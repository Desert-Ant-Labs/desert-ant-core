// The greedy TDT decode on the GPU beside a ConformerGPU: the file's decode step (dec.*) as fp16 weights on the same
// device, every window's steps in recorded chunks resubmitted only until every window is done, so the host waits once a
// chunk instead of once a step and runs only the steps the group needs. Not bit-exact to the CPU kernels' Q8 step (fp16
// weights, fp32 sums); the transcript is the gate.
#if canImport(CAntGPU)
import CAntGPU

public final class DecoderGPU: @unchecked Sendable {
    let backend: VulkanBackend
    let dec: OpaquePointer
    public let hidden: Int, rows: Int, vocab: Int, maxWindows: Int, maxTokens: Int, lanes: Int

    /// The decode of `gpu`'s file on a stream of its own: `rows` joint rows (`vocab` token rows with the blank, then
    /// the durations), the token embeddings [vocab][hidden] as fp16 bits, up to `maxWindows` windows of `maxTokens`
    /// tokens in `lanes` lanes (32 at most).
    public init(gpu: ConformerGPU, embedding: UnsafePointer<UInt16>, rows: Int, vocab: Int, maxWindows: Int, maxTokens: Int, lanes: Int) throws {
        guard let w = gpu.encoder.decodeStep else { throw AntKernelsError.format("the file has no decode step") }
        guard ag_has_decode(gpu.backend.ctx) != 0 else { throw GPUError(code: AG_UNSUPPORTED, detail: "the device has no decode kernels") }
        let backend = try VulkanBackend(streamOf: gpu.backend)
        self.backend = backend
        hidden = w.hidden; self.rows = rows; self.vocab = vocab
        self.maxWindows = maxWindows; self.maxTokens = maxTokens; self.lanes = lanes
        let ms = [w.l0, w.l1, w.proj, w.head]
        let codes: [UnsafePointer<UInt8>?] = ms.map { $0.codes }
        let scales: [UnsafePointer<UInt16>?] = ms.map { $0.scales }
        let bias: [UnsafePointer<Float>?] = [w.b0, w.b1, w.projB, w.headB]
        var code: Int32 = 0
        let d = codes.withUnsafeBufferPointer { c in scales.withUnsafeBufferPointer { s in bias.withUnsafeBufferPointer { b in
            ag_decoder_q8(backend.ctx, Int32(w.hidden), Int32(rows), Int32(vocab), Int32(w.logits), c.baseAddress, s.baseAddress, b.baseAddress,
                          embedding, Int32(maxWindows), Int32(maxTokens), Int32(lanes), &code)
        }}}
        guard let d else { throw GPUError(code: code, detail: "the decoder") }
        dec = d
    }

    deinit { ag_decoder_free(backend.ctx, dec) }

    /// Every window's tokens with their first frame and end: projections [window][hidden][frames] (frames a window),
    /// window w valid for valid[w] frames.
    public func decode(projections: UnsafePointer<Float>, frames: Int, valid: [Int], blank: Int, durations: [Int])
        throws -> (tokens: [[Int]], frames: [[Int]], ends: [[Int]], steps: Int) {
        let n = valid.count
        guard n <= maxWindows else { throw GPUError(code: AG_UNSUPPORTED, detail: "\(n) windows, the decoder holds \(maxWindows)") }
        var counts = [Int32](repeating: 0, count: n)
        var tok = [Int32](repeating: 0, count: n * maxTokens), frm = tok, end = tok
        let v = valid.map(Int32.init), du = durations.map(Int32.init)
        let steps = ag_decode_host(backend.ctx, dec, projections, Int32(frames), 1, Int32(n), v, Int32(lanes), Int32(blank), du, Int32(du.count),
                                   Int32(maxTokens), &counts, &tok, &frm, &end)
        guard steps >= 0 else { throw GPUError(code: steps, detail: "the decode") }
        var t = [[Int]](), f = [[Int]](), e = [[Int]]()
        for w in 0..<n {
            let r = (w * maxTokens)..<(w * maxTokens + Int(counts[w]))
            t.append(tok[r].map(Int.init)); f.append(frm[r].map(Int.init)); e.append(end[r].map(Int.init))
        }
        return (t, f, e, Int(steps))
    }
}
#endif
