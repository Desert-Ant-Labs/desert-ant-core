// A text decoder on a Vulkan GPU through the decoder ops (CAntGPU's antops.h): the same mapped file and checks as
// DecoderModel, greedy decoding on the device. Float activations, so its tokens agree with a float reference rather
// than match the CPU kernels' int8 bits; the caller self-tests it against the CPU kernels and keeps them as the fallback.
#if canImport(CAntGPU)
import CAntGPU

public final class VulkanDecoderModel: @unchecked Sendable {
    public let decoder: TextDecoder
    /// Positions a prompt and its reply take at most.
    public let context: Int
    private let ctx: OpaquePointer
    private let dec: OpaquePointer

    /// Opens Vulkan device `device` (GPUDevice.list's index) and uploads the file's weights. Throws GPUError when the
    /// device can't run the ops, or AntKernelsError.format naming a matrix the ops don't take (a format other than Q8C and
    /// Q4, or a shape outside their tiles), which the CPU kernels may still run.
    public init(path: String, device: Int, context: Int) throws {
        decoder = try TextDecoder(path: path)
        let d = decoder
        guard context >= 1, context <= d.maxPositions else { throw AntKernelsError.format("a context of \(context), the file takes \(d.maxPositions)") }
        self.context = context
        var code: Int32 = 0
        var err = [CChar](repeating: 0, count: 512)
        guard let c = ao_open(Int32(device), &code, &err, 512) else { throw GPUError(code: code, detail: String(cString: err)) }
        func matrix(_ m: Q4Matrix) -> ao_matrix {
            var a = ao_matrix()
            a.rows = Int32(m.rows); a.cols = Int32(m.cols); a.codes = UnsafeRawPointer(m.codes)
            if let rs = m.rowScales, !m.q6 { a.format = Int32(AO_Q8C); a.scales = UnsafeRawPointer(rs) }
            else if m.rowScales == nil, !m.q8 { a.format = Int32(AO_Q4); a.scales = UnsafeRawPointer(m.scales) }
            else { a.format = 0; a.scales = UnsafeRawPointer(m.scales) }
            return a
        }
        let layers = d.L
        let natt = layers.map { Optional($0.normAtt) }, nmlp = layers.map { Optional($0.normMLP) }
        let qkv = layers.map { matrix($0.qkv) }, o = layers.map { matrix($0.o) }, up = layers.map { matrix($0.up) }, down = layers.map { matrix($0.down) }
        let stops = Array(d.stop.sorted().prefix(5))
        guard d.tied, stops.count <= 4 else {
            ao_close(c)
            throw AntKernelsError.format(d.tied ? "\(d.stop.count) stop tokens, the GPU decoder takes 4" : "an untied head")
        }
        let made: OpaquePointer? = d.invFreq.withUnsafeBufferPointer { inv in
            natt.withUnsafeBufferPointer { na in nmlp.withUnsafeBufferPointer { nm in
                qkv.withUnsafeBufferPointer { q in o.withUnsafeBufferPointer { ob in up.withUnsafeBufferPointer { u in down.withUnsafeBufferPointer { dn in
                    var s = ao_decoder_desc()
                    s.layers = Int32(d.layers); s.width = Int32(d.width); s.heads = Int32(d.heads); s.kv_heads = Int32(d.kvHeads)
                    s.head_dim = Int32(d.headDim); s.ff = Int32(d.ff); s.vocab = Int32(d.vocab)
                    s.embed_scale = d.embedScale; s.residual = d.residual; s.attn_scale = d.attentionScale; s.logit_scale = d.logitScale
                    s.eps = d.eps; s.rope_scale = d.ropeScale
                    s.inv_freq = inv.baseAddress; s.embed = matrix(d.embed); s.norm = d.norm
                    s.norm_att = na.baseAddress; s.norm_mlp = nm.baseAddress
                    s.qkv = q.baseAddress; s.o = ob.baseAddress; s.up = u.baseAddress; s.down = dn.baseAddress
                    s.nstop = Int32(stops.count)
                    withUnsafeMutableBytes(of: &s.stop) { b in for (i, t) in stops.enumerated() { b.storeBytes(of: UInt32(t), toByteOffset: i * 4, as: UInt32.self) } }
                    return ao_decoder(c, &s, Int32(context), &code, &err, 512)
                } } } }
            } }
        }
        guard let made else {
            ao_close(c)
            let why = String(cString: err)
            if code == AO_FORMAT || code == AO_CONTEXT { throw AntKernelsError.format(why) }
            throw GPUError(code: code, detail: why)
        }
        ctx = c; dec = made
    }

    deinit {
        ao_decoder_free(dec)
        ao_close(ctx)
    }

    public var deviceName: String { String(cString: ao_device_name(ctx)) }

    /// The decode path against the prefill path on the same tokens: `steps` greedy steps after `prompt`, then a prefill of
    /// the prompt and the tokens the last step followed. Nil when the last step's logits and the prefill's pick the same
    /// token and keep a cosine of 0.999 (both the float path, through different kernels), else what differs.
    public func decodeMatchesPrefill(prompt: [Int], steps: Int = 8) throws -> String? {
        let g = try generate(prompt: prompt, maxTokens: steps)
        let decoded = Array(UnsafeBufferPointer(start: ao_logits(dec), count: decoder.vocab))
        // The last step ran after every token but the last written, or after all of them when a stop token ended it.
        let followed = g.stopped ? g.tokens : Array(g.tokens.dropLast())
        guard !followed.isEmpty else { return nil }
        let prefilled = try logits(after: prompt + followed)
        func argmax(_ v: [Float]) -> Int { v.indices.max { v[$0] < v[$1] || (v[$0] == v[$1] && $0 > $1) }! }
        var dot = 0.0, aa = 0.0, bb = 0.0
        for (x, y) in zip(decoded, prefilled) { dot += Double(x) * Double(y); aa += Double(x) * Double(x); bb += Double(y) * Double(y) }
        let cosine = dot / max(1e-30, (aa * bb).squareRoot())
        if argmax(decoded) != argmax(prefilled) { return "decode picks \(argmax(decoded)), prefill \(argmax(prefilled))" }
        return cosine >= 0.999 ? nil : "decode against prefill: cosine \(cosine)"
    }

    /// The logits after `prompt` (times the logits multiplier), from a prefill alone: the self-test's output.
    public func logits(after prompt: [Int]) throws -> [Float] {
        _ = try generate(prompt: prompt, maxTokens: 0)
        return Array(UnsafeBufferPointer(start: ao_logits(dec), count: decoder.vocab))
    }
    public var tokenizer: BPETokenizer { decoder.tokenizer }

    /// Greedy tokens after `prompt`, up to `maxTokens`, a stop token ending them. Throws NonFiniteLogits when a step's
    /// logits are not all finite, AntKernelsError for a prompt the context or vocabulary refuses, GPUError when the
    /// device fails (lost, timed out), after which every call throws.
    public func generate(prompt: [Int], maxTokens: Int) throws -> Generation {
        guard !prompt.isEmpty else { throw AntKernelsError.format("an empty prompt") }
        guard prompt.allSatisfy({ $0 >= 0 && $0 < decoder.vocab }) else { throw AntKernelsError.format("a token past the vocabulary") }
        guard maxTokens >= 0, prompt.count + maxTokens <= context else {
            throw AntKernelsError.format("\(prompt.count + maxTokens) positions, the GPU decoder holds \(context)")
        }
        var out = [Int32](repeating: 0, count: max(1, maxTokens))
        var stopped: Int32 = 0, bad: Int32 = -1
        var st = ao_stats()
        let ids = prompt.map { Int32($0) }
        let n = ao_generate(dec, ids, Int32(ids.count), Int32(maxTokens), &out, &stopped, &bad, &st)
        if n == AG_NONFINITE { throw NonFiniteLogits(step: Int(bad)) }
        if n == AO_CONTEXT || n == AO_FORMAT { throw AntKernelsError.format("a prompt the GPU decoder refuses") }
        guard n >= 0 else { throw GPUError(code: n, detail: "generating on \(deviceName)") }
        return Generation(tokens: out.prefix(Int(n)).map { Int($0) }, stopped: stopped != 0, promptTokens: prompt.count,
                          prefillSeconds: st.prefill_ms / 1000, decodeSeconds: st.decode_ms / 1000)
    }
}
#endif
