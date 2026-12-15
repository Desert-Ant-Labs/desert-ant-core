// A waveform network on the Ant Kernels: samples to each output's frames. Convolutions and linears with int8 weights
// run on the text encoder's int8 products (one activation scale per 32 inputs, its order on every CPU), a convolution
// over its windows gathered a block of frames at a time; LayerNorm, GELU and attention are the text encoder's too.
import CAntKernels
#if canImport(Glibc)
import Glibc
#elseif canImport(Android)
import Android
#elseif canImport(ucrt)
import ucrt
#elseif canImport(WASILibc)
import WASILibc
#else
import Darwin
#endif

public final class AudioModel: @unchecked Sendable {
    public let network: AudioNetwork
    let backend: CPUBackend
    /// Floats of windows gathered at once for an int8 conv.
    static let windowFloats = 1 << 21
    /// Frame chunks of a channel norm's sums: fixed, so the sums don't depend on the threads.
    static let normChunks = 64

    /// `threads` run every op, `productThreads` (little cores past `threads`) join the matrix products. Workers pin
    /// from the `pinBase`-th fastest CPU. `sharing` reuses another model's weights and repacked matrices.
    public init(path: String, threads: Int, productThreads: Int, pinBase: Int = 0, sharing: AudioModel? = nil) throws {
        network = try sharing?.network ?? AudioNetwork(path: path)
        backend = CPUBackend(pool: Pool(threads: max(productThreads, threads), narrow: threads, pinBase: pinBase), gemvThreads: threads)
        backend.activationBlock = 32
        backend.textOrder = true
        if let other = sharing { backend.packed = other.backend.packed } else { backend.prepare(network.matrices) }
    }

    public enum Failure: Error, Equatable {
        /// A waveform of no samples, or more than the file's longest.
        case samples(Int, most: Int)
        /// A waveform too short for op `op` to give a frame.
        case tooShort(samples: Int, op: Int)
    }

    public struct Output: Sendable { public let name: String; public let frames: Int; public let width: Int; public let values: [Float] }

    /// Every output on `count` samples.
    public func run(_ samples: UnsafePointer<Float>, count: Int) throws -> [Output] {
        let net = network
        guard (1...net.maxSamples).contains(count) else { throw Failure.samples(count, most: net.maxSamples) }
        var frames = [count]
        for (i, op) in net.ops.enumerated() {
            let n = op.frames(frames[op.src])
            guard n > 0 else { throw Failure.tooShort(samples: count, op: i) }
            frames.append(n)
        }
        // The last op reading each tensor, so its memory goes back once read; outputs stay.
        var last = [Int](repeating: -1, count: net.widths.count)
        for (i, op) in net.ops.enumerated() {
            last[op.src] = i
            if let r = op.residual { last[r] = i }
        }
        for o in net.outputs { last[o.tensor] = Int.max }

        return backend.pool.withCaller(pinned: backend.profile.pinCaller, always: true) {
            var tensors = [UnsafeMutablePointer<Float>?](repeating: nil, count: net.widths.count)
            defer { for (i, t) in tensors.enumerated() where i > 0 { t?.deallocate() } }
            tensors[0] = UnsafeMutablePointer(mutating: samples)
            for (i, op) in net.ops.enumerated() {
                let y = UnsafeMutablePointer<Float>.allocate(capacity: frames[op.out] * op.cout)
                tensors[op.out] = y
                run(op, tensors[op.src]!, frames: frames[op.src], into: y, outFrames: frames[op.out])
                if op.gelu { backend.gelu(y, count: frames[op.out] * op.cout) }
                if let r = op.residual {
                    let x = tensors[r]!, W = op.cout
                    backend.byRows(frames[op.out]) { a, b in addInPlace(y + a * W, x + a * W, (b - a) * W) }
                }
                for t in [op.src] + (op.residual.map { [$0] } ?? []) where t > 0 && last[t] == i {
                    tensors[t]?.deallocate(); tensors[t] = nil
                }
            }
            return net.outputs.map { o in
                let n = frames[o.tensor] * net.widths[o.tensor]
                return Output(name: o.name, frames: frames[o.tensor], width: net.widths[o.tensor],
                              values: Array(UnsafeBufferPointer(start: tensors[o.tensor]!, count: n)))
            }
        }
    }

    private func run(_ op: AudioNetwork.Op, _ x: UnsafeMutablePointer<Float>, frames T: Int, into y: UnsafeMutablePointer<Float>, outFrames To: Int) {
        let b = backend
        switch op.kind {
        case .conv where !op.matrices.isEmpty:
            conv8(op, x, frames: T, into: y, outFrames: To)
        case .conv,
             .linear where op.floats != nil:
            let k = op.kind == .conv ? op.kernel : 1, s = op.kind == .conv ? op.stride : 1, g = op.kind == .conv ? op.groups : 1
            let w = op.floats!, bias = op.bias!
            b.byRows(To) { a, e in
                ant_audio_conv_f32(x, Int32(T), Int32(op.cin), w, bias, Int32(op.cout), Int32(g), Int32(k), Int32(s), Int32(op.padLeft),
                                   Int32(a), Int32(e), y)
            }
        case .linear:
            linear8(op.matrices[0], op.bias!, x, rows: T, cout: op.cout, into: y, stride: op.cout)
        case .channelNorm:
            channelNorm(op, x, frames: T, into: y)
        case .layerNorm:
            b.layerNorm(x, y, residual: nil, op.norm!, rows: T, width: op.cout, eps: op.p, feeding: nil)
        case .attention:
            var zero: Float = 0
            b.attention(x, spans: [(0, T)], width: op.cout, heads: op.heads, zeros: &zero, longest: T, into: y)
        case .softmax:
            let C = op.cout, m = op.p
            b.byRows(T) { a, e in
                for t in a..<e {
                    let r = x + t * C, o = y + t * C
                    var top = -Float.infinity
                    for c in 0..<C { top = max(top, r[c] * m) }
                    var sum: Float = 0
                    for c in 0..<C { o[c] = expf(r[c] * m - top); sum += o[c] }
                    let inv = 1 / sum
                    for c in 0..<C { o[c] *= inv }
                }
            }
        }
    }

    /// y[rows][stride] (the first cout columns) = W x + bias on the int8 product; through a scratch when the matrix's
    /// rows are padded past cout or y's rows are wider.
    private func linear8(_ w: Q4Matrix, _ bias: UnsafePointer<Float>, _ x: UnsafeMutablePointer<Float>, rows n: Int, cout: Int,
                         into y: UnsafeMutablePointer<Float>, stride: Int) {
        if w.rows == stride {
            backend.linear(w, x, rows: n, into: y, bias: bias, siluInput: false, reluOutput: false)
            return
        }
        let scratch = UnsafeMutablePointer<Float>.allocate(capacity: n * w.rows)
        defer { scratch.deallocate() }
        backend.linear(w, x, rows: n, into: scratch, bias: bias, siluInput: false, reluOutput: false)
        for t in 0..<n { (y + t * stride).update(from: scratch + t * w.rows, count: cout) }
    }

    /// An int8 convolution: per group, a block of frames' windows gathered as rows, then the product.
    private func conv8(_ op: AudioNetwork.Op, _ x: UnsafeMutablePointer<Float>, frames T: Int, into y: UnsafeMutablePointer<Float>, outFrames To: Int) {
        let g = op.groups, cg = op.cin / g, og = op.cout / g, K = op.kernel * cg
        let block = max(16, min(To, Self.windowFloats / K))
        let windows = UnsafeMutablePointer<Float>.allocate(capacity: block * K)
        defer { windows.deallocate() }
        for t0 in stride(from: 0, to: To, by: block) {
            let n = min(block, To - t0)
            for j in 0..<g {
                backend.byRows(n) { a, e in
                    ant_audio_windows(x, Int32(T), Int32(op.cin), Int32(op.kernel), Int32(op.stride), Int32(op.padLeft), Int32(j * cg), Int32(cg),
                                      Int32(t0 + a), Int32(t0 + e), windows + a * K)
                }
                let m = op.matrices[g == 1 ? 0 : j]
                if g == 1 {
                    linear8(m, op.bias!, windows, rows: n, cout: op.cout, into: y + t0 * op.cout, stride: op.cout)
                } else {
                    let part = UnsafeMutablePointer<Float>.allocate(capacity: n * og)
                    defer { part.deallocate() }
                    linear8(m, op.bias! + j * og, windows, rows: n, cout: og, into: part, stride: og)
                    for t in 0..<n { (y + (t0 + t) * op.cout + j * og).update(from: part + t * og, count: og) }
                }
            }
        }
    }

    /// GroupNorm with a group per channel: each channel over the frames. The sums run over fixed chunks, added in order.
    private func channelNorm(_ op: AudioNetwork.Op, _ x: UnsafeMutablePointer<Float>, frames T: Int, into y: UnsafeMutablePointer<Float>) {
        let C = op.cout, chunks = min(Self.normChunks, T), per = (T + chunks - 1) / chunks
        let sums = UnsafeMutablePointer<Double>.allocate(capacity: 2 * chunks * C)
        defer { sums.deallocate() }
        backend.pool.parallelFor(chunks) { a, e in
            for i in a..<e {
                let t0 = min(T, i * per), t1 = min(T, t0 + per)
                ant_audio_channel_sums(x, Int32(C), Int32(t0), Int32(t1), sums + 2 * i * C, sums + (2 * i + 1) * C)
            }
        }
        var scale = [Float](repeating: 0, count: C), shift = [Float](repeating: 0, count: C)
        let (w, b) = op.norm!
        for c in 0..<C {
            var s = 0.0, q = 0.0
            for i in 0..<chunks { s += sums[2 * i * C + c]; q += sums[(2 * i + 1) * C + c] }
            let mean = s / Double(T), variance = max(0, q / Double(T) - mean * mean)
            let inv = 1 / (variance + Double(op.p)).squareRoot()
            scale[c] = Float(inv) * w[c]
            shift[c] = b[c] - Float(mean * inv) * w[c]
        }
        scale.withUnsafeBufferPointer { sp in shift.withUnsafeBufferPointer { hp in
            backend.byRows(T) { a, e in ant_audio_channel_apply(x, Int32(C), sp.baseAddress!, hp.baseAddress!, Int32(a), Int32(e), y) }
        } }
    }

    public func pinned<T>(_ body: () throws -> T) rethrows -> T { try backend.pool.withCaller(pinned: true, body) }
}
