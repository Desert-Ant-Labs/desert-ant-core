// A text encoder's forward pass on a backend. The kept tokens of every sequence in a batch go through the trunk as one
// set of rows, each sequence attending only to its own, so the products see the whole batch and no padding is computed.
// A dropped token changes no kept token's state, so this is the model's own arithmetic, not an approximation of it.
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

/// The ops a text encoder asks beyond the conformer's.
protocol TextBackend: AntBackend {
    /// GELU (erf) in place over the first `count` floats.
    func gelu(_ x: Buffer, count: Int)
    /// Self-attention of each span of rows over its own rows, from qkv rows [rows][3 width]. `zeros`: at least
    /// (2 longest - 1) x width zeros, the relative attention's position rows.
    func attention(_ qkv: Buffer, spans: [(start: Int, count: Int)], width: Int, heads: Int, zeros: UnsafePointer<Float>, longest: Int,
                   into out: Buffer)
    /// The pre-LN layers' self-attention: each query of a span over the keys within `window` of it on each side (0: every
    /// key of its span), from qkv rows [rows][3 width] already rotated.
    func windowAttention(_ qkv: Buffer, spans: [(start: Int, count: Int)], width: Int, heads: Int, window: Int, into out: Buffer)
    /// Rotary positions on the queries and keys of qkv rows [rows][3 width], in place: row t's position `positions[t]`
    /// picks its row of `cos` and `sin` [positions][head width / 2]; each head's halves (x1, x2) become
    /// (x1 cos - x2 sin, x2 cos + x1 sin).
    func rope(_ qkv: Buffer, rows: Int, width: Int, heads: Int, positions: [Int], cos: UnsafePointer<Float>, sin: UnsafePointer<Float>)
    /// y[rows][ff] = GELU(x[:, :ff]) * x[:, ff:], from x [rows][2 ff].
    func geglu(_ x: Buffer, rows: Int, ff: Int, into y: Buffer)
    /// x += h over the first `count` floats.
    func add(_ x: Buffer, _ h: Buffer, count: Int)
    /// Fused pre-LN step: x += h in place, then y = layerNorm(x).
    func addPreNorm(_ x: Buffer, _ h: Buffer, _ norm: Norm, into y: Buffer, rows: Int, width: Int, eps: Float)
}

extension CPUBackend: TextBackend {
    func gelu(_ x: Buffer, count: Int) {
        let lanes = 256
        pool.parallelFor((count + lanes - 1) / lanes) { a, b in kernels.gelu!(x + a * lanes, Int32(min(b * lanes, count) - a * lanes)) }
    }

    /// text_attention per (head, block of queries) of each span, every item with work of its own: the one arithmetic
    /// every instruction set gives to the bit, so every CPU picks the same clips.
    func attention(_ qkv: Buffer, spans: [(start: Int, count: Int)], width W: Int, heads: Int, zeros: UnsafePointer<Float>, longest: Int,
                   into out: Buffer) {
        let D = W / heads, qb = CPUBackend.queryBlock
        #if os(WASI)
        let starts = spans.map { Int32($0.start) }, counts = spans.map { Int32($0.count) }
        ant_wasm_text_attention_spans(qkv, starts, counts, Int32(spans.count), Int32(W), Int32(heads), 1 / Float(D).squareRoot(), Int32(qb), out)
        #else
        for s in spans where s.count > 0 {
            let nb = (s.count + qb - 1) / qb, work = (ant_text_attention_work(Int32(s.count), Int32(D), Int32(qb)) + 63) / 64 * 64
            if heads * nb * work > textWorkCap { textWork?.deallocate(); textWorkCap = heads * nb * work; textWork = .allocate(byteCount: textWorkCap, alignment: 64) }
            var a = TextAttention(qkv: qkv + s.start * 3 * W, T: s.count, W: W, D: D, nb: nb, work: work, base: textWork!, out: out + s.start * W,
                                  scale: 1 / Float(D).squareRoot())
            withUnsafeMutablePointer(to: &a) { ap in
                pool.items(heads * nb, CPUBackend.textAttentionItems, UnsafeMutableRawPointer(ap), chunk: 1, wide: profile.wideAttention,
                           reserve: profile.wideAttention ? profile.littleReserve * pool.narrow : 0)
            }
        }
        #endif
    }
}

extension CPUBackend {
    /// Each block of queries on `text_window_attention`: every query over its own window of keys, to the bit the
    /// arithmetic of a span that holds exactly those keys, on every instruction set, with the block's keys quantized
    /// once. A global layer, or a span inside one window, is the whole span's `attention`.
    func windowAttention(_ qkv: Buffer, spans: [(start: Int, count: Int)], width W: Int, heads: Int, window: Int, into out: Buffer) {
        let D = W / heads, qb = CPUBackend.queryBlock
        for s in spans where s.count > 0 {
            if window == 0 || s.count <= window + 1 {
                attention(qkv, spans: [s], width: W, heads: heads, zeros: qkv, longest: s.count, into: out)
                continue
            }
            let nb = (s.count + qb - 1) / qb, work = (ant_text_window_work(Int32(D), Int32(window), Int32(qb)) + 63) / 64 * 64
            if heads * nb * work > textWorkCap { textWork?.deallocate(); textWorkCap = heads * nb * work; textWork = .allocate(byteCount: textWorkCap, alignment: 64) }
            var a = TextAttention(qkv: qkv + s.start * 3 * W, T: s.count, W: W, D: D, nb: nb, work: work, base: textWork!, out: out + s.start * W,
                                  scale: 1 / Float(D).squareRoot(), window: window)
            withUnsafeMutablePointer(to: &a) { ap in
                pool.items(heads * nb, CPUBackend.textWindowItems, UnsafeMutableRawPointer(ap), chunk: 1, wide: profile.wideAttention,
                           reserve: profile.wideAttention ? profile.littleReserve * pool.narrow : 0)
            }
        }
    }

    static let textWindowItems: ItemsBody = { raw, a, b in
        let s = raw!.assumingMemoryBound(to: TextAttention.self).pointee, qb = CPUBackend.queryBlock
        for item in a..<b {
            let h = item / s.nb, i0 = (item % s.nb) * qb
            kernels.text_window_attention!(s.qkv, Int32(s.T), Int32(s.W), Int32(s.D), s.scale, Int32(s.window), s.base + item * s.work,
                                           s.out, Int32(h), Int32(i0), Int32(min(s.T, i0 + qb)))
        }
    }

    func rope(_ qkv: Buffer, rows n: Int, width W: Int, heads: Int, positions: [Int], cos: UnsafePointer<Float>, sin: UnsafePointer<Float>) {
        let D = W / heads, half = D / 2
        positions.withUnsafeBufferPointer { ps in
            let ps = ps.baseAddress!
            byRows(n) { r0, r1 in
                for t in r0..<r1 {
                    let c = cos + ps[t] * half, s = sin + ps[t] * half, row = qkv + t * 3 * W
                    for v in 0..<(2 * heads) {
                        let x = row + v * D
                        for d in 0..<half {
                            let x1 = x[d], x2 = x[d + half]
                            x[d] = x1 * c[d] - x2 * s[d]
                            x[d + half] = x2 * c[d] + x1 * s[d]
                        }
                    }
                }
            }
        }
    }

    func geglu(_ x: Buffer, rows n: Int, ff: Int, into y: Buffer) {
        byRows(n, wide: profile.wideRows) { r0, r1 in
            for t in r0..<r1 {
                let a = x + t * 2 * ff, o = y + t * ff
                kernels.gelu!(a, Int32(ff))
                for j in 0..<ff { o[j] = a[j] * a[ff + j] }
            }
        }
    }

    func add(_ x: Buffer, _ h: Buffer, count: Int) {
        let lanes = 1024
        pool.parallelFor((count + lanes - 1) / lanes) { a, b in
            for i in (a * lanes)..<min(b * lanes, count) { x[i] += h[i] }
        }
    }

    func addPreNorm(_ x: Buffer, _ h: Buffer, _ norm: Norm, into y: Buffer, rows n: Int, width W: Int, eps: Float) {
        #if os(WASI)
        if textOrder {
            ant_wasm_text_norm(x, h, 1, 1, norm.w, norm.b, y, nil, nil, nil, Int32(n), Int32(W), eps)
            return
        }
        #endif
        let addNorm = (textOrder ? kernels.text_add_layer_norm : kernels.add_layer_norm)!
        byRows(n, wide: profile.wideRows) { r0, r1 in
            for t in r0..<r1 { addNorm(x + t * W, h + t * W, 1, norm.w, norm.b, y + t * W, Int32(W), eps) }
        }
    }
}

struct TextAttention {
    var qkv: UnsafeMutablePointer<Float>; var T: Int; var W: Int; var D: Int; var nb: Int; var work: Int; var base: UnsafeMutableRawPointer
    var out: UnsafeMutablePointer<Float>; var scale: Float
    /// The keys a query reaches on each side, for the pre-LN layers' windows.
    var window = 0
}

extension CPUBackend {
    static let textAttentionItems: ItemsBody = { raw, a, b in
        let s = raw!.assumingMemoryBound(to: TextAttention.self).pointee, qb = CPUBackend.queryBlock
        for i in a..<b {
            let h = i / s.nb, i0 = (i % s.nb) * qb
            kernels.text_attention!(s.qkv, Int32(s.T), Int32(s.W), Int32(s.D), s.scale, s.base + i * s.work, s.out, Int32(h), Int32(i0),
                                    Int32(min(s.T, i0 + qb)))
        }
    }
}

final class TextRunner<B: TextBackend> {
    let backend: B
    /// Rows the buffers hold.
    var capacity = 0
    var x: B.Buffer!, h: B.Buffer!, big: B.Buffer!, att: B.Buffer!
    /// Pre-LN only: the normed rows a layer's products read, and the gated GELU's [rows][ff].
    var y: B.Buffer!, gate: B.Buffer!
    /// Pre-LN only: the rotary angles' cosines and sines [longest][head width / 2].
    var ropeCos: UnsafeMutablePointer<Float>? = nil, ropeSin: UnsafeMutablePointer<Float>? = nil
    var xHost: UnsafeMutablePointer<Float>? = nil
    let zeros: UnsafeMutablePointer<Float>, longest: Int

    init(backend: B, encoder f: TextEncoder) {
        self.backend = backend
        longest = f.functions.map(\.maxTokens).max()!
        // Attention's position rows; a file with no layers attends to nothing.
        let n = f.layers > 0 ? (2 * longest - 1) * f.width : 1
        zeros = .allocate(capacity: n)
        zeros.initialize(repeating: 0, count: n)
        if let p = f.pre {
            // Position t's angle is t x inv_freq in f32, as torch forms it; its cosine and sine rounded from double.
            let half = f.width / f.heads / 2
            // TextModel.run refuses a position outside these rows (TextEncoder.positionRows) before anything reads them.
            let rows = f.ropeRows
            let c = UnsafeMutablePointer<Float>.allocate(capacity: rows * half), s = UnsafeMutablePointer<Float>.allocate(capacity: rows * half)
            for t in 0..<rows {
                for d in 0..<half {
                    let angle = Float(t) * p.invFreq[d]
                    c[t * half + d] = Float(cos(Double(angle)))
                    s[t * half + d] = Float(sin(Double(angle)))
                }
            }
            ropeCos = c; ropeSin = s
        }
    }

    deinit {
        release()
        zeros.deallocate()
        ropeCos?.deallocate(); ropeSin?.deallocate()
    }

    func release() {
        guard capacity > 0 else { return }
        for b in [h, big, att] { backend.release(b!) }
        for b in [y, gate] { if let b { backend.release(b) } }
        xHost?.deallocate()
    }

    func ensure(_ f: TextEncoder, rows n: Int) {
        guard n > capacity else { return }
        release()
        capacity = max(n, capacity * 2)
        let W = f.width
        xHost = .allocate(capacity: capacity * W)
        x = backend.host(xHost!)
        let wide = f.pre == nil ? max(f.ff, 3 * W) : max(2 * f.ff, 3 * W)
        h = backend.buffer(floats: capacity * W); big = backend.buffer(floats: capacity * wide); att = backend.buffer(floats: capacity * W)
        if f.pre != nil { y = backend.buffer(floats: capacity * W); gate = backend.buffer(floats: capacity * f.ff) }
    }

    /// The trunk over the kept tokens of `spans` (each sequence's ids, in order, with its position ids), leaving their
    /// last hidden states in `xHost` [rows][width].
    func encode(_ f: TextEncoder, ids: [Int], positions: [Int], spans: [(start: Int, count: Int)]) {
        let n = ids.count, W = f.width
        ensure(f, rows: n)
        if let p = f.pre { return encodePre(f, p, ids: ids, positions: positions, spans: spans) }
        let xp = xHost!
        for t in 0..<n {
            let row = xp + t * W
            f.token(ids[t], into: row)
            if let table = f.positionTable {
                let p = table + positions[t] * W
                for c in 0..<W { row[c] += p[c] }
            }
        }
        let b = backend
        if let norm = f.embedNorm { b.layerNorm(x, x, residual: nil, norm, rows: n, width: W, eps: f.eps, feeding: nil) }
        for ly in f.L {
            b.linear(ly.qkv, x, rows: n, into: big, bias: ly.qkvB, siluInput: false, reluOutput: false)
            b.attention(big, spans: spans, width: W, heads: f.heads, zeros: zeros, longest: longest, into: att)
            b.linear(ly.o, att, rows: n, into: h, bias: ly.oB, siluInput: false, reluOutput: false)
            b.addLayerNorm(x, h, residual: 1, ly.norm1, then: nil, rows: n, width: W, eps: f.eps, feeding: nil)
            b.linear(ly.up, x, rows: n, into: big, bias: ly.upB, siluInput: false, reluOutput: false)
            b.gelu(big, count: n * f.ff)
            b.linear(ly.down, big, rows: n, into: h, bias: ly.downB, siluInput: false, reluOutput: false)
            b.addLayerNorm(x, h, residual: 1, ly.norm2, then: nil, rows: n, width: W, eps: f.eps, feeding: nil)
        }
    }

    /// The pre-LN trunk (ModernBERT's): the token rows, the embedding norm, then per layer
    /// x += o(attention(rope(qkv(norm1(x))))) and x += down(geglu(up(norm2(x)))), and the final norm in place, every
    /// norm without a bias. Leaves the last hidden states in `xHost`.
    func encodePre(_ f: TextEncoder, _ p: TextEncoder.Pre, ids: [Int], positions: [Int], spans: [(start: Int, count: Int)]) {
        let n = ids.count, W = f.width, xp = xHost!, b = backend
        for t in 0..<n { f.token(ids[t], into: xp + t * W) }
        if let e = f.embedNorm { b.layerNorm(x, x, residual: nil, e, rows: n, width: W, eps: f.eps, feeding: nil) }
        var pendingAdd = false
        for ly in p.layers {
            let input: B.Buffer
            if let w = ly.norm1 {
                if pendingAdd {
                    b.addPreNorm(x, h, (w, UnsafePointer(p.zeros)), into: y, rows: n, width: W, eps: f.eps)
                    pendingAdd = false
                } else {
                    b.layerNorm(x, y, residual: nil, (w, UnsafePointer(p.zeros)), rows: n, width: W, eps: f.eps, feeding: nil)
                }
                input = y
            } else {
                if pendingAdd { b.add(x, h, count: n * W); pendingAdd = false }
                input = x
            }
            b.linear(ly.qkv, input, rows: n, into: big, bias: nil, siluInput: false, reluOutput: false)
            b.rope(big, rows: n, width: W, heads: f.heads, positions: positions, cos: ropeCos!, sin: ropeSin!)
            b.windowAttention(big, spans: spans, width: W, heads: f.heads, window: ly.window, into: att)
            b.linear(ly.o, att, rows: n, into: h, bias: nil, siluInput: false, reluOutput: false)
            b.addPreNorm(x, h, (ly.norm2, UnsafePointer(p.zeros)), into: y, rows: n, width: W, eps: f.eps)
            b.linear(ly.up, y, rows: n, into: big, bias: nil, siluInput: false, reluOutput: false)
            b.geglu(big, rows: n, ff: f.ff, into: gate)
            b.linear(ly.down, gate, rows: n, into: h, bias: nil, siluInput: false, reluOutput: false)
            pendingAdd = true
        }
        if pendingAdd {
            b.addPreNorm(x, h, (p.final, UnsafePointer(p.zeros)), into: x, rows: n, width: W, eps: f.eps)
        } else {
            b.layerNorm(x, x, residual: nil, (p.final, UnsafePointer(p.zeros)), rows: n, width: W, eps: f.eps, feeding: nil)
        }
    }

    /// The function's ops over `sequences` rows: tensor 0's mean per span, then the linears, or a per-token head over
    /// the kept rows (`places`: each one's index among the `T` token rows of every sequence). Every pooled tensor's rows
    /// are zero-padded to a multiple of 32, the width the next product reads. Returns each output [sequences][its width],
    /// or [sequences][T][its width] for a per-token head.
    /// A file with no layers never ran the trunk: its pool sums the kept `ids`' table rows in order and divides by
    /// their count, as Gist's pool always has.
    func heads(_ f: TextEncoder, _ fn: TextEncoder.Function, spans: [(start: Int, count: Int)], extra: UnsafePointer<Float>?, places: [Int],
               tokens T: Int, ids: [Int], bag: TextModel.BagInputs? = nil) -> [[Float]] {
        let B = spans.count, W = f.width
        func stride(_ w: Int) -> Int { (w + 31) / 32 * 32 }
        var tensors = [[Float]](repeating: [], count: fn.widths.count)
        let concats = fn.ops.contains { $0.kind == .concat }
        for op in fn.ops {
            if op.kind == .tokens {
                tensors[op.out] = tokenHead(op, rows: places.count, places: places, sequences: B, tokens: T)
                continue
            }
            let S = stride(op.rows)
            var y = [Float](repeating: 0, count: B * S)
            switch op.kind {
            case .pool:
                // A batch whose every token is masked never ran the trunk, so the hidden states may not exist: its rows
                // stay zero, and only spans with tokens read them.
                var row = [Float](repeating: 0, count: f.layers == 0 ? W : 0)
                for (r, s) in spans.enumerated() {
                    let dst = r * S
                    if f.layers == 0, s.count > 0 {
                        row.withUnsafeMutableBufferPointer { rp in
                            for t in s.start..<(s.start + s.count) {
                                f.token(ids[t], into: rp.baseAddress!)
                                for c in 0..<W { y[dst + c] += rp[c] }
                            }
                        }
                        let n = Float(s.count)
                        for c in 0..<W { y[dst + c] /= n }
                    } else if s.count > 0, let xp = xHost {
                        for t in s.start..<(s.start + s.count) { for c in 0..<W { y[dst + c] += xp[t * W + c] } }
                        let inv = 1 / Float(s.count)
                        for c in 0..<W { y[dst + c] *= inv }
                    }
                    if let extra, !concats { for c in 0..<fn.extraWidth { y[dst + W + c] = extra[r * fn.extraWidth + c] } }
                }
            case .l2:
                // x / max(|x|, 1e-12), the sum in order, so every CPU gives the same bits; zeros stay zeros.
                let x = tensors[op.src], K = stride(op.cols)
                for r in 0..<B {
                    var ss: Float = 0
                    for c in 0..<op.cols { ss += x[r * K + c] * x[r * K + c] }
                    let inv = 1 / max(ss.squareRoot(), 1e-12)
                    for c in 0..<op.cols { y[r * S + c] = x[r * K + c] * inv }
                }
            case .concat:
                let x = tensors[op.src], K = stride(op.cols)
                for r in 0..<B {
                    for c in 0..<op.cols { y[r * S + c] = x[r * K + c] }
                    if let extra { for c in 0..<fn.extraWidth { y[r * S + op.cols + c] = extra[r * fn.extraWidth + c] } }
                }
            case .tokens:
                continue
            case .bag:
                bagSum(op, bag!, sequences: B, into: &y, stride: S)
            case .attentionPool:
                attentionPool(f, op, spans: spans, prefix: op.pool!.prefix.map { (tensors[$0], fn.widths[$0]) }, into: &y, stride: S)
            case .linear:
                let w = op.w!, R = w.rows
                var out = [Float](repeating: 0, count: B * R)
                if let wf = op.wf {
                    // The file keeps this linear's input f32: the product runs on the dequantized weights.
                    let C = w.cols, K = stride(op.cols)
                    tensors[op.src].withUnsafeBufferPointer { x in
                        wf.withUnsafeBufferPointer { wp in
                            out.withUnsafeMutableBufferPointer { o in
                                for r in 0..<B {
                                    Self.f32Product(x.baseAddress! + r * K, wp.baseAddress!, rows: R, cols: C, into: o.baseAddress! + r * R)
                                }
                            }
                        }
                    }
                } else {
                    tensors[op.src].withUnsafeMutableBufferPointer { xs in
                        out.withUnsafeMutableBufferPointer { o in
                            backend.linear(w, backend.host(xs.baseAddress!), rows: B, into: backend.host(o.baseAddress!), bias: nil, siluInput: false,
                                           reluOutput: false)
                        }
                    }
                }
                for r in 0..<B { for c in 0..<op.rows { y[r * S + c] = out[r * R + c] + op.b![c] } }
                switch op.act {
                case .none: break
                case .gelu:
                    for r in 0..<B { y.withUnsafeMutableBufferPointer { kernels.gelu!($0.baseAddress! + r * S, Int32(op.rows)) } }
                case .sigmoid:
                    for r in 0..<B { for c in 0..<op.rows { y[r * S + c] = 1 / (1 + expf(-y[r * S + c])) } }
                case .softmax:
                    for r in 0..<B { y.withUnsafeMutableBufferPointer { ant_softmax($0.baseAddress! + r * S, Int32(op.rows)) } }
                case .relu:
                    for r in 0..<B { for c in 0..<op.rows { y[r * S + c] = max(y[r * S + c], 0) } }
                }
            }
            tensors[op.out] = y
        }
        return fn.outputs.map { o in
            if fn.tokenTensors.contains(o.tensor) { return tensors[o.tensor] }
            let w = fn.widths[o.tensor], S = stride(w), t = tensors[o.tensor]
            return (0..<B).flatMap { r in t[(r * S)..<(r * S + w)] }
        }
    }

    /// `y[o] = sum over k of x[k] * w[o * cols + k]` for `rows` rows, each sum added in k order, so every CPU gives the
    /// same bits as one row at a time. Eight rows go together: their sums don't depend on each other, so their adds
    /// overlap instead of each waiting on the last (Gist's 8448-wide head was about 2ms one row at a time).
    static func f32Product(_ x: UnsafePointer<Float>, _ w: UnsafePointer<Float>, rows: Int, cols C: Int,
                           into y: UnsafeMutablePointer<Float>) {
        var o = 0
        while o + 8 <= rows {
            let w0 = w + o * C, w1 = w0 + C, w2 = w1 + C, w3 = w2 + C, w4 = w3 + C, w5 = w4 + C, w6 = w5 + C, w7 = w6 + C
            var a0: Float = 0, a1: Float = 0, a2: Float = 0, a3: Float = 0, a4: Float = 0, a5: Float = 0, a6: Float = 0, a7: Float = 0
            for k in 0..<C {
                let xk = x[k]
                a0 += xk * w0[k]; a1 += xk * w1[k]; a2 += xk * w2[k]; a3 += xk * w3[k]
                a4 += xk * w4[k]; a5 += xk * w5[k]; a6 += xk * w6[k]; a7 += xk * w7[k]
            }
            y[o] = a0; y[o + 1] = a1; y[o + 2] = a2; y[o + 3] = a3; y[o + 4] = a4; y[o + 5] = a5; y[o + 6] = a6; y[o + 7] = a7
            o += 8
        }
        while o < rows {
            let wr = w + o * C
            var a: Float = 0
            for k in 0..<C { a += x[k] * wr[k] }
            y[o] = a
            o += 1
        }
    }
}
