// A text decoder's forward pass over a KV cache, generic over its backend like the other families' runners: new tokens
// after the ones the cache holds, prefill in chunks of rows and decode one row at a time through the same code.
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

/// The decoder's ops beyond the shared ones, refined from `AntBackend` so the shared protocol stays as it is.
protocol AntDecoderBackend: AntBackend {
    /// Rows of the embedding for `ids`, times `scale`, into x [ids.count][m.cols].
    func embed(_ m: Q4Matrix, ids: ArraySlice<Int32>, scale: Float, into x: Buffer)
    /// y = RMSNorm(x), after x += residual h when h is given.
    func rmsNorm(_ x: Buffer, adding h: Buffer?, residual: Float, weight: UnsafePointer<Float>, into y: Buffer, rows: Int, width: Int,
                 eps: Float)
    /// RoPE on the query and key heads of qkv rows [rows][stride], row t at `position + t` of the table [positions][2 D].
    func rope(_ qkv: Buffer, rows: Int, stride: Int, heads: Int, headDim: Int, table: UnsafePointer<Float>, position: Int)
    /// The key and value heads of qkv rows into the cache's rows [position, position + rows), each head's rows apart from
    /// the others' ([kv heads][capacity][head width]).
    func appendCache(_ qkv: Buffer, rows: Int, stride: Int, offset: Int, kvHeads: Int, headDim: Int, capacity: Int, k: Buffer, v: Buffer,
                     position: Int)
    /// y[rows][ff] = SiLU(a[:, :ff]) a[:, ff:].
    func swiglu(_ a: Buffer, into y: Buffer, rows: Int, ff: Int)
    /// Causal grouped-query attention of qkv rows' query heads over the cache's first position + rows rows.
    func causalAttention(_ qkv: Buffer, rows: Int, stride: Int, position: Int, k: Buffer, v: Buffer, capacity: Int, heads: Int, kvHeads: Int,
                         headDim: Int, scale: Float, into out: Buffer)
    /// x *= s over n values.
    func scale(_ x: Buffer, _ s: Float, count: Int)
    /// The buffer from its `floats`-th value on.
    func offset(_ b: Buffer, by floats: Int) -> Buffer
    func copy(_ a: Buffer, into b: Buffer, count: Int)
    /// Whether all n values are finite. The int8 quantizers drop a NaN on some instruction sets (x86's max and the
    /// scalar fmaxf return the other operand), so the runner checks each activation before it is quantized.
    func finite(_ x: Buffer, count: Int) -> Bool
}

extension CPUBackend: AntDecoderBackend {
    func embed(_ m: Q4Matrix, ids: ArraySlice<Int32>, scale: Float, into x: Buffer) {
        for (t, id) in ids.enumerated() {
            if let rs = m.rowScales, m.q6 {
                let r = Int(id), K = m.cols, s = rs[r], out = x + t * K
                for c in 0..<K { out[c] = Float(ant_q6_code(m.codes, Int32(K), Int32(r), Int32(c))) * s * scale }
                continue
            }
            if let rs = m.rowScales {
                // Row id's codes from its eight-row panel, eight bytes per tile; four and four, 32 bytes apart, where
                // the panels were repacked in place (Packed.inPlace).
                let r = Int(id), K = m.cols, s = rs[r], out = x + t * K
                let base = UnsafeRawPointer(m.codes).assumingMemoryBound(to: Int8.self) + (r / 8) * K * 8
                if packed[UnsafeRawPointer(m.codes)]?.inPlace == true {
                    let row = base + (r % 8) * 4
                    for c in 0..<(K / 8) { for j in 0..<8 { out[c * 8 + j] = Float(row[c * 64 + (j / 4) * 32 + j % 4]) * s * scale } }
                    continue
                }
                let panel = base + (r % 8) * 8
                for c in 0..<(K / 8) { for j in 0..<8 { out[c * 8 + j] = Float(panel[c * 64 + j]) * s * scale } }
                continue
            }
            ant_dequant_row(m.codes, m.scales, Int32(m.blocks), m.q8 ? 1 : 0, id, scale, x + t * m.cols)
        }
    }

    func rmsNorm(_ x: Buffer, adding h: Buffer?, residual: Float, weight: UnsafePointer<Float>, into y: Buffer, rows: Int, width W: Int,
                 eps: Float) {
        byRows(rows) { a, b in
            for t in a..<b {
                if let h { kernels.add_rms_norm!(x + t * W, h + t * W, residual, weight, y + t * W, Int32(W), eps) }
                else { kernels.rms_norm!(x + t * W, weight, y + t * W, Int32(W), eps) }
            }
        }
    }

    func rope(_ qkv: Buffer, rows: Int, stride: Int, heads: Int, headDim D: Int, table: UnsafePointer<Float>, position: Int) {
        byRows(rows) { a, b in
            for t in a..<b { kernels.rope!(qkv + t * stride, Int32(heads), Int32(D), Int32(D), table + (position + t) * 2 * D) }
        }
    }

    func appendCache(_ qkv: Buffer, rows: Int, stride: Int, offset: Int, kvHeads KV: Int, headDim D: Int, capacity: Int, k: Buffer, v: Buffer,
                     position: Int) {
        for t in 0..<rows {
            let row = qkv + t * stride + offset
            for h in 0..<KV {
                (k + (h * capacity + position + t) * D).update(from: row + h * D, count: D)
                (v + (h * capacity + position + t) * D).update(from: row + KV * D + h * D, count: D)
            }
        }
    }

    func swiglu(_ a: Buffer, into y: Buffer, rows: Int, ff: Int) {
        byRows(rows) { r0, r1 in kernels.swiglu!(a + r0 * 2 * ff, y + r0 * ff, Int32(r1 - r0), Int32(ff)) }
    }

    func causalAttention(_ qkv: Buffer, rows: Int, stride: Int, position: Int, k: Buffer, v: Buffer, capacity: Int, heads H: Int, kvHeads KV: Int,
                         headDim D: Int, scale: Float, into out: Buffer) {
        // Items are (key-value head, block of query rows), the last blocks first: a block's work grows with its rows'
        // positions, so the longest are handed out while every thread is still free. The kernel keeps a block's scores
        // in its thread's scratch.
        let block = 16, blocks = (rows + block - 1) / block, g = H / KV
        #if arch(wasm32)
        // A browser's pool is the caller alone: the same items on the page's kernel threads instead.
        if ant_par_threads() > 1 {
            ant_wasm_causal_attention(qkv, Int32(stride), Int32(rows), Int32(position), Int32(g), Int32(KV), k, v, Int32(capacity),
                                      Int32(D), scale, out, Int32(H * D), Int32(block))
            return
        }
        #endif
        let items = KV * blocks
        pool.parallelFor(items) { a, b in
            for i in a..<b {
                let kv = i % KV, r0 = (blocks - 1 - i / KV) * block, r1 = min(rows, r0 + block)
                kernels.causal_attention!(qkv + r0 * stride + kv * g * D, Int32(stride), Int32(r1 - r0), Int32(position + r0), Int32(g),
                                          k + kv * capacity * D, v + kv * capacity * D, Int32(D), Int32(D), scale, nil,
                                          out + r0 * H * D + kv * g * D, Int32(H * D))
            }
        }
    }

    func scale(_ x: Buffer, _ s: Float, count: Int) { for i in 0..<count { x[i] *= s } }
    func offset(_ b: Buffer, by floats: Int) -> Buffer { b + floats }
    func copy(_ a: Buffer, into b: Buffer, count: Int) { b.update(from: a, count: count) }

    func finite(_ x: Buffer, count: Int) -> Bool {
        // A value is NaN or infinite exactly when its exponent bits are all set; an integer max over them vectorizes,
        // where a float sum would wait on each add.
        let bits = UnsafeRawPointer(x).assumingMemoryBound(to: UInt32.self)
        var top: UInt32 = 0
        for i in 0..<count { top = max(top, bits[i] & 0x7f80_0000) }
        return top != 0x7f80_0000
    }
}

final class DecoderRunner<B: AntDecoderBackend> {
    let backend: B
    let f: TextDecoder
    /// Rows a prefill step takes at once.
    static var chunk: Int { 256 }
    var x: B.Buffer, h: B.Buffer, qkv: B.Buffer, att: B.Buffer, big: B.Buffer, gated: B.Buffer, last: B.Buffer
    let logits: B.Buffer
    /// The cache, per layer [kv heads][capacity][head width] for keys and for values: a head's rows in one run, which a
    /// decode step streams whole.
    var keys: [B.Buffer] = [], values: [B.Buffer] = []
    public private(set) var capacity = 0
    /// The most bytes the cache may hold, the old one and the new together while it grows: a quarter of the device's
    /// memory (ANT_KV_BUDGET in bytes overrides; no limit where the system doesn't say). Past it a prompt is refused,
    /// not left to an allocation that fails.
    var cacheBudget = DecoderRunner.defaultBudget
    static var defaultBudget: Int {
        if let s = antSetting("ANT_KV_BUDGET"), let b = Int(s) { return b }
        let m = ant_physical_memory()
        return m > 0 ? Int(clamping: m / 4) : Int.max
    }
    /// Cache bytes per position: keys and values, fp32, every layer, and the RoPE table's row.
    var bytesPerPosition: Int { (f.layers * f.kvHeads * f.headDim * 2 + 2 * f.headDim) * MemoryLayout<Float>.size }
    /// Tokens the cache holds.
    public private(set) var position = 0
    /// Whether a value that is not finite entered a product since the cache was emptied; the logits are then NaN.
    private(set) var poisoned = false
    /// The RoPE table [capacity][2 head width]: cosines then sines, times the file's multiplier.
    var table: [Float] = []

    init(backend: B, decoder f: TextDecoder) {
        self.backend = backend; self.f = f
        let C = Self.chunk
        x = backend.buffer(floats: C * f.width); h = backend.buffer(floats: C * f.width)
        qkv = backend.buffer(floats: C * f.qkvWidth); att = backend.buffer(floats: C * f.heads * f.headDim)
        big = backend.buffer(floats: C * 2 * f.ff); gated = backend.buffer(floats: C * f.ff)
        last = backend.buffer(floats: f.width); logits = backend.buffer(floats: f.vocab)
    }

    deinit {
        release()
        for b in [x, h, qkv, att, big, gated, last, logits] { backend.release(b) }
    }

    /// A cache for `positions` tokens, empty. Its memory: 8 x layers x kv heads x head width bytes per position.
    func reserve(_ positions: Int) throws {
        position = 0; poisoned = false
        try grow(positions)
    }

    /// The most positions a cache grown from this one can hold within the budget.
    var budgetPositions: Int { max(0, cacheBudget / bytesPerPosition - capacity) }

    /// Room for `positions` tokens, the cached ones kept.
    func grow(_ positions: Int) throws {
        guard positions <= f.maxPositions else { throw AntKernelsError.format("\(positions) positions, the decoder takes \(f.maxPositions)") }
        guard positions > capacity else { return }
        guard positions <= budgetPositions else {
            throw AntKernelsError.format("\(positions) positions need \((positions + capacity) * bytesPerPosition) cache bytes, the budget is \(cacheBudget)")
        }
        let D = f.headDim, w = f.kvHeads * D, held = position, old = capacity
        let k = (0..<f.layers).map { _ in backend.buffer(floats: positions * w) }
        let v = (0..<f.layers).map { _ in backend.buffer(floats: positions * w) }
        for i in 0..<keys.count where held > 0 {
            for h in 0..<f.kvHeads {
                backend.copy(backend.offset(keys[i], by: h * old * D), into: backend.offset(k[i], by: h * positions * D), count: held * D)
                backend.copy(backend.offset(values[i], by: h * old * D), into: backend.offset(v[i], by: h * positions * D), count: held * D)
            }
        }
        release()
        keys = k; values = v; capacity = positions; position = held
        table = [Float](repeating: 0, count: positions * 2 * D)
        for p in 0..<positions {
            for d in 0..<D {
                let angle = Float(p) * f.invFreq[d % (D / 2)]
                table[p * 2 * D + d] = Float(cos(Double(angle))) * f.ropeScale
                table[p * 2 * D + D + d] = Float(sin(Double(angle))) * f.ropeScale
            }
        }
    }

    /// Frees the cache.
    func release() {
        for b in keys + values { backend.release(b) }
        keys = []; values = []; capacity = 0; position = 0; poisoned = false; table = []
    }

    /// Runs `ids` after the cache's tokens and leaves the last one's logits in `logits`.
    func forward(_ ids: ArraySlice<Int32>) throws {
        guard !ids.isEmpty else { return }
        guard position + ids.count <= f.maxPositions else {
            throw AntKernelsError.format("\(position + ids.count) positions, the decoder takes \(f.maxPositions)")
        }
        // Doubling where the budget allows, else just what the input needs (grow refuses past the budget).
        if position + ids.count > capacity { try grow(max(position + ids.count, min(f.maxPositions, 2 * capacity, budgetPositions))) }
        var start = ids.startIndex
        while start < ids.endIndex {
            let end = min(start + Self.chunk, ids.endIndex)
            step(ids[start..<end], final: end == ids.endIndex)
            start = end
        }
    }

    private func step(_ ids: ArraySlice<Int32>, final: Bool) {
        let b = backend, n = ids.count, W = f.width, H = f.heads, KV = f.kvHeads, D = f.headDim, QW = f.qkvWidth, p0 = position
        func check(_ v: B.Buffer, _ count: Int) { if !poisoned && !b.finite(v, count: count) { poisoned = true } }
        b.embed(f.embed, ids: ids, scale: f.embedScale, into: x)
        table.withUnsafeBufferPointer { tp in
            for (i, l) in f.L.enumerated() {
                if i == 0 { b.rmsNorm(x, adding: nil, residual: 0, weight: l.normAtt, into: h, rows: n, width: W, eps: f.eps) }
                check(h, n * W)
                b.linear(l.qkv, h, rows: n, into: qkv, bias: nil, siluInput: false, reluOutput: false)
                b.rope(qkv, rows: n, stride: QW, heads: H + KV, headDim: D, table: tp.baseAddress!, position: p0)
                b.appendCache(qkv, rows: n, stride: QW, offset: H * D, kvHeads: KV, headDim: D, capacity: capacity, k: keys[i], v: values[i],
                              position: p0)
                b.causalAttention(qkv, rows: n, stride: QW, position: p0, k: keys[i], v: values[i], capacity: capacity, heads: H, kvHeads: KV,
                                  headDim: D,
                                  scale: f.attentionScale, into: att)
                check(att, n * H * D)
                b.linear(l.o, att, rows: n, into: h, bias: nil, siluInput: false, reluOutput: false)
                b.rmsNorm(x, adding: h, residual: f.residual, weight: l.normMLP, into: h, rows: n, width: W, eps: f.eps)
                check(h, n * W)
                b.linear(l.up, h, rows: n, into: big, bias: nil, siluInput: false, reluOutput: false)
                b.swiglu(big, into: gated, rows: n, ff: f.ff)
                check(gated, n * f.ff)
                b.linear(l.down, gated, rows: n, into: h, bias: nil, siluInput: false, reluOutput: false)
                let next = i + 1 < f.layers ? f.L[i + 1].normAtt : f.norm
                b.rmsNorm(x, adding: h, residual: f.residual, weight: next, into: h, rows: n, width: W, eps: f.eps)
            }
        }
        position += n
        guard final else { return }
        b.linear(f.head, b.offset(h, by: (n - 1) * W), rows: 1, into: logits, bias: nil, siluInput: false, reluOutput: false)
        check(b.offset(h, by: (n - 1) * W), W)
        b.scale(logits, poisoned ? .nan : f.logitScale, count: f.vocab)
    }
}
