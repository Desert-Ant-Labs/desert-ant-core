// A diarizer's forward pass on a backend, in two functions as Who's graphs split it: `encode` (the filterbank to the
// 100ms memory and the 10ms frames) and `queries` (the decoder of speaker queries over them). The arithmetic is
// ml-core's `ml_core.export.ant.diarizer.forward`, which the tests hold this to.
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

/// Host buffers: the window, the query positions, the crop and the presence head run here in Swift. A GPU backend moves
/// them into ops before it runs this.
final class DiarizerRunner<B: DiarizerBackend> where B.Buffer == UnsafeMutablePointer<Float> {
    let backend: B
    var low = 0
    var x: B.Buffer!, h: B.Buffer!, big: B.Buffer!, att: B.Buffer!, tmp: B.Buffer!, up1: B.Buffer!, up1n: B.Buffer!, big2: B.Buffer!
    /// Per layer, the position projection of the encodings of distances `relFrames` - 1 down to -(`relFrames` - 1).
    var rel: [UnsafeMutablePointer<Float>] = [], relFrames = 0
    var queriesReady = false
    var qQ: B.Buffer!, qIn: B.Buffer!, qA: B.Buffer!, qB: B.Buffer!, qFF: B.Buffer!, qN: B.Buffer!
    var kv: B.Buffer!, pairs: B.Buffer!, coarse: B.Buffer!, kvRows = 0

    init(backend: B) { self.backend = backend }

    deinit {
        if low > 0 { for b in [x, h, big, att, tmp, up1, up1n, big2] { backend.release(b!) } }
        if queriesReady { for b in [qQ, qIn, qA, qB, qFF, qN] { backend.release(b!) } }
        if kvRows > 0 { for b in [kv, pairs, coarse] { backend.release(b!) } }
        for r in rel { r.deallocate() }
    }

    /// Buffers grown to the longest input seen.
    func ensure(_ f: DiarizerWeights, low L: Int) {
        guard L > low else { return }
        if low > 0 { for b in [x, h, big, att, tmp, up1, up1n, big2] { backend.release(b!) } }
        low = L
        let W = f.width, n1 = (L - 1) * f.upStride1 + f.upKernel1
        x = backend.buffer(floats: L * W); h = backend.buffer(floats: L * W); att = backend.buffer(floats: L * W); tmp = backend.buffer(floats: L * W)
        big = backend.buffer(floats: L * max(f.ff, 3 * W, f.upKernel1 * W))
        up1 = backend.buffer(floats: n1 * W); up1n = backend.buffer(floats: n1 * W)
        big2 = backend.buffer(floats: max(n1 * f.upKernel2 * W, ((n1 - 1) * f.upStride2 + f.upKernel2) * W))
    }

    /// The relative tables for inputs of up to `L` 100ms frames, built once per longer input: Transformer-XL's
    /// sinusoids in f32 as torch computes them, times each layer's position projection.
    func ensureRel(_ f: DiarizerWeights, low L: Int, pool: Pool) {
        guard L > relFrames else { return }
        for r in rel { r.deallocate() }
        let W = f.width, R = 2 * L - 1
        let enc = UnsafeMutablePointer<Float>.allocate(capacity: R * W)
        defer { enc.deallocate() }
        let c = Float(-log(10000.0) / Double(W))
        for r in 0..<R {
            let p = Float(L - 1 - r)
            for i in 0..<(W / 2) {
                let a = p * expf(Float(2 * i) * c)
                enc[r * W + 2 * i] = sinf(a); enc[r * W + 2 * i + 1] = cosf(a)
            }
        }
        rel = f.L.map { ly in
            let t = UnsafeMutablePointer<Float>.allocate(capacity: R * W)
            pool.parallelFor(R) { a, b in
                for r in a..<b { for o in 0..<W { t[r * W + o] = dotF(enc + r * W, ly.pos + o * W, W) } }
            }
            return t
        }
        relFrames = L
    }

    /// mel [T][mels] to memory [L][W] (left in `x`) and frames [T][W] into `frames`. T is a multiple of `down` up to
    /// `maxFrames`.
    func encode(_ f: DiarizerWeights, mel: UnsafePointer<Float>, frames T: Int, into frames: B.Buffer, pool: Pool) -> Int {
        let b = backend, W = f.width, L = T / f.down
        ensure(f, low: L)
        ensureRel(f, low: L, pool: pool)
        b.downsample(mel, frames: T, mels: f.mels, depthwise: f.downDW, kernel: f.downKernel, stride: f.down, pointwise: f.downPW, width: W,
                     norm: f.downNorm, eps: f.eps, scale: f.scale, into: x)
        let eps = f.eps
        for (li, ly) in f.L.enumerated() {
            b.layerNorm(x, h, residual: nil, ly.nFF1, rows: L, width: W, eps: eps, feeding: nil)
            b.linear(ly.ff1Up, h, rows: L, into: big, bias: ly.ff1UpB, siluInput: false, reluOutput: false)
            b.linear(ly.ff1Down, big, rows: L, into: h, bias: ly.ff1DownB, siluInput: true, reluOutput: false)
            b.layerNorm(x, h, residual: 0.5, ly.nAtt, rows: L, width: W, eps: eps, feeding: nil)
            b.linear(ly.qkv, h, rows: L, into: big, bias: ly.qkvB, siluInput: false, reluOutput: false)
            b.relativeAttention(big, rows: L, keys: L, width: W, heads: f.heads, u: ly.u, v: ly.v, rel: UnsafePointer(rel[li]),
                                maxFrames: relFrames, positions: nil, into: att)
            b.linear(ly.o, att, rows: L, into: h, bias: ly.oB, siluInput: false, reluOutput: false)
            b.layerNorm(x, h, residual: 1, ly.nConv, rows: L, width: W, eps: eps, feeding: nil)
            b.linear(ly.convIn, h, rows: L, into: big, bias: ly.convInB, siluInput: false, reluOutput: false)
            b.glu(big, into: h, rows: L, width: W)
            b.depthwiseConv(h, rows: L, width: W, weights: ly.dw, kernel: f.kernel, into: att)
            b.layerNorm(att, tmp, residual: nil, ly.convNorm, rows: L, width: W, eps: eps, feeding: nil)
            b.linear(ly.convOut, tmp, rows: L, into: h, bias: ly.convOutB, siluInput: true, reluOutput: false)
            b.layerNorm(x, h, residual: 1, ly.nFF2, rows: L, width: W, eps: eps, feeding: nil)
            b.linear(ly.ff2Up, h, rows: L, into: big, bias: ly.ff2UpB, siluInput: false, reluOutput: false)
            b.linear(ly.ff2Down, big, rows: L, into: h, bias: ly.ff2DownB, siluInput: true, reluOutput: false)
            b.addLayerNorm(x, h, residual: 0.5, ly.nOut, then: nil, rows: L, width: W, eps: eps, feeding: nil)
        }
        // The upsample: each transposed convolution as one product into its taps, then their scatter, norm and GELU.
        let n1 = (L - 1) * f.upStride1 + f.upKernel1, n2 = (n1 - 1) * f.upStride2 + f.upKernel2
        b.linear(f.up1, x, rows: L, into: big, bias: nil, siluInput: false, reluOutput: false)
        b.scatterTaps(big, rows: L, width: W, kernel: f.upKernel1, stride: f.upStride1, bias: f.up1B, into: up1)
        b.layerNorm(up1, up1n, residual: nil, f.upNorm1, rows: n1, width: W, eps: eps, feeding: nil)
        b.gelu(up1n, count: n1 * W)
        b.linear(f.up2, up1n, rows: n1, into: big2, bias: nil, siluInput: false, reluOutput: false)
        let full = b.buffer(floats: n2 * W)
        defer { b.release(full) }
        b.scatterTaps(big2, rows: n1, width: W, kernel: f.upKernel2, stride: f.upStride2, bias: f.up2B, into: full)
        b.layerNorm(full, full, residual: nil, f.upNorm2, rows: n2, width: W, eps: eps, feeding: nil)
        crop(full, rows: n2, shift: f.shift, frames: T, width: W, into: frames)
        return L
    }

    /// frames[t] = GELU(full[shift + t]) for the rows the upsample gave, the last of them repeated past its end.
    func crop(_ full: B.Buffer, rows n2: Int, shift: Int, frames T: Int, width W: Int, into frames: B.Buffer) {
        let have = min(T, n2 - shift)
        let src = full, dst = frames
        dst.update(from: src + shift * W, count: have * W)
        backend.gelu(frames, count: have * W)
        for t in have..<T { (dst + t * W).update(from: dst + (have - 1) * W, count: W) }
    }

    func ensureQueries(_ f: DiarizerWeights, low L: Int) {
        let N = f.queries, W = f.width
        if !queriesReady {
            qQ = backend.buffer(floats: N * W); qIn = backend.buffer(floats: N * W); qA = backend.buffer(floats: N * 2 * W)
            qB = backend.buffer(floats: N * W); qFF = backend.buffer(floats: N * max(f.decFF, W)); qN = backend.buffer(floats: N * W)
            queriesReady = true
        }
        if L > kvRows {
            if kvRows > 0 { for b in [kv, pairs, coarse] { backend.release(b!) } }
            kv = backend.buffer(floats: L * 2 * W); pairs = backend.buffer(floats: L * W); coarse = backend.buffer(floats: N * L)
            kvRows = L
        }
    }

    /// The mask MLP of the normed queries `qn` into `out`.
    func embed(_ f: DiarizerWeights, _ qn: B.Buffer, into out: B.Buffer) {
        let N = f.queries
        backend.linear(f.mask1, qn, rows: N, into: qFF, bias: f.mask1B, siluInput: false, reluOutput: true)
        backend.linear(f.mask2, qFF, rows: N, into: qB, bias: f.mask2B, siluInput: false, reluOutput: true)
        backend.linear(f.mask3, qB, rows: N, into: out, bias: f.mask3B, siluInput: false, reluOutput: false)
    }

    /// memory [L][W] and frames [T][W] to presence [N], the normed queries [N][W] and mask logits [N][T].
    func queries(_ f: DiarizerWeights, memory: B.Buffer, low L: Int, frames: B.Buffer, count T: Int, presence: UnsafeMutablePointer<Float>,
                 queries out: B.Buffer, masks: B.Buffer) {
        ensureQueries(f, low: L)
        let b = backend, W = f.width, N = f.queries, eps = f.eps
        let fr = frames, pr = pairs!
        let lo = (f.down - 1) / 2, hi = f.down / 2
        for j in 0..<L {
            let a = fr + (j * f.down + lo) * W, c = fr + (j * f.down + hi) * W, p = pr + j * W
            for i in 0..<W { p[i] = (a[i] + c[i]) / 2 }
        }
        let Q = qQ!, qin = qIn!, cs = coarse!
        Q.update(from: f.qFeat, count: N * W)
        for d in f.D {
            // The window from the prediction before this layer.
            b.layerNorm(qQ, qN, residual: nil, f.headNorm, rows: N, width: W, eps: eps, feeding: nil)
            embed(f, qN, into: qIn)
            b.productT(qIn, rows: N, pairs, rows: L, width: W, into: coarse)
            for i in 0..<N {
                let row = cs + i * L
                var any = false
                for j in 0..<L { any = any || row[j] >= 0 }
                for j in 0..<L { row[j] = !any || row[j] >= 0 ? 0 : f.hidden }
            }
            // Masked cross-attention to the memory.
            for i in 0..<(N * W) { qin[i] = Q[i] + f.qPos[i] }
            b.linear(d.crossQ, qIn, rows: N, into: qB, bias: d.crossQB, siluInput: false, reluOutput: false)
            b.linear(d.crossKV, memory, rows: L, into: kv, bias: d.crossKVB, siluInput: false, reluOutput: false)
            b.attention(q: qB, qStride: W, k: kv, v: kv + W, kvStride: 2 * W, rows: N, keys: L, width: W, heads: f.heads,
                        bias: coarse, into: qN)
            b.linear(d.crossO, qN, rows: N, into: qB, bias: d.crossOB, siluInput: false, reluOutput: false)
            b.addLayerNorm(qQ, qB, residual: 1, d.n1, then: nil, rows: N, width: W, eps: eps, feeding: nil)
            // Self-attention: queries and keys from queries + positions, values from the queries.
            for i in 0..<(N * W) { qin[i] = Q[i] + f.qPos[i] }
            b.linear(d.selfQK, qIn, rows: N, into: qA, bias: d.selfQKB, siluInput: false, reluOutput: false)
            b.linear(d.selfV, qQ, rows: N, into: qB, bias: d.selfVB, siluInput: false, reluOutput: false)
            let qa = qA!, qb = qB!
            // attention takes keys and values at one stride: lay the values beside the keys.
            let vk = UnsafeMutablePointer<Float>.allocate(capacity: N * 2 * W)
            defer { vk.deallocate() }
            for i in 0..<N { (vk + i * 2 * W).update(from: qa + i * 2 * W + W, count: W); (vk + i * 2 * W + W).update(from: qb + i * W, count: W) }
            b.attention(q: qA, qStride: 2 * W, k: vk, v: vk + W, kvStride: 2 * W, rows: N, keys: N, width: W, heads: f.heads,
                        bias: nil, into: qN)
            b.linear(d.selfO, qN, rows: N, into: qB, bias: d.selfOB, siluInput: false, reluOutput: false)
            b.addLayerNorm(qQ, qB, residual: 1, d.n2, then: nil, rows: N, width: W, eps: eps, feeding: nil)
            b.linear(d.ffUp, qQ, rows: N, into: qFF, bias: d.ffUpB, siluInput: false, reluOutput: true)
            b.linear(d.ffDown, qFF, rows: N, into: qB, bias: d.ffDownB, siluInput: false, reluOutput: false)
            b.addLayerNorm(qQ, qB, residual: 1, d.n3, then: nil, rows: N, width: W, eps: eps, feeding: nil)
        }
        b.layerNorm(qQ, out, residual: nil, f.headNorm, rows: N, width: W, eps: eps, feeding: nil)
        let qn = out
        for i in 0..<N { presence[i] = dotF(qn + i * W, f.presence, W) + f.presenceB }
        embed(f, out, into: qIn)
        b.productT(qIn, rows: N, frames, rows: T, width: W, into: masks)
    }
}
