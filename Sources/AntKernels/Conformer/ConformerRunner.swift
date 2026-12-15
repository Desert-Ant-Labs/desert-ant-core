// A conformer encoder's forward pass on a backend: the subsampler, then every layer, computing exactly the audio's
// frames (no buckets, no padding).

final class ConformerRunner<B: AntBackend> {
    let backend: B
    var subCap = 0, rowsCap = 0
    var s1: B.Buffer!, s2: B.Buffer!, x: B.Buffer!, h: B.Buffer!, big: B.Buffer!, att: B.Buffer!
    /// WEB PROTOTYPE: run only the first this many conformer layers (ConformerModel.residual).
    var layerLimit = Int.max
    /// WEB PROTOTYPE: called after each op of layer `traceLayer` with the op's name and output buffer.
    var traceLayer = -1
    var trace: ((String, B.Buffer) -> Void)? = nil

    init(backend: B) { self.backend = backend }

    deinit { release() }

    func release() {
        guard subCap > 0 else { return }
        for b in [s1, s2, x, h, big, att] { backend.release(b!) }
    }

    /// Buffers grown to the longest audio seen.
    func ensure(_ f: ConformerEncoder, mels n: Int) {
        let n1 = (n - 1) / 2 + 1, n2 = (n1 - 1) / 2 + 1, n3 = (n2 - 1) / 2 + 1
        ensureBatch(f, longest: n, frames: n3)
    }

    /// The subsampler's buffers for the longest window `n` and the layers' for `total` frames (WEB PROTOTYPE: a batch
    /// of windows stacks its frames, ConformerRunner.encodeBatch), each grown only past what they hold.
    func ensureBatch(_ f: ConformerEncoder, longest n: Int, frames total: Int) {
        let C = f.channels, W = f.width
        let n1 = (n - 1) / 2 + 1, n2 = (n1 - 1) / 2 + 1, n3 = (n2 - 1) / 2 + 1
        let m1 = (f.mels - 1) / 2 + 1, m2 = (m1 - 1) / 2 + 1, m3 = (m2 - 1) / 2 + 1
        let sub = max(n2 * m2 * C, n3 * C * m3), rows = max(total, n3)
        guard sub > subCap || rows > rowsCap else { return }
        release()
        subCap = max(sub, subCap); rowsCap = max(rows, rowsCap)
        s1 = backend.buffer(floats: subCap); s2 = backend.buffer(floats: subCap)
        x = backend.buffer(floats: rowsCap * W); h = backend.buffer(floats: rowsCap * W * 2)
        big = backend.buffer(floats: rowsCap * max(f.ff, 3 * W)); att = backend.buffer(floats: rowsCap * W)
    }

    /// The subsampler and the conformer layers over log-mel features [n][mels], attending to the first `keys` frames.
    /// Leaves the frames in `x` and returns their count, -1 for no frames, or -2 when the audio is longer than the
    /// file's tables.
    func encode(_ f: ConformerEncoder, mels feats: UnsafePointer<Float>, n: Int, keys: Int) -> Int {
        guard n > 0 else { return -1 }
        ensure(f, mels: n)
        let b = backend
        let C = f.channels, W = f.width, M = f.mels
        let n1 = (n - 1) / 2 + 1, n2 = (n1 - 1) / 2 + 1, n3 = (n2 - 1) / 2 + 1
        let m1 = (M - 1) / 2 + 1, m2 = (m1 - 1) / 2 + 1, m3 = (m2 - 1) / 2 + 1
        guard n3 <= f.maxFrames else { return -2 }
        let keys = min(max(keys, 1), n3)

        b.subsampleConv(feats, frames: n, mels: M, conv: f.conv0, depthwise: f.dw1, channels: C, into: s1, feeding: f.pw1)
        b.linear(f.pw1, s1, rows: n2 * m2, into: s2, bias: f.pw1B, siluInput: false, reluOutput: true)
        b.subsampleDepthwise(s2, frames: n2, freqs: m2, depthwise: f.dw2, channels: C, outFrames: n3, into: s1, feeding: f.pw2)
        b.linear(f.pw2, s1, rows: n3 * m3, into: s2, bias: f.pw2B, siluInput: false, reluOutput: true)
        b.flatten(s2, frames: n3, freqs: m3, channels: C, into: s1)
        b.linear(f.subLinear, s1, rows: n3, into: x, bias: f.subLinearB, siluInput: false, reluOutput: false)

        // Conformer layers: SiLU in the down projections' quantize, and each residual add in the LayerNorm after it,
        // the last one of a layer also running the next layer's first LayerNorm.
        let eps: Float = 1e-5
        var hReady = false
        for (li, ly) in f.L.enumerated() where li < layerLimit {
            if !hReady { b.layerNorm(x, h, residual: nil, ly.nFF1, rows: n3, width: W, eps: eps, feeding: ly.ff1Up) }
            b.linear(ly.ff1Up, h, rows: n3, into: big, bias: nil, siluInput: false, reluOutput: false)
            if li == traceLayer { trace?("ff1Up", big) }
            b.linear(ly.ff1Down, big, rows: n3, into: h, bias: nil, siluInput: true, reluOutput: false)
            if li == traceLayer { trace?("ff1Down", h) }
            b.layerNorm(x, h, residual: 0.5, ly.nAtt, rows: n3, width: W, eps: eps, feeding: ly.qkv)
            if li == traceLayer { trace?("lnAtt", x) }
            b.linear(ly.qkv, h, rows: n3, into: big, bias: nil, siluInput: false, reluOutput: false)
            if li == traceLayer { trace?("qkv", big) }
            b.relativeAttention(big, rows: n3, keys: keys, width: W, heads: f.heads, u: ly.u, v: ly.v, rel: ly.rel, maxFrames: f.maxFrames,
                                positions: f.positions, into: att)
            if li == traceLayer { trace?("att", att) }
            b.linear(ly.o, att, rows: n3, into: h, bias: nil, siluInput: false, reluOutput: false)
            if li == traceLayer { trace?("o", h) }
            b.layerNorm(x, h, residual: 1, ly.nConv, rows: n3, width: W, eps: eps, feeding: ly.pw1)
            if li == traceLayer { trace?("lnConv", x) }
            b.linear(ly.pw1, h, rows: n3, into: big, bias: nil, siluInput: false, reluOutput: false)
            if li == traceLayer { trace?("pw1", big) }
            b.glu(big, into: h, rows: n3, width: W)
            if li == traceLayer { trace?("glu", h) }
            b.depthwiseConvSilu(h, rows: n3, width: W, weights: (ly.dwW, ly.dwB), kernel: f.kernel, into: att)
            if li == traceLayer { trace?("conv", att) }
            b.linear(ly.pw2, att, rows: n3, into: h, bias: nil, siluInput: false, reluOutput: false)
            if li == traceLayer { trace?("pw2", h) }
            b.layerNorm(x, h, residual: 1, ly.nFF2, rows: n3, width: W, eps: eps, feeding: ly.ff2Up)
            if li == traceLayer { trace?("lnFF2", x) }
            b.linear(ly.ff2Up, h, rows: n3, into: big, bias: nil, siluInput: false, reluOutput: false)
            if li == traceLayer { trace?("ff2Up", big) }
            b.linear(ly.ff2Down, big, rows: n3, into: h, bias: nil, siluInput: true, reluOutput: false)
            if li == traceLayer { trace?("ff2Down", h) }
            let next = li + 1 < f.L.count ? f.L[li + 1] : nil
            b.addLayerNorm(x, h, residual: 0.5, ly.nOut, then: next?.nFF1, rows: n3, width: W, eps: eps, feeding: next?.ff1Up)
            if li == traceLayer { trace?("out", x) }
            hReady = next != nil
        }
        return n3
    }
}

// WEB PROTOTYPE: several windows of one recording through one pass. The row-wise ops (the products, the
// LayerNorms, GLU) take every window's frames stacked, so each kernel call has the rows of all of them to split; the
// subsampler, attention and the depthwise convolution, which mix frames, run window by window on that window's rows.
// Every op computes a row from that row alone, so each window's frames are the single-window pass's to the bit.
extension ConformerRunner where B.Buffer == UnsafeMutablePointer<Float> {
    /// Windows (features [n][mels], attended frames) into `x`, stacked [sum of frames][width]. Returns each window's
    /// frame count (as encode's), or nil when a window has no frames or is too long.
    func encodeBatch(_ f: ConformerEncoder, windows: [(feats: UnsafePointer<Float>, n: Int, keys: Int)]) -> [Int]? {
        let C = f.channels, W = f.width, M = f.mels
        let m1 = (M - 1) / 2 + 1, m2 = (m1 - 1) / 2 + 1, m3 = (m2 - 1) / 2 + 1
        func frames(_ n: Int) -> (Int, Int) { let n1 = (n - 1) / 2 + 1, n2 = (n1 - 1) / 2 + 1; return (n2, (n2 - 1) / 2 + 1) }
        var counts: [Int] = [], offsets: [Int] = [], total = 0
        for w in windows {
            guard w.n > 0 else { return nil }
            let n3 = frames(w.n).1
            guard n3 <= f.maxFrames else { return nil }
            offsets.append(total); counts.append(n3); total += n3
        }
        ensureBatch(f, longest: windows.map(\.n).max() ?? 1, frames: total)
        let b = backend
        for (i, w) in windows.enumerated() {
            let (n2, n3) = frames(w.n)
            b.subsampleConv(w.feats, frames: w.n, mels: M, conv: f.conv0, depthwise: f.dw1, channels: C, into: s1, feeding: f.pw1)
            b.linear(f.pw1, s1, rows: n2 * m2, into: s2, bias: f.pw1B, siluInput: false, reluOutput: true)
            b.subsampleDepthwise(s2, frames: n2, freqs: m2, depthwise: f.dw2, channels: C, outFrames: n3, into: s1, feeding: f.pw2)
            b.linear(f.pw2, s1, rows: n3 * m3, into: s2, bias: f.pw2B, siluInput: false, reluOutput: true)
            b.flatten(s2, frames: n3, freqs: m3, channels: C, into: s1)
            b.linear(f.subLinear, s1, rows: n3, into: x + offsets[i] * W, bias: f.subLinearB, siluInput: false, reluOutput: false)
        }
        let eps: Float = 1e-5, T = total
        let keys = zip(windows, counts).map { min(max($0.keys, 1), $1) }
        var hReady = false
        for (li, ly) in f.L.enumerated() where li < layerLimit {
            if !hReady { b.layerNorm(x, h, residual: nil, ly.nFF1, rows: T, width: W, eps: eps, feeding: ly.ff1Up) }
            b.linear(ly.ff1Up, h, rows: T, into: big, bias: nil, siluInput: false, reluOutput: false)
            b.linear(ly.ff1Down, big, rows: T, into: h, bias: nil, siluInput: true, reluOutput: false)
            b.layerNorm(x, h, residual: 0.5, ly.nAtt, rows: T, width: W, eps: eps, feeding: ly.qkv)
            b.linear(ly.qkv, h, rows: T, into: big, bias: nil, siluInput: false, reluOutput: false)
            for i in counts.indices {
                b.relativeAttention(big + offsets[i] * 3 * W, rows: counts[i], keys: keys[i], width: W, heads: f.heads, u: ly.u, v: ly.v,
                                    rel: ly.rel, maxFrames: f.maxFrames, positions: f.positions, into: att + offsets[i] * W)
            }
            b.linear(ly.o, att, rows: T, into: h, bias: nil, siluInput: false, reluOutput: false)
            b.layerNorm(x, h, residual: 1, ly.nConv, rows: T, width: W, eps: eps, feeding: ly.pw1)
            b.linear(ly.pw1, h, rows: T, into: big, bias: nil, siluInput: false, reluOutput: false)
            b.glu(big, into: h, rows: T, width: W)
            for i in counts.indices {
                b.depthwiseConvSilu(h + offsets[i] * W, rows: counts[i], width: W, weights: (ly.dwW, ly.dwB), kernel: f.kernel,
                                    into: att + offsets[i] * W)
            }
            b.linear(ly.pw2, att, rows: T, into: h, bias: nil, siluInput: false, reluOutput: false)
            b.layerNorm(x, h, residual: 1, ly.nFF2, rows: T, width: W, eps: eps, feeding: ly.ff2Up)
            b.linear(ly.ff2Up, h, rows: T, into: big, bias: nil, siluInput: false, reluOutput: false)
            b.linear(ly.ff2Down, big, rows: T, into: h, bias: nil, siluInput: true, reluOutput: false)
            let next = li + 1 < f.L.count ? f.L[li + 1] : nil
            b.addLayerNorm(x, h, residual: 0.5, ly.nOut, then: next?.nFF1, rows: T, width: W, eps: eps, feeding: next?.ff1Up)
            hReady = next != nil
        }
        return counts
    }

}
