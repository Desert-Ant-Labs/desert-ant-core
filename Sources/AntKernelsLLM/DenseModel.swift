import AntKernels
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

public final class DenseLLMModel: @unchecked Sendable {
    public let weights: DenseLLMWeights
    public let threads: Int
    private let pool: Pool
    private let maxContext: Int
    public private(set) var kvCapacity: Int
    public private(set) var position: Int = 0

    private var kCache: [[Float]]
    private var vCache: [[Float]]

    // Reusable single-step scratch buffers (zero per-token allocations)
    private var hBuf: [Float]
    private var hnBuf: [Float]
    private var yBuf: [Float]
    private var qkvBuf: [Float]
    private var attBuf: [Float]
    private var gateUpBuf: [Float]
    private var mlpBuf: [Float]
    private var scoresBuf: [Float]
    private var xqBuf: [Int8]
    private var xsBuf: [Float]

    public init(path: String, context: Int = 2048, threads: Int = 0) throws {
        let w = try DenseLLMWeights(path: path)
        self.weights = w
        let n = threads > 0 ? threads : max(1, Int(ant_cpu_big_cores()))
        self.pool = Pool(threads: n)
        self.threads = pool.threads
        let ctx = min(max(1, context), w.shape.maxPositions)
        self.maxContext = ctx
        let initCap = AntLLMKVDefaults.initialCapacity(for: ctx)
        self.kvCapacity = initCap
        let kvSize = initCap * w.shape.kvHeads * w.shape.headDim
        self.kCache = (0..<w.shape.layers).map { _ in [Float](repeating: 0, count: kvSize) }
        self.vCache = (0..<w.shape.layers).map { _ in [Float](repeating: 0, count: kvSize) }

        let s = w.shape
        let W = s.width, H = s.heads, KV = s.kvHeads, HD = s.headDim, FF = s.ff
        let qDim = H * HD, kvDim = KV * HD
        let maxCols = max(W, max(qDim, FF))
        self.hBuf = [Float](repeating: 0, count: W)
        self.hnBuf = [Float](repeating: 0, count: W)
        self.yBuf = [Float](repeating: 0, count: W)
        self.qkvBuf = [Float](repeating: 0, count: qDim + 2 * kvDim)
        self.attBuf = [Float](repeating: 0, count: qDim)
        self.gateUpBuf = [Float](repeating: 0, count: 2 * FF)
        self.mlpBuf = [Float](repeating: 0, count: FF)
        self.scoresBuf = [Float](repeating: 0, count: H * initCap)
        self.xqBuf = [Int8](repeating: 0, count: maxCols)
        self.xsBuf = [Float](repeating: 0, count: max(1, maxCols / 32))
    }

    private func ensureKVCapacity(_ needed: Int) {
        if needed <= kvCapacity { return }
        let newCap = AntLLMKVDefaults.nextCapacity(current: kvCapacity, needed: needed, maxContext: maxContext)
        let s = weights.shape
        let kvDim = s.kvHeads * s.headDim
        let validCount = position * kvDim
        for i in 0..<s.layers {
            var newK = [Float](repeating: 0, count: newCap * kvDim)
            var newV = [Float](repeating: 0, count: newCap * kvDim)
            if validCount > 0 {
                kCache[i].withUnsafeBufferPointer { src in
                    newK.withUnsafeMutableBufferPointer { dst in
                        dst.baseAddress!.update(from: src.baseAddress!, count: validCount)
                    }
                }
                vCache[i].withUnsafeBufferPointer { src in
                    newV.withUnsafeMutableBufferPointer { dst in
                        dst.baseAddress!.update(from: src.baseAddress!, count: validCount)
                    }
                }
            }
            kCache[i] = newK
            vCache[i] = newV
        }
        if scoresBuf.count < s.heads * newCap {
            scoresBuf = [Float](repeating: 0, count: s.heads * newCap)
        }
        kvCapacity = newCap
    }

    package func resetKVCapacityForTesting(_ cap: Int) throws {
        guard position == 0 else { throw AntKernelsError.format("cannot set test KV capacity when position != 0") }
        let clamped = min(maxContext, max(1, cap))
        let s = weights.shape
        let kvDim = s.kvHeads * s.headDim
        kCache = (0..<s.layers).map { _ in [Float](repeating: 0, count: clamped * kvDim) }
        vCache = (0..<s.layers).map { _ in [Float](repeating: 0, count: clamped * kvDim) }
        scoresBuf = [Float](repeating: 0, count: s.heads * clamped)
        kvCapacity = clamped
    }

    public func reset() {
        position = 0
        if kvCapacity > AntLLMKVDefaults.resetShrinkThreshold {
            let initCap = AntLLMKVDefaults.initialCapacity(for: maxContext)
            let s = weights.shape
            let kvDim = s.kvHeads * s.headDim
            kCache = (0..<s.layers).map { _ in [Float](repeating: 0, count: initCap * kvDim) }
            vCache = (0..<s.layers).map { _ in [Float](repeating: 0, count: initCap * kvDim) }
            scoresBuf = [Float](repeating: 0, count: s.heads * initCap)
            kvCapacity = initCap
        }
    }

    public func rewind(to newPosition: Int) throws {
        guard newPosition >= 0 && newPosition <= position else {
            throw AntKernelsError.format("rewind position \(newPosition) out of range 0...\(position)")
        }
        if newPosition == 0 {
            reset()
            return
        }
        position = newPosition
    }

    private func matmul(_ mat: AntLLMMatrix, _ x: UnsafePointer<Float>, n: Int,
                        into y: UnsafeMutablePointer<Float>, ldy: Int,
                        xq: UnsafeMutablePointer<Int8>, xs: UnsafeMutablePointer<Float>,
                        accumulate: Bool = false) {
        var cm = mat.cMat()
        let rows = mat.rows
        let acc: Int32 = accumulate ? 1 : 0
        ant_llm_quant_x(x, Int32(n), Int32(mat.cols), xq, xs)
        if threads == 1 || rows < 64 {
            ant_llm_matmul_rows_q8x(&cm, x, xq, xs, Int32(n), y, Int32(ldy), 0, Int32(rows), acc)
        } else {
            let align = 32
            let slices = (rows + align - 1) / align
            pool.parallelFor(slices) { a, b in
                let r0 = a * align, r1 = min(rows, b * align)
                if r0 < r1 {
                    var local = cm
                    ant_llm_matmul_rows_q8x(&local, x, xq, xs, Int32(n), y, Int32(ldy), Int32(r0), Int32(r1), acc)
                }
            }
        }
    }

    private func matvec(_ mat: AntLLMMatrix, _ x: [Float], into y: inout [Float], accumulate: Bool = false) {
        x.withUnsafeBufferPointer { xp in
            y.withUnsafeMutableBufferPointer { yp in
                xqBuf.withUnsafeMutableBufferPointer { xqp in
                    xsBuf.withUnsafeMutableBufferPointer { xsp in
                        matmul(mat, xp.baseAddress!, n: 1, into: yp.baseAddress!, ldy: mat.rows,
                               xq: xqp.baseAddress!, xs: xsp.baseAddress!, accumulate: accumulate)
                    }
                }
            }
        }
    }

    private func applyRoPE(_ vec: UnsafeMutablePointer<Float>, heads: Int, hd: Int, ropeDims: Int, pos: Int, mscale: Float) {
        let half = ropeDims / 2
        let inv = weights.invFreq
        let fPos = Float(pos)
        var cs = [Float](repeating: 0, count: half)
        var sn = [Float](repeating: 0, count: half)
        for d in 0..<half {
            let ang = fPos * inv[d]
            cs[d] = cosf(ang) * mscale
            sn[d] = sinf(ang) * mscale
        }
        for h in 0..<heads {
            let p = vec + h * hd
            for d in 0..<half {
                let a = p[d], b = p[d + half]
                p[d] = a * cs[d] - b * sn[d]
                p[d + half] = b * cs[d] + a * sn[d]
            }
        }
    }

    public func step(tokenId: Int, computeLogits: Bool = true) throws -> [Float] {
        let s = weights.shape
        guard tokenId >= 0 && tokenId < s.vocab else {
            throw AntKernelsError.format("token \(tokenId) outside vocab 0..<\(s.vocab)")
        }
        guard position < maxContext else {
            throw AntKernelsError.format("position \(position) reached context limit \(maxContext)")
        }
        ensureKVCapacity(position + 1)

        let W = s.width, H = s.heads, KV = s.kvHeads, HD = s.headDim, FF = s.ff
        let qDim = H * HD, kvDim = KV * HD
        let invSqrtHD = 1.0 / sqrtf(Float(HD))
        let pos = position

        var qAttnScale: Float = 1.0
        if s.hasLogAttnScale && weights.attnScaleBeta > 0 && weights.attnScaleFloor > 0 {
            let bucket = floorf(Float(pos) / weights.attnScaleFloor)
            qAttnScale = 1.0 + weights.attnScaleBeta * logf(1.0 + bucket)
        }

        var embC = weights.embed.cMat()
        hBuf.withUnsafeMutableBufferPointer { ant_llm_dequant_row(&embC, Int32(tokenId), $0.baseAddress!) }

        for i in 0..<s.layers {
            let ly = weights.layers[i]
            hBuf.withUnsafeBufferPointer { hp in
                hnBuf.withUnsafeMutableBufferPointer { hnp in
                    ant_llm_rms_norm(hp.baseAddress!, ly.inNorm, 0.0, weights.eps, Int32(W), hnp.baseAddress!)
                }
            }

            matvec(ly.qkv, hnBuf, into: &qkvBuf)
            qkvBuf.withUnsafeMutableBufferPointer { qp in
                let qPtr = qp.baseAddress!
                let kPtr = qPtr + qDim
                let vPtr = kPtr + kvDim
                applyRoPE(qPtr, heads: H, hd: HD, ropeDims: s.ropeDims, pos: pos, mscale: weights.ropeMscale)
                applyRoPE(kPtr, heads: KV, hd: HD, ropeDims: s.ropeDims, pos: pos, mscale: weights.ropeMscale)
                if qAttnScale != 1.0 {
                    for j in 0..<qDim { qPtr[j] *= qAttnScale }
                }

                let span = pos + 1
                kCache[i].withUnsafeMutableBufferPointer { kcp in
                    vCache[i].withUnsafeMutableBufferPointer { vcp in
                        (kcp.baseAddress! + pos * kvDim).update(from: kPtr, count: kvDim)
                        (vcp.baseAddress! + pos * kvDim).update(from: vPtr, count: kvDim)
                        attBuf.withUnsafeMutableBufferPointer { ap in
                            scoresBuf.withUnsafeMutableBufferPointer { sp in
                                if threads == 1 || span < 32 {
                                    ant_llm_attn_decode_range(qPtr, kcp.baseAddress!, vcp.baseAddress!, nil,
                                                              ap.baseAddress!, sp.baseAddress!,
                                                              Int32(H), Int32(KV), Int32(HD), 0, Int32(span), Int32(kvCapacity),
                                                              invSqrtHD, 0, Int32(H))
                                } else {
                                    pool.parallelFor(H) { h0, h1 in
                                        ant_llm_attn_decode_range(qPtr, kcp.baseAddress!, vcp.baseAddress!, nil,
                                                                  ap.baseAddress!, sp.baseAddress!,
                                                                  Int32(H), Int32(KV), Int32(HD), 0, Int32(span), Int32(kvCapacity),
                                                                  invSqrtHD, Int32(h0), Int32(h1))
                                    }
                                }
                            }
                        }
                    }
                }
            }

            matvec(ly.o, attBuf, into: &hBuf, accumulate: true)

            hBuf.withUnsafeBufferPointer { hp in
                hnBuf.withUnsafeMutableBufferPointer { hnp in
                    ant_llm_rms_norm(hp.baseAddress!, ly.ffNorm, 0.0, weights.eps, Int32(W), hnp.baseAddress!)
                }
            }
            matvec(ly.gateUp, hnBuf, into: &gateUpBuf)
            gateUpBuf.withUnsafeBufferPointer { gp in
                mlpBuf.withUnsafeMutableBufferPointer { mp in
                    ant_llm_swiglu(gp.baseAddress!, mp.baseAddress!, 1, Int32(FF))
                }
            }
            matvec(ly.down, mlpBuf, into: &hBuf, accumulate: true)
        }

        position += 1
        guard computeLogits else { return [] }

        hBuf.withUnsafeBufferPointer { hp in
            hnBuf.withUnsafeMutableBufferPointer { hnp in
                ant_llm_rms_norm(hp.baseAddress!, weights.finalNorm, 0.0, weights.eps, Int32(W), hnp.baseAddress!)
            }
        }
        var logits = [Float](repeating: 0, count: s.vocab)
        matvec(weights.head, hnBuf, into: &logits)
        return logits
    }

    private func stepBatch(_ tokens: [Int], computeLastLogits: Bool) throws -> [Float] {
        let T = tokens.count
        if T == 1 { return try step(tokenId: tokens[0], computeLogits: computeLastLogits) }
        let s = weights.shape
        guard position + T <= maxContext else {
            throw AntKernelsError.format("position \(position) + \(T) exceeds context limit \(maxContext)")
        }
        ensureKVCapacity(position + T)
        let W = s.width, H = s.heads, KV = s.kvHeads, HD = s.headDim, FF = s.ff
        let qDim = H * HD, kvDim = KV * HD, qkvDim = qDim + 2 * kvDim
        let invSqrtHD = 1.0 / sqrtf(Float(HD))
        let pos0 = position

        var h = [Float](repeating: 0, count: T * W)
        var hn = [Float](repeating: 0, count: T * W)
        var qkv = [Float](repeating: 0, count: T * qkvDim)
        var qOnly = [Float](repeating: 0, count: T * qDim)
        var att = [Float](repeating: 0, count: T * qDim)
        var gateUp = [Float](repeating: 0, count: T * 2 * FF)
        var mlp = [Float](repeating: 0, count: T * FF)
        let maxCols = max(W, max(qDim, FF))
        let np = (T + 1) / 2
        let nTiles = (np + 3) / 4
        var xq = [Int8](repeating: 0, count: nTiles * (maxCols / 32) * 256)
        var xs = [Float](repeating: 0, count: nTiles * (maxCols / 32) * 8)

        for tok in tokens {
            guard tok >= 0 && tok < s.vocab else {
                throw AntKernelsError.format("token \(tok) outside vocab 0..<\(s.vocab)")
            }
        }
        var embC = weights.embed.cMat()
        h.withUnsafeMutableBufferPointer { hp in
            for t in 0..<T {
                let tok = tokens[t]
                ant_llm_dequant_row(&embC, Int32(tok), hp.baseAddress! + t * W)
            }
        }

        for i in 0..<s.layers {
            let ly = weights.layers[i]
            h.withUnsafeBufferPointer { hp in
                hn.withUnsafeMutableBufferPointer { hnp in
                    for t in 0..<T {
                        ant_llm_rms_norm(hp.baseAddress! + t * W, ly.inNorm, 0.0, weights.eps, Int32(W), hnp.baseAddress! + t * W)
                    }
                }
            }

            hn.withUnsafeBufferPointer { hnp in
                qkv.withUnsafeMutableBufferPointer { qkvp in
                    xq.withUnsafeMutableBufferPointer { xqp in
                        xs.withUnsafeMutableBufferPointer { xsp in
                            matmul(ly.qkv, hnp.baseAddress!, n: T, into: qkvp.baseAddress!, ldy: qkvDim,
                                   xq: xqp.baseAddress!, xs: xsp.baseAddress!)
                        }
                    }
                }
            }

            qkv.withUnsafeMutableBufferPointer { qkvp in
                qOnly.withUnsafeMutableBufferPointer { qop in
                    kCache[i].withUnsafeMutableBufferPointer { kcp in
                        vCache[i].withUnsafeMutableBufferPointer { vcp in
                            for t in 0..<T {
                                let pos = pos0 + t
                                let row = qkvp.baseAddress! + t * qkvDim
                                let qPtr = row
                                let kPtr = row + qDim
                                let vPtr = kPtr + kvDim
                                applyRoPE(qPtr, heads: H, hd: HD, ropeDims: s.ropeDims, pos: pos, mscale: weights.ropeMscale)
                                applyRoPE(kPtr, heads: KV, hd: HD, ropeDims: s.ropeDims, pos: pos, mscale: weights.ropeMscale)
                                if s.hasLogAttnScale && weights.attnScaleBeta > 0 && weights.attnScaleFloor > 0 {
                                    let bucket = floorf(Float(pos) / weights.attnScaleFloor)
                                    let sc = 1.0 + weights.attnScaleBeta * logf(1.0 + bucket)
                                    if sc != 1.0 { for j in 0..<qDim { qPtr[j] *= sc } }
                                }
                                (qop.baseAddress! + t * qDim).update(from: qPtr, count: qDim)
                                (kcp.baseAddress! + pos * kvDim).update(from: kPtr, count: kvDim)
                                (vcp.baseAddress! + pos * kvDim).update(from: vPtr, count: kvDim)
                            }
                            att.withUnsafeMutableBufferPointer { ap in
                                scoresBuf.withUnsafeMutableBufferPointer { sp in
                                    if threads == 1 {
                                        ant_llm_attn_prefill_range(qop.baseAddress!, kcp.baseAddress!, vcp.baseAddress!, nil,
                                                                   ap.baseAddress!, sp.baseAddress!,
                                                                   Int32(T), Int32(pos0), Int32(H), Int32(KV), Int32(HD),
                                                                   0, Int32(kvCapacity), invSqrtHD, 0, Int32(H))
                                    } else {
                                        pool.parallelFor(H) { h0, h1 in
                                            ant_llm_attn_prefill_range(qop.baseAddress!, kcp.baseAddress!, vcp.baseAddress!, nil,
                                                                       ap.baseAddress!, sp.baseAddress!,
                                                                       Int32(T), Int32(pos0), Int32(H), Int32(KV), Int32(HD),
                                                                       0, Int32(kvCapacity), invSqrtHD, Int32(h0), Int32(h1))
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }

            att.withUnsafeBufferPointer { ap in
                h.withUnsafeMutableBufferPointer { hp in
                    xq.withUnsafeMutableBufferPointer { xqp in
                        xs.withUnsafeMutableBufferPointer { xsp in
                            matmul(ly.o, ap.baseAddress!, n: T, into: hp.baseAddress!, ldy: W,
                                   xq: xqp.baseAddress!, xs: xsp.baseAddress!, accumulate: true)
                        }
                    }
                }
            }

            h.withUnsafeBufferPointer { hp in
                hn.withUnsafeMutableBufferPointer { hnp in
                    for t in 0..<T {
                        ant_llm_rms_norm(hp.baseAddress! + t * W, ly.ffNorm, 0.0, weights.eps, Int32(W), hnp.baseAddress! + t * W)
                    }
                }
            }
            hn.withUnsafeBufferPointer { hnp in
                gateUp.withUnsafeMutableBufferPointer { gp in
                    xq.withUnsafeMutableBufferPointer { xqp in
                        xs.withUnsafeMutableBufferPointer { xsp in
                            matmul(ly.gateUp, hnp.baseAddress!, n: T, into: gp.baseAddress!, ldy: 2 * FF,
                                   xq: xqp.baseAddress!, xs: xsp.baseAddress!)
                        }
                    }
                }
            }
            gateUp.withUnsafeBufferPointer { gp in
                mlp.withUnsafeMutableBufferPointer { mp in
                    ant_llm_swiglu(gp.baseAddress!, mp.baseAddress!, Int32(T), Int32(FF))
                }
            }
            mlp.withUnsafeBufferPointer { mp in
                h.withUnsafeMutableBufferPointer { hp in
                    xq.withUnsafeMutableBufferPointer { xqp in
                        xs.withUnsafeMutableBufferPointer { xsp in
                            matmul(ly.down, mp.baseAddress!, n: T, into: hp.baseAddress!, ldy: W,
                                   xq: xqp.baseAddress!, xs: xsp.baseAddress!, accumulate: true)
                        }
                    }
                }
            }
        }

        position += T
        guard computeLastLogits else { return [] }

        h.withUnsafeBufferPointer { hp in
            hnBuf.withUnsafeMutableBufferPointer { hnp in
                ant_llm_rms_norm(hp.baseAddress! + (T - 1) * W, weights.finalNorm, 0.0, weights.eps, Int32(W), hnp.baseAddress!)
            }
        }
        var logits = [Float](repeating: 0, count: s.vocab)
        matvec(weights.head, hnBuf, into: &logits)
        return logits
    }

    public func generate(prompt: [Int], maxTokens: Int, sampling: Sampling = .greedy, stop: Set<Int>? = nil,
                         resetCache: Bool = true, onToken: ((Int) -> Bool)? = nil) throws -> Generation {
        guard !prompt.isEmpty else { throw AntKernelsError.format("an empty prompt") }
        let basePos = resetCache ? 0 : position
        guard maxTokens >= 0, basePos + prompt.count + maxTokens <= maxContext else {
            throw AntKernelsError.format("\(basePos + prompt.count) prompt tokens + \(maxTokens) decode exceeds context \(maxContext)")
        }
        if resetCache { reset() }
        var picker = Picker(sampling)
        let stops = stop ?? [weights.shape.eos]
        var out: [Int] = [], stopped = false

        let t0 = ant_now()
        var logits: [Float] = []
        try pool.withCaller(pinned: true, always: true) {
            let chunk = 128
            var idx = 0
            while idx < prompt.count {
                let end = min(prompt.count, idx + chunk)
                let slice = Array(prompt[idx..<end])
                logits = try stepBatch(slice, computeLastLogits: end == prompt.count)
                idx = end
            }
        }
        let t1 = ant_now()

        try pool.withCaller(pinned: true, always: true) {
            while out.count < maxTokens {
                guard logits.allSatisfy({ $0.isFinite }) else { throw NonFiniteLogits(step: out.count) }
                let next = logits.withUnsafeBufferPointer { picker.pick($0) }
                if stops.contains(next) { stopped = true; break }
                out.append(next)
                if let onToken, !onToken(next) { break }
                if out.count == maxTokens { break }
                logits = try step(tokenId: next, computeLogits: true)
            }
        }
        return Generation(tokens: out, stopped: stopped, promptTokens: prompt.count,
                          prefillSeconds: t1 - t0, decodeSeconds: ant_now() - t1)
    }
}
