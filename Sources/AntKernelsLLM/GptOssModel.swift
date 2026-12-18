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

public final class GptOssModel: @unchecked Sendable {
    public let weights: GptOssWeights
    public let threads: Int
    private let pool: Pool
    private let maxContext: Int
    public private(set) var kvCapacity: Int
    private var kvCaps: [Int]
    public private(set) var position: Int = 0
    private var kvWrittenThrough: Int = 0

    private var kCache: [[Float]]
    private var vCache: [[Float]]

    public init(path: String, context: Int = 2048, threads: Int = 0) throws {
        let w = try GptOssWeights(path: path)
        self.weights = w
        let n = threads > 0 ? threads : max(1, Int(ant_cpu_big_cores()))
        self.pool = Pool(threads: n)
        self.threads = pool.threads
        let ctx = min(max(1, context), w.shape.maxPositions)
        self.maxContext = ctx
        let initCap = AntLLMKVDefaults.initialCapacity(for: ctx)
        self.kvCapacity = initCap
        let caps = (0..<w.shape.layers).map { i in
            (!w.layers[i].isGlobal && w.shape.slideWindow > 0) ? min(ctx, w.shape.slideWindow) : initCap
        }
        self.kvCaps = caps
        self.kCache = (0..<w.shape.layers).map { i in
            [Float](repeating: 0, count: caps[i] * w.shape.kvHeads * w.shape.headDim)
        }
        self.vCache = (0..<w.shape.layers).map { i in
            [Float](repeating: 0, count: caps[i] * w.shape.kvHeads * w.shape.headDim)
        }
    }

    private func ensureKVCapacity(_ needed: Int) {
        if needed <= kvCapacity { return }
        let newCap = AntLLMKVDefaults.nextCapacity(current: kvCapacity, needed: needed, maxContext: maxContext)
        let s = weights.shape
        let kvDim = s.kvHeads * s.headDim
        let validCount = position * kvDim
        for i in 0..<s.layers {
            if !weights.layers[i].isGlobal && s.slideWindow > 0 { continue }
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
            kvCaps[i] = newCap
        }
        kvCapacity = newCap
    }

    package func resetKVCapacityForTesting(_ cap: Int) throws {
        guard position == 0 else { throw AntKernelsError.format("cannot set test KV capacity when position != 0") }
        let clamped = min(maxContext, max(1, cap))
        let s = weights.shape
        let kvDim = s.kvHeads * s.headDim
        for i in 0..<s.layers {
            if !weights.layers[i].isGlobal && s.slideWindow > 0 { continue }
            kvCaps[i] = clamped
            kCache[i] = [Float](repeating: 0, count: clamped * kvDim)
            vCache[i] = [Float](repeating: 0, count: clamped * kvDim)
        }
        kvCapacity = clamped
    }

    public func reset() {
        position = 0
        kvWrittenThrough = 0
        if kvCapacity > AntLLMKVDefaults.resetShrinkThreshold {
            let initCap = AntLLMKVDefaults.initialCapacity(for: maxContext)
            let s = weights.shape
            let kvDim = s.kvHeads * s.headDim
            for i in 0..<s.layers {
                if !weights.layers[i].isGlobal && s.slideWindow > 0 { continue }
                kvCaps[i] = initCap
                kCache[i] = [Float](repeating: 0, count: initCap * kvDim)
                vCache[i] = [Float](repeating: 0, count: initCap * kvDim)
            }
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
        if newPosition == position { return }
        let s = weights.shape
        if s.slideWindow > 0 {
            let written = max(position, kvWrittenThrough)
            for i in 0..<s.layers where !weights.layers[i].isGlobal {
                try AntLLMKVDefaults.validateSlidingWindowRewind(
                    currentPosition: written,
                    newPosition: newPosition,
                    slideWindow: s.slideWindow,
                    ringCapacity: kvCaps[i]
                )
            }
        }
        position = newPosition
    }

    private func matvec(_ mat: AntLLMMatrix, _ x: [Float], into y: inout [Float]) {
        var cm = mat.cMat()
        matvecRaw(&cm, x, into: &y)
    }

    private func matvecRaw(_ cm: inout ant_llm_mat, _ x: [Float], into y: inout [Float]) {
        let rows = Int(cm.rows)
        let copy = cm
        x.withUnsafeBufferPointer { xp in
            y.withUnsafeMutableBufferPointer { yp in
                if threads == 1 || rows < 32 {
                    var local = copy
                    ant_llm_matmul_rows(&local, xp.baseAddress!, 1, yp.baseAddress!, Int32(rows), 0, Int32(rows), 0)
                } else {
                    let slices = (rows + 15) / 16
                    pool.parallelFor(slices) { a, b in
                        let r0 = a * 16, r1 = min(rows, b * 16)
                        if r0 < r1 {
                            var local = copy
                            ant_llm_matmul_rows(&local, xp.baseAddress!, 1, yp.baseAddress!, Int32(rows), Int32(r0), Int32(r1), 0)
                        }
                    }
                }
            }
        }
    }

    private func applyRoPE(_ vec: UnsafeMutablePointer<Float>, heads: Int, hd: Int, pos: Int, mscale: Float) {
        let half = hd / 2
        let inv = weights.invFreq
        let fPos = Float(pos)
        for h in 0..<heads {
            let p = vec + h * hd
            for d in 0..<half {
                let ang = fPos * inv[d]
                let c = cosf(ang) * mscale
                let sn = sinf(ang) * mscale
                let a = p[d], b = p[d + half]
                p[d] = a * c - b * sn
                p[d + half] = b * c + a * sn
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
        let E = s.experts, K = s.topK
        let gqa = H / KV
        let qDim = H * HD, kvDim = KV * HD
        let invSqrtHD = 1.0 / sqrtf(Float(HD))
        let pos = position
        let alpha = weights.swigluAlpha, lim = weights.swigluLimit

        var h = [Float](repeating: 0, count: W)
        var embC = weights.embed.cMat()
        h.withUnsafeMutableBufferPointer { ant_llm_dequant_row(&embC, Int32(tokenId), $0.baseAddress!) }

        var hn = [Float](repeating: 0, count: W)
        var y = [Float](repeating: 0, count: W)
        var qkv = [Float](repeating: 0, count: qDim + 2 * kvDim)
        var att = [Float](repeating: 0, count: qDim)
        var rLogits = [Float](repeating: 0, count: E)
        var topIdx = [Int32](repeating: 0, count: K)
        var topWts = [Float](repeating: 0, count: K)
        var expGU = [Float](repeating: 0, count: 2 * FF)
        var expAct = [Float](repeating: 0, count: FF)
        var expOut = [Float](repeating: 0, count: W)
        var scores = [Float](repeating: 0, count: pos + 1)

        for i in 0..<s.layers {
            let ly = weights.layers[i]
            let cap = kvCaps[i]
            let slot = pos % cap

            h.withUnsafeBufferPointer { hp in
                hn.withUnsafeMutableBufferPointer { hnp in
                    ant_llm_rms_norm(hp.baseAddress!, ly.inNorm, 0.0, weights.eps, Int32(W), hnp.baseAddress!)
                }
            }

            matvec(ly.qkv, hn, into: &qkv)
            for j in 0..<(qDim + 2 * kvDim) { qkv[j] += ly.qkvBias[j] }

            qkv.withUnsafeMutableBufferPointer { qp in
                let qPtr = qp.baseAddress!
                let kPtr = qPtr + qDim
                let vPtr = kPtr + kvDim
                applyRoPE(qPtr, heads: H, hd: HD, pos: pos, mscale: weights.ropeMscale)
                applyRoPE(kPtr, heads: KV, hd: HD, pos: pos, mscale: weights.ropeMscale)

                kCache[i].withUnsafeMutableBufferPointer { kcp in
                    vCache[i].withUnsafeMutableBufferPointer { vcp in
                        (kcp.baseAddress! + slot * kvDim).update(from: kPtr, count: kvDim)
                        (vcp.baseAddress! + slot * kvDim).update(from: vPtr, count: kvDim)

                        let first = (!ly.isGlobal && s.slideWindow > 0 && pos >= s.slideWindow)
                            ? (pos - s.slideWindow + 1) : 0
                        let span = pos - first + 1

                        att.withUnsafeMutableBufferPointer { ap in
                            for hi in 0..<H {
                                let kvh = hi / gqa
                                let qh = qPtr + hi * HD
                                var mx = ly.sinks[hi]
                                for idx in 0..<span {
                                    let kvSlot = (first + idx) % cap
                                    let kh = kcp.baseAddress! + (kvSlot * KV + kvh) * HD
                                    var dot: Float = 0
                                    for d in 0..<HD { dot += qh[d] * kh[d] }
                                    let sc = dot * invSqrtHD
                                    scores[idx] = sc
                                    if sc > mx { mx = sc }
                                }
                                var sum = expf(ly.sinks[hi] - mx)
                                for idx in 0..<span {
                                    let w = expf(scores[idx] - mx)
                                    scores[idx] = w
                                    sum += w
                                }
                                let invS = 1.0 / sum
                                let outH = ap.baseAddress! + hi * HD
                                for d in 0..<HD { outH[d] = 0 }
                                for idx in 0..<span {
                                    let wt = scores[idx] * invS
                                    let kvSlot = (first + idx) % cap
                                    let vh = vcp.baseAddress! + (kvSlot * KV + kvh) * HD
                                    for d in 0..<HD { outH[d] += wt * vh[d] }
                                }
                            }
                        }
                    }
                }
            }

            matvec(ly.o, att, into: &y)
            for j in 0..<W { h[j] += y[j] + ly.oBias[j] }

            h.withUnsafeBufferPointer { hp in
                hn.withUnsafeMutableBufferPointer { hnp in
                    ant_llm_rms_norm(hp.baseAddress!, ly.ffNorm, 0.0, weights.eps, Int32(W), hnp.baseAddress!)
                }
            }

            matvec(ly.router, hn, into: &rLogits)
            for e in 0..<E { rLogits[e] += ly.routerBias[e] }
            rLogits.withUnsafeBufferPointer { rp in
                topIdx.withUnsafeMutableBufferPointer { ip in
                    topWts.withUnsafeMutableBufferPointer { wp in
                        ant_llm_topk_route(rp.baseAddress!, Int32(E), Int32(K), 1, ip.baseAddress!, wp.baseAddress!)
                    }
                }
            }

            for j in 0..<W { y[j] = 0 }
            for ki in 0..<K {
                let eid = Int(topIdx[ki])
                let wt = topWts[ki]
                var guMat = ly.gateUp.slice(rowStart: eid * 2 * FF, rows: 2 * FF, expertIndex: eid)
                matvecRaw(&guMat, hn, into: &expGU)
                let guBias = ly.gateUpBias + eid * 2 * FF
                for j in 0..<FF {
                    let g = min(expGU[j] + guBias[j], lim)
                    let u = max(-lim, min(expGU[j + FF] + guBias[j + FF], lim))
                    let glu = g / (1.0 + expf(-alpha * g))
                    expAct[j] = glu * (u + 1.0)
                }
                var dnMat = ly.down.slice(rowStart: eid * W, rows: W, expertIndex: eid)
                matvecRaw(&dnMat, expAct, into: &expOut)
                let dnBias = ly.downBias + eid * W
                for j in 0..<W { y[j] += wt * (expOut[j] + dnBias[j]) }
            }
            for j in 0..<W { h[j] += y[j] }
        }

        position += 1
        kvWrittenThrough = max(kvWrittenThrough, position)
        guard computeLogits else { return [] }

        h.withUnsafeBufferPointer { hp in
            hn.withUnsafeMutableBufferPointer { hnp in
                ant_llm_rms_norm(hp.baseAddress!, weights.finalNorm, 0.0, weights.eps, Int32(W), hnp.baseAddress!)
            }
        }
        var logits = [Float](repeating: 0, count: s.vocab)
        matvec(weights.head, hn, into: &logits)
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
        for (idx, tok) in prompt.enumerated() {
            logits = try step(tokenId: tok, computeLogits: idx == prompt.count - 1)
        }
        let t1 = ant_now()

        while out.count < maxTokens {
            guard logits.allSatisfy({ $0.isFinite }) else { throw NonFiniteLogits(step: out.count) }
            let next = logits.withUnsafeBufferPointer { picker.pick($0) }
            if stops.contains(next) { stopped = true; break }
            out.append(next)
            if let onToken, !onToken(next) { break }
            if out.count == maxTokens { break }
            logits = try step(tokenId: next, computeLogits: true)
        }
        return Generation(tokens: out, stopped: stopped, promptTokens: prompt.count,
                          prefillSeconds: t1 - t0, decodeSeconds: ant_now() - t1)
    }
}
