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

public final class MuseGlimmerModel: @unchecked Sendable {
    public let weights: MuseGlimmerWeights
    public let threads: Int
    private let pool: Pool
    private let maxContext: Int
    public private(set) var kvCapacity: Int
    private var kvCapacities: [Int]
    public private(set) var position: Int = 0
    private var kvWrittenThrough: Int = 0
    public var useDFlash: Bool = true
    public private(set) var lastSpeculationStats: SpeculationStats? = nil

    private let useQ8GlobalKV: Bool
    private var kCache: [[Float]]
    private var vCache: [[Float]]
    // Per-32 symmetric Q8_0 global KV cache (128 int8 + 4 fp32 scales = 144 B/head vs 512 B/head FP32).
    // Cuts 1M CPU global KV from 28.0 GiB -> 7.5 GiB and matches GPU Q8_0 parity.
    private var kCacheQ: [[Int8]]
    private var kCacheS: [[Float]]
    private var vCacheQ: [[Int8]]
    private var vCacheS: [[Float]]

    // DFlash-2 drafter KV cache (sliding window per draft layer)
    private var dfKCache: [[Float]] = []
    private var dfVCache: [[Float]] = []
    private var dfKVLen: Int = 0
    private var dfKVCap: Int = 0
    private var dfKVWrittenThrough: Int = 0
    private var dfTapSlotForLayer: [Int]
    private var dfLastTaps: [Float] = []

    // Single-step scratch buffers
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
        let w = try MuseGlimmerWeights(path: path)
        self.weights = w
        let n = threads > 0 ? threads : max(1, Int(ant_cpu_big_cores()))
        self.pool = Pool(threads: n)
        self.threads = pool.threads
        let s = w.shape
        let ctx = min(max(1, context), s.maxPositions)
        self.maxContext = ctx
        let initCap = AntLLMKVDefaults.initialCapacity(for: ctx)
        self.kvCapacity = initCap

        let slideCap = min(ctx, s.slideWindow + 64)
        let caps = w.layers.map { $0.isGlobal ? initCap : slideCap }
        self.kvCapacities = caps
        let kvDim = s.kvHeads * s.headDim
        let useQ8 = (s.headDim == 128)
        self.useQ8GlobalKV = useQ8
        let kvS = max(1, kvDim / 32)
        self.kCache = w.layers.enumerated().map { (i, ly) in
            (ly.isGlobal && useQ8) ? [] : [Float](repeating: 0, count: caps[i] * kvDim)
        }
        self.vCache = w.layers.enumerated().map { (i, ly) in
            (ly.isGlobal && useQ8) ? [] : [Float](repeating: 0, count: caps[i] * kvDim)
        }
        self.kCacheQ = w.layers.enumerated().map { (i, ly) in
            (ly.isGlobal && useQ8) ? [Int8](repeating: 0, count: caps[i] * kvDim) : []
        }
        self.kCacheS = w.layers.enumerated().map { (i, ly) in
            (ly.isGlobal && useQ8) ? [Float](repeating: 0, count: caps[i] * kvS) : []
        }
        self.vCacheQ = w.layers.enumerated().map { (i, ly) in
            (ly.isGlobal && useQ8) ? [Int8](repeating: 0, count: caps[i] * kvDim) : []
        }
        self.vCacheS = w.layers.enumerated().map { (i, ly) in
            (ly.isGlobal && useQ8) ? [Float](repeating: 0, count: caps[i] * kvS) : []
        }

        var tapMap = [Int](repeating: -1, count: s.layers)
        if let df = w.dflash {
            for (slot, tId) in df.taps.enumerated() {
                if tId >= 0 && tId < s.layers {
                    tapMap[tId] = slot
                }
            }
            let dfCap = df.shape.window > 0 ? min(ctx, df.shape.window + 64) : initCap
            self.dfKVCap = dfCap
            let dfKVDim = df.shape.kvHeads * df.shape.headDim
            self.dfKCache = (0..<df.shape.layers).map { _ in [Float](repeating: 0, count: dfCap * dfKVDim) }
            self.dfVCache = (0..<df.shape.layers).map { _ in [Float](repeating: 0, count: dfCap * dfKVDim) }
            self.dfLastTaps = [Float](repeating: 0, count: df.shape.nTaps * s.width)
        }
        self.dfTapSlotForLayer = tapMap

        let W = s.width, H = s.heads, KV = s.kvHeads, HD = s.headDim, FF = s.ff
        let qDim = H * HD
        let maxCols = max(W, max(qDim, FF), (w.dflash?.shape.nTaps ?? 1) * W)
        self.hBuf = [Float](repeating: 0, count: W)
        self.hnBuf = [Float](repeating: 0, count: W)
        self.yBuf = [Float](repeating: 0, count: W)
        self.qkvBuf = [Float](repeating: 0, count: 2 * qDim + 2 * KV * HD)
        self.attBuf = [Float](repeating: 0, count: qDim)
        self.gateUpBuf = [Float](repeating: 0, count: 2 * FF)
        self.mlpBuf = [Float](repeating: 0, count: FF)
        self.scoresBuf = [Float](repeating: 0, count: H * (useQ8 ? slideCap : max(initCap, slideCap)))
        self.xqBuf = [Int8](repeating: 0, count: maxCols)
        self.xsBuf = [Float](repeating: 0, count: max(1, maxCols / 32))
    }

    private func ensureKVCapacity(_ needed: Int) throws {
        guard needed <= maxContext else {
            throw AntKernelsError.format("context limit \(maxContext) exceeded (needed \(needed))")
        }
        if needed <= kvCapacity {
            if let df = weights.dflash, df.shape.window == 0, needed > dfKVCap {
                growDFlashKVCapacity(needed)
            }
            return
        }
        let newCap = AntLLMKVDefaults.nextCapacity(current: kvCapacity, needed: needed, maxContext: maxContext)
        let s = weights.shape
        let kvDim = s.kvHeads * s.headDim
        let kvS = max(1, kvDim / 32)
        let validCount = position * kvDim
        let validS = position * kvS
        for i in 0..<s.layers where weights.layers[i].isGlobal {
            if useQ8GlobalKV {
                var newKQ = [Int8](repeating: 0, count: newCap * kvDim)
                var newKS = [Float](repeating: 0, count: newCap * kvS)
                var newVQ = [Int8](repeating: 0, count: newCap * kvDim)
                var newVS = [Float](repeating: 0, count: newCap * kvS)
                if validCount > 0 {
                    kCacheQ[i].withUnsafeBufferPointer { src in
                        newKQ.withUnsafeMutableBufferPointer { dst in dst.baseAddress!.update(from: src.baseAddress!, count: validCount) }
                    }
                    kCacheS[i].withUnsafeBufferPointer { src in
                        newKS.withUnsafeMutableBufferPointer { dst in dst.baseAddress!.update(from: src.baseAddress!, count: validS) }
                    }
                    vCacheQ[i].withUnsafeBufferPointer { src in
                        newVQ.withUnsafeMutableBufferPointer { dst in dst.baseAddress!.update(from: src.baseAddress!, count: validCount) }
                    }
                    vCacheS[i].withUnsafeBufferPointer { src in
                        newVS.withUnsafeMutableBufferPointer { dst in dst.baseAddress!.update(from: src.baseAddress!, count: validS) }
                    }
                }
                kCacheQ[i] = newKQ; kCacheS[i] = newKS
                vCacheQ[i] = newVQ; vCacheS[i] = newVS
            } else {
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
            kvCapacities[i] = newCap
        }
        if !useQ8GlobalKV {
            let maxSpan = max(newCap, s.slideWindow + 64)
            if scoresBuf.count < s.heads * maxSpan {
                scoresBuf = [Float](repeating: 0, count: s.heads * maxSpan)
            }
        }
        kvCapacity = newCap
        if let df = weights.dflash, df.shape.window == 0, needed > dfKVCap {
            growDFlashKVCapacity(needed)
        }
    }

    private func growDFlashKVCapacity(_ needed: Int) {
        guard let df = weights.dflash, df.shape.window == 0 else { return }
        let newCap = AntLLMKVDefaults.nextCapacity(current: dfKVCap, needed: needed, maxContext: maxContext)
        let dfKVDim = df.shape.kvHeads * df.shape.headDim
        let validCount = dfKVLen * dfKVDim
        for l in 0..<df.shape.layers {
            var newK = [Float](repeating: 0, count: newCap * dfKVDim)
            var newV = [Float](repeating: 0, count: newCap * dfKVDim)
            if validCount > 0 {
                dfKCache[l].withUnsafeBufferPointer { src in
                    newK.withUnsafeMutableBufferPointer { dst in dst.baseAddress!.update(from: src.baseAddress!, count: validCount) }
                }
                dfVCache[l].withUnsafeBufferPointer { src in
                    newV.withUnsafeMutableBufferPointer { dst in dst.baseAddress!.update(from: src.baseAddress!, count: validCount) }
                }
            }
            dfKCache[l] = newK
            dfVCache[l] = newV
        }
        dfKVCap = newCap
    }

    public func reset() {
        position = 0
        kvWrittenThrough = 0
        dfKVLen = 0
        dfKVWrittenThrough = 0
        lastSpeculationStats = nil
        if kvCapacity > AntLLMKVDefaults.resetShrinkThreshold {
            let initCap = AntLLMKVDefaults.initialCapacity(for: maxContext)
            let s = weights.shape
            let kvDim = s.kvHeads * s.headDim
            let kvS = max(1, kvDim / 32)
            for i in 0..<s.layers where weights.layers[i].isGlobal {
                if useQ8GlobalKV {
                    kCacheQ[i] = [Int8](repeating: 0, count: initCap * kvDim)
                    kCacheS[i] = [Float](repeating: 0, count: initCap * kvS)
                    vCacheQ[i] = [Int8](repeating: 0, count: initCap * kvDim)
                    vCacheS[i] = [Float](repeating: 0, count: initCap * kvS)
                } else {
                    kCache[i] = [Float](repeating: 0, count: initCap * kvDim)
                    vCache[i] = [Float](repeating: 0, count: initCap * kvDim)
                }
                kvCapacities[i] = initCap
            }
            if !useQ8GlobalKV {
                let slideCap = min(maxContext, s.slideWindow + 64)
                scoresBuf = [Float](repeating: 0, count: s.heads * max(initCap, slideCap))
            }
            kvCapacity = initCap
        }
        if let df = weights.dflash, df.shape.window == 0, dfKVCap > AntLLMKVDefaults.resetShrinkThreshold {
            let initCap = AntLLMKVDefaults.initialCapacity(for: maxContext)
            let dfKVDim = df.shape.kvHeads * df.shape.headDim
            dfKCache = (0..<df.shape.layers).map { _ in [Float](repeating: 0, count: initCap * dfKVDim) }
            dfVCache = (0..<df.shape.layers).map { _ in [Float](repeating: 0, count: initCap * dfKVDim) }
            dfKVCap = initCap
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
        let s = weights.shape
        let highWater = max(position, kvWrittenThrough)
        try AntLLMKVDefaults.validateSlidingWindowRewind(
            currentPosition: highWater, newPosition: newPosition,
            slideWindow: s.slideWindow, ringCapacity: min(maxContext, s.slideWindow + 64)
        )
        if let df = weights.dflash, df.shape.window > 0, dfKVLen > newPosition {
            let dfHighWater = max(dfKVLen, dfKVWrittenThrough)
            try AntLLMKVDefaults.validateSlidingWindowRewind(
                currentPosition: dfHighWater, newPosition: newPosition,
                slideWindow: df.shape.window, ringCapacity: dfKVCap
            )
        }
        position = newPosition
        if dfKVLen > newPosition { dfKVLen = newPosition }
    }

    // MARK: - Primitives

    private static func rmsNormWeightless(_ src: UnsafePointer<Float>, _ dst: UnsafeMutablePointer<Float>, _ n: Int, _ eps: Float) {
        var ss: Float = 0
        for i in 0..<n { let v = src[i]; ss += v * v }
        let inv = 1.0 / sqrtf(ss / Float(n) + eps)
        for i in 0..<n { dst[i] = src[i] * inv }
    }

    private static func rmsNorm(_ src: UnsafePointer<Float>, _ w: UnsafePointer<Float>, _ dst: UnsafeMutablePointer<Float>, _ n: Int, _ eps: Float) {
        var ss: Float = 0
        for i in 0..<n { let v = src[i]; ss += v * v }
        let inv = 1.0 / sqrtf(ss / Float(n) + eps)
        for i in 0..<n { dst[i] = src[i] * inv * w[i] }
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

    private func matvec(_ mat: AntLLMMatrix, _ x: [Float], into y: inout [Float]) {
        x.withUnsafeBufferPointer { xp in
            y.withUnsafeMutableBufferPointer { yp in
                xqBuf.withUnsafeMutableBufferPointer { xqp in
                    xsBuf.withUnsafeMutableBufferPointer { xsp in
                        matmul(mat, xp.baseAddress!, n: 1, into: yp.baseAddress!, ldy: mat.rows,
                               xq: xqp.baseAddress!, xs: xsp.baseAddress!)
                    }
                }
            }
        }
    }

    private func embedRaw(_ tokenId: Int, into dst: UnsafeMutablePointer<Float>) {
        var em = weights.embed.cMat()
        ant_llm_dequant_row(&em, Int32(tokenId), dst)
    }

    private func applyLogitTransform(_ logits: UnsafeMutablePointer<Float>, count: Int) {
        let mult = weights.outputMultiplier
        let cap = weights.softcap
        if cap > 0 {
            let invCap = mult / cap
            for i in 0..<count {
                logits[i] = cap * tanhf(logits[i] * invCap)
            }
        } else if mult != 1.0 {
            for i in 0..<count { logits[i] *= mult }
        }
    }

    // MARK: - Single-token Forward

    private func stepBody(_ tokenId: Int, pos: Int, captureTaps: Bool) {
        let s = weights.shape
        let W = s.width, H = s.heads, KV = s.kvHeads, HD = s.headDim, FF = s.ff
        let qDim = H * HD, kvDim = KV * HD
        let attnScale = weights.qkScaleFactor / sqrtf(Float(HD))

        hBuf.withUnsafeMutableBufferPointer { hp in
            embedRaw(tokenId, into: hp.baseAddress!)
            Self.rmsNormWeightless(hp.baseAddress!, hp.baseAddress!, W, weights.rmsEps)
        }

        let tapsDirect = weights.dflash?.shape.tapsDirect ?? false
        for i in 0..<s.layers {
            if captureTaps && tapsDirect {
                let slot = dfTapSlotForLayer[i]
                if slot >= 0 {
                    dfLastTaps.withUnsafeMutableBufferPointer { tp in
                        hBuf.withUnsafeBufferPointer { hp in
                            (tp.baseAddress! + slot * W).update(from: hp.baseAddress!, count: W)
                        }
                    }
                }
            }

            let ly = weights.layers[i]
            let kvCap = kvCapacities[i]
            let kvSlot = pos % kvCap

            hBuf.withUnsafeBufferPointer { hp in
                hnBuf.withUnsafeMutableBufferPointer { hnp in
                    Self.rmsNorm(hp.baseAddress!, ly.inNorm, hnp.baseAddress!, W, weights.rmsEps)
                }
            }
            matvec(ly.qkv, hnBuf, into: &qkvBuf)

            qkvBuf.withUnsafeMutableBufferPointer { qp in
                let qPtr = qp.baseAddress!
                let kPtr = qPtr + qDim
                let vPtr = kPtr + kvDim
                let gPtr = vPtr + kvDim

                // Weightless QK RMSNorm per head
                for h in 0..<H {
                    Self.rmsNormWeightless(qPtr + h * HD, qPtr + h * HD, HD, weights.rmsEps)
                }
                for kvh in 0..<KV {
                    Self.rmsNormWeightless(kPtr + kvh * HD, kPtr + kvh * HD, HD, weights.rmsEps)
                }

                // RoPE only on sliding-window layers; global layers are NoPE.
                if !ly.isGlobal {
                    for h in 0..<H {
                        ant_llm_rope_apply(qPtr + h * HD, Int32(HD), Int32(s.ropeDims), weights.invFreq, Int32(pos))
                    }
                    for kvh in 0..<KV {
                        ant_llm_rope_apply(kPtr + kvh * HD, Int32(HD), Int32(s.ropeDims), weights.invFreq, Int32(pos))
                    }
                }

                if ly.isGlobal && useQ8GlobalKV {
                    let blocksPerHead = HD / 32
                    let kvS = KV * blocksPerHead
                    let slotQOff = kvSlot * kvDim
                    let slotSOff = kvSlot * kvS
                    for kvh in 0..<KV {
                        let off = kvh * HD
                        for b in 0..<blocksPerHead {
                            let b0 = b * 32
                            var kMax: Float = 0, vMax: Float = 0
                            for j in 0..<32 {
                                let ak = abs(kPtr[off + b0 + j]); if ak > kMax { kMax = ak }
                                let av = abs(vPtr[off + b0 + j]); if av > vMax { vMax = av }
                            }
                            let kSc = kMax * (1.0 / 127.0)
                            let vSc = vMax * (1.0 / 127.0)
                            let kInv: Float = kSc > 0 ? (127.0 / kMax) : 0
                            let vInv: Float = vSc > 0 ? (127.0 / vMax) : 0
                            kCacheS[i][slotSOff + kvh * blocksPerHead + b] = kSc
                            vCacheS[i][slotSOff + kvh * blocksPerHead + b] = vSc
                            let qBase = slotQOff + off + b0
                            for j in 0..<32 {
                                let kv = kPtr[off + b0 + j] * kInv
                                let vv = vPtr[off + b0 + j] * vInv
                                kCacheQ[i][qBase + j] = kv.isFinite ? Int8(max(-127, min(127, Int(rintf(kv))))) : 0
                                vCacheQ[i][qBase + j] = vv.isFinite ? Int8(max(-127, min(127, Int(rintf(vv))))) : 0
                            }
                        }
                    }
                    let span = pos + 1
                    let gqa = H / KV
                    kCacheQ[i].withUnsafeBufferPointer { kqp in
                        kCacheS[i].withUnsafeBufferPointer { ksp in
                            vCacheQ[i].withUnsafeBufferPointer { vqp in
                                vCacheS[i].withUnsafeBufferPointer { vsp in
                                    attBuf.withUnsafeMutableBufferPointer { op in
                                        let kqPtr = kqp.baseAddress!, ksPtr = ksp.baseAddress!
                                        let vqPtr = vqp.baseAddress!, vsPtr = vsp.baseAddress!
                                        let oPtr = op.baseAddress!
                                        let doHeads: (Int, Int) -> Void = { ha, hb in
                                            for h in ha..<hb {
                                                let kvh = h / gqa
                                                let qOff = h * HD
                                                var mx: Float = -Float.infinity
                                                var l: Float = 0
                                                for d in 0..<HD { oPtr[qOff + d] = 0 }
                                                for p in 0..<span {
                                                    let pSlot = p % kvCap
                                                    let kOff = pSlot * kvDim + kvh * HD
                                                    let sOff = pSlot * kvS + kvh * blocksPerHead
                                                    var dot: Float = 0
                                                    for b in 0..<blocksPerHead {
                                                        let bOff = b * 32
                                                        var bDot: Float = 0
                                                        for j in 0..<32 {
                                                            bDot = fmaf(qPtr[qOff + bOff + j], Float(kqPtr[kOff + bOff + j]), bDot)
                                                        }
                                                        dot = fmaf(bDot, ksPtr[sOff + b], dot)
                                                    }
                                                    let sc = dot * attnScale
                                                    let mNew = sc > mx ? sc : mx
                                                    let corr = mx.isFinite ? expf(mx - mNew) : 0
                                                    let e = expf(sc - mNew)
                                                    l = l * corr + e
                                                    mx = mNew
                                                    for b in 0..<blocksPerHead {
                                                        let bOff = b * 32
                                                        let wt = e * vsPtr[sOff + b]
                                                        for j in 0..<32 {
                                                            oPtr[qOff + bOff + j] = fmaf(wt, Float(vqPtr[kOff + bOff + j]), oPtr[qOff + bOff + j] * corr)
                                                        }
                                                    }
                                                }
                                                let invL = l > 0 ? (1.0 / l) : 0
                                                for d in 0..<HD {
                                                    oPtr[qOff + d] *= invL / (1.0 + expf(-gPtr[qOff + d]))
                                                }
                                            }
                                        }
                                        if threads > 1 && span >= 16 {
                                            pool.parallelFor(H, doHeads)
                                        } else {
                                            doHeads(0, H)
                                        }
                                    }
                                }
                            }
                        }
                    }
                } else {
                    kCache[i].withUnsafeMutableBufferPointer { kcp in
                        vCache[i].withUnsafeMutableBufferPointer { vcp in
                            (kcp.baseAddress! + kvSlot * kvDim).update(from: kPtr, count: kvDim)
                            (vcp.baseAddress! + kvSlot * kvDim).update(from: vPtr, count: kvDim)
                            let first = (!ly.isGlobal && pos >= s.slideWindow) ? (pos - s.slideWindow + 1) : 0
                            let span = pos - first + 1
                            attBuf.withUnsafeMutableBufferPointer { op in
                                scoresBuf.withUnsafeMutableBufferPointer { sp in
                                    ant_llm_attn_decode_range(
                                        qPtr, kcp.baseAddress!, vcp.baseAddress!, nil,
                                        op.baseAddress!, sp.baseAddress!,
                                        Int32(H), Int32(KV), Int32(HD), Int32(first), Int32(span), Int32(kvCap),
                                        attnScale, 0, Int32(H)
                                    )
                                    for j in 0..<qDim {
                                        op[j] *= 1.0 / (1.0 + expf(-gPtr[j]))
                                    }
                                }
                            }
                        }
                    }
                }
            }

            matvec(ly.o, attBuf, into: &yBuf)
            yBuf.withUnsafeMutableBufferPointer { yp in
                hBuf.withUnsafeMutableBufferPointer { hp in
                    Self.rmsNorm(yp.baseAddress!, ly.postAttNorm, yp.baseAddress!, W, weights.postNormEps)
                    for j in 0..<W { hp[j] += yp[j] }
                }
            }

            hBuf.withUnsafeBufferPointer { hp in
                hnBuf.withUnsafeMutableBufferPointer { hnp in
                    Self.rmsNorm(hp.baseAddress!, ly.preFFNorm, hnp.baseAddress!, W, weights.rmsEps)
                }
            }
            matvec(ly.gateUp, hnBuf, into: &gateUpBuf)
            gateUpBuf.withUnsafeBufferPointer { gup in
                mlpBuf.withUnsafeMutableBufferPointer { mp in
                    let up = gup.baseAddress! + FF
                    for j in 0..<FF {
                        let gv = gup[j]
                        mp[j] = (gv / (1.0 + expf(-gv))) * up[j]
                    }
                }
            }
            matvec(ly.down, mlpBuf, into: &yBuf)
            yBuf.withUnsafeMutableBufferPointer { yp in
                hBuf.withUnsafeMutableBufferPointer { hp in
                    Self.rmsNorm(yp.baseAddress!, ly.postFFNorm, yp.baseAddress!, W, weights.postNormEps)
                    for j in 0..<W { hp[j] += yp[j] }
                }
            }
            if captureTaps && !tapsDirect {
                let slot = dfTapSlotForLayer[i]
                if slot >= 0 {
                    dfLastTaps.withUnsafeMutableBufferPointer { tp in
                        hBuf.withUnsafeBufferPointer { hp in
                            (tp.baseAddress! + slot * W).update(from: hp.baseAddress!, count: W)
                        }
                    }
                }
            }
        }
    }

    private func forwardChecked(_ tokenId: Int) throws -> [Float] {
        let s = weights.shape
        guard tokenId >= 0 && tokenId < s.vocab else {
            throw AntKernelsError.format("token id \(tokenId) out of range 0..<\(s.vocab)")
        }
        try ensureKVCapacity(position + 1)
        let pos = position
        let wantTaps = weights.dflash != nil && useDFlash && dfKVLen == pos
        stepBody(tokenId, pos: pos, captureTaps: wantTaps)
        position = pos + 1
        if position > kvWrittenThrough { kvWrittenThrough = position }

        if wantTaps {
            commitDFlashContext(taps: dfLastTaps, pos: pos)
        }

        hBuf.withUnsafeBufferPointer { hp in
            hnBuf.withUnsafeMutableBufferPointer { hnp in
                Self.rmsNorm(hp.baseAddress!, weights.finalNorm, hnp.baseAddress!, s.width, weights.rmsEps)
            }
        }
        var logits = [Float](repeating: 0, count: s.vocab)
        matvec(weights.head, hnBuf, into: &logits)
        logits.withUnsafeMutableBufferPointer { lp in
            applyLogitTransform(lp.baseAddress!, count: s.vocab)
        }
        return logits
    }

    public func forward(_ tokenId: Int) -> [Float] {
        (try? forwardChecked(tokenId)) ?? [Float](repeating: 0, count: weights.shape.vocab)
    }

    private func prefillChecked(_ tokens: [Int]) throws -> [Float] {
        let s = weights.shape
        guard !tokens.isEmpty else { throw AntKernelsError.format("an empty prompt") }
        for tok in tokens {
            guard tok >= 0 && tok < s.vocab else {
                throw AntKernelsError.format("prompt token id \(tok) out of range 0..<\(s.vocab)")
            }
        }
        try ensureKVCapacity(position + tokens.count)
        let wantTaps = weights.dflash != nil && useDFlash && dfKVLen == position
        for i in 0..<(tokens.count - 1) {
            let pos = position
            stepBody(tokens[i], pos: pos, captureTaps: wantTaps)
            position = pos + 1
            if position > kvWrittenThrough { kvWrittenThrough = position }
            if wantTaps { commitDFlashContext(taps: dfLastTaps, pos: pos) }
        }
        return try forwardChecked(tokens[tokens.count - 1])
    }

    public func prefill(_ tokens: [Int]) -> [Float] {
        (try? prefillChecked(tokens)) ?? [Float](repeating: 0, count: weights.shape.vocab)
    }

    // MARK: - DFlash-2 CPU Drafter

    private static func ropeAngle(_ pos: Int, _ hd: Int, _ theta: Float, _ vec: UnsafeMutablePointer<Float>, _ heads: Int) {
        let half = hd / 2
        let dTheta = Double(theta)
        let dPos = Double(pos)
        for h in 0..<heads {
            let p = vec + h * hd
            for j in 0..<half {
                let inv = 1.0 / pow(dTheta, Double(2 * j) / Double(hd))
                let ang = dPos * inv
                let c = Float(cos(ang)), s = Float(sin(ang))
                let a = p[j], b = p[j + half]
                p[j] = a * c - b * s
                p[j + half] = a * s + b * c
            }
        }
    }

    private func commitDFlashContext(taps: [Float], pos: Int) {
        guard let df = weights.dflash else { return }
        let ds = df.shape
        let H = ds.hidden, KV = ds.kvHeads, HD = ds.headDim, kvDim = KV * HD
        var cBuf = [Float](repeating: 0, count: H)
        matvec(df.fc, taps, into: &cBuf)
        cBuf.withUnsafeMutableBufferPointer { cp in
            Self.rmsNorm(cp.baseAddress!, df.hiddenNorm, cp.baseAddress!, H, df.eps)
        }
        let slot = pos % dfKVCap
        var kTmp = [Float](repeating: 0, count: kvDim)
        var vTmp = [Float](repeating: 0, count: kvDim)
        for l in 0..<ds.layers {
            let ly = df.layers[l]
            matvec(ly.k, cBuf, into: &kTmp)
            matvec(ly.v, cBuf, into: &vTmp)
            kTmp.withUnsafeMutableBufferPointer { kp in
                for kvh in 0..<KV {
                    Self.rmsNorm(kp.baseAddress! + kvh * HD, ly.kNorm, kp.baseAddress! + kvh * HD, HD, df.eps)
                }
                Self.ropeAngle(pos, HD, df.ropeTheta, kp.baseAddress!, KV)
                dfKCache[l].withUnsafeMutableBufferPointer { kcp in
                    (kcp.baseAddress! + slot * kvDim).update(from: kp.baseAddress!, count: kvDim)
                }
            }
            vTmp.withUnsafeBufferPointer { vp in
                dfVCache[l].withUnsafeMutableBufferPointer { vcp in
                    (vcp.baseAddress! + slot * kvDim).update(from: vp.baseAddress!, count: kvDim)
                }
            }
        }
        dfKVLen = pos + 1
        if dfKVLen > dfKVWrittenThrough { dfKVWrittenThrough = dfKVLen }
    }

    private func dflashGroupedConv(
        x: [Float], T: Int, H: Int, taps: Int, group: Int,
        base: UnsafePointer<Float>, side: Int, delta: [Float]
    ) -> [Float] {
        let numGroups = H / group
        let baseOff = side * taps * H
        let deltaStride = 2 * taps * numGroups
        let sideOff = side * taps * numGroups
        var out = [Float](repeating: 0, count: T * H)
        for t in 0..<T {
            for c in 0..<H {
                let g = c / group
                var acc: Float = 0
                for k in 0..<taps where t >= k {
                    let coef = base[baseOff + k * H + c] + delta[t * deltaStride + sideOff + k * numGroups + g]
                    acc += coef * x[(t - k) * H + c]
                }
                out[t * H + c] = acc
            }
        }
        return out
    }

    internal func draftBlock(anchor: Int, startPos: Int, blockSize: Int) -> [Int] {
        guard let df = weights.dflash else { return [] }
        let ds = df.shape
        let T = blockSize
        let H = ds.hidden, NH = ds.heads, KV = ds.kvHeads, HD = ds.headDim, FF = ds.ff
        let qDim = NH * HD, kvDim = KV * HD, gqa = NH / KV
        let scale = 1.0 / sqrtf(Float(HD))

        // Build input embeddings for [anchor, mask, mask, ...] using RAW (un-normed) target embed_tokens.
        var X = [Float](repeating: 0, count: T * H)
        X.withUnsafeMutableBufferPointer { xp in
            embedRaw(anchor, into: xp.baseAddress!)
            if T > 1 {
                embedRaw(ds.maskToken, into: xp.baseAddress! + H)
                for t in 2..<T {
                    (xp.baseAddress! + t * H).update(from: xp.baseAddress! + H, count: H)
                }
            }
            if ds.inputNorm {
                for t in 0..<T {
                    Self.rmsNormWeightless(xp.baseAddress! + t * H, xp.baseAddress! + t * H, H, weights.rmsEps)
                }
            }
            if df.embedScale != 1.0 {
                for j in 0..<(T * H) { xp[j] *= df.embedScale }
            }
        }

        // Gather active context positions in chronological order within window.
        let ctxStart = (ds.window > 0 && dfKVLen > ds.window) ? (dfKVLen - ds.window) : 0
        let ctxLen = max(0, dfKVLen - ctxStart)
        let totalK = ctxLen + T
        var xq = [Int8](repeating: 0, count: T * max(H, max(qDim, FF)))
        var xs = [Float](repeating: 0, count: T * max(1, max(H, max(qDim, FF)) / 32))

        func batchMat(_ mat: AntLLMMatrix, _ inp: [Float], rowsN: Int) -> [Float] {
            var out = [Float](repeating: 0, count: rowsN * mat.rows)
            inp.withUnsafeBufferPointer { ip in
                out.withUnsafeMutableBufferPointer { op in
                    xq.withUnsafeMutableBufferPointer { xqp in
                        xs.withUnsafeMutableBufferPointer { xsp in
                            matmul(mat, ip.baseAddress!, n: rowsN, into: op.baseAddress!, ldy: mat.rows,
                                   xq: xqp.baseAddress!, xs: xsp.baseAddress!)
                        }
                    }
                }
            }
            return out
        }

        for l in 0..<ds.layers {
            let ly = df.layers[l]
            let isCausal = ds.isCausal(l)
            let isSliding = ds.isSliding(l) && ds.window > 0

            var hNorm = [Float](repeating: 0, count: T * H)
            X.withUnsafeBufferPointer { xp in
                hNorm.withUnsafeMutableBufferPointer { hp in
                    for t in 0..<T {
                        Self.rmsNorm(xp.baseAddress! + t * H, ly.inNorm, hp.baseAddress! + t * H, H, df.eps)
                    }
                }
            }

            var aDelta: [Float] = []
            if ds.isDFlash2, let aProj = ly.aconvProj, let aBase = ly.aconvBase {
                aDelta = batchMat(aProj, hNorm, rowsN: T)
                hNorm = dflashGroupedConv(x: hNorm, T: T, H: H, taps: ds.convKernel, group: ds.convGroup,
                                          base: aBase, side: 0, delta: aDelta)
            }

            var qB = batchMat(ly.q, hNorm, rowsN: T)
            var kB = batchMat(ly.k, hNorm, rowsN: T)
            let vB = batchMat(ly.v, hNorm, rowsN: T)

            qB.withUnsafeMutableBufferPointer { qp in
                kB.withUnsafeMutableBufferPointer { kp in
                    for t in 0..<T {
                        for h in 0..<NH {
                            Self.rmsNorm(qp.baseAddress! + t * qDim + h * HD, ly.qNorm,
                                         qp.baseAddress! + t * qDim + h * HD, HD, df.eps)
                        }
                        for kvh in 0..<KV {
                            Self.rmsNorm(kp.baseAddress! + t * kvDim + kvh * HD, ly.kNorm,
                                         kp.baseAddress! + t * kvDim + kvh * HD, HD, df.eps)
                        }
                        Self.ropeAngle(startPos + t, HD, df.ropeTheta, qp.baseAddress! + t * qDim, NH)
                        Self.ropeAngle(startPos + t, HD, df.ropeTheta, kp.baseAddress! + t * kvDim, KV)
                    }
                }
            }

            // Concatenate [ctxKV, blockKV]
            var allK = [Float](repeating: 0, count: totalK * kvDim)
            var allV = [Float](repeating: 0, count: totalK * kvDim)
            var allPos = [Int](repeating: 0, count: totalK)
            allK.withUnsafeMutableBufferPointer { akp in
                allV.withUnsafeMutableBufferPointer { avp in
                    dfKCache[l].withUnsafeBufferPointer { kcp in
                        dfVCache[l].withUnsafeBufferPointer { vcp in
                            for ci in 0..<ctxLen {
                                let p = ctxStart + ci
                                let slot = p % dfKVCap
                                (akp.baseAddress! + ci * kvDim).update(from: kcp.baseAddress! + slot * kvDim, count: kvDim)
                                (avp.baseAddress! + ci * kvDim).update(from: vcp.baseAddress! + slot * kvDim, count: kvDim)
                                allPos[ci] = p
                            }
                        }
                    }
                    kB.withUnsafeBufferPointer { kp in
                        (akp.baseAddress! + ctxLen * kvDim).update(from: kp.baseAddress!, count: T * kvDim)
                    }
                    vB.withUnsafeBufferPointer { vp in
                        (avp.baseAddress! + ctxLen * kvDim).update(from: vp.baseAddress!, count: T * kvDim)
                    }
                    for t in 0..<T { allPos[ctxLen + t] = startPos + t }
                }
            }

            var attOut = [Float](repeating: 0, count: T * qDim)
            var sc = [Float](repeating: 0, count: totalK)
            for t in 0..<T {
                let qpPos = startPos + t
                for h in 0..<NH {
                    let kvh = h / gqa
                    let qOff = t * qDim + h * HD
                    var mx = -Float.infinity
                    for ki in 0..<totalK {
                        let kpPos = allPos[ki]
                        let vis = (!isCausal || kpPos <= qpPos)
                            && (!isSliding || ((qpPos - kpPos) < ds.window && (isCausal || (kpPos - qpPos) < ds.window)))
                        if !vis { sc[ki] = -Float.infinity; continue }
                        let kOff = ki * kvDim + kvh * HD
                        var dot: Float = 0
                        for d in 0..<HD { dot += qB[qOff + d] * allK[kOff + d] }
                        let v = dot * scale
                        sc[ki] = v
                        if v > mx { mx = v }
                    }
                    var sum: Float = 0
                    for ki in 0..<totalK {
                        if sc[ki].isFinite { let e = expf(sc[ki] - mx); sc[ki] = e; sum += e } else { sc[ki] = 0 }
                    }
                    let invS: Float = sum > 0 ? (1.0 / sum) : 0
                    let oOff = t * qDim + h * HD
                    for ki in 0..<totalK where sc[ki] > 0 {
                        let wv = sc[ki] * invS
                        let vOff = ki * kvDim + kvh * HD
                        for d in 0..<HD { attOut[oOff + d] += wv * allV[vOff + d] }
                    }
                }
            }

            var oOut = batchMat(ly.o, attOut, rowsN: T)
            if ds.isDFlash2, let aBase = ly.aconvBase {
                oOut = dflashGroupedConv(x: oOut, T: T, H: H, taps: ds.convKernel, group: ds.convGroup,
                                         base: aBase, side: 1, delta: aDelta)
            }
            for j in 0..<(T * H) { X[j] += oOut[j] }

            X.withUnsafeBufferPointer { xp in
                hNorm.withUnsafeMutableBufferPointer { hp in
                    for t in 0..<T {
                        Self.rmsNorm(xp.baseAddress! + t * H, ly.postNorm, hp.baseAddress! + t * H, H, df.eps)
                    }
                }
            }
            var mDelta: [Float] = []
            if ds.isDFlash2, let mProj = ly.mconvProj, let mBase = ly.mconvBase {
                mDelta = batchMat(mProj, hNorm, rowsN: T)
                hNorm = dflashGroupedConv(x: hNorm, T: T, H: H, taps: ds.convKernel, group: ds.convGroup,
                                          base: mBase, side: 0, delta: mDelta)
            }
            let gOut = batchMat(ly.gate, hNorm, rowsN: T)
            let uOut = batchMat(ly.up, hNorm, rowsN: T)
            var mAct = [Float](repeating: 0, count: T * FF)
            for j in 0..<(T * FF) {
                let gv = gOut[j]
                mAct[j] = (gv / (1.0 + expf(-gv))) * uOut[j]
            }
            var dOut = batchMat(ly.down, mAct, rowsN: T)
            if ds.isDFlash2, let mBase = ly.mconvBase {
                dOut = dflashGroupedConv(x: dOut, T: T, H: H, taps: ds.convKernel, group: ds.convGroup,
                                         base: mBase, side: 1, delta: mDelta)
            }
            for j in 0..<(T * H) { X[j] += dOut[j] }
        }

        // Final norm on slots 1..<T
        let M = T - 1
        var hdRows = [Float](repeating: 0, count: M * H)
        X.withUnsafeBufferPointer { xp in
            hdRows.withUnsafeMutableBufferPointer { hp in
                for t in 0..<M {
                    Self.rmsNorm(xp.baseAddress! + (t + 1) * H, df.norm, hp.baseAddress! + t * H, H, df.eps)
                }
            }
        }

        let V = ds.vocab
        let logitsAll = batchMat(weights.head, hdRows, rowsN: M)
        let K = ds.isDFlash2 ? ds.selTopK : 1
        var candIds = [[Int]](repeating: [Int](repeating: 0, count: K), count: M)
        var candVals = [[Float]](repeating: [Float](repeating: -Float.infinity, count: K), count: M)
        for j in 0..<M {
            let baseOff = j * weights.head.rows
            for v in 0..<V {
                var val = logitsAll[baseOff + v] * df.outputMultiplier
                if df.softcap > 0 && ds.softcapMode == 1 {
                    val = df.softcap * tanhf(val / df.softcap)
                }
                if val > candVals[j][K - 1] {
                    var pos = K - 1
                    while pos > 0 && val > candVals[j][pos - 1] {
                        candVals[j][pos] = candVals[j][pos - 1]
                        candIds[j][pos] = candIds[j][pos - 1]
                        pos -= 1
                    }
                    candVals[j][pos] = val
                    candIds[j][pos] = v
                }
            }
        }

        if !ds.isDFlash2 {
            return (0..<M).map { candIds[$0][0] }
        }
        guard let selProj = df.selProj, let predPtr = df.selPred, let succPtr = df.selSucc else {
            return (0..<M).map { candIds[$0][0] }
        }
        let R = ds.selRank
        let cbRows = df.codebookRows
        let P = batchMat(selProj, hdRows, rowsN: M)
        var out = [Int](repeating: 0, count: M)
        var prev = anchor
        var prod = [Float](repeating: 0, count: R)
        for j in 0..<M {
            let prevValid = prev >= 0 && prev < cbRows
            if prevValid {
                let predOff = prev * R
                let pOff = j * R
                for r in 0..<R { prod[r] = ant_half(predPtr[predOff + r]) * P[pOff + r] }
            }
            var bestK = 0
            var bestS = -Float.infinity
            for k in 0..<K {
                let cid = candIds[j][k]
                var dot: Float = 0
                if prevValid && cid >= 0 && cid < cbRows {
                    let succOff = cid * R
                    for r in 0..<R { dot += ant_half(succPtr[succOff + r]) * prod[r] }
                }
                var sc = candVals[j][k] + dot
                if df.softcap > 0 && ds.softcapMode == 2 {
                    sc = df.softcap * tanhf(sc / df.softcap)
                }
                if sc > bestS { bestS = sc; bestK = k }
            }
            prev = candIds[j][bestK]
            out[j] = prev
        }
        return out
    }

    private func argmax(_ logits: [Float]) -> Int {
        var best = 0
        var bestVal = -Float.infinity
        for i in 0..<logits.count where logits[i] > bestVal {
            bestVal = logits[i]; best = i
        }
        return best
    }

    public func generate(prompt: [Int], maxTokens: Int, eos: Int? = nil) -> [Int] {
        guard maxTokens > 0, !prompt.isEmpty else { return [] }
        let stop = eos ?? weights.shape.eos
        guard let firstLogits = try? prefillChecked(prompt) else { return [] }
        var logits = firstLogits
        var next = argmax(logits)
        var out: [Int] = []
        out.reserveCapacity(maxTokens)
        lastSpeculationStats = nil

        guard let df = weights.dflash, useDFlash, dfKVLen == position else {
            while out.count < maxTokens {
                out.append(next)
                if next == stop || out.count == maxTokens || position >= maxContext { break }
                guard let stepLogits = try? forwardChecked(next) else { break }
                logits = stepLogits
                next = argmax(logits)
            }
            return out
        }

        var stats = SpeculationStats()
        while out.count < maxTokens {
            out.append(next)
            if next == stop || out.count == maxTokens || position >= maxContext { break }
            let blockSize = min(df.shape.block, min(maxTokens - out.count + 1, maxContext - position))
            if blockSize <= 1 {
                guard let stepLogits = try? forwardChecked(next) else { break }
                logits = stepLogits
                next = argmax(logits)
                continue
            }
            let startPos = position
            let drafts = draftBlock(anchor: next, startPos: startPos, blockSize: blockSize)
            stats.rounds += 1
            stats.drafted += drafts.count

            // Verify sequentially on CPU (bit-identical to plain decode); accept longest matching prefix + bonus token.
            let verifyTokens = [next] + drafts
            var accepted = 0
            var bonus = 0
            var verifyTaps: [[Float]] = []
            verifyTaps.reserveCapacity(verifyTokens.count)
            guard (try? ensureKVCapacity(startPos + verifyTokens.count)) != nil else { break }

            var ranSteps = 0
            for j in 0..<verifyTokens.count {
                let p = startPos + j
                stepBody(verifyTokens[j], pos: p, captureTaps: true)
                ranSteps = j + 1
                verifyTaps.append(dfLastTaps)
                hBuf.withUnsafeBufferPointer { hp in
                    hnBuf.withUnsafeMutableBufferPointer { hnp in
                        Self.rmsNorm(hp.baseAddress!, weights.finalNorm, hnp.baseAddress!, weights.shape.width, weights.rmsEps)
                    }
                }
                matvec(weights.head, hnBuf, into: &logits)
                logits.withUnsafeMutableBufferPointer { lp in
                    applyLogitTransform(lp.baseAddress!, count: weights.shape.vocab)
                }
                let targetTok = argmax(logits)
                if j < drafts.count && targetTok == drafts[j] {
                    accepted += 1
                } else {
                    bonus = targetTok
                    break
                }
            }
            if startPos + ranSteps > kvWrittenThrough { kvWrittenThrough = startPos + ranSteps }

            var hitStop = false
            var emittedDrafts = 0
            var commitCount = accepted + 1
            for j in 0..<accepted {
                out.append(drafts[j])
                emittedDrafts = j + 1
                if drafts[j] == stop || out.count == maxTokens {
                    commitCount = j + 1
                    hitStop = true
                    break
                }
            }
            position = startPos + commitCount
            for j in 0..<commitCount {
                commitDFlashContext(taps: verifyTaps[j], pos: startPos + j)
            }
            stats.accepted += emittedDrafts
            if hitStop { break }
            next = bonus
        }
        lastSpeculationStats = stats
        return out
    }

    public func generate(prompt: [Int], maxTokens: Int, sampling: Sampling = .greedy, stop: Set<Int>? = nil,
                         resetCache: Bool = true, onToken: ((Int) -> Bool)? = nil) throws -> Generation {
        guard !prompt.isEmpty else { throw AntKernelsError.format("an empty prompt") }
        let basePos = resetCache ? 0 : position
        guard maxTokens >= 0, basePos + prompt.count + maxTokens <= maxContext else {
            throw AntKernelsError.format("\(basePos + prompt.count) prompt tokens + \(maxTokens) decode exceeds context \(maxContext)")
        }
        if resetCache { reset() }
        let stops = stop ?? [weights.shape.eos]
        var picker = Picker(sampling)
        var out: [Int] = []
        out.reserveCapacity(maxTokens)
        var stopped = false
        lastSpeculationStats = nil

        let t0 = ant_now()
        var logits = try prefillChecked(prompt)
        let t1 = ant_now()
        guard maxTokens > 0 else {
            return Generation(tokens: [], stopped: false, promptTokens: prompt.count,
                              prefillSeconds: t1 - t0, decodeSeconds: 0)
        }
        guard logits.withUnsafeBufferPointer({ Picker.allFinite($0) }) else {
            throw NonFiniteLogits(step: 0)
        }
        var next = (sampling == .greedy) ? argmax(logits) : logits.withUnsafeBufferPointer { picker.pick($0) }

        if let df = weights.dflash, useDFlash, sampling == .greedy, dfKVLen == position {
            var stats = SpeculationStats()
            while out.count < maxTokens {
                if stops.contains(next) { stopped = true; break }
                out.append(next)
                if let cb = onToken, !cb(next) { break }
                if out.count == maxTokens { break }
                let rem = min(maxTokens - out.count, maxContext - position)
                let blockSize = min(df.shape.block, rem + 1)
                if blockSize <= 1 {
                    logits = try forwardChecked(next)
                    guard logits.withUnsafeBufferPointer({ Picker.allFinite($0) }) else {
                        throw NonFiniteLogits(step: out.count)
                    }
                    next = argmax(logits)
                    continue
                }
                let startPos = position
                let drafts = draftBlock(anchor: next, startPos: startPos, blockSize: blockSize)
                stats.rounds += 1
                stats.drafted += drafts.count

                let verifyTokens = [next] + drafts
                var accepted = 0
                var bonus = 0
                var verifyTaps: [[Float]] = []
                verifyTaps.reserveCapacity(verifyTokens.count)
                try ensureKVCapacity(startPos + verifyTokens.count)

                for j in 0..<verifyTokens.count {
                    let p = startPos + j
                    stepBody(verifyTokens[j], pos: p, captureTaps: true)
                    if p + 1 > kvWrittenThrough { kvWrittenThrough = p + 1 }
                    verifyTaps.append(dfLastTaps)
                    hBuf.withUnsafeBufferPointer { hp in
                        hnBuf.withUnsafeMutableBufferPointer { hnp in
                            Self.rmsNorm(hp.baseAddress!, weights.finalNorm, hnp.baseAddress!, weights.shape.width, weights.rmsEps)
                        }
                    }
                    matvec(weights.head, hnBuf, into: &logits)
                    logits.withUnsafeMutableBufferPointer { lp in
                        applyLogitTransform(lp.baseAddress!, count: weights.shape.vocab)
                    }
                    guard logits.withUnsafeBufferPointer({ Picker.allFinite($0) }) else {
                        throw NonFiniteLogits(step: out.count + accepted)
                    }
                    let targetTok = argmax(logits)
                    if j < drafts.count && targetTok == drafts[j] {
                        accepted += 1
                    } else {
                        bonus = targetTok
                        break
                    }
                }

                var hitStop = false
                var emittedDrafts = 0
                var commitCount = accepted + 1
                for j in 0..<accepted {
                    let tok = drafts[j]
                    if stops.contains(tok) {
                        stopped = true
                        hitStop = true
                        commitCount = j + 1
                        break
                    }
                    out.append(tok)
                    emittedDrafts = j + 1
                    if let cb = onToken, !cb(tok) {
                        hitStop = true
                        commitCount = j + 1
                        break
                    }
                    if out.count == maxTokens {
                        hitStop = true
                        commitCount = j + 1
                        break
                    }
                }
                position = startPos + commitCount
                for j in 0..<commitCount {
                    commitDFlashContext(taps: verifyTaps[j], pos: startPos + j)
                }
                stats.accepted += emittedDrafts
                if hitStop { break }
                next = bonus
            }
            lastSpeculationStats = stats
        } else {
            while out.count < maxTokens {
                if stops.contains(next) { stopped = true; break }
                out.append(next)
                if let cb = onToken, !cb(next) { break }
                if out.count == maxTokens { break }
                logits = try forwardChecked(next)
                guard logits.withUnsafeBufferPointer({ Picker.allFinite($0) }) else {
                    throw NonFiniteLogits(step: out.count)
                }
                next = (sampling == .greedy) ? argmax(logits) : logits.withUnsafeBufferPointer { picker.pick($0) }
            }
        }
        let t2 = ant_now()
        return Generation(tokens: out, stopped: stopped, promptTokens: prompt.count,
                          prefillSeconds: t1 - t0, decodeSeconds: t2 - t1)
    }
}
