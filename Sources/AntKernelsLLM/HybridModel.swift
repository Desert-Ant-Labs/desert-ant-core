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

public final class HybridModel: @unchecked Sendable {
    public let weights: HybridWeights
    public let threads: Int
    private let full: HybridWeights.Full
    private let pool: Pool
    private let maxContext: Int
    public private(set) var kvCapacity: Int
    public private(set) var position: Int = 0
    private var prefixTracker = AntLLMPrefixEpochTracker()

    public struct PrefixSnapshot: Sendable {
        public let position: Int
        fileprivate let modelID: ObjectIdentifier
        fileprivate let epoch: UInt64
        fileprivate let createdSeq: UInt64
        fileprivate let mctx0: Int
        fileprivate let mctx1: Int
        fileprivate let pleState: [Float]
        fileprivate let convState: [[Float]]
        fileprivate let deltaState: [[Float]]
    }

    private var mctx0: Int
    private var mctx1: Int
    private var pleState: [Float]
    private var convState: [[Float]]
    private var deltaState: [[Float]]
    private var kCache: [[Float]]
    private var vCache: [[Float]]

    public init(path: String, context: Int = 2048, threads: Int = 0) throws {
        let w = try HybridWeights(path: path)
        guard let full = w.full else {
            throw AntKernelsError.format("\(path) is missing Hybrid layer weights")
        }
        self.weights = w
        self.full = full
        let n = threads > 0 ? threads : max(1, Int(ant_cpu_big_cores()))
        self.pool = Pool(threads: n)
        self.threads = pool.threads
        let ctx = min(max(1, context), w.shape.maxPositions)
        self.maxContext = ctx
        let initCap = AntLLMKVDefaults.initialCapacity(for: ctx)
        self.kvCapacity = initCap

        let s = w.shape
        let HW = s.hc * s.width
        let kd = s.linKHeads * s.linKDim, vd = s.linVHeads * s.linVDim, qkvr = 2 * kd + vd
        self.mctx0 = s.eos
        self.mctx1 = s.eos
        self.pleState = [Float](repeating: 0, count: max(0, (s.pleConv - 1) * s.ngram) * HW)
        self.convState = full.layers.map { $0.isFullAttention ? [] : [Float](repeating: 0, count: max(0, s.convKernel - 1) * qkvr) }
        self.deltaState = full.layers.map { $0.isFullAttention ? [] : [Float](repeating: 0, count: s.linVHeads * s.linVDim * s.linKDim) }
        self.kCache = full.layers.map { $0.isFullAttention ? [Float](repeating: 0, count: initCap * s.kvHeads * s.headDim) : [] }
        self.vCache = full.layers.map { $0.isFullAttention ? [Float](repeating: 0, count: initCap * s.kvHeads * s.headDim) : [] }
    }

    private func ensureKVCapacity(_ needed: Int) {
        if needed <= kvCapacity { return }
        let newCap = AntLLMKVDefaults.nextCapacity(current: kvCapacity, needed: needed, maxContext: maxContext)
        let s = weights.shape
        let kvDim = s.kvHeads * s.headDim
        let validCount = position * kvDim
        for i in 0..<full.layers.count where full.layers[i].isFullAttention {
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
        kvCapacity = newCap
    }

    package func resetKVCapacityForTesting(_ cap: Int) throws {
        guard position == 0 else { throw AntKernelsError.format("cannot set test KV capacity when position != 0") }
        let clamped = min(maxContext, max(1, cap))
        let s = weights.shape
        let kvDim = s.kvHeads * s.headDim
        kCache = full.layers.map { $0.isFullAttention ? [Float](repeating: 0, count: clamped * kvDim) : [] }
        vCache = full.layers.map { $0.isFullAttention ? [Float](repeating: 0, count: clamped * kvDim) : [] }
        kvCapacity = clamped
    }

    public func reset() {
        let s = weights.shape
        mctx0 = s.eos
        mctx1 = s.eos
        if !pleState.isEmpty { pleState.withUnsafeMutableBufferPointer { $0.initialize(repeating: 0) } }
        for i in 0..<full.layers.count {
            if !convState[i].isEmpty { convState[i].withUnsafeMutableBufferPointer { $0.initialize(repeating: 0) } }
            if !deltaState[i].isEmpty { deltaState[i].withUnsafeMutableBufferPointer { $0.initialize(repeating: 0) } }
        }
        position = 0
        prefixTracker.recordReset()
        if kvCapacity > AntLLMKVDefaults.resetShrinkThreshold {
            let initCap = AntLLMKVDefaults.initialCapacity(for: maxContext)
            let kvDim = s.kvHeads * s.headDim
            kCache = full.layers.map { $0.isFullAttention ? [Float](repeating: 0, count: initCap * kvDim) : [] }
            vCache = full.layers.map { $0.isFullAttention ? [Float](repeating: 0, count: initCap * kvDim) : [] }
            kvCapacity = initCap
        }
    }

    public func savePrefixSnapshot() -> PrefixSnapshot {
        PrefixSnapshot(
            position: position,
            modelID: ObjectIdentifier(self),
            epoch: prefixTracker.epoch,
            createdSeq: prefixTracker.branchSeq,
            mctx0: mctx0,
            mctx1: mctx1,
            pleState: pleState,
            convState: convState,
            deltaState: deltaState
        )
    }

    public func restorePrefixSnapshot(_ snapshot: PrefixSnapshot) throws {
        try prefixTracker.validateSnapshot(
            snapshotModelID: snapshot.modelID,
            expectedModelID: ObjectIdentifier(self),
            snapshotEpoch: snapshot.epoch,
            snapshotCreatedSeq: snapshot.createdSeq,
            snapshotPosition: snapshot.position,
            currentPosition: position,
            kvCapacity: kvCapacity
        )
        mctx0 = snapshot.mctx0
        mctx1 = snapshot.mctx1
        pleState = snapshot.pleState
        convState = snapshot.convState
        deltaState = snapshot.deltaState
        position = snapshot.position
        prefixTracker.recordRewind(to: snapshot.position)
    }

    private func matvec(_ mat: AntLLMMatrix, _ x: [Float], into y: inout [Float], accumulate: Bool = false) {
        var cm = mat.cMat()
        matvecRaw(&cm, x, into: &y, accumulate: accumulate)
    }

    private func matvecRaw(_ cm: inout ant_llm_mat, _ x: [Float], into y: inout [Float], accumulate: Bool = false) {
        let rows = Int(cm.rows)
        let acc: Int32 = accumulate ? 1 : 0
        x.withUnsafeBufferPointer { xp in
            y.withUnsafeMutableBufferPointer { yp in
                if threads == 1 || rows < 32 {
                    ant_llm_matmul_rows(&cm, xp.baseAddress!, 1, yp.baseAddress!, Int32(rows), 0, Int32(rows), acc)
                } else {
                    let slices = (rows + 15) / 16
                    let baseMat = cm
                    pool.parallelFor(slices) { a, b in
                        let r0 = a * 16, r1 = min(rows, b * 16)
                        if r0 < r1 {
                            var local = baseMat
                            ant_llm_matmul_rows(&local, xp.baseAddress!, 1, yp.baseAddress!, Int32(rows), Int32(r0), Int32(r1), acc)
                        }
                    }
                }
            }
        }
    }

    private static func sigmoid(_ x: Float) -> Float { 1.0 / (1.0 + expf(-x)) }
    private static func silu(_ x: Float) -> Float { x / (1.0 + expf(-x)) }

    private func runMix(norm: UnsafePointer<Float>, down: AntLLMMatrix, up: AntLLMMatrix, inj: AntLLMMatrix?,
                        h: [Float], hn: inout [Float], a: inout [Float], b: inout [Float],
                        mix: inout [Float], injOut: inout [Float]) {
        let s = weights.shape
        let W = s.width, hc = s.hc, R = s.hcRank
        let invHC = 1.0 / Float(hc)
        h.withUnsafeBufferPointer { hp in
            hn.withUnsafeMutableBufferPointer { hnp in
                for st in 0..<hc {
                    ant_llm_rms_norm(hp.baseAddress! + st * W, norm + st * W, 0, full.eps, Int32(W), hnp.baseAddress! + st * W)
                }
            }
        }
        matvec(down, hn, into: &a)
        for i in 0..<R { a[i] = Self.silu(a[i] * invHC) }
        matvec(up, a, into: &b)
        for d in 0..<W {
            var acc: Float = 0
            for st in 0..<hc {
                let idx = st * W + d
                acc += Self.sigmoid(b[idx]) * hn[idx]
            }
            mix[d] = acc * invHC
        }
        if let inj {
            matvec(inj, hn, into: &injOut)
        }
    }

    private func hcAdd(_ h: inout [Float], y: [Float], inj: [Float]) {
        let W = weights.shape.width, hc = weights.shape.hc
        let invHC = 1.0 / Float(hc)
        for st in 0..<hc {
            let sc = 2.0 * Self.sigmoid(inj[st] * invHC)
            let off = st * W
            for d in 0..<W { h[off + d] += y[d] * sc }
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

        let W = s.width, hc = s.hc, HW = hc * W, R = s.hcRank
        let kd = s.linKHeads * s.linKDim, vd = s.linVHeads * s.linVDim, qkvr = 2 * kd + vd
        let D = s.headDim, gqa = s.heads / s.kvHeads

        var embRow = [Float](repeating: 0, count: W)
        var embC = full.embed.cMat()
        embRow.withUnsafeMutableBufferPointer { ant_llm_dequant_row(&embC, Int32(tokenId), $0.baseAddress!) }
        var h = [Float](repeating: 0, count: HW)
        for st in 0..<hc {
            for d in 0..<W { h[st * W + d] = embRow[d] }
        }

        let s0 = Int64(tokenId), s1 = Int64(mctx1)
        let s2 = (s1 == Int64(s.eos)) ? Int64(s.eos) : Int64(mctx0)
        mctx0 = Int(s1)
        mctx1 = tokenId

        let m2 = (UInt64(bitPattern: s0) &* UInt64(bitPattern: full.ngMult[0]))
            ^ (UInt64(bitPattern: s1) &* UInt64(bitPattern: full.ngMult[1]))
        let m3 = m2 ^ (UInt64(bitPattern: s2) &* UInt64(bitPattern: full.ngMult[2]))
        let per = s.ngramHeads / max(1, s.ngram - 1)
        var ngEmb = [Float](repeating: 0, count: s.ngramHeads * s.ngramDim)
        var ngC = full.ngram.cMat()
        ngEmb.withUnsafeMutableBufferPointer { ngp in
            for hi in 0..<s.ngramHeads {
                let m = Int64(bitPattern: hi < per ? m2 : m3)
                let sz = full.ngSizes[hi]
                var rem = m % sz
                if rem < 0 { rem += sz }
                let row = Int(rem + full.ngOffsets[hi])
                ant_llm_dequant_row(&ngC, Int32(row), ngp.baseAddress! + hi * s.ngramDim)
            }
        }

        var hn = [Float](repeating: 0, count: HW)
        var aBuf = [Float](repeating: 0, count: R)
        var bBuf = [Float](repeating: 0, count: HW)
        var mixBuf = [Float](repeating: 0, count: W)
        var injBuf = [Float](repeating: 0, count: hc)
        var yBuf = [Float](repeating: 0, count: W)

        var qkvBuf = [Float](repeating: 0, count: qkvr)
        var convOut = [Float](repeating: 0, count: qkvr)
        var zBuf = [Float](repeating: 0, count: vd)
        var baBuf = [Float](repeating: 0, count: 2 * s.linVHeads)
        var deltaOut = [Float](repeating: 0, count: vd)

        var qgBuf = [Float](repeating: 0, count: 2 * s.heads * D)
        var kvBuf = [Float](repeating: 0, count: 2 * s.kvHeads * D)
        var qBuf = [Float](repeating: 0, count: s.heads * D)
        var attOut = [Float](repeating: 0, count: s.heads * D)

        var routerLogits = [Float](repeating: 0, count: s.experts)
        var expertIds = [Int32](repeating: 0, count: s.topK)
        var expertWts = [Float](repeating: 0, count: s.topK)
        var eupBuf = [Float](repeating: 0, count: 2 * s.expertFF)
        var eactBuf = [Float](repeating: 0, count: s.expertFF)
        var edownBuf = [Float](repeating: 0, count: W)
        let parMoE = threads >= 4 && s.topK >= 4
        var parEup = parMoE ? [Float](repeating: 0, count: s.topK * 2 * s.expertFF) : []
        var parEact = parMoE ? [Float](repeating: 0, count: s.topK * s.expertFF) : []
        var parEdown = parMoE ? [Float](repeating: 0, count: s.topK * W) : []
        var supBuf = [Float](repeating: 0, count: 2 * s.sharedFF)
        var sactBuf = [Float](repeating: 0, count: s.sharedFF)
        var sdownBuf = [Float](repeating: 0, count: W)

        let pos = position
        for (i, ly) in full.layers.enumerated() {
            if i == s.pleLayer {
                var keyBuf = [Float](repeating: 0, count: HW)
                var valBuf = [Float](repeating: 0, count: W)
                matvec(full.pleKey, ngEmb, into: &keyBuf)
                matvec(full.pleValue, ngEmb, into: &valBuf)
                var keyNorm = [Float](repeating: 0, count: HW)
                var qNormBuf = [Float](repeating: 0, count: HW)
                keyBuf.withUnsafeBufferPointer { kp in
                    keyNorm.withUnsafeMutableBufferPointer { knp in
                        h.withUnsafeBufferPointer { hp in
                            qNormBuf.withUnsafeMutableBufferPointer { qnp in
                                for st in 0..<hc {
                                    ant_llm_rms_norm(kp.baseAddress! + st * W, full.pleNormKey + st * W, 0, full.eps, Int32(W), knp.baseAddress! + st * W)
                                    ant_llm_rms_norm(hp.baseAddress! + st * W, full.pleNormQuery + st * W, 0, full.eps, Int32(W), qnp.baseAddress! + st * W)
                                }
                            }
                        }
                    }
                }
                var gv = [Float](repeating: 0, count: HW)
                let invSqrtW = 1.0 / sqrtf(Float(W))
                for st in 0..<hc {
                    let off = st * W
                    var dot: Float = 0
                    for d in 0..<W { dot = fmaf(keyNorm[off + d], qNormBuf[off + d], dot) }
                    dot *= invSqrtW
                    let sgn: Float = dot > 0 ? 1.0 : (dot < 0 ? -1.0 : 0.0)
                    let gs = Self.sigmoid(sqrtf(max(abs(dot), 1e-6)) * sgn)
                    for d in 0..<W { gv[off + d] = valBuf[d] * gs }
                }
                var gvn = [Float](repeating: 0, count: HW)
                gv.withUnsafeBufferPointer { gvp in
                    gvn.withUnsafeMutableBufferPointer { gvnp in
                        for st in 0..<hc {
                            ant_llm_rms_norm(gvp.baseAddress! + st * W, full.pleNormConv + st * W, 0, full.eps, Int32(W), gvnp.baseAddress! + st * W)
                        }
                    }
                }
                let taps = s.pleConv, dil = s.ngram, lh = (taps - 1) * dil
                var po = [Float](repeating: 0, count: HW)
                for c in 0..<HW {
                    var acc: Float = 0
                    for j in 0..<taps {
                        let p = lh - (taps - 1 - j) * dil
                        let v = (p < lh) ? pleState[p * HW + c] : gvn[c]
                        acc = fmaf(v, full.pleConv[c * taps + j], acc)
                    }
                    po[c] = Self.silu(acc)
                    if lh > 0 {
                        for k in 0..<(lh - 1) { pleState[k * HW + c] = pleState[(k + 1) * HW + c] }
                        pleState[(lh - 1) * HW + c] = gvn[c]
                    }
                    h[c] += gv[c] + po[c]
                }
            }

            runMix(norm: ly.hcaNorm, down: ly.hcaDown, up: ly.hcaUp, inj: ly.hcaInject,
                   h: h, hn: &hn, a: &aBuf, b: &bBuf, mix: &mixBuf, injOut: &injBuf)

            if !ly.isFullAttention {
                matvec(ly.qkv!, mixBuf, into: &qkvBuf)
                matvec(ly.z!, mixBuf, into: &zBuf)
                matvec(ly.ba!, mixBuf, into: &baBuf)
                qkvBuf.withUnsafeBufferPointer { qp in
                    convState[i].withUnsafeMutableBufferPointer { sp in
                        convOut.withUnsafeMutableBufferPointer { op in
                            ant_llm_conv1d_silu_step(qp.baseAddress!, sp.baseAddress!, ly.conv!, Int32(qkvr), Int32(s.convKernel), op.baseAddress!)
                        }
                    }
                }
                convOut.withUnsafeBufferPointer { cp in
                    baBuf.withUnsafeBufferPointer { bp in
                        deltaState[i].withUnsafeMutableBufferPointer { sp in
                            deltaOut.withUnsafeMutableBufferPointer { op in
                                ant_llm_delta_step(cp.baseAddress!, cp.baseAddress! + kd, cp.baseAddress! + 2 * kd,
                                                   bp.baseAddress!, bp.baseAddress! + s.linVHeads,
                                                   ly.decay!, ly.dtBias!,
                                                   Int32(s.linKHeads), Int32(s.linVHeads), Int32(s.linKDim), Int32(s.linVDim),
                                                   sp.baseAddress!, op.baseAddress!)
                            }
                        }
                    }
                }
                deltaOut.withUnsafeMutableBufferPointer { dop in
                    zBuf.withUnsafeBufferPointer { zp in
                        var tmp = [Float](repeating: 0, count: s.linVDim)
                        for vh in 0..<s.linVHeads {
                            let off = vh * s.linVDim
                            tmp.withUnsafeMutableBufferPointer { tp in
                                ant_llm_rms_norm(dop.baseAddress! + off, ly.gnorm!, 0, full.eps, Int32(s.linVDim), tp.baseAddress!)
                                for d in 0..<s.linVDim {
                                    dop[off + d] = tp[d] * Self.sigmoid(zp[off + d])
                                }
                            }
                        }
                    }
                }
                matvec(ly.out!, deltaOut, into: &yBuf)
            } else {
                matvec(ly.q!, mixBuf, into: &qgBuf)
                matvec(ly.kv!, mixBuf, into: &kvBuf)
                let kvStride = s.kvHeads * D
                let kcOff = pos * kvStride
                for hh in 0..<s.heads {
                    qgBuf.withUnsafeBufferPointer { qgp in
                        qBuf.withUnsafeMutableBufferPointer { qp in
                            let dst = qp.baseAddress! + hh * D
                            ant_llm_rms_norm(qgp.baseAddress! + hh * 2 * D, ly.qNorm!, 0, full.eps, Int32(D), dst)
                            ant_llm_rope_apply(dst, Int32(D), Int32(s.ropeDims), full.invFreq, Int32(pos))
                        }
                    }
                }
                for kh in 0..<s.kvHeads {
                    kvBuf.withUnsafeBufferPointer { kvp in
                        kCache[i].withUnsafeMutableBufferPointer { kp in
                            let dst = kp.baseAddress! + kcOff + kh * D
                            ant_llm_rms_norm(kvp.baseAddress! + kh * D, ly.kNorm!, 0, full.eps, Int32(D), dst)
                            ant_llm_rope_apply(dst, Int32(D), Int32(s.ropeDims), full.invFreq, Int32(pos))
                        }
                        vCache[i].withUnsafeMutableBufferPointer { vp in
                            let src = kvp.baseAddress! + (s.kvHeads + kh) * D
                            let dst = vp.baseAddress! + kcOff + kh * D
                            for d in 0..<D { dst[d] = src[d] }
                        }
                    }
                }
                let scale = 1.0 / sqrtf(Float(D))
                let seqLen = pos + 1
                qBuf.withUnsafeBufferPointer { qp in
                    kCache[i].withUnsafeBufferPointer { kp in
                        vCache[i].withUnsafeBufferPointer { vp in
                            qgBuf.withUnsafeBufferPointer { qgp in
                                attOut.withUnsafeMutableBufferPointer { aop in
                                    let qPtr = qp.baseAddress!
                                    let kPtr = kp.baseAddress!
                                    let vPtr = vp.baseAddress!
                                    let qgPtr = qgp.baseAddress!
                                    let aPtr = aop.baseAddress!
                                    let doHead: (Int, Int) -> Void = { ha, hb in
                                        var locScores = [Float](repeating: 0, count: seqLen)
                                        for hh in ha..<hb {
                                            let kh = hh / gqa
                                            let qOff = hh * D
                                            var mx = -Float.infinity
                                            for p in 0..<seqLen {
                                                let kOff = p * kvStride + kh * D
                                                var dot: Float = 0
                                                for d in 0..<D { dot = fmaf(qPtr[qOff + d], kPtr[kOff + d], dot) }
                                                let sc = dot * scale
                                                locScores[p] = sc
                                                if sc > mx { mx = sc }
                                            }
                                            var sum: Float = 0
                                            for p in 0..<seqLen { let e = expf(locScores[p] - mx); locScores[p] = e; sum += e }
                                            let inv = 1.0 / sum
                                            for d in 0..<D { aPtr[qOff + d] = 0 }
                                            for p in 0..<seqLen {
                                                let w = locScores[p] * inv
                                                let vOff = p * kvStride + kh * D
                                                for d in 0..<D { aPtr[qOff + d] = fmaf(w, vPtr[vOff + d], aPtr[qOff + d]) }
                                            }
                                            let gOff = hh * 2 * D + D
                                            for d in 0..<D { aPtr[qOff + d] *= Self.sigmoid(qgPtr[gOff + d]) }
                                        }
                                    }
                                    if threads > 1 && seqLen >= 16 {
                                        pool.parallelFor(s.heads, doHead)
                                    } else {
                                        doHead(0, s.heads)
                                    }
                                }
                            }
                        }
                    }
                }
                matvec(ly.o!, attOut, into: &yBuf)
            }
            hcAdd(&h, y: yBuf, inj: injBuf)

            runMix(norm: ly.hcmNorm, down: ly.hcmDown, up: ly.hcmUp, inj: ly.hcmInject,
                   h: h, hn: &hn, a: &aBuf, b: &bBuf, mix: &mixBuf, injOut: &injBuf)

            matvec(ly.router, mixBuf, into: &routerLogits)
            routerLogits.withUnsafeBufferPointer { rp in
                expertIds.withUnsafeMutableBufferPointer { ip in
                    expertWts.withUnsafeMutableBufferPointer { wp in
                        ant_llm_topk_route(rp.baseAddress!, Int32(s.experts), Int32(s.topK), 1, ip.baseAddress!, wp.baseAddress!)
                    }
                }
            }
            matvec(ly.sharedUp, mixBuf, into: &supBuf)
            supBuf.withUnsafeBufferPointer { sp in
                sactBuf.withUnsafeMutableBufferPointer { ap in
                    ant_llm_swiglu(sp.baseAddress!, ap.baseAddress!, 1, Int32(s.sharedFF))
                }
            }
            matvec(ly.sharedDown, sactBuf, into: &sdownBuf)
            var gateDot: Float = 0
            for d in 0..<W { gateDot = fmaf(mixBuf[d], ly.sharedGate[d], gateDot) }
            let gs = Self.sigmoid(gateDot)
            for d in 0..<W { yBuf[d] = sdownBuf[d] * gs }

            if parMoE {
                let eff = s.expertFF
                let eff2 = 2 * eff
                mixBuf.withUnsafeBufferPointer { mp in
                    parEup.withUnsafeMutableBufferPointer { eupP in
                        parEact.withUnsafeMutableBufferPointer { actP in
                            parEdown.withUnsafeMutableBufferPointer { dnP in
                                let xBase = mp.baseAddress!
                                let eupBase = eupP.baseAddress!
                                let actBase = actP.baseAddress!
                                let dnBase = dnP.baseAddress!
                                pool.parallelFor(s.topK) { a, b in
                                    for slot in a..<b {
                                        let eid = Int(expertIds[slot])
                                        var eupSlice = ly.expertsUp.slice(rowStart: eid * eff2, rows: eff2, expertIndex: eid)
                                        let myEup = eupBase + slot * eff2
                                        let myAct = actBase + slot * eff
                                        let myDn = dnBase + slot * W
                                        ant_llm_matmul_rows(&eupSlice, xBase, 1, myEup, Int32(eff2), 0, Int32(eff2), 0)
                                        ant_llm_swiglu(myEup, myAct, 1, Int32(eff))
                                        var edownSlice = ly.expertsDown.slice(rowStart: eid * W, rows: W, expertIndex: eid)
                                        ant_llm_matmul_rows(&edownSlice, myAct, 1, myDn, Int32(W), 0, Int32(W), 0)
                                    }
                                }
                            }
                        }
                    }
                }
                for slot in 0..<s.topK {
                    let wt = expertWts[slot]
                    let off = slot * W
                    for d in 0..<W { yBuf[d] = fmaf(wt, parEdown[off + d], yBuf[d]) }
                }
            } else {
                for slot in 0..<s.topK {
                    let eid = Int(expertIds[slot])
                    let wt = expertWts[slot]
                    var eupSlice = ly.expertsUp.slice(rowStart: eid * 2 * s.expertFF, rows: 2 * s.expertFF, expertIndex: eid)
                    matvecRaw(&eupSlice, mixBuf, into: &eupBuf)
                    eupBuf.withUnsafeBufferPointer { ep in
                        eactBuf.withUnsafeMutableBufferPointer { ap in
                            ant_llm_swiglu(ep.baseAddress!, ap.baseAddress!, 1, Int32(s.expertFF))
                        }
                    }
                    var edownSlice = ly.expertsDown.slice(rowStart: eid * W, rows: W, expertIndex: eid)
                    matvecRaw(&edownSlice, eactBuf, into: &edownBuf)
                    for d in 0..<W { yBuf[d] = fmaf(wt, edownBuf[d], yBuf[d]) }
                }
            }
            hcAdd(&h, y: yBuf, inj: injBuf)
        }

        position += 1
        guard computeLogits else { return [] }

        runMix(norm: full.mixNorm, down: full.mixDown, up: full.mixUp, inj: nil,
               h: h, hn: &hn, a: &aBuf, b: &bBuf, mix: &mixBuf, injOut: &injBuf)
        var logits = [Float](repeating: 0, count: s.vocab)
        matvec(weights.head, mixBuf, into: &logits)
        return logits
    }

    public func generate(prompt: [Int], maxTokens: Int, sampling: Sampling = .greedy,
                         stop: Set<Int>? = nil, resetCache: Bool = true,
                         onToken: ((Int) -> Bool)? = nil) throws -> Generation {
        guard !prompt.isEmpty else { throw AntKernelsError.format("an empty prompt") }
        let basePos = resetCache ? 0 : position
        guard maxTokens >= 0, basePos + prompt.count + maxTokens <= maxContext else {
            throw AntKernelsError.format("\(basePos + prompt.count) prompt tokens + \(maxTokens) decode exceeds context \(maxContext)")
        }
        if resetCache { reset() }
        let stops = stop ?? [weights.shape.eos]
        var picker = Picker(sampling)
        var out: [Int] = []
        var stopped = false

        let t0 = ant_now()
        var logits: [Float] = []
        try pool.withCaller {
            for (idx, tok) in prompt.enumerated() {
                logits = try step(tokenId: tok, computeLogits: idx == prompt.count - 1)
            }
        }
        let t1 = ant_now()

        try pool.withCaller {
            while out.count < maxTokens {
                guard logits.allSatisfy({ $0.isFinite }) else { throw NonFiniteLogits(step: out.count) }
                let next = logits.withUnsafeBufferPointer { picker.pick($0) }
                if stops.contains(next) { stopped = true; break }
                out.append(next)
                if let cb = onToken, !cb(next) { break }
                if out.count == maxTokens { break }
                logits = try step(tokenId: next, computeLogits: true)
            }
        }
        return Generation(tokens: out, stopped: stopped, promptTokens: prompt.count,
                          prefillSeconds: t1 - t0, decodeSeconds: ant_now() - t1)
    }
}
