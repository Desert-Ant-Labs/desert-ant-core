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

public final class InklingModel: @unchecked Sendable {
    public let weights: InklingWeights
    public let threads: Int
    private let pool: Pool
    private let maxContext: Int
    public private(set) var kvCapacity: Int
    private let visitIsSwaRing: [Bool]
    private var kvCaps: [Int]
    public private(set) var position: Int = 0
    private var prefixTracker = AntLLMPrefixEpochTracker()

    public struct PrefixSnapshot: Sendable {
        public let position: Int
        fileprivate let modelID: ObjectIdentifier
        fileprivate let epoch: UInt64
        fileprivate let createdSeq: UInt64
        fileprivate let kConvState: [[Float]]
        fileprivate let vConvState: [[Float]]
        fileprivate let attnConvState: [[Float]]
        fileprivate let mlpConvState: [[Float]]
    }

    private var kCache: [[Float]]
    private var vCache: [[Float]]
    private var kConvState: [[Float]]
    private var vConvState: [[Float]]
    private var attnConvState: [[Float]]
    private var mlpConvState: [[Float]]

    public init(path: String, context: Int = 2048, threads: Int = 0) throws {
        let w = try InklingWeights(path: path)
        guard !w.layers.isEmpty else {
            throw AntKernelsError.format("\(path) is missing Inkling layer weights")
        }
        self.weights = w
        let n = threads > 0 ? threads : max(1, Int(ant_cpu_big_cores()))
        self.pool = Pool(threads: n)
        self.threads = pool.threads
        let s = w.shape
        let ctx = min(max(1, context), s.maxPositions)
        self.maxContext = ctx

        let visits = s.visits
        let coreLen = s.coreEnd - s.coreStart
        var visitLayer = [Int](repeating: 0, count: visits)
        for ip in 0..<s.layers { visitLayer[ip] = ip }
        if s.numPasses > 1 && coreLen > 0 {
            for pass in 1..<s.numPasses {
                for off in 0..<coreLen {
                    visitLayer[s.layers + (pass - 1) * coreLen + off] = s.coreStart + off
                }
            }
        }

        let kvD = s.kvHeads * s.headDim
        let hist = max(0, s.sconvK - 1)
        let initCap = AntLLMKVDefaults.initialCapacity(for: ctx)
        self.kvCapacity = initCap
        let isSwaRing = (0..<visits).map { il in
            let ly = w.layers[visitLayer[il]]
            return ly.isSwa && s.swaWindow > 0 && s.swaWindow < ctx
        }
        self.visitIsSwaRing = isSwaRing
        let caps = (0..<visits).map { il in
            isSwaRing[il] ? s.swaWindow : initCap
        }
        self.kvCaps = caps
        self.kCache = (0..<visits).map { il in [Float](repeating: 0, count: caps[il] * kvD) }
        self.vCache = (0..<visits).map { il in [Float](repeating: 0, count: caps[il] * kvD) }
        self.kConvState = (0..<visits).map { _ in [Float](repeating: 0, count: hist * kvD) }
        self.vConvState = (0..<visits).map { _ in [Float](repeating: 0, count: hist * kvD) }
        self.attnConvState = (0..<visits).map { _ in [Float](repeating: 0, count: hist * s.width) }
        self.mlpConvState = (0..<visits).map { _ in [Float](repeating: 0, count: hist * s.width) }
    }

    private func ensureKVCapacity(_ needed: Int) {
        if needed <= kvCapacity { return }
        let newCap = AntLLMKVDefaults.nextCapacity(current: kvCapacity, needed: needed, maxContext: maxContext)
        let s = weights.shape
        let kvD = s.kvHeads * s.headDim
        let validCount = position * kvD
        for il in 0..<kvCaps.count where !visitIsSwaRing[il] {
            var newK = [Float](repeating: 0, count: newCap * kvD)
            var newV = [Float](repeating: 0, count: newCap * kvD)
            if validCount > 0 {
                kCache[il].withUnsafeBufferPointer { src in
                    newK.withUnsafeMutableBufferPointer { dst in
                        dst.baseAddress!.update(from: src.baseAddress!, count: validCount)
                    }
                }
                vCache[il].withUnsafeBufferPointer { src in
                    newV.withUnsafeMutableBufferPointer { dst in
                        dst.baseAddress!.update(from: src.baseAddress!, count: validCount)
                    }
                }
            }
            kCache[il] = newK
            vCache[il] = newV
            kvCaps[il] = newCap
        }
        kvCapacity = newCap
    }

    package func resetKVCapacityForTesting(_ cap: Int) throws {
        guard position == 0 else { throw AntKernelsError.format("cannot set test KV capacity when position != 0") }
        let clamped = min(maxContext, max(1, cap))
        let s = weights.shape
        let kvD = s.kvHeads * s.headDim
        for il in 0..<kvCaps.count where !visitIsSwaRing[il] {
            kvCaps[il] = clamped
            kCache[il] = [Float](repeating: 0, count: clamped * kvD)
            vCache[il] = [Float](repeating: 0, count: clamped * kvD)
        }
        kvCapacity = clamped
    }

    public func reset() {
        for i in 0..<kConvState.count {
            if !kConvState[i].isEmpty { kConvState[i].withUnsafeMutableBufferPointer { $0.initialize(repeating: 0) } }
            if !vConvState[i].isEmpty { vConvState[i].withUnsafeMutableBufferPointer { $0.initialize(repeating: 0) } }
            if !attnConvState[i].isEmpty { attnConvState[i].withUnsafeMutableBufferPointer { $0.initialize(repeating: 0) } }
            if !mlpConvState[i].isEmpty { mlpConvState[i].withUnsafeMutableBufferPointer { $0.initialize(repeating: 0) } }
        }
        position = 0
        prefixTracker.recordReset()
        if kvCapacity > AntLLMKVDefaults.resetShrinkThreshold {
            let initCap = AntLLMKVDefaults.initialCapacity(for: maxContext)
            let s = weights.shape
            let kvD = s.kvHeads * s.headDim
            for il in 0..<kvCaps.count where !visitIsSwaRing[il] {
                kvCaps[il] = initCap
                kCache[il] = [Float](repeating: 0, count: initCap * kvD)
                vCache[il] = [Float](repeating: 0, count: initCap * kvD)
            }
            kvCapacity = initCap
        }
    }

    public func savePrefixSnapshot() -> PrefixSnapshot {
        PrefixSnapshot(
            position: position,
            modelID: ObjectIdentifier(self),
            epoch: prefixTracker.epoch,
            createdSeq: prefixTracker.branchSeq,
            kConvState: kConvState,
            vConvState: vConvState,
            attnConvState: attnConvState,
            mlpConvState: mlpConvState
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
        let s = weights.shape
        if s.swaWindow > 0 {
            for il in 0..<kvCaps.count where visitIsSwaRing[il] {
                try AntLLMKVDefaults.validateSlidingWindowRewind(
                    currentPosition: position,
                    newPosition: snapshot.position,
                    slideWindow: s.swaWindow,
                    ringCapacity: kvCaps[il]
                )
            }
        }
        kConvState = snapshot.kConvState
        vConvState = snapshot.vConvState
        attnConvState = snapshot.attnConvState
        mlpConvState = snapshot.mlpConvState
        position = snapshot.position
        prefixTracker.recordRewind(to: snapshot.position)
    }

    @inline(__always) private static func sigmoid(_ x: Float) -> Float { 1.0 / (1.0 + expf(-x)) }

    private func matvec(_ mat: AntLLMMatrix, _ x: [Float], into y: inout [Float], accumulate: Bool = false) {
        var cm = mat.cMat()
        matvecRaw(&cm, x, into: &y, accumulate: accumulate)
    }

    private func matvecRaw(_ cm: inout ant_llm_mat, _ x: [Float], into y: inout [Float], accumulate: Bool = false) {
        let rows = Int(cm.rows)
        let acc: Int32 = accumulate ? 1 : 0
        let copy = cm
        x.withUnsafeBufferPointer { xp in
            y.withUnsafeMutableBufferPointer { yp in
                if threads == 1 || rows < 32 {
                    var local = copy
                    ant_llm_matmul_rows(&local, xp.baseAddress!, 1, yp.baseAddress!, Int32(rows), 0, Int32(rows), acc)
                } else {
                    let slices = (rows + 15) / 16
                    pool.parallelFor(slices) { a, b in
                        let r0 = a * 16, r1 = min(rows, b * 16)
                        if r0 < r1 {
                            var local = copy
                            ant_llm_matmul_rows(&local, xp.baseAddress!, 1, yp.baseAddress!, Int32(rows), Int32(r0), Int32(r1), acc)
                        }
                    }
                }
            }
        }
    }

    private func rmsNorm(_ x: UnsafePointer<Float>, _ w: UnsafePointer<Float>?, eps: Float, n: Int, out: UnsafeMutablePointer<Float>) {
        ant_llm_rms_norm(x, w, 0.0, eps, Int32(n), out)
    }

    private func attnResMix(blocks: [Float], nBlocks: Int, cur: [Float],
                            queries: UnsafePointer<Float>, nQ: Int,
                            normW: [UnsafePointer<Float>?]?, applyNorm: Bool,
                            out: inout [Float], curNormScratch: inout [Float]) {
        let W = weights.shape.width
        let scale = 1.0 / sqrtf(Float(W))
        let nS = nBlocks + 1

        cur.withUnsafeBufferPointer { cp in
            curNormScratch.withUnsafeMutableBufferPointer { cnp in
                ant_llm_rms_norm(cp.baseAddress!, nil, 0.0, 1e-6, Int32(W), cnp.baseAddress!)
            }
        }

        var scores = [Float](repeating: 0, count: nS)
        var sw = [Float](repeating: 0, count: nS)

        blocks.withUnsafeBufferPointer { bp in
            curNormScratch.withUnsafeBufferPointer { cnp in
                out.withUnsafeMutableBufferPointer { op in
                    for q in 0..<nQ {
                        let qPtr = queries + q * W
                        var mx: Float = -.infinity
                        for s in 0..<nBlocks {
                            let bPtr = bp.baseAddress! + s * W
                            var d: Float = 0
                            for i in 0..<W { d = fmaf(bPtr[i], qPtr[i], d) }
                            let sc = d * scale
                            scores[s] = sc
                            if sc > mx { mx = sc }
                        }
                        do {
                            var d: Float = 0
                            for i in 0..<W { d = fmaf(cnp[i], qPtr[i], d) }
                            let sc = d * scale
                            scores[nBlocks] = sc
                            if sc > mx { mx = sc }
                        }
                        var l: Float = 0
                        for s in 0..<nS {
                            let e = expf(scores[s] - mx)
                            sw[s] = e
                            l += e
                        }
                        let invL = 1.0 / l
                        for s in 0..<nS { sw[s] *= invL }

                        let oPtr = op.baseAddress! + q * W
                        let wCur = sw[nBlocks]
                        for i in 0..<W {
                            var acc = cnp[i] * wCur
                            for s in 0..<nBlocks {
                                acc = fmaf(sw[s], bp[s * W + i], acc)
                            }
                            oPtr[i] = acc
                        }
                        if applyNorm {
                            let nw = normW?[q]
                            ant_llm_rms_norm(oPtr, nw, 0.0, weights.rmsEps, Int32(W), oPtr)
                        }
                    }
                }
            }
        }
    }

    private func loopCtrlNorm(cur: UnsafePointer<Float>, msg: UnsafePointer<Float>,
                              ctrl: InklingWeights.LoopCtrl, normW: UnsafePointer<Float>,
                              out: inout [Float], catScratch: inout [Float],
                              gateScratch: inout [Float], gainScratch: inout [Float], forgetScratch: inout [Float]) {
        let W = weights.shape.width
        catScratch.withUnsafeMutableBufferPointer { cp in
            ant_llm_rms_norm(cur, nil, 0.0, 1e-6, Int32(W), cp.baseAddress!)
            ant_llm_rms_norm(msg, nil, 0.0, 1e-6, Int32(W), cp.baseAddress! + W)
        }
        matvec(ctrl.down, catScratch, into: &gateScratch)
        matvec(ctrl.gain, gateScratch, into: &gainScratch)
        matvec(ctrl.forget, gateScratch, into: &forgetScratch)

        out.withUnsafeMutableBufferPointer { op in
            for i in 0..<W {
                let c = cur[i]
                let m = msg[i]
                op[i] = (1.0 - tanhf(forgetScratch[i])) * c + tanhf(gainScratch[i]) * m
            }
            ant_llm_rms_norm(op.baseAddress!, normW, 0.0, weights.rmsEps, Int32(W), op.baseAddress!)
        }
    }

    private func sconvStep(x: [Float], state: inout [Float], w: UnsafePointer<Float>,
                           dyn: [Float]?, res: [Float]?, out: inout [Float],
                           channels: Int, headDim: Int) {
        let K = weights.shape.sconvK
        let hist = K - 1
        let hasDyn = dyn != nil
        let scale: Float = hasDyn ? (1.0 / sqrtf(Float(1 + 2 * K))) : (1.0 / sqrtf(Float(1 + K)))

        for c in 0..<channels {
            let wc = w + c * K
            let x0 = x[c]
            var acc = x0 + x0 * wc[hist]
            for j in 0..<hist {
                acc = fmaf(state[j * channels + c], wc[j], acc)
            }
            if let dyn {
                let h = c / headDim
                let dOff = h * K
                acc = fmaf(dyn[dOff], x0, acc)
                for j in 1..<K {
                    acc = fmaf(dyn[dOff + j], state[(hist - j) * channels + c], acc)
                }
            }
            let outVal = acc * scale
            if hist > 0 {
                for j in 0..<(hist - 1) {
                    state[j * channels + c] = state[(j + 1) * channels + c]
                }
                state[(hist - 1) * channels + c] = x0
            }
            out[c] = (res != nil) ? (res![c] + outVal) : outVal
        }
    }

    public func step(tokenId: Int, computeLogits: Bool = true) throws -> [Float] {
        let s = weights.shape
        guard tokenId >= 0 && tokenId < s.vocabPad else {
            throw AntKernelsError.format("token \(tokenId) outside vocab 0..<\(s.vocabPad)")
        }
        guard position < maxContext else {
            throw AntKernelsError.format("position \(position) reached context limit \(maxContext)")
        }
        ensureKVCapacity(position + 1)

        let W = s.width
        let qD = s.heads * s.headDim
        let kvD = s.kvHeads * s.headDim
        let rD = s.heads * s.dRel
        let wqgrD = qD + qD + rD
        let maxBlocks = max(8, (s.layers + max(1, s.attnResBlock) - 1) / max(1, s.attnResBlock) + 4)

        var cur = [Float](repeating: 0, count: W)
        cur.withUnsafeMutableBufferPointer { cp in
            weights.fillEmbedding(tokenId, into: cp.baseAddress!)
            ant_llm_rms_norm(cp.baseAddress!, weights.embedNorm, 0.0, weights.rmsEps, Int32(W), cp.baseAddress!)
        }

        var inpSA = [Float](repeating: 0, count: W)
        var ffnInp = [Float](repeating: 0, count: W)
        var prelude = [Float](repeating: 0, count: W)
        var bankOut = [Float](repeating: 0, count: W)
        var blocks = [Float](repeating: 0, count: maxBlocks * W)
        var bank = [Float](repeating: 0, count: maxBlocks * W)

        var mixBuf = [Float](repeating: 0, count: 4 * W)
        var msgBuf = [Float](repeating: 0, count: 4 * W)
        var curNormScratch = [Float](repeating: 0, count: W)
        var inQ = [Float](repeating: 0, count: W)
        var inK = [Float](repeating: 0, count: W)
        var inV = [Float](repeating: 0, count: W)
        var ffnX = [Float](repeating: 0, count: W)
        var catScratch = [Float](repeating: 0, count: 2 * W)
        var gateScratch = [Float](repeating: 0, count: max(1, s.gateRank))
        var gainScratch = [Float](repeating: 0, count: W)
        var forgetScratch = [Float](repeating: 0, count: W)

        var wqgrBuf = [Float](repeating: 0, count: wqgrD)
        var kRaw = [Float](repeating: 0, count: kvD)
        var vRaw = [Float](repeating: 0, count: kvD)
        var kConv = [Float](repeating: 0, count: kvD)
        var vConv = [Float](repeating: 0, count: kvD)
        var kDyn = [Float](repeating: 0, count: s.kvHeads * s.sconvK)
        var vDyn = [Float](repeating: 0, count: s.kvHeads * s.sconvK)
        var qBuf = [Float](repeating: 0, count: qD)
        var rBuf = [Float](repeating: 0, count: rD)
        var sinkBuf = [Float](repeating: 0, count: s.heads)
        var attOut = [Float](repeating: 0, count: qD)
        var woOut = [Float](repeating: 0, count: W)

        var rLogits = [Float](repeating: 0, count: s.experts)
        var rProbs = [Float](repeating: 0, count: s.experts)
        var rScores = [Float](repeating: 0, count: s.experts)
        var topIds = [Int](repeating: 0, count: s.topK)
        var topWts = [Float](repeating: 0, count: s.topK)
        var eupBuf = [Float](repeating: 0, count: 2 * s.expertFF)
        var egBuf = [Float](repeating: 0, count: s.expertFF)
        var edownBuf = [Float](repeating: 0, count: W)
        var moeOut = [Float](repeating: 0, count: W)
        let parMoE = threads >= 4 && s.topK >= 4
        var parEup = parMoE ? [Float](repeating: 0, count: s.topK * 2 * s.expertFF) : []
        var parEg = parMoE ? [Float](repeating: 0, count: s.topK * s.expertFF) : []
        var parEdown = parMoE ? [Float](repeating: 0, count: s.topK * W) : []

        let pos = position
        let gqa = s.heads / s.kvHeads
        let invSqrtHD = 1.0 / sqrtf(Float(s.headDim))
        var nBlocks = 0

        func runLayer(il: Int, ip: Int, hasMsg: Bool) {
            let ly = weights.layers[ip]
            swap(&cur, &inpSA)

            var sameQKV = false
            if ip == 0 {
                inpSA.withUnsafeBufferPointer { ipPtr in
                    inQ.withUnsafeMutableBufferPointer { oPtr in
                        rmsNorm(ipPtr.baseAddress!, ly.attnNorm, eps: weights.rmsEps, n: W, out: oPtr.baseAddress!)
                    }
                }
                sameQKV = true
            } else if !hasMsg {
                if ly.isSwa {
                    attnResMix(blocks: blocks, nBlocks: nBlocks, cur: inpSA,
                               queries: ly.attnResQ!, nQ: 1, normW: [ly.attnNorm], applyNorm: true,
                               out: &inQ, curNormScratch: &curNormScratch)
                    sameQKV = true
                } else {
                    attnResMix(blocks: blocks, nBlocks: nBlocks, cur: inpSA,
                               queries: ly.attnResQ!, nQ: 3, normW: [ly.qNorm, ly.kNorm, ly.vNorm], applyNorm: true,
                               out: &mixBuf, curNormScratch: &curNormScratch)
                    for d in 0..<W {
                        inQ[d] = mixBuf[d]
                        inK[d] = mixBuf[W + d]
                        inV[d] = mixBuf[2 * W + d]
                    }
                }
            } else {
                let nQ = ly.isSwa ? 1 : 3
                attnResMix(blocks: blocks, nBlocks: nBlocks, cur: inpSA,
                           queries: ly.attnResQ!, nQ: nQ, normW: nil, applyNorm: false,
                           out: &mixBuf, curNormScratch: &curNormScratch)
                let nwQ = ly.isSwa ? ly.attnNorm! : ly.qNorm!
                let nwK = ly.isSwa ? ly.attnNorm! : ly.kNorm!
                let nwV = ly.isSwa ? ly.attnNorm! : ly.vNorm!
                mixBuf.withUnsafeBufferPointer { mp in
                    msgBuf.withUnsafeBufferPointer { msgp in
                        let mQ = mp.baseAddress!
                        let mK = ly.isSwa ? mQ : (mQ + W)
                        let mV = ly.isSwa ? mQ : (mQ + 2 * W)
                        loopCtrlNorm(cur: mQ, msg: msgp.baseAddress!, ctrl: ly.ctrl[0], normW: nwQ,
                                     out: &inQ, catScratch: &catScratch, gateScratch: &gateScratch,
                                     gainScratch: &gainScratch, forgetScratch: &forgetScratch)
                        loopCtrlNorm(cur: mK, msg: msgp.baseAddress! + W, ctrl: ly.ctrl[1], normW: nwK,
                                     out: &inK, catScratch: &catScratch, gateScratch: &gateScratch,
                                     gainScratch: &gainScratch, forgetScratch: &forgetScratch)
                        loopCtrlNorm(cur: mV, msg: msgp.baseAddress! + 2 * W, ctrl: ly.ctrl[2], normW: nwV,
                                     out: &inV, catScratch: &catScratch, gateScratch: &gateScratch,
                                     gainScratch: &gainScratch, forgetScratch: &forgetScratch)
                    }
                }
            }

            if sameQKV {
                matvec(ly.wqgr, inQ, into: &wqgrBuf)
                matvec(ly.wk, inQ, into: &kRaw)
                matvec(ly.wv, inQ, into: &vRaw)
                matvec(ly.wsink, inQ, into: &sinkBuf)
                if !ly.isSwa {
                    matvec(ly.kConvProj!, inQ, into: &kDyn)
                    matvec(ly.vConvProj!, inQ, into: &vDyn)
                }
            } else {
                matvec(ly.wqgr, inQ, into: &wqgrBuf)
                matvec(ly.wk, inK, into: &kRaw)
                matvec(ly.wv, inV, into: &vRaw)
                matvec(ly.wsink, inQ, into: &sinkBuf)
                if !ly.isSwa {
                    matvec(ly.kConvProj!, inK, into: &kDyn)
                    matvec(ly.vConvProj!, inV, into: &vDyn)
                }
            }

            sconvStep(x: kRaw, state: &kConvState[il], w: ly.kConv,
                      dyn: ly.isSwa ? nil : kDyn, res: nil, out: &kConv,
                      channels: kvD, headDim: s.headDim)
            sconvStep(x: vRaw, state: &vConvState[il], w: ly.vConv,
                      dyn: ly.isSwa ? nil : vDyn, res: nil, out: &vConv,
                      channels: kvD, headDim: s.headDim)

            let tau: Float = ly.isSwa ? 1.0 : (1.0 + weights.logAlpha * logf(max(1.0, Float(pos + 1) / weights.logFloor)))
            let hd = s.headDim
            for hi in 0..<s.heads {
                let off = hi * hd
                var ss: Float = 0
                for d in 0..<hd {
                    let v = wqgrBuf[off + d] * ly.qClip[off + d]
                    qBuf[off + d] = v
                    ss = fmaf(v, v, ss)
                }
                let nrm = sqrtf(ss)
                let sc = (nrm > weights.qkClip ? (weights.qkClip / nrm) : 1.0) * tau
                for d in 0..<hd { qBuf[off + d] *= sc }
            }

            let cap = kvCaps[il]
            let slot = pos % cap
            let kvSlotOff = slot * kvD
            for kvh in 0..<s.kvHeads {
                let off = kvh * hd
                var ss: Float = 0
                for d in 0..<hd {
                    let v = kConv[off + d]
                    ss = fmaf(v, v, ss)
                }
                let nrm = sqrtf(ss)
                let sc: Float = (nrm > weights.qkClip) ? (weights.qkClip / nrm) : 1.0
                for d in 0..<hd { kCache[il][kvSlotOff + off + d] = kConv[off + d] * sc }
            }
            for kvh in 0..<s.kvHeads {
                let off = kvh * hd
                var ss: Float = 0
                for d in 0..<hd {
                    let v = vConv[off + d]
                    ss = fmaf(v, v, ss)
                }
                let inv = 1.0 / sqrtf(ss / Float(hd) + weights.rmsEps)
                for d in 0..<hd { vCache[il][kvSlotOff + off + d] = vConv[off + d] * inv }
            }
            for rh in 0..<s.heads {
                let rOff = rh * s.dRel
                let wOff = 2 * qD + rOff
                var ss: Float = 0
                for d in 0..<s.dRel {
                    let v = wqgrBuf[wOff + d] * ly.relClip[rOff + d]
                    rBuf[rOff + d] = v
                    ss = fmaf(v, v, ss)
                }
                let nrm = sqrtf(ss)
                let sc = (nrm > weights.relClip ? (weights.relClip / nrm) : 1.0) * tau
                for d in 0..<s.dRel { rBuf[rOff + d] *= sc }
            }

            let addAttnRes = (ip % s.attnResBlock != 0)
            if !addAttnRes {
                inpSA.withUnsafeBufferPointer { ipPtr in
                    blocks.withUnsafeMutableBufferPointer { bp in
                        ant_llm_rms_norm(ipPtr.baseAddress!, nil, 0.0, 1e-6, Int32(W), bp.baseAddress! + nBlocks * W)
                    }
                }
                nBlocks += 1
            }

            let kStart = ly.isSwa ? max(0, pos - s.swaWindow + 1) : 0
            let span = pos - kStart + 1
            let dRel = s.dRel
            let relExtent = s.relExtent
            let relBiasPtr = ly.relBias
            qBuf.withUnsafeBufferPointer { qp in
                rBuf.withUnsafeBufferPointer { rp in
                    kCache[il].withUnsafeBufferPointer { kp in
                        vCache[il].withUnsafeBufferPointer { vp in
                            wqgrBuf.withUnsafeBufferPointer { wp in
                                sinkBuf.withUnsafeBufferPointer { sp in
                                    attOut.withUnsafeMutableBufferPointer { aop in
                                        let qPtr = qp.baseAddress!
                                        let rPtr = rp.baseAddress!
                                        let kPtr = kp.baseAddress!
                                        let vPtr = vp.baseAddress!
                                        let wPtr = wp.baseAddress!
                                        let sPtr = sp.baseAddress!
                                        let aPtr = aop.baseAddress!
                                        let doHead: (Int, Int) -> Void = { ha, hb in
                                            var locScores = [Float](repeating: 0, count: span)
                                            for h in ha..<hb {
                                                let kvh = h / gqa
                                                let qOff = h * hd
                                                let rOff = h * dRel
                                                let sinkLogit = sPtr[h]
                                                var mx = sinkLogit
                                                for idx in 0..<span {
                                                    let p = kStart + idx
                                                    let pSlot = p % cap
                                                    let kOff = pSlot * kvD + kvh * hd
                                                    var dot: Float = 0
                                                    for d in 0..<hd { dot = fmaf(qPtr[qOff + d], kPtr[kOff + d], dot) }
                                                    var sc = dot * invSqrtHD
                                                    let dist = pos - p
                                                    if dist < relExtent {
                                                        let rbOff = dist * dRel
                                                        for d in 0..<dRel { sc = fmaf(rPtr[rOff + d], relBiasPtr[rbOff + d], sc) }
                                                    }
                                                    locScores[idx] = sc
                                                    if sc > mx { mx = sc }
                                                }
                                                var l = expf(sinkLogit - mx)
                                                for idx in 0..<span {
                                                    let e = expf(locScores[idx] - mx)
                                                    locScores[idx] = e
                                                    l += e
                                                }
                                                let invL = 1.0 / l
                                                for d in 0..<hd { aPtr[qOff + d] = 0 }
                                                for idx in 0..<span {
                                                    let wt = locScores[idx] * invL
                                                    let pSlot = (kStart + idx) % cap
                                                    let vOff = pSlot * kvD + kvh * hd
                                                    for d in 0..<hd { aPtr[qOff + d] = fmaf(wt, vPtr[vOff + d], aPtr[qOff + d]) }
                                                }
                                                let gOff = qD + qOff
                                                for d in 0..<hd { aPtr[qOff + d] *= Self.sigmoid(wPtr[gOff + d]) }
                                            }
                                        }
                                        if threads > 1 && span >= 16 {
                                            pool.parallelFor(s.heads, doHead)
                                        } else {
                                            doHead(0, s.heads)
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }

            matvec(ly.wo, attOut, into: &woOut)
            sconvStep(x: woOut, state: &attnConvState[il], w: ly.attnConv,
                      dyn: nil, res: addAttnRes ? inpSA : nil, out: &ffnInp,
                      channels: W, headDim: W)

            if !hasMsg {
                attnResMix(blocks: blocks, nBlocks: nBlocks, cur: ffnInp,
                           queries: ly.mlpResQ, nQ: 1, normW: [ly.mlpNorm], applyNorm: true,
                           out: &ffnX, curNormScratch: &curNormScratch)
            } else {
                attnResMix(blocks: blocks, nBlocks: nBlocks, cur: ffnInp,
                           queries: ly.mlpResQ, nQ: 1, normW: nil, applyNorm: false,
                           out: &mixBuf, curNormScratch: &curNormScratch)
                mixBuf.withUnsafeBufferPointer { mp in
                    msgBuf.withUnsafeBufferPointer { msgp in
                        loopCtrlNorm(cur: mp.baseAddress!, msg: msgp.baseAddress! + 3 * W,
                                     ctrl: ly.ctrl[3], normW: ly.mlpNorm,
                                     out: &ffnX, catScratch: &catScratch, gateScratch: &gateScratch,
                                     gainScratch: &gainScratch, forgetScratch: &forgetScratch)
                    }
                }
            }

            matvec(ly.router, ffnX, into: &rLogits)
            for e in 0..<s.experts {
                let p = Self.sigmoid(rLogits[e])
                rProbs[e] = p
                rScores[e] = p + ly.routerBias[e]
            }
            var pickedSum: Float = 0
            for j in 0..<s.topK {
                var bestVal: Float = -.infinity
                var bestIdx = 0
                for e in 0..<s.experts {
                    if rScores[e] > bestVal {
                        bestVal = rScores[e]
                        bestIdx = e
                    }
                }
                topIds[j] = bestIdx
                let rawW = rProbs[bestIdx]
                topWts[j] = rawW
                pickedSum += rawW
                rScores[bestIdx] = -.infinity
            }
            let routeInv = weights.routeScale / (pickedSum + 1e-20)
            for j in 0..<s.topK { topWts[j] *= routeInv }

            for d in 0..<W { moeOut[d] = 0 }
            let beta = weights.gateSoftcap
            let lb = weights.upSoftcap
            if parMoE {
                let eff = s.expertFF
                let eff2 = 2 * eff
                ffnX.withUnsafeBufferPointer { xp in
                    parEup.withUnsafeMutableBufferPointer { eupP in
                        parEg.withUnsafeMutableBufferPointer { egP in
                            parEdown.withUnsafeMutableBufferPointer { dnP in
                                let xBase = xp.baseAddress!
                                let eupBase = eupP.baseAddress!
                                let egBase = egP.baseAddress!
                                let dnBase = dnP.baseAddress!
                                pool.parallelFor(s.topK) { a, b in
                                    for j in a..<b {
                                        let eid = topIds[j]
                                        var eupSlice = ly.eup.slice(rowStart: eid * eff2, rows: eff2, expertIndex: eid)
                                        let myEup = eupBase + j * eff2
                                        let myEg = egBase + j * eff
                                        let myDn = dnBase + j * W
                                        ant_llm_matmul_rows(&eupSlice, xBase, 1, myEup, Int32(eff2), 0, Int32(eff2), 0)
                                        for f in 0..<eff {
                                            let g = myEup[f]
                                            let u = myEup[eff + f]
                                            let aVal = (beta > 0 ? beta * tanhf(g / beta) : g) * Self.sigmoid(g)
                                            let bVal = (lb > 0 ? lb * tanhf(u / lb) : u)
                                            myEg[f] = aVal * bVal
                                        }
                                        var edownSlice = ly.edown.slice(rowStart: eid * W, rows: W, expertIndex: eid)
                                        ant_llm_matmul_rows(&edownSlice, myEg, 1, myDn, Int32(W), 0, Int32(W), 0)
                                    }
                                }
                            }
                        }
                    }
                }
                for j in 0..<s.topK {
                    let wt = topWts[j]
                    let off = j * W
                    for d in 0..<W { moeOut[d] = fmaf(wt, parEdown[off + d], moeOut[d]) }
                }
            } else {
                for j in 0..<s.topK {
                    let eid = topIds[j]
                    let wt = topWts[j]
                    var eupSlice = ly.eup.slice(rowStart: eid * 2 * s.expertFF, rows: 2 * s.expertFF, expertIndex: eid)
                    matvecRaw(&eupSlice, ffnX, into: &eupBuf)
                    for f in 0..<s.expertFF {
                        let g = eupBuf[f]
                        let u = eupBuf[s.expertFF + f]
                        let a = (beta > 0 ? beta * tanhf(g / beta) : g) * Self.sigmoid(g)
                        let b = (lb > 0 ? lb * tanhf(u / lb) : u)
                        egBuf[f] = a * b
                    }
                    var edownSlice = ly.edown.slice(rowStart: eid * W, rows: W, expertIndex: eid)
                    matvecRaw(&edownSlice, egBuf, into: &edownBuf)
                    for d in 0..<W { moeOut[d] = fmaf(wt, edownBuf[d], moeOut[d]) }
                }
            }

            sconvStep(x: moeOut, state: &mlpConvState[il], w: ly.mlpConv,
                      dyn: nil, res: ffnInp, out: &cur,
                      channels: W, headDim: W)
        }

        for ip in 0..<s.coreStart {
            runLayer(il: ip, ip: ip, hasMsg: false)
        }

        for d in 0..<W { prelude[d] = cur[d] }
        let preludeBlocks = nBlocks
        let coreLen = s.coreEnd - s.coreStart

        for pass in 0..<s.numPasses {
            var nBank = 0
            if pass > 0 {
                nBank = max(0, nBlocks - (preludeBlocks + 1))
                for b in 0..<nBank {
                    let srcOff = (preludeBlocks + 1 + b) * W
                    let dstOff = b * W
                    for d in 0..<W { bank[dstOff + d] = blocks[srcOff + d] }
                }
                for d in 0..<W {
                    bankOut[d] = cur[d]
                    cur[d] = prelude[d]
                }
                nBlocks = preludeBlocks
            }
            for ip in s.coreStart..<s.coreEnd {
                let il = (pass == 0) ? ip : (s.layers + (pass - 1) * coreLen + (ip - s.coreStart))
                if pass == 0 {
                    runLayer(il: il, ip: ip, hasMsg: false)
                } else {
                    attnResMix(blocks: bank, nBlocks: nBank, cur: bankOut,
                               queries: weights.layers[ip].msgQ!, nQ: 4, normW: nil, applyNorm: false,
                               out: &msgBuf, curNormScratch: &curNormScratch)
                    runLayer(il: il, ip: ip, hasMsg: true)
                }
            }
        }

        for ip in s.coreEnd..<s.layers {
            runLayer(il: ip, ip: ip, hasMsg: false)
        }

        position += 1
        guard computeLogits else { return [] }

        var finalX = [Float](repeating: 0, count: W)
        attnResMix(blocks: blocks, nBlocks: nBlocks, cur: cur,
                   queries: weights.outResQuery, nQ: 1, normW: [weights.outNorm], applyNorm: true,
                   out: &finalX, curNormScratch: &curNormScratch)

        var logitsPad = [Float](repeating: 0, count: s.vocabPad)
        matvec(weights.unembed, finalX, into: &logitsPad)

        var logits = Array(logitsPad.prefix(s.vocabUnpad))
        if weights.logitSoftcap > 0 {
            let cap = weights.logitSoftcap
            let invCap = 1.0 / cap
            for i in 0..<logits.count {
                logits[i] = cap * tanhf(logits[i] * invCap)
            }
        }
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
