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
    private var mropeDelta: Int = 0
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
        fileprivate let idxTailK: [[Float]]
        fileprivate let mropeDelta: Int
    }

    private var mctx0: Int
    private var mctx1: Int
    private var pleState: [Float]
    private var convState: [[Float]]
    private var deltaState: [[Float]]
    private var kCacheQ: [[Int8]]
    private var kCacheS: [[UInt16]]
    private var vCacheQ: [[Int8]]
    private var vCacheS: [[UInt16]]
    private var idxKCacheQ: [[Int8]]
    private var idxKCacheS: [[UInt16]]
    private var idxTailK: [[Float]]
    private var groupScoresScratch: [Float] = []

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
        let kvDim = s.kvHeads * s.headDim
        let kvScales = kvDim >> 5
        self.kCacheQ = full.layers.map { $0.isFullAttention ? [Int8](repeating: 0, count: initCap * kvDim) : [] }
        self.kCacheS = full.layers.map { $0.isFullAttention ? [UInt16](repeating: 0, count: initCap * kvScales) : [] }
        self.vCacheQ = full.layers.map { $0.isFullAttention ? [Int8](repeating: 0, count: initCap * kvDim) : [] }
        self.vCacheS = full.layers.map { $0.isFullAttention ? [UInt16](repeating: 0, count: initCap * kvScales) : [] }
        let idxGroup = max(1, s.idxGroup)
        let initGroups = (initCap + idxGroup - 1) / idxGroup
        let idxScales = max(1, s.idxDim >> 5)
        self.idxKCacheQ = full.layers.map { $0.idxQK != nil ? [Int8](repeating: 0, count: initGroups * s.idxDim) : [] }
        self.idxKCacheS = full.layers.map { $0.idxQK != nil ? [UInt16](repeating: 0, count: initGroups * idxScales) : [] }
        self.idxTailK = full.layers.map { $0.idxQK != nil ? [Float](repeating: 0, count: idxGroup * s.idxDim) : [] }
    }

    private func ensureKVCapacity(_ needed: Int) {
        if needed <= kvCapacity { return }
        let newCap = AntLLMKVDefaults.nextCapacity(current: kvCapacity, needed: needed, maxContext: maxContext)
        let s = weights.shape
        let kvDim = s.kvHeads * s.headDim
        let kvScales = kvDim >> 5
        let validQCount = position * kvDim
        let validSCount = position * kvScales
        let idxGroup = max(1, s.idxGroup)
        let idxScales = max(1, s.idxDim >> 5)
        let newGroups = (newCap + idxGroup - 1) / idxGroup
        let validIdxGroups = position / idxGroup
        let validIdxQCount = validIdxGroups * s.idxDim
        let validIdxSCount = validIdxGroups * idxScales
        for i in 0..<full.layers.count where full.layers[i].isFullAttention {
            do {
                var newKQ = [Int8](repeating: 0, count: newCap * kvDim)
                if validQCount > 0 {
                    kCacheQ[i].withUnsafeBufferPointer { src in
                        newKQ.withUnsafeMutableBufferPointer { dst in dst.baseAddress!.update(from: src.baseAddress!, count: validQCount) }
                    }
                }
                kCacheQ[i] = newKQ
                var newKS = [UInt16](repeating: 0, count: newCap * kvScales)
                if validSCount > 0 {
                    kCacheS[i].withUnsafeBufferPointer { src in
                        newKS.withUnsafeMutableBufferPointer { dst in dst.baseAddress!.update(from: src.baseAddress!, count: validSCount) }
                    }
                }
                kCacheS[i] = newKS
            }
            do {
                var newVQ = [Int8](repeating: 0, count: newCap * kvDim)
                if validQCount > 0 {
                    vCacheQ[i].withUnsafeBufferPointer { src in
                        newVQ.withUnsafeMutableBufferPointer { dst in dst.baseAddress!.update(from: src.baseAddress!, count: validQCount) }
                    }
                }
                vCacheQ[i] = newVQ
                var newVS = [UInt16](repeating: 0, count: newCap * kvScales)
                if validSCount > 0 {
                    vCacheS[i].withUnsafeBufferPointer { src in
                        newVS.withUnsafeMutableBufferPointer { dst in dst.baseAddress!.update(from: src.baseAddress!, count: validSCount) }
                    }
                }
                vCacheS[i] = newVS
            }
            if full.layers[i].idxQK != nil {
                var newIdxKQ = [Int8](repeating: 0, count: newGroups * s.idxDim)
                if validIdxQCount > 0 {
                    idxKCacheQ[i].withUnsafeBufferPointer { src in
                        newIdxKQ.withUnsafeMutableBufferPointer { dst in dst.baseAddress!.update(from: src.baseAddress!, count: validIdxQCount) }
                    }
                }
                idxKCacheQ[i] = newIdxKQ
                var newIdxKS = [UInt16](repeating: 0, count: newGroups * idxScales)
                if validIdxSCount > 0 {
                    idxKCacheS[i].withUnsafeBufferPointer { src in
                        newIdxKS.withUnsafeMutableBufferPointer { dst in dst.baseAddress!.update(from: src.baseAddress!, count: validIdxSCount) }
                    }
                }
                idxKCacheS[i] = newIdxKS
            }
        }
        kvCapacity = newCap
    }

    package func resetKVCapacityForTesting(_ cap: Int) throws {
        guard position == 0 else { throw AntKernelsError.format("cannot set test KV capacity when position != 0") }
        let clamped = min(maxContext, max(1, cap))
        let s = weights.shape
        let kvDim = s.kvHeads * s.headDim
        let kvScales = kvDim >> 5
        let idxGroup = max(1, s.idxGroup)
        let idxScales = max(1, s.idxDim >> 5)
        let groups = (clamped + idxGroup - 1) / idxGroup
        kCacheQ = full.layers.map { $0.isFullAttention ? [Int8](repeating: 0, count: clamped * kvDim) : [] }
        kCacheS = full.layers.map { $0.isFullAttention ? [UInt16](repeating: 0, count: clamped * kvScales) : [] }
        vCacheQ = full.layers.map { $0.isFullAttention ? [Int8](repeating: 0, count: clamped * kvDim) : [] }
        vCacheS = full.layers.map { $0.isFullAttention ? [UInt16](repeating: 0, count: clamped * kvScales) : [] }
        idxKCacheQ = full.layers.map { $0.idxQK != nil ? [Int8](repeating: 0, count: groups * s.idxDim) : [] }
        idxKCacheS = full.layers.map { $0.idxQK != nil ? [UInt16](repeating: 0, count: groups * idxScales) : [] }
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
            if !idxTailK[i].isEmpty { idxTailK[i].withUnsafeMutableBufferPointer { $0.initialize(repeating: 0) } }
        }
        position = 0
        mropeDelta = 0
        prefixTracker.recordReset()
        if kvCapacity > AntLLMKVDefaults.resetShrinkThreshold {
            let initCap = AntLLMKVDefaults.initialCapacity(for: maxContext)
            let kvDim = s.kvHeads * s.headDim
            let kvScales = kvDim >> 5
            let idxGroup = max(1, s.idxGroup)
            let idxScales = max(1, s.idxDim >> 5)
            let initGroups = (initCap + idxGroup - 1) / idxGroup
            kCacheQ = full.layers.map { $0.isFullAttention ? [Int8](repeating: 0, count: initCap * kvDim) : [] }
            kCacheS = full.layers.map { $0.isFullAttention ? [UInt16](repeating: 0, count: initCap * kvScales) : [] }
            vCacheQ = full.layers.map { $0.isFullAttention ? [Int8](repeating: 0, count: initCap * kvDim) : [] }
            vCacheS = full.layers.map { $0.isFullAttention ? [UInt16](repeating: 0, count: initCap * kvScales) : [] }
            idxKCacheQ = full.layers.map { $0.idxQK != nil ? [Int8](repeating: 0, count: initGroups * s.idxDim) : [] }
            idxKCacheS = full.layers.map { $0.idxQK != nil ? [UInt16](repeating: 0, count: initGroups * idxScales) : [] }
            groupScoresScratch = []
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
            deltaState: deltaState,
            idxTailK: idxTailK,
            mropeDelta: mropeDelta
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
        idxTailK = snapshot.idxTailK
        mropeDelta = snapshot.mropeDelta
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

    private static func selectTopKGroups(scores: UnsafeBufferPointer<Float>, count: Int, k: Int) -> [Int] {
        var heapVal = [Float](repeating: 0, count: k)
        var heapIdx = [Int](repeating: 0, count: k)
        for i in 0..<k {
            heapVal[i] = scores[i]
            heapIdx[i] = i
        }
        @inline(__always)
        func isWorse(_ va: Float, _ ia: Int, _ vb: Float, _ ib: Int) -> Bool {
            va < vb || (va == vb && ia > ib)
        }
        @inline(__always)
        func siftDown(_ start: Int) {
            var p = start
            while true {
                let l = 2 * p + 1
                if l >= k { break }
                var worst = l
                let r = l + 1
                if r < k && isWorse(heapVal[r], heapIdx[r], heapVal[l], heapIdx[l]) {
                    worst = r
                }
                if isWorse(heapVal[worst], heapIdx[worst], heapVal[p], heapIdx[p]) {
                    heapVal.swapAt(p, worst)
                    heapIdx.swapAt(p, worst)
                    p = worst
                } else {
                    break
                }
            }
        }
        for i in stride(from: k / 2 - 1, through: 0, by: -1) {
            siftDown(i)
        }
        for g in k..<count {
            let sc = scores[g]
            if sc > heapVal[0] {
                heapVal[0] = sc
                heapIdx[0] = g
                siftDown(0)
            }
        }
        heapIdx.sort()
        return heapIdx
    }

    public func step(tokenId: Int, computeLogits: Bool = true) throws -> [Float] {
        let p = position + mropeDelta
        return try stepInternal(tokenId: tokenId, embeddingOverride: nil, ropePos: (p, p, p), computeLogits: computeLogits)
    }

    package func stepInternal(
        tokenId: Int,
        embeddingOverride: UnsafePointer<Float>?,
        ropePos: (t: Int, h: Int, w: Int),
        computeLogits: Bool
    ) throws -> [Float] {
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
        if let embeddingOverride {
            embRow.withUnsafeMutableBufferPointer { $0.baseAddress!.update(from: embeddingOverride, count: W) }
        } else {
            var embC = full.embed.cMat()
            embRow.withUnsafeMutableBufferPointer { ant_llm_dequant_row(&embC, Int32(tokenId), $0.baseAddress!) }
        }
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
        let hasIdx = s.idxHeads > 0 && s.idxDim > 0 && s.idxGroup > 0 && s.idxBudget > 0
        var idxQKBuf = hasIdx ? [Float](repeating: 0, count: (s.idxHeads + 1) * s.idxDim) : []
        var idxQBuf = hasIdx ? [Float](repeating: 0, count: s.idxHeads * s.idxDim) : []
        var idxMeanK = hasIdx ? [Float](repeating: 0, count: s.idxDim) : []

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
                let kvScaleStride = kvStride >> 5
                let dScales = D >> 5
                let kcOff = pos * kvStride
                let ksOff = pos * kvScaleStride
                for hh in 0..<s.heads {
                    qgBuf.withUnsafeBufferPointer { qgp in
                        qBuf.withUnsafeMutableBufferPointer { qp in
                            let dst = qp.baseAddress! + hh * D
                            ant_llm_rms_norm(qgp.baseAddress! + hh * 2 * D, ly.qNorm!, 0, full.eps, Int32(D), dst)
                            antApplyInterleavedMRoPE(dst, headDim: D, ropeDims: s.ropeDims, invFreq: full.invFreq,
                                                     posT: ropePos.t, posH: ropePos.h, posW: ropePos.w)
                        }
                    }
                }
                var kTmp = [Float](repeating: 0, count: D)
                for kh in 0..<s.kvHeads {
                    kvBuf.withUnsafeBufferPointer { kvp in
                        kTmp.withUnsafeMutableBufferPointer { kt in
                            ant_llm_rms_norm(kvp.baseAddress! + kh * D, ly.kNorm!, 0, full.eps, Int32(D), kt.baseAddress!)
                            antApplyInterleavedMRoPE(kt.baseAddress!, headDim: D, ropeDims: s.ropeDims, invFreq: full.invFreq,
                                                     posT: ropePos.t, posH: ropePos.h, posW: ropePos.w)
                            kCacheQ[i].withUnsafeMutableBufferPointer { kqp in
                                kCacheS[i].withUnsafeMutableBufferPointer { ksp in
                                    ant_llm_q8_quantize(kt.baseAddress!, Int32(D),
                                                        kqp.baseAddress! + kcOff + kh * D,
                                                        ksp.baseAddress! + ksOff + kh * dScales)
                                }
                            }
                        }
                        vCacheQ[i].withUnsafeMutableBufferPointer { vqp in
                            vCacheS[i].withUnsafeMutableBufferPointer { vsp in
                                ant_llm_q8_quantize(kvp.baseAddress! + (s.kvHeads + kh) * D, Int32(D),
                                                    vqp.baseAddress! + kcOff + kh * D,
                                                    vsp.baseAddress! + ksOff + kh * dScales)
                            }
                        }
                    }
                }
                let scale = 1.0 / sqrtf(Float(D))
                let seqLen = pos + 1
                var sparsePositions: [Int]? = nil
                if let idxQK = ly.idxQK, let idxQNorm = ly.idxQNorm, let idxKNorm = ly.idxKNorm {
                    let iH = s.idxHeads, iD = s.idxDim, G = s.idxGroup, budgetG = s.idxBudget / G
                    let iScales = iD >> 5
                    matvec(idxQK, mixBuf, into: &idxQKBuf)
                    let slotOff = (pos % G) * iD
                    let ikOff = iH * iD
                    for d in 0..<iD {
                        idxTailK[i][slotOff + d] = idxQKBuf[ikOff + d]
                    }
                    if seqLen % G == 0 {
                        let g = pos / G
                        let invG = 1.0 / Float(G)
                        for d in 0..<iD {
                            var sum: Float = 0
                            for j in 0..<G { sum += idxTailK[i][j * iD + d] }
                            idxMeanK[d] = sum * invG
                        }
                        var idxKTmp = [Float](repeating: 0, count: iD)
                        idxMeanK.withUnsafeBufferPointer { mp in
                            idxKTmp.withUnsafeMutableBufferPointer { kt in
                                ant_llm_rms_norm(mp.baseAddress!, idxKNorm, 0, full.eps, Int32(iD), kt.baseAddress!)
                                ant_llm_rope_apply(kt.baseAddress!, Int32(iD), Int32(s.ropeDims), full.invFreq, Int32(g * G))
                                idxKCacheQ[i].withUnsafeMutableBufferPointer { kqp in
                                    idxKCacheS[i].withUnsafeMutableBufferPointer { ksp in
                                        ant_llm_q8_quantize(kt.baseAddress!, Int32(iD),
                                                            kqp.baseAddress! + g * iD,
                                                            ksp.baseAddress! + g * iScales)
                                    }
                                }
                            }
                        }
                    }
                    let complete = seqLen / G
                    if complete > budgetG {
                        idxQKBuf.withUnsafeBufferPointer { qkp in
                            idxQBuf.withUnsafeMutableBufferPointer { iqp in
                                for ih in 0..<iH {
                                    let dst = iqp.baseAddress! + ih * iD
                                    ant_llm_rms_norm(qkp.baseAddress! + ih * iD, idxQNorm, 0, full.eps, Int32(iD), dst)
                                    ant_llm_rope_apply(dst, Int32(iD), Int32(s.ropeDims), full.invFreq, Int32(pos))
                                }
                            }
                        }
                        let idxScale = 1.0 / sqrtf(Float(iD))
                        if groupScoresScratch.count < complete {
                            groupScoresScratch = [Float](repeating: 0, count: max(complete, groupScoresScratch.count * 2))
                        }
                        idxQBuf.withUnsafeBufferPointer { iqp in
                            idxKCacheQ[i].withUnsafeBufferPointer { kqp in
                                idxKCacheS[i].withUnsafeBufferPointer { ksp in
                                    groupScoresScratch.withUnsafeMutableBufferPointer { sp in
                                        let qBase = iqp.baseAddress!
                                        let kqBase = kqp.baseAddress!
                                        let ksBase = ksp.baseAddress!
                                        let sBase = sp.baseAddress!
                                        if threads > 1 && complete >= 256 {
                                            let slices = (complete + 63) / 64
                                            pool.parallelFor(slices) { a, b in
                                                let g0 = a * 64
                                                let g1 = min(complete, b * 64)
                                                if g0 < g1 {
                                                    ant_llm_idx_score_range_q8(qBase, kqBase, ksBase, sBase, Int32(g0), Int32(g1),
                                                                               Int32(iH), Int32(iD), idxScale)
                                                }
                                            }
                                        } else {
                                            ant_llm_idx_score_range_q8(qBase, kqBase, ksBase, sBase, 0, Int32(complete),
                                                                       Int32(iH), Int32(iD), idxScale)
                                        }
                                    }
                                }
                            }
                        }
                        let selGroups = groupScoresScratch.withUnsafeBufferPointer {
                            Self.selectTopKGroups(scores: $0, count: complete, k: budgetG)
                        }
                        let tailStart = complete * G
                        var attPos = [Int]()
                        attPos.reserveCapacity(budgetG * G + (seqLen - tailStart))
                        for g in selGroups {
                            let base = g * G
                            for j in 0..<G { attPos.append(base + j) }
                        }
                        for p in tailStart..<seqLen { attPos.append(p) }
                        sparsePositions = attPos
                    }
                }
                qBuf.withUnsafeBufferPointer { qp in
                    kCacheQ[i].withUnsafeBufferPointer { kqp in
                        kCacheS[i].withUnsafeBufferPointer { ksp in
                            vCacheQ[i].withUnsafeBufferPointer { vqp in
                                vCacheS[i].withUnsafeBufferPointer { vsp in
                                    qgBuf.withUnsafeBufferPointer { qgp in
                                        attOut.withUnsafeMutableBufferPointer { aop in
                                            let qPtr = qp.baseAddress!
                                            let kqPtr = kqp.baseAddress!
                                            let ksPtr = ksp.baseAddress!
                                            let vqPtr = vqp.baseAddress!
                                            let vsPtr = vsp.baseAddress!
                                            let qgPtr = qgp.baseAddress!
                                            let aPtr = aop.baseAddress!
                                            let attCount = sparsePositions?.count ?? seqLen
                                            let doHead: (Int, Int) -> Void = { ha, hb in
                                                for hh in ha..<hb {
                                                    let kh = hh / gqa
                                                    let qOff = hh * D
                                                    let outH = aPtr + qOff
                                                    for d in 0..<D { outH[d] = 0 }
                                                    var mx = -Float.infinity
                                                    var lsum: Float = 0
                                                    if let attPos = sparsePositions {
                                                        for idx in 0..<attCount {
                                                            let p = attPos[idx]
                                                            let kqOff = p * kvStride + kh * D
                                                            let ksOff = p * kvScaleStride + kh * dScales
                                                            let sc = ant_llm_q8_dot(qPtr + qOff, kqPtr + kqOff, ksPtr + ksOff, Int32(D)) * scale
                                                            let mn = max(mx, sc)
                                                            let corr = mx == -Float.infinity ? 0 : expf(mx - mn)
                                                            let e = expf(sc - mn)
                                                            if corr != 1.0 && lsum > 0 {
                                                                for d in 0..<D { outH[d] *= corr }
                                                            }
                                                            ant_llm_q8_axpy(outH, e, vqPtr + kqOff, vsPtr + ksOff, Int32(D))
                                                            lsum = lsum * corr + e
                                                            mx = mn
                                                        }
                                                    } else {
                                                        for p in 0..<seqLen {
                                                            let kqOff = p * kvStride + kh * D
                                                            let ksOff = p * kvScaleStride + kh * dScales
                                                            let sc = ant_llm_q8_dot(qPtr + qOff, kqPtr + kqOff, ksPtr + ksOff, Int32(D)) * scale
                                                            let mn = max(mx, sc)
                                                            let corr = mx == -Float.infinity ? 0 : expf(mx - mn)
                                                            let e = expf(sc - mn)
                                                            if corr != 1.0 && lsum > 0 {
                                                                for d in 0..<D { outH[d] *= corr }
                                                            }
                                                            ant_llm_q8_axpy(outH, e, vqPtr + kqOff, vsPtr + ksOff, Int32(D))
                                                            lsum = lsum * corr + e
                                                            mx = mn
                                                        }
                                                    }
                                                    let inv = 1.0 / lsum
                                                    let gOff = hh * 2 * D + D
                                                    for d in 0..<D { outH[d] = (outH[d] * inv) * Self.sigmoid(qgPtr[gOff + d]) }
                                                }
                                            }
                                            if threads > 1 && attCount >= 16 {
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

    public func generate(multimodal input: AntLLMMultimodalInput, maxTokens: Int, sampling: Sampling = .greedy,
                         stop: Set<Int>? = nil, resetCache: Bool = true,
                         onToken: ((Int) -> Bool)? = nil) throws -> Generation {
        if input.spans.isEmpty && input.mropePositionIDs == nil && input.mropePositionDelta == (resetCache ? 0 : mropeDelta) {
            return try generate(prompt: input.tokens, maxTokens: maxTokens, sampling: sampling,
                                stop: stop, resetCache: resetCache, onToken: onToken)
        }
        guard !input.tokens.isEmpty else { throw AntKernelsError.format("an empty prompt") }
        let basePos = resetCache ? 0 : position
        guard maxTokens >= 0, basePos + input.tokens.count + maxTokens <= maxContext else {
            throw AntKernelsError.format("\(basePos + input.tokens.count) prompt tokens + \(maxTokens) decode exceeds context \(maxContext)")
        }
        let W = weights.shape.width
        let lookup = try antBuildMultimodalSpanLookup(input, width: W)
        if resetCache { reset() }
        let stops = stop ?? [weights.shape.eos]
        var picker = Picker(sampling)
        var out: [Int] = []
        var stopped = false

        let t0 = ant_now()
        ensureKVCapacity(position + input.tokens.count)
        let n = input.tokens.count
        let mrope = input.mropePositionIDs
        var logits: [Float] = []
        try pool.withCaller {
            for (idx, tok) in input.tokens.enumerated() {
                let isLast = idx == n - 1
                let rp: (Int, Int, Int)
                if let mrope {
                    rp = (Int(mrope[idx]), Int(mrope[n + idx]), Int(mrope[2 * n + idx]))
                } else {
                    let p = position + mropeDelta
                    rp = (p, p, p)
                }
                if let hit = lookup[idx] {
                    logits = try input.spans[hit.spanIndex].embeddings.withUnsafeBufferPointer { ep in
                        try stepInternal(tokenId: tok, embeddingOverride: ep.baseAddress! + hit.rowInSpan * W,
                                         ropePos: rp, computeLogits: isLast)
                    }
                } else {
                    logits = try stepInternal(tokenId: tok, embeddingOverride: nil, ropePos: rp, computeLogits: isLast)
                }
            }
        }
        mropeDelta = input.mropePositionDelta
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
        return Generation(tokens: out, stopped: stopped, promptTokens: input.tokens.count,
                          prefillSeconds: t1 - t0, decodeSeconds: ant_now() - t1)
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
        ensureKVCapacity(position + prompt.count)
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
