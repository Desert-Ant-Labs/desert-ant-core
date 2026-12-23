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

public struct Qwen35MTPStats: Sendable {
    public let tokens: [Int]
    public let prefillSeconds: Double
    public let decodeSeconds: Double
    public let draftSeconds: Double
    public let verifySeconds: Double
    public let totalRounds: Int
    public let totalDrafted: Int
    public let totalAccepted: Int
    /// Whether the model picked a stop token, as `Generation.stopped` says.
    public var stopped: Bool = false
    public var tokensPerRound: Double { totalRounds > 0 ? Double(totalAccepted + totalRounds) / Double(totalRounds) : 1.0 }
    public var acceptanceRate: Double { totalDrafted > 0 ? Double(totalAccepted) / Double(totalDrafted) : 0.0 }
}

public final class Qwen35Model: @unchecked Sendable {
    public let weights: Qwen35Weights
    public let threads: Int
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
        fileprivate let convState: [[Float]]
        fileprivate let deltaState: [[Float]]
        fileprivate let mropeDelta: Int
    }

    // Double-buffered DeltaNet / Conv1D state for zero-cost ping-pong MTP rollback
    private var curBuf: Int = 0
    private var convState: [[[Float]]]   // [2][layers][hist * qkvr]
    private var deltaState: [[[Float]]]  // [2][layers][vh * dv * dk]
    private var kCache: [[Float]]
    private var vCache: [[Float]]

    // MTP KV cache (allocated lazily when MTP is used)
    private var mtpKCache: [Float] = []
    private var mtpVCache: [Float] = []

    // Reusable single-step scratch buffers (zero per-token / per-layer heap allocations)
    private var hBuf: [Float]
    private var hnBuf: [Float]
    private var qkvBuf: [Float]
    private var convOutBuf: [Float]
    private var zBuf: [Float]
    private var baBuf: [Float]
    private var deltaOutBuf: [Float]
    private var gnormTmpBuf: [Float]
    private var qgBuf: [Float]
    private var kvBuf: [Float]
    private var qBuf: [Float]
    private var attOutBuf: [Float]
    private var guBuf: [Float]
    private var mlpBuf: [Float]
    private var scoresBuf: [Float]
    private var xqBuf: [Int8]
    private var xsBuf: [Float]

    public init(path: String, context: Int = 2048, threads: Int = 0) throws {
        let w = try Qwen35Weights(path: path)
        self.weights = w
        let n = threads > 0 ? threads : max(1, Int(ant_cpu_big_cores()))
        self.pool = Pool(threads: n)
        self.threads = pool.threads
        let ctx = min(max(1, context), w.shape.maxPositions)
        self.maxContext = ctx
        let initCap = AntLLMKVDefaults.initialCapacity(for: ctx)
        self.kvCapacity = initCap

        let s = w.shape
        let kd = s.linKHeads * s.linKDim, vd = s.linVHeads * s.linVDim, qkvr = 2 * kd + vd
        let convLayer: [[Float]] = w.layers.map { $0.isFullAttention ? [] : [Float](repeating: 0, count: max(0, s.convKernel - 1) * qkvr) }
        let deltaLayer: [[Float]] = w.layers.map { $0.isFullAttention ? [] : [Float](repeating: 0, count: s.linVHeads * s.linVDim * s.linKDim) }
        self.convState = [convLayer, w.hasMTP ? convLayer : []]
        self.deltaState = [deltaLayer, w.hasMTP ? deltaLayer : []]
        self.kCache = w.layers.map { $0.isFullAttention ? [Float](repeating: 0, count: initCap * s.kvHeads * s.headDim) : [] }
        self.vCache = w.layers.map { $0.isFullAttention ? [Float](repeating: 0, count: initCap * s.kvHeads * s.headDim) : [] }

        let W = s.width, D = s.headDim
        let maxCols = max(2 * W, max(vd, max(s.heads * D, s.ff)))
        self.hBuf = [Float](repeating: 0, count: W)
        self.hnBuf = [Float](repeating: 0, count: W)
        self.qkvBuf = [Float](repeating: 0, count: qkvr)
        self.convOutBuf = [Float](repeating: 0, count: qkvr)
        self.zBuf = [Float](repeating: 0, count: vd)
        self.baBuf = [Float](repeating: 0, count: 2 * s.linVHeads)
        self.deltaOutBuf = [Float](repeating: 0, count: vd)
        self.gnormTmpBuf = [Float](repeating: 0, count: s.linVDim)
        self.qgBuf = [Float](repeating: 0, count: 2 * s.heads * D)
        self.kvBuf = [Float](repeating: 0, count: 2 * s.kvHeads * D)
        self.qBuf = [Float](repeating: 0, count: s.heads * D)
        self.attOutBuf = [Float](repeating: 0, count: s.heads * D)
        self.guBuf = [Float](repeating: 0, count: 2 * s.ff)
        self.mlpBuf = [Float](repeating: 0, count: s.ff)
        self.scoresBuf = [Float](repeating: 0, count: s.heads * initCap)
        self.xqBuf = [Int8](repeating: 0, count: maxCols)
        self.xsBuf = [Float](repeating: 0, count: max(1, maxCols / 32))
    }

    private func ensureKVCapacity(_ needed: Int) {
        if needed <= kvCapacity { return }
        let newCap = AntLLMKVDefaults.nextCapacity(current: kvCapacity, needed: needed, maxContext: maxContext)
        let s = weights.shape
        let kvDim = s.kvHeads * s.headDim
        let validCount = position * kvDim
        for i in 0..<weights.layers.count where weights.layers[i].isFullAttention {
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
        if !mtpKCache.isEmpty {
            var newMK = [Float](repeating: 0, count: newCap * kvDim)
            var newMV = [Float](repeating: 0, count: newCap * kvDim)
            let mtpCopy = min(validCount, mtpKCache.count)
            if mtpCopy > 0 {
                mtpKCache.withUnsafeBufferPointer { src in
                    newMK.withUnsafeMutableBufferPointer { dst in
                        dst.baseAddress!.update(from: src.baseAddress!, count: mtpCopy)
                    }
                }
                mtpVCache.withUnsafeBufferPointer { src in
                    newMV.withUnsafeMutableBufferPointer { dst in
                        dst.baseAddress!.update(from: src.baseAddress!, count: mtpCopy)
                    }
                }
            }
            mtpKCache = newMK
            mtpVCache = newMV
        }
        if scoresBuf.count < s.heads * newCap {
            scoresBuf = [Float](repeating: 0, count: s.heads * newCap)
        }
        kvCapacity = newCap
    }

    /// Tests only: generateMTP calls it after each verify pass with the position of the pass's first row, the tokens
    /// it verified and their logits, one row of vocab floats per token.
    package var verifyRowsObserverForTesting: ((Int, [Int], UnsafeBufferPointer<Float>) -> Void)?

    package func resetKVCapacityForTesting(_ cap: Int) throws {
        guard position == 0 else { throw AntKernelsError.format("cannot set test KV capacity when position != 0") }
        let clamped = min(maxContext, max(1, cap))
        let s = weights.shape
        let kvDim = s.kvHeads * s.headDim
        kCache = weights.layers.map { $0.isFullAttention ? [Float](repeating: 0, count: clamped * kvDim) : [] }
        vCache = weights.layers.map { $0.isFullAttention ? [Float](repeating: 0, count: clamped * kvDim) : [] }
        if !mtpKCache.isEmpty {
            mtpKCache = [Float](repeating: 0, count: clamped * kvDim)
            mtpVCache = [Float](repeating: 0, count: clamped * kvDim)
        }
        scoresBuf = [Float](repeating: 0, count: s.heads * clamped)
        kvCapacity = clamped
    }

    public func reset() {
        curBuf = 0
        for b in 0..<convState.count where !convState[b].isEmpty {
            for i in 0..<weights.layers.count {
                if !convState[b][i].isEmpty { convState[b][i].withUnsafeMutableBufferPointer { $0.initialize(repeating: 0) } }
                if !deltaState[b][i].isEmpty { deltaState[b][i].withUnsafeMutableBufferPointer { $0.initialize(repeating: 0) } }
            }
        }
        position = 0
        mropeDelta = 0
        prefixTracker.recordReset()
        if kvCapacity > AntLLMKVDefaults.resetShrinkThreshold {
            let initCap = AntLLMKVDefaults.initialCapacity(for: maxContext)
            let s = weights.shape
            let kvDim = s.kvHeads * s.headDim
            kCache = weights.layers.map { $0.isFullAttention ? [Float](repeating: 0, count: initCap * kvDim) : [] }
            vCache = weights.layers.map { $0.isFullAttention ? [Float](repeating: 0, count: initCap * kvDim) : [] }
            if !mtpKCache.isEmpty {
                mtpKCache = [Float](repeating: 0, count: initCap * kvDim)
                mtpVCache = [Float](repeating: 0, count: initCap * kvDim)
            }
            scoresBuf = [Float](repeating: 0, count: s.heads * initCap)
            kvCapacity = initCap
        }
    }

    public func savePrefixSnapshot() -> PrefixSnapshot {
        PrefixSnapshot(
            position: position,
            modelID: ObjectIdentifier(self),
            epoch: prefixTracker.epoch,
            createdSeq: prefixTracker.branchSeq,
            convState: convState[curBuf],
            deltaState: deltaState[curBuf],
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
        curBuf = 0
        convState[0] = snapshot.convState
        deltaState[0] = snapshot.deltaState
        mropeDelta = snapshot.mropeDelta
        position = snapshot.position
        prefixTracker.recordRewind(to: snapshot.position)
    }

    private func matmul(_ mat: AntLLMMatrix, _ x: UnsafePointer<Float>, n: Int,
                        into y: UnsafeMutablePointer<Float>, ldy: Int,
                        xq: UnsafeMutablePointer<Int8>, xs: UnsafeMutablePointer<Float>,
                        accumulate: Bool = false, rowLimit: Int? = nil, rowwise: Bool = false) {
        var cm = mat.cMat()
        let rows = min(mat.rows, rowLimit ?? mat.rows)
        let acc: Int32 = accumulate ? 1 : 0
        // MTP verify rows go row-wise so each one equals the one-token step bit for bit; prefill keeps the batched path.
        let mul = rowwise ? ant_llm_matmul_rows_q8x_rowwise : ant_llm_matmul_rows_q8x
        if rowwise {
            ant_llm_quant_x_rowwise(x, Int32(n), Int32(mat.cols), xq, xs)
        } else {
            ant_llm_quant_x(x, Int32(n), Int32(mat.cols), xq, xs)
        }
        if threads == 1 || rows < 64 {
            mul(&cm, x, xq, xs, Int32(n), y, Int32(ldy), 0, Int32(rows), acc)
        } else {
            let align = 32
            let slices = (rows + align - 1) / align
            pool.parallelFor(slices) { a, b in
                let r0 = a * align, r1 = min(rows, b * align)
                if r0 < r1 {
                    var local = cm
                    mul(&local, x, xq, xs, Int32(n), y, Int32(ldy), Int32(r0), Int32(r1), acc)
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

    private func runDeltaParallel(convOut: UnsafePointer<Float>, ba: UnsafePointer<Float>,
                                  ly: Qwen35Weights.Layer, state: UnsafeMutablePointer<Float>,
                                  out: UnsafeMutablePointer<Float>) {
        let s = weights.shape
        let kd = s.linKHeads * s.linKDim
        let qPtr = convOut
        let kPtr = qPtr + kd
        let vPtr = kPtr + kd
        let betaPtr = ba
        let alphaPtr = betaPtr + s.linVHeads
        if threads == 1 {
            ant_llm_delta_step_range(qPtr, kPtr, vPtr, betaPtr, alphaPtr,
                                     ly.decay!, ly.dtBias!, Int32(s.linKHeads), Int32(s.linVHeads),
                                     Int32(s.linKDim), Int32(s.linVDim), state, out, 0, Int32(s.linVHeads))
        } else {
            pool.parallelFor(s.linVHeads) { vh0, vh1 in
                ant_llm_delta_step_range(qPtr, kPtr, vPtr, betaPtr, alphaPtr,
                                         ly.decay!, ly.dtBias!, Int32(s.linKHeads), Int32(s.linVHeads),
                                         Int32(s.linKDim), Int32(s.linVDim), state, out, Int32(vh0), Int32(vh1))
            }
        }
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

        let W = s.width, kd = s.linKHeads * s.linKDim, vd = s.linVHeads * s.linVDim, qkvr = 2 * kd + vd
        let D = s.headDim
        if let embeddingOverride {
            hBuf.withUnsafeMutableBufferPointer { $0.baseAddress!.update(from: embeddingOverride, count: W) }
        } else {
            var embedC = weights.embed.cMat()
            hBuf.withUnsafeMutableBufferPointer { ant_llm_dequant_row(&embedC, Int32(tokenId), $0.baseAddress!) }
        }

        let pos = position
        let cb = curBuf
        for (i, ly) in weights.layers.enumerated() {
            hBuf.withUnsafeBufferPointer { hp in
                hnBuf.withUnsafeMutableBufferPointer { hnp in
                    ant_llm_rms_norm(hp.baseAddress!, ly.norm1, 0, weights.eps, Int32(W), hnp.baseAddress!)
                }
            }

            if !ly.isFullAttention {
                matvec(ly.qkv!, hnBuf, into: &qkvBuf)
                matvec(ly.z!, hnBuf, into: &zBuf)
                matvec(ly.ba!, hnBuf, into: &baBuf)

                qkvBuf.withUnsafeBufferPointer { qp in
                    convState[cb][i].withUnsafeMutableBufferPointer { sp in
                        convOutBuf.withUnsafeMutableBufferPointer { op in
                            ant_llm_conv1d_silu_step(qp.baseAddress!, sp.baseAddress!, ly.conv!, Int32(qkvr), Int32(s.convKernel), op.baseAddress!)
                        }
                    }
                }

                convOutBuf.withUnsafeBufferPointer { cp in
                    baBuf.withUnsafeBufferPointer { bap in
                        deltaState[cb][i].withUnsafeMutableBufferPointer { sp in
                            deltaOutBuf.withUnsafeMutableBufferPointer { op in
                                runDeltaParallel(convOut: cp.baseAddress!, ba: bap.baseAddress!,
                                                 ly: ly, state: sp.baseAddress!, out: op.baseAddress!)
                            }
                        }
                    }
                }

                for vh in 0..<s.linVHeads {
                    let off = vh * s.linVDim
                    deltaOutBuf.withUnsafeBufferPointer { dp in
                        gnormTmpBuf.withUnsafeMutableBufferPointer { tp in
                            ant_llm_rms_norm(dp.baseAddress! + off, ly.gnorm!, 0, weights.eps, Int32(s.linVDim), tp.baseAddress!)
                        }
                    }
                    for d in 0..<s.linVDim {
                        let zv = zBuf[off + d]
                        deltaOutBuf[off + d] = gnormTmpBuf[d] * (zv / (1.0 + expf(-zv)))
                    }
                }
                matvec(ly.out!, deltaOutBuf, into: &hBuf, accumulate: true)
            } else {
                matvec(ly.q!, hnBuf, into: &qgBuf)
                matvec(ly.kv!, hnBuf, into: &kvBuf)

                for hi in 0..<s.heads {
                    let srcOff = hi * 2 * D
                    let dstOff = hi * D
                    qgBuf.withUnsafeBufferPointer { qgp in
                        qBuf.withUnsafeMutableBufferPointer { qp in
                            ant_llm_rms_norm(qgp.baseAddress! + srcOff, ly.qNorm!, 0, weights.eps, Int32(D), qp.baseAddress! + dstOff)
                            if s.ropeDims > 0 {
                                antApplyInterleavedMRoPE(qp.baseAddress! + dstOff, headDim: D, ropeDims: s.ropeDims, invFreq: weights.invFreq,
                                                         posT: ropePos.t, posH: ropePos.h, posW: ropePos.w)
                            }
                        }
                    }
                }
                for kvh in 0..<s.kvHeads {
                    let kSrc = kvh * D
                    let vSrc = (s.kvHeads + kvh) * D
                    let cacheOff = (pos * s.kvHeads + kvh) * D
                    kvBuf.withUnsafeBufferPointer { kvp in
                        kCache[i].withUnsafeMutableBufferPointer { kp in
                            ant_llm_rms_norm(kvp.baseAddress! + kSrc, ly.kNorm!, 0, weights.eps, Int32(D), kp.baseAddress! + cacheOff)
                            if s.ropeDims > 0 {
                                antApplyInterleavedMRoPE(kp.baseAddress! + cacheOff, headDim: D, ropeDims: s.ropeDims, invFreq: weights.invFreq,
                                                         posT: ropePos.t, posH: ropePos.h, posW: ropePos.w)
                            }
                        }
                        vCache[i].withUnsafeMutableBufferPointer { vp in
                            (vp.baseAddress! + cacheOff).update(from: kvp.baseAddress! + vSrc, count: D)
                        }
                    }
                }

                let scale = 1.0 / sqrtf(Float(D))
                let span = pos + 1
                qBuf.withUnsafeBufferPointer { qp in
                    kCache[i].withUnsafeBufferPointer { kp in
                        vCache[i].withUnsafeBufferPointer { vp in
                            qgBuf.withUnsafeBufferPointer { qgp in
                                attOutBuf.withUnsafeMutableBufferPointer { aop in
                                    scoresBuf.withUnsafeMutableBufferPointer { sp in
                                        if threads == 1 || span < 32 {
                                            ant_llm_attn_decode_range(qp.baseAddress!, kp.baseAddress!, vp.baseAddress!, qgp.baseAddress!,
                                                                      aop.baseAddress!, sp.baseAddress!,
                                                                      Int32(s.heads), Int32(s.kvHeads), Int32(D),
                                                                      0, Int32(span), Int32(kvCapacity), scale, 0, Int32(s.heads))
                                        } else {
                                            pool.parallelFor(s.heads) { h0, h1 in
                                                ant_llm_attn_decode_range(qp.baseAddress!, kp.baseAddress!, vp.baseAddress!, qgp.baseAddress!,
                                                                          aop.baseAddress!, sp.baseAddress!,
                                                                          Int32(s.heads), Int32(s.kvHeads), Int32(D),
                                                                          0, Int32(span), Int32(kvCapacity), scale, Int32(h0), Int32(h1))
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
                matvec(ly.o!, attOutBuf, into: &hBuf, accumulate: true)
            }

            hBuf.withUnsafeBufferPointer { hp in
                hnBuf.withUnsafeMutableBufferPointer { hnp in
                    ant_llm_rms_norm(hp.baseAddress!, ly.norm2, 0, weights.eps, Int32(W), hnp.baseAddress!)
                }
            }
            matvec(ly.gateUp, hnBuf, into: &guBuf)
            guBuf.withUnsafeBufferPointer { gp in
                mlpBuf.withUnsafeMutableBufferPointer { mp in
                    ant_llm_swiglu(gp.baseAddress!, mp.baseAddress!, 1, Int32(s.ff))
                }
            }
            matvec(ly.down, mlpBuf, into: &hBuf, accumulate: true)
        }

        position += 1
        guard computeLogits else { return [] }

        hBuf.withUnsafeBufferPointer { hp in
            hnBuf.withUnsafeMutableBufferPointer { hnp in
                ant_llm_rms_norm(hp.baseAddress!, weights.finalNorm, 0, weights.eps, Int32(W), hnp.baseAddress!)
            }
        }
        var logits = [Float](repeating: 0, count: s.vocab)
        matvec(weights.head, hnBuf, into: &logits)
        return logits
    }

    // Batched forward pass for prefill (T up to 128) and MTP verification (T = K + 1).
    // When targetStateBuf != nil (MTP verify): copies curBuf -> targetBuf before updating, and saves qkv/conv/ba for rollback.
    private func stepBatch(_ tokens: [Int], computeLastLogits: Bool,
                           saveAllHidden: UnsafeMutablePointer<Float>? = nil,
                           targetStateBuf: Int? = nil,
                           qkvSave: UnsafeMutablePointer<[Float]>? = nil,
                           convSave: UnsafeMutablePointer<[Float]>? = nil,
                           baSave: UnsafeMutablePointer<[Float]>? = nil) throws -> [Float] {
        let T = tokens.count
        if T == 1 && saveAllHidden == nil && targetStateBuf == nil {
            return try step(tokenId: tokens[0], computeLogits: computeLastLogits)
        }
        let s = weights.shape
        guard position + T <= maxContext else {
            throw AntKernelsError.format("position \(position) + \(T) exceeds context limit \(maxContext)")
        }
        ensureKVCapacity(position + T)

        let W = s.width, kd = s.linKHeads * s.linKDim, vd = s.linVHeads * s.linVDim, qkvr = 2 * kd + vd
        let D = s.headDim, qDim = s.heads * D
        let pos0 = position
        let srcBuf = curBuf
        let dstBuf = targetStateBuf ?? curBuf
        let rowwise = targetStateBuf != nil

        var h = [Float](repeating: 0, count: T * W)
        var hn = [Float](repeating: 0, count: T * W)
        var qkv = [Float](repeating: 0, count: T * qkvr)
        var convOut = [Float](repeating: 0, count: T * qkvr)
        var z = [Float](repeating: 0, count: T * vd)
        var ba = [Float](repeating: 0, count: T * 2 * s.linVHeads)
        var deltaOut = [Float](repeating: 0, count: T * vd)
        var qg = [Float](repeating: 0, count: T * 2 * qDim)
        var kv = [Float](repeating: 0, count: T * 2 * s.kvHeads * D)
        var qOnly = [Float](repeating: 0, count: T * qDim)
        var att = [Float](repeating: 0, count: T * qDim)
        var gu = [Float](repeating: 0, count: T * 2 * s.ff)
        var mlp = [Float](repeating: 0, count: T * s.ff)

        let maxCols = max(W, max(vd, max(qDim, s.ff)))
        let np = (T + 1) / 2
        let nTiles = (np + 3) / 4
        var xq = [Int8](repeating: 0, count: nTiles * (maxCols / 32) * 256)
        var xs = [Float](repeating: 0, count: nTiles * (maxCols / 32) * 8)

        for tok in tokens {
            guard tok >= 0 && tok < s.vocab else {
                throw AntKernelsError.format("token \(tok) outside vocab 0..<\(s.vocab)")
            }
        }
        var embedC = weights.embed.cMat()
        h.withUnsafeMutableBufferPointer { hp in
            for t in 0..<T {
                ant_llm_dequant_row(&embedC, Int32(tokens[t]), hp.baseAddress! + t * W)
            }
        }

        for (i, ly) in weights.layers.enumerated() {
            h.withUnsafeBufferPointer { hp in
                hn.withUnsafeMutableBufferPointer { hnp in
                    for t in 0..<T {
                        ant_llm_rms_norm(hp.baseAddress! + t * W, ly.norm1, 0, weights.eps, Int32(W), hnp.baseAddress! + t * W)
                    }
                }
            }

            if !ly.isFullAttention {
                hn.withUnsafeBufferPointer { hnp in
                    xq.withUnsafeMutableBufferPointer { xqp in
                        xs.withUnsafeMutableBufferPointer { xsp in
                            qkv.withUnsafeMutableBufferPointer { qp in
                                matmul(ly.qkv!, hnp.baseAddress!, n: T, into: qp.baseAddress!, ldy: qkvr, xq: xqp.baseAddress!, xs: xsp.baseAddress!, rowwise: rowwise)
                            }
                            z.withUnsafeMutableBufferPointer { zp in
                                matmul(ly.z!, hnp.baseAddress!, n: T, into: zp.baseAddress!, ldy: vd, xq: xqp.baseAddress!, xs: xsp.baseAddress!, rowwise: rowwise)
                            }
                            ba.withUnsafeMutableBufferPointer { bap in
                                matmul(ly.ba!, hnp.baseAddress!, n: T, into: bap.baseAddress!, ldy: 2 * s.linVHeads, xq: xqp.baseAddress!, xs: xsp.baseAddress!, rowwise: rowwise)
                            }
                        }
                    }
                }

                if dstBuf != srcBuf {
                    convState[srcBuf][i].withUnsafeBufferPointer { sp in
                        convState[dstBuf][i].withUnsafeMutableBufferPointer { dp in
                            dp.baseAddress!.update(from: sp.baseAddress!, count: sp.count)
                        }
                    }
                }

                qkv.withUnsafeBufferPointer { qp in
                    convOut.withUnsafeMutableBufferPointer { cp in
                        convState[dstBuf][i].withUnsafeMutableBufferPointer { sp in
                            for t in 0..<T {
                                ant_llm_conv1d_silu_step(qp.baseAddress! + t * qkvr, sp.baseAddress!, ly.conv!,
                                                         Int32(qkvr), Int32(s.convKernel), cp.baseAddress! + t * qkvr)
                            }
                        }
                    }
                }

                if let qkvSave { qkvSave[i] = qkv }
                if let convSave { convSave[i] = convOut }
                if let baSave { baSave[i] = ba }

                convOut.withUnsafeBufferPointer { cp in
                    ba.withUnsafeBufferPointer { bap in
                        deltaOut.withUnsafeMutableBufferPointer { op in
                            if dstBuf == srcBuf {
                                deltaState[dstBuf][i].withUnsafeMutableBufferPointer { sp in
                                    if threads == 1 {
                                        ant_llm_delta_batch_range(cp.baseAddress!, bap.baseAddress!, ly.decay!, ly.dtBias!,
                                                                  Int32(T), Int32(s.linKHeads), Int32(s.linVHeads),
                                                                  Int32(s.linKDim), Int32(s.linVDim), Int32(qkvr),
                                                                  sp.baseAddress!, sp.baseAddress!, op.baseAddress!,
                                                                  0, Int32(s.linVHeads))
                                    } else {
                                        pool.parallelFor(s.linVHeads) { vh0, vh1 in
                                            ant_llm_delta_batch_range(cp.baseAddress!, bap.baseAddress!, ly.decay!, ly.dtBias!,
                                                                      Int32(T), Int32(s.linKHeads), Int32(s.linVHeads),
                                                                      Int32(s.linKDim), Int32(s.linVDim), Int32(qkvr),
                                                                      sp.baseAddress!, sp.baseAddress!, op.baseAddress!,
                                                                      Int32(vh0), Int32(vh1))
                                        }
                                    }
                                }
                            } else {
                                deltaState[srcBuf][i].withUnsafeBufferPointer { spSrc in
                                    deltaState[dstBuf][i].withUnsafeMutableBufferPointer { spDst in
                                        if threads == 1 {
                                            ant_llm_delta_batch_range(cp.baseAddress!, bap.baseAddress!, ly.decay!, ly.dtBias!,
                                                                      Int32(T), Int32(s.linKHeads), Int32(s.linVHeads),
                                                                      Int32(s.linKDim), Int32(s.linVDim), Int32(qkvr),
                                                                      spSrc.baseAddress!, spDst.baseAddress!, op.baseAddress!,
                                                                      0, Int32(s.linVHeads))
                                        } else {
                                            pool.parallelFor(s.linVHeads) { vh0, vh1 in
                                                ant_llm_delta_batch_range(cp.baseAddress!, bap.baseAddress!, ly.decay!, ly.dtBias!,
                                                                          Int32(T), Int32(s.linKHeads), Int32(s.linVHeads),
                                                                          Int32(s.linKDim), Int32(s.linVDim), Int32(qkvr),
                                                                          spSrc.baseAddress!, spDst.baseAddress!, op.baseAddress!,
                                                                          Int32(vh0), Int32(vh1))
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }

                for t in 0..<T {
                    let tOff = t * vd
                    for vh in 0..<s.linVHeads {
                        let off = tOff + vh * s.linVDim
                        deltaOut.withUnsafeBufferPointer { dp in
                            gnormTmpBuf.withUnsafeMutableBufferPointer { tp in
                                ant_llm_rms_norm(dp.baseAddress! + off, ly.gnorm!, 0, weights.eps, Int32(s.linVDim), tp.baseAddress!)
                            }
                        }
                        for d in 0..<s.linVDim {
                            let zv = z[off + d]
                            deltaOut[off + d] = gnormTmpBuf[d] * (zv / (1.0 + expf(-zv)))
                        }
                    }
                }

                deltaOut.withUnsafeBufferPointer { dp in
                    h.withUnsafeMutableBufferPointer { hp in
                        xq.withUnsafeMutableBufferPointer { xqp in
                            xs.withUnsafeMutableBufferPointer { xsp in
                                matmul(ly.out!, dp.baseAddress!, n: T, into: hp.baseAddress!, ldy: W,
                                       xq: xqp.baseAddress!, xs: xsp.baseAddress!, accumulate: true, rowwise: rowwise)
                            }
                        }
                    }
                }
            } else {
                hn.withUnsafeBufferPointer { hnp in
                    xq.withUnsafeMutableBufferPointer { xqp in
                        xs.withUnsafeMutableBufferPointer { xsp in
                            qg.withUnsafeMutableBufferPointer { qgp in
                                matmul(ly.q!, hnp.baseAddress!, n: T, into: qgp.baseAddress!, ldy: 2 * qDim, xq: xqp.baseAddress!, xs: xsp.baseAddress!, rowwise: rowwise)
                            }
                            kv.withUnsafeMutableBufferPointer { kvp in
                                matmul(ly.kv!, hnp.baseAddress!, n: T, into: kvp.baseAddress!, ldy: 2 * s.kvHeads * D, xq: xqp.baseAddress!, xs: xsp.baseAddress!, rowwise: rowwise)
                            }
                        }
                    }
                }

                let scale = 1.0 / sqrtf(Float(D))
                qg.withUnsafeBufferPointer { qgp in
                    kv.withUnsafeBufferPointer { kvp in
                        qOnly.withUnsafeMutableBufferPointer { qop in
                            kCache[i].withUnsafeMutableBufferPointer { kp in
                                vCache[i].withUnsafeMutableBufferPointer { vp in
                                    for t in 0..<T {
                                        let pos = pos0 + t
                                        let ropePos = pos + mropeDelta
                                        let qgRow = qgp.baseAddress! + t * 2 * qDim
                                        let qDst = qop.baseAddress! + t * qDim
                                        for hi in 0..<s.heads {
                                            ant_llm_rms_norm(qgRow + hi * 2 * D, ly.qNorm!, 0, weights.eps, Int32(D), qDst + hi * D)
                                            if s.ropeDims > 0 {
                                                ant_llm_rope_apply(qDst + hi * D, Int32(D), Int32(s.ropeDims), weights.invFreq, Int32(ropePos))
                                            }
                                        }
                                        let kvRow = kvp.baseAddress! + t * 2 * s.kvHeads * D
                                        for kvh in 0..<s.kvHeads {
                                            let cacheOff = (pos * s.kvHeads + kvh) * D
                                            ant_llm_rms_norm(kvRow + kvh * D, ly.kNorm!, 0, weights.eps, Int32(D), kp.baseAddress! + cacheOff)
                                            if s.ropeDims > 0 {
                                                ant_llm_rope_apply(kp.baseAddress! + cacheOff, Int32(D), Int32(s.ropeDims), weights.invFreq, Int32(ropePos))
                                            }
                                            (vp.baseAddress! + cacheOff).update(from: kvRow + (s.kvHeads + kvh) * D, count: D)
                                        }
                                    }
                                    att.withUnsafeMutableBufferPointer { aop in
                                        scoresBuf.withUnsafeMutableBufferPointer { sp in
                                            if threads == 1 {
                                                ant_llm_attn_prefill_range(qop.baseAddress!, kp.baseAddress!, vp.baseAddress!, qgp.baseAddress!,
                                                                           aop.baseAddress!, sp.baseAddress!,
                                                                           Int32(T), Int32(pos0), Int32(s.heads), Int32(s.kvHeads), Int32(D),
                                                                           0, Int32(kvCapacity), scale, 0, Int32(s.heads))
                                            } else {
                                                pool.parallelFor(s.heads) { h0, h1 in
                                                    ant_llm_attn_prefill_range(qop.baseAddress!, kp.baseAddress!, vp.baseAddress!, qgp.baseAddress!,
                                                                               aop.baseAddress!, sp.baseAddress!,
                                                                               Int32(T), Int32(pos0), Int32(s.heads), Int32(s.kvHeads), Int32(D),
                                                                               0, Int32(kvCapacity), scale, Int32(h0), Int32(h1))
                                                }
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
                                matmul(ly.o!, ap.baseAddress!, n: T, into: hp.baseAddress!, ldy: W,
                                       xq: xqp.baseAddress!, xs: xsp.baseAddress!, accumulate: true, rowwise: rowwise)
                            }
                        }
                    }
                }
            }

            h.withUnsafeBufferPointer { hp in
                hn.withUnsafeMutableBufferPointer { hnp in
                    for t in 0..<T {
                        ant_llm_rms_norm(hp.baseAddress! + t * W, ly.norm2, 0, weights.eps, Int32(W), hnp.baseAddress! + t * W)
                    }
                }
            }
            hn.withUnsafeBufferPointer { hnp in
                gu.withUnsafeMutableBufferPointer { gp in
                    xq.withUnsafeMutableBufferPointer { xqp in
                        xs.withUnsafeMutableBufferPointer { xsp in
                            matmul(ly.gateUp, hnp.baseAddress!, n: T, into: gp.baseAddress!, ldy: 2 * s.ff,
                                   xq: xqp.baseAddress!, xs: xsp.baseAddress!, rowwise: rowwise)
                        }
                    }
                }
            }
            gu.withUnsafeBufferPointer { gp in
                mlp.withUnsafeMutableBufferPointer { mp in
                    ant_llm_swiglu(gp.baseAddress!, mp.baseAddress!, Int32(T), Int32(s.ff))
                }
            }
            mlp.withUnsafeBufferPointer { mp in
                h.withUnsafeMutableBufferPointer { hp in
                    xq.withUnsafeMutableBufferPointer { xqp in
                        xs.withUnsafeMutableBufferPointer { xsp in
                            matmul(ly.down, mp.baseAddress!, n: T, into: hp.baseAddress!, ldy: W,
                                   xq: xqp.baseAddress!, xs: xsp.baseAddress!, accumulate: true, rowwise: rowwise)
                        }
                    }
                }
            }
        }

        if let saveAllHidden {
            h.withUnsafeBufferPointer { hp in
                saveAllHidden.update(from: hp.baseAddress!, count: T * W)
            }
        }

        if targetStateBuf == nil {
            position += T
        }
        guard computeLastLogits else { return [] }

        h.withUnsafeBufferPointer { hp in
            hnBuf.withUnsafeMutableBufferPointer { hnp in
                ant_llm_rms_norm(hp.baseAddress! + (T - 1) * W, weights.finalNorm, 0, weights.eps, Int32(W), hnp.baseAddress!)
            }
        }
        var logits = [Float](repeating: 0, count: s.vocab)
        matvec(weights.head, hnBuf, into: &logits)
        return logits
    }

    // Native lossless Multi-Token Prediction (MTP) with zero-byte dynamic shortlist (`ctx_16k`)
    // and exact ping-pong DeltaNet/Conv1D rollback for bit-exact greedy parity vs K=0.
    //
    // The target picks every token with the Picker `generate` uses, from the full-vocabulary logits of the verify
    // pass, and takes a draft only when it is the token picked there: one draw per token emitted, so a seed writes
    // the tokens `generate` writes. `onToken` gets each token as it is picked, as in `generate`, and false ends the
    // call. A call cut short by `onToken` or `maxTokens` can leave tokens of its last round in the cache past the last
    // one emitted, so continue from a fresh cache.
    public func generateMTP(prompt: [Int], maxTokens: Int, mtpK: Int = 2, draftVocab: Int = 16384,
                            sampling: Sampling = .greedy, stop: Set<Int>? = nil, resetCache: Bool = true,
                            onToken: ((Int) -> Bool)? = nil) throws -> Qwen35MTPStats {
        guard let mtp = weights.mtp else {
            throw AntKernelsError.format("model has no embedded mtp.* weights")
        }
        guard !prompt.isEmpty else { throw AntKernelsError.format("an empty prompt") }
        guard mtpK >= 1 && mtpK <= 4 else { throw AntKernelsError.format("mtpK must be 1..4") }
        let s = weights.shape
        for tok in prompt {
            guard tok >= 0 && tok < s.vocab else {
                throw AntKernelsError.format("token \(tok) outside vocab 0..<\(s.vocab)")
            }
        }
        let basePos = resetCache ? 0 : position
        let W = s.width, D = s.headDim, qDim = s.heads * D
        let TV = mtpK + 1
        guard maxTokens >= 0, basePos + prompt.count + maxTokens + TV <= maxContext else {
            throw AntKernelsError.format("prompt+maxTokens+TV exceeds context \(maxContext)")
        }
        if resetCache { reset() }

        ensureKVCapacity(basePos + prompt.count)
        if mtpKCache.count < kvCapacity * s.kvHeads * D {
            mtpKCache = [Float](repeating: 0, count: kvCapacity * s.kvHeads * D)
            mtpVCache = [Float](repeating: 0, count: kvCapacity * s.kvHeads * D)
        }
        let stops = stop ?? [s.eos]
        let effDraftVocab = (draftVocab > 0 && draftVocab < s.vocab) ? (draftVocab & ~31) : s.vocab

        // Dynamic shortlist extra 4-row groups (Qwen3.5 special tokens 248044..248075 + live context tokens >= effDraftVocab)
        var seenGroups = [UInt8](repeating: 0, count: ((s.vocab / 4) + 7) / 8)
        var extraGroups: [Int32] = []
        extraGroups.reserveCapacity(1024)
        func addExtraTok(_ tok: Int) {
            guard effDraftVocab < s.vocab, tok >= 0, tok < s.vocab else { return }
            let g = tok >> 2
            if g < (effDraftVocab >> 2) { return }
            if extraGroups.count >= 4096 { return }
            let bi = g >> 3, bm = UInt8(1 << (g & 7))
            if (seenGroups[bi] & bm) != 0 { return }
            seenGroups[bi] |= bm
            extraGroups.append(Int32(g))
        }
        // Always include Qwen3.5 special token groups
        var spTok = 248044
        while spTok < 248076 && spTok < s.vocab { addExtraTok(spTok); spTok += 4 }
        for tok in prompt { addExtraTok(tok) }

        var mtpHprev = [Float](repeating: 0, count: TV * W)
        var mtpHchain = [Float](repeating: 0, count: W)
        var mtpCat = [Float](repeating: 0, count: TV * 2 * W)
        var mtpH = [Float](repeating: 0, count: TV * W)
        var mtpHn = [Float](repeating: 0, count: TV * W)
        var mtpKV = [Float](repeating: 0, count: TV * 2 * s.kvHeads * D)
        var draftLogits = [Float](repeating: 0, count: effDraftVocab)
        var verifyLogits = [Float](repeating: 0, count: TV * s.vocab)
        var verifyHn = [Float](repeating: 0, count: TV * W)
        var embTmp = [Float](repeating: 0, count: W)

        let nLayers = weights.layers.count
        var qkvSave = [[Float]](repeating: [], count: nLayers)
        var convSave = [[Float]](repeating: [], count: nLayers)
        var baSave = [[Float]](repeating: [], count: nLayers)

        let maxBatchCols = max(2 * W, max(s.heads * D, s.ff))
        let tvNp = (TV + 1) / 2
        let tvTiles = (tvNp + 3) / 4
        var tvXq = [Int8](repeating: 0, count: tvTiles * (maxBatchCols / 32) * 256)
        var tvXs = [Float](repeating: 0, count: tvTiles * (maxBatchCols / 32) * 8)

        var headC = weights.head.cMat()
        var embedC = weights.embed.cMat()

        // Helper: run MTP step for `T` tokens (`toks[0..<T]`, hidden inputs from `hSrc` or `mtpHchain`),
        // update MTP KV cache at `mtpPos0..mtpPos0+T-1`, and return argmax draft token from shortlisted lm_head.
        func runMtpStep(toks: [Int], mtpPos0: Int, useChain: Bool) -> Int {
            let T = toks.count
            // 1. Prepare concatenated [rms(embed, enorm), rms(h, hnorm)]
            mtpCat.withUnsafeMutableBufferPointer { catp in
                embTmp.withUnsafeMutableBufferPointer { ep in
                    for t in 0..<T {
                        ant_llm_dequant_row(&embedC, Int32(toks[t]), ep.baseAddress!)
                        let dst = catp.baseAddress! + t * 2 * W
                        ant_llm_rms_norm(ep.baseAddress!, mtp.enorm, 0, weights.eps, Int32(W), dst)
                        if useChain {
                            mtpHchain.withUnsafeBufferPointer { hcp in
                                ant_llm_rms_norm(hcp.baseAddress!, mtp.hnorm, 0, weights.eps, Int32(W), dst + W)
                            }
                        } else {
                            mtpHprev.withUnsafeBufferPointer { hpp in
                                ant_llm_rms_norm(hpp.baseAddress! + t * W, mtp.hnorm, 0, weights.eps, Int32(W), dst + W)
                            }
                        }
                    }
                }
            }
            // 2. fc projection: [T, 2W] -> [T, W]
            mtpCat.withUnsafeBufferPointer { catp in
                mtpH.withUnsafeMutableBufferPointer { mhp in
                    if T == 1 {
                        xqBuf.withUnsafeMutableBufferPointer { xqp in
                            xsBuf.withUnsafeMutableBufferPointer { xsp in
                                matmul(mtp.fc, catp.baseAddress!, n: 1, into: mhp.baseAddress!, ldy: W, xq: xqp.baseAddress!, xs: xsp.baseAddress!)
                            }
                        }
                    } else {
                        tvXq.withUnsafeMutableBufferPointer { xqp in
                            tvXs.withUnsafeMutableBufferPointer { xsp in
                                matmul(mtp.fc, catp.baseAddress!, n: T, into: mhp.baseAddress!, ldy: W, xq: xqp.baseAddress!, xs: xsp.baseAddress!)
                            }
                        }
                    }
                }
            }
            // 3. Norm1 + KV projection for all T tokens -> write MTP KV cache
            mtpH.withUnsafeBufferPointer { mhp in
                mtpHn.withUnsafeMutableBufferPointer { mhnp in
                    for t in 0..<T {
                        ant_llm_rms_norm(mhp.baseAddress! + t * W, mtp.layer.norm1, 0, weights.eps, Int32(W), mhnp.baseAddress! + t * W)
                    }
                }
            }
            mtpHn.withUnsafeBufferPointer { mhnp in
                mtpKV.withUnsafeMutableBufferPointer { mkvp in
                    if T == 1 {
                        xqBuf.withUnsafeMutableBufferPointer { xqp in
                            xsBuf.withUnsafeMutableBufferPointer { xsp in
                                matmul(mtp.layer.kv!, mhnp.baseAddress!, n: 1, into: mkvp.baseAddress!, ldy: 2 * s.kvHeads * D, xq: xqp.baseAddress!, xs: xsp.baseAddress!)
                            }
                        }
                    } else {
                        tvXq.withUnsafeMutableBufferPointer { xqp in
                            tvXs.withUnsafeMutableBufferPointer { xsp in
                                matmul(mtp.layer.kv!, mhnp.baseAddress!, n: T, into: mkvp.baseAddress!, ldy: 2 * s.kvHeads * D, xq: xqp.baseAddress!, xs: xsp.baseAddress!)
                            }
                        }
                    }
                }
            }
            mtpKV.withUnsafeBufferPointer { mkvp in
                mtpKCache.withUnsafeMutableBufferPointer { kp in
                    mtpVCache.withUnsafeMutableBufferPointer { vp in
                        for t in 0..<T {
                            let p = mtpPos0 + t
                            let row = mkvp.baseAddress! + t * 2 * s.kvHeads * D
                            for kvh in 0..<s.kvHeads {
                                let cacheOff = (p * s.kvHeads + kvh) * D
                                ant_llm_rms_norm(row + kvh * D, mtp.layer.kNorm!, 0, weights.eps, Int32(D), kp.baseAddress! + cacheOff)
                                if s.ropeDims > 0 {
                                    ant_llm_rope_apply(kp.baseAddress! + cacheOff, Int32(D), Int32(s.ropeDims), weights.invFreq, Int32(p))
                                }
                                (vp.baseAddress! + cacheOff).update(from: row + (s.kvHeads + kvh) * D, count: D)
                            }
                        }
                    }
                }
            }
            // 4. Q, Attention, O, and MLP are only needed for the last token (t = T - 1).
            let lastPos = mtpPos0 + T - 1
            let lastOff = (T - 1) * W
            mtpHn.withUnsafeBufferPointer { mhnp in
                qgBuf.withUnsafeMutableBufferPointer { qgp in
                    xqBuf.withUnsafeMutableBufferPointer { xqp in
                        xsBuf.withUnsafeMutableBufferPointer { xsp in
                            matmul(mtp.layer.q!, mhnp.baseAddress! + lastOff, n: 1, into: qgp.baseAddress!, ldy: 2 * qDim, xq: xqp.baseAddress!, xs: xsp.baseAddress!)
                        }
                    }
                }
            }
            for hi in 0..<s.heads {
                qgBuf.withUnsafeBufferPointer { qgp in
                    qBuf.withUnsafeMutableBufferPointer { qp in
                        ant_llm_rms_norm(qgp.baseAddress! + hi * 2 * D, mtp.layer.qNorm!, 0, weights.eps, Int32(D), qp.baseAddress! + hi * D)
                        if s.ropeDims > 0 {
                            ant_llm_rope_apply(qp.baseAddress! + hi * D, Int32(D), Int32(s.ropeDims), weights.invFreq, Int32(lastPos))
                        }
                    }
                }
            }
            let scale = 1.0 / sqrtf(Float(D))
            let span = lastPos + 1
            qBuf.withUnsafeBufferPointer { qp in
                mtpKCache.withUnsafeBufferPointer { kp in
                    mtpVCache.withUnsafeBufferPointer { vp in
                        qgBuf.withUnsafeBufferPointer { qgp in
                            attOutBuf.withUnsafeMutableBufferPointer { aop in
                                scoresBuf.withUnsafeMutableBufferPointer { sp in
                                    if threads == 1 || span < 32 {
                                        ant_llm_attn_decode_range(qp.baseAddress!, kp.baseAddress!, vp.baseAddress!, qgp.baseAddress!,
                                                                  aop.baseAddress!, sp.baseAddress!,
                                                                  Int32(s.heads), Int32(s.kvHeads), Int32(D),
                                                                  0, Int32(span), Int32(kvCapacity), scale, 0, Int32(s.heads))
                                    } else {
                                        pool.parallelFor(s.heads) { h0, h1 in
                                            ant_llm_attn_decode_range(qp.baseAddress!, kp.baseAddress!, vp.baseAddress!, qgp.baseAddress!,
                                                                      aop.baseAddress!, sp.baseAddress!,
                                                                      Int32(s.heads), Int32(s.kvHeads), Int32(D),
                                                                      0, Int32(span), Int32(kvCapacity), scale, Int32(h0), Int32(h1))
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
            // O + residual into mtpHchain (which holds lastH)
            for j in 0..<W { mtpHchain[j] = mtpH[lastOff + j] }
            matvec(mtp.layer.o!, attOutBuf, into: &mtpHchain, accumulate: true)
            // MLP
            mtpHchain.withUnsafeBufferPointer { hp in
                hnBuf.withUnsafeMutableBufferPointer { hnp in
                    ant_llm_rms_norm(hp.baseAddress!, mtp.layer.norm2, 0, weights.eps, Int32(W), hnp.baseAddress!)
                }
            }
            matvec(mtp.layer.gateUp, hnBuf, into: &guBuf)
            guBuf.withUnsafeBufferPointer { gp in
                mlpBuf.withUnsafeMutableBufferPointer { mp in
                    ant_llm_swiglu(gp.baseAddress!, mp.baseAddress!, 1, Int32(s.ff))
                }
            }
            matvec(mtp.layer.down, mlpBuf, into: &mtpHchain, accumulate: true)
            // Final MTP norm -> shortlisted lm_head argmax
            mtpHchain.withUnsafeBufferPointer { hp in
                hnBuf.withUnsafeMutableBufferPointer { hnp in
                    ant_llm_rms_norm(hp.baseAddress!, mtp.norm, 0, weights.eps, Int32(W), hnp.baseAddress!)
                }
            }
            var bestTok = 0
            var bestVal: Float = -.infinity
            hnBuf.withUnsafeBufferPointer { hnp in
                draftLogits.withUnsafeMutableBufferPointer { dlp in
                    xqBuf.withUnsafeMutableBufferPointer { xqp in
                        xsBuf.withUnsafeMutableBufferPointer { xsp in
                            matmul(weights.head, hnp.baseAddress!, n: 1, into: dlp.baseAddress!, ldy: effDraftVocab,
                                   xq: xqp.baseAddress!, xs: xsp.baseAddress!, rowLimit: effDraftVocab)
                            for i in 0..<effDraftVocab {
                                if dlp[i] > bestVal { bestVal = dlp[i]; bestTok = i }
                            }
                            if !extraGroups.isEmpty {
                                var exTok: Int32 = 0
                                var exVal: Float = -.infinity
                                extraGroups.withUnsafeBufferPointer { egp in
                                    ant_llm_head_argmax_groups(&headC, hnp.baseAddress!, xqp.baseAddress!, xsp.baseAddress!,
                                                               egp.baseAddress!, Int32(extraGroups.count), &exTok, &exVal)
                                }
                                if exVal > bestVal { bestVal = exVal; bestTok = Int(exTok) }
                            }
                        }
                    }
                }
            }
            return bestTok
        }

        // Helper: rollback DeltaNet and Conv1D from curBuf + (a+1) accepted tokens into nxtBuf, then flip curBuf.
        func runRollback(_ nAcc: Int) {
            let src = curBuf, dst = 1 - curBuf
            let kd = s.linKHeads * s.linKDim, vd = s.linVHeads * s.linVDim, qkvr = 2 * kd + vd
            for (i, ly) in weights.layers.enumerated() where !ly.isFullAttention {
                qkvSave[i].withUnsafeBufferPointer { qp in
                    convState[src][i].withUnsafeBufferPointer { sp in
                        convState[dst][i].withUnsafeMutableBufferPointer { dp in
                            ant_llm_conv1d_silu_rollback(qp.baseAddress!, sp.baseAddress!, dp.baseAddress!,
                                                         Int32(nAcc), Int32(qkvr), Int32(s.convKernel))
                        }
                    }
                }
                convSave[i].withUnsafeBufferPointer { cp in
                    baSave[i].withUnsafeBufferPointer { bap in
                        deltaState[src][i].withUnsafeBufferPointer { sp in
                            deltaState[dst][i].withUnsafeMutableBufferPointer { dp in
                                if threads == 1 {
                                    ant_llm_delta_replay_range(cp.baseAddress!, bap.baseAddress!, ly.decay!, ly.dtBias!,
                                                               Int32(nAcc), Int32(s.linKHeads), Int32(s.linVHeads),
                                                               Int32(s.linKDim), Int32(s.linVDim), Int32(qkvr),
                                                               sp.baseAddress!, dp.baseAddress!, 0, Int32(s.linVHeads))
                                } else {
                                    pool.parallelFor(s.linVHeads) { vh0, vh1 in
                                        ant_llm_delta_replay_range(cp.baseAddress!, bap.baseAddress!, ly.decay!, ly.dtBias!,
                                                                   Int32(nAcc), Int32(s.linKHeads), Int32(s.linVHeads),
                                                                   Int32(s.linKDim), Int32(s.linVDim), Int32(qkvr),
                                                                   sp.baseAddress!, dp.baseAddress!, Int32(vh0), Int32(vh1))
                                    }
                                }
                            }
                        }
                    }
                }
            }
            curBuf = dst
        }

        // Prefill prompt & seed MTP KV cache
        let t0 = ant_now()
        var picker = Picker(sampling)
        var firstTok = 0
        var out: [Int] = []
        out.reserveCapacity(maxTokens)
        var draftSec = 0.0, verifySec = 0.0
        var totalRounds = 0, totalDrafted = 0, totalAccepted = 0

        try pool.withCaller(pinned: true, always: true) {
            let P = prompt.count
            var allH = [Float](repeating: 0, count: P * W)
            var lastLogits: [Float] = []
            let chunk = 128
            var idx = 0
            while idx < P {
                let end = min(P, idx + chunk)
                let slice = Array(prompt[idx..<end])
                lastLogits = try allH.withUnsafeMutableBufferPointer { ahp in
                    try stepBatch(slice, computeLastLogits: end == P, saveAllHidden: ahp.baseAddress! + idx * W)
                }
                idx = end
            }
            // Pick the first generated token as `generate` does.
            if maxTokens > 0 {
                guard lastLogits.withUnsafeBufferPointer({ Picker.allFinite($0) }) else { throw NonFiniteLogits(step: 0) }
                firstTok = lastLogits.withUnsafeBufferPointer { picker.pick($0) }
            }

            // Save H_{P-1} -> mtpHprev[0]
            for j in 0..<W { mtpHprev[j] = allH[(P - 1) * W + j] }

            // Seed MTP KV cache for prompt positions 0..P-1: (prompt[t], t==0 ? 0 : H_{t-1})
            var pfCat = [Float](repeating: 0, count: P * 2 * W)
            var pfH = [Float](repeating: 0, count: P * W)
            var pfHn = [Float](repeating: 0, count: P * W)
            var pfKV = [Float](repeating: 0, count: P * 2 * s.kvHeads * D)
            let pfNp = (P + 1) / 2
            let pfTiles = (pfNp + 3) / 4
            var pfXq = [Int8](repeating: 0, count: pfTiles * ((2 * W) / 32) * 256)
            var pfXs = [Float](repeating: 0, count: pfTiles * ((2 * W) / 32) * 8)
            let zeroW = [Float](repeating: 0, count: W)
            pfCat.withUnsafeMutableBufferPointer { catp in
                embTmp.withUnsafeMutableBufferPointer { ep in
                    allH.withUnsafeBufferPointer { ahp in
                        zeroW.withUnsafeBufferPointer { zp in
                            for t in 0..<P {
                                ant_llm_dequant_row(&embedC, Int32(prompt[t]), ep.baseAddress!)
                                let dst = catp.baseAddress! + t * 2 * W
                                ant_llm_rms_norm(ep.baseAddress!, mtp.enorm, 0, weights.eps, Int32(W), dst)
                                let hSrc = (t == 0) ? zp.baseAddress! : (ahp.baseAddress! + (t - 1) * W)
                                ant_llm_rms_norm(hSrc, mtp.hnorm, 0, weights.eps, Int32(W), dst + W)
                            }
                        }
                    }
                }
            }
            pfCat.withUnsafeBufferPointer { catp in
                pfH.withUnsafeMutableBufferPointer { hp in
                    pfXq.withUnsafeMutableBufferPointer { xqp in
                        pfXs.withUnsafeMutableBufferPointer { xsp in
                            matmul(mtp.fc, catp.baseAddress!, n: P, into: hp.baseAddress!, ldy: W, xq: xqp.baseAddress!, xs: xsp.baseAddress!)
                        }
                    }
                }
            }
            pfH.withUnsafeBufferPointer { hp in
                pfHn.withUnsafeMutableBufferPointer { hnp in
                    for t in 0..<P {
                        ant_llm_rms_norm(hp.baseAddress! + t * W, mtp.layer.norm1, 0, weights.eps, Int32(W), hnp.baseAddress! + t * W)
                    }
                }
            }
            pfHn.withUnsafeBufferPointer { hnp in
                pfKV.withUnsafeMutableBufferPointer { kvp in
                    pfXq.withUnsafeMutableBufferPointer { xqp in
                        pfXs.withUnsafeMutableBufferPointer { xsp in
                            matmul(mtp.layer.kv!, hnp.baseAddress!, n: P, into: kvp.baseAddress!, ldy: 2 * s.kvHeads * D, xq: xqp.baseAddress!, xs: xsp.baseAddress!)
                        }
                    }
                }
            }
            pfKV.withUnsafeBufferPointer { kvp in
                mtpKCache.withUnsafeMutableBufferPointer { kp in
                    mtpVCache.withUnsafeMutableBufferPointer { vp in
                        for t in 0..<P {
                            let row = kvp.baseAddress! + t * 2 * s.kvHeads * D
                            for kvh in 0..<s.kvHeads {
                                let cacheOff = (t * s.kvHeads + kvh) * D
                                ant_llm_rms_norm(row + kvh * D, mtp.layer.kNorm!, 0, weights.eps, Int32(D), kp.baseAddress! + cacheOff)
                                if s.ropeDims > 0 {
                                    ant_llm_rope_apply(kp.baseAddress! + cacheOff, Int32(D), Int32(s.ropeDims), weights.invFreq, Int32(t))
                                }
                                (vp.baseAddress! + cacheOff).update(from: row + (s.kvHeads + kvh) * D, count: D)
                            }
                        }
                    }
                }
            }
        }
        let t1 = ant_now()

        if maxTokens > 0 && !stops.contains(firstTok) {
            out.append(firstTok)
            addExtraTok(firstTok)
        } else {
            var stats = Qwen35MTPStats(tokens: out, prefillSeconds: t1 - t0, decodeSeconds: 0,
                                       draftSeconds: 0, verifySeconds: 0, totalRounds: 0, totalDrafted: 0, totalAccepted: 0)
            stats.stopped = maxTokens > 0
            return stats
        }
        var stopped = false
        var halted = false
        if let onToken, !onToken(firstTok) { halted = true }

        // MTP decode loop
        try pool.withCaller(pinned: true, always: true) {
            var curTok = firstTok
            var needRollback = false
            var rbAcc = 0
            var catchToks: [Int] = [curTok]
            var catchPos0 = position
            var dIds = [Int](repeating: 0, count: TV)
            var pOut = [Int](repeating: 0, count: TV)

            while !halted && out.count < maxTokens && position + TV < maxContext {
                ensureKVCapacity(position + TV)
                let td0 = ant_now()
                if needRollback {
                    runRollback(rbAcc)
                    needRollback = false
                }
                dIds[0] = curTok
                dIds[1] = runMtpStep(toks: catchToks, mtpPos0: catchPos0, useChain: false)
                for j in 1..<mtpK {
                    dIds[j + 1] = runMtpStep(toks: [dIds[j]], mtpPos0: position + j, useChain: true)
                }
                let td1 = ant_now()
                draftSec += (td1 - td0)

                // Verify all TV = K + 1 tokens in one batched SMMLA pass.
                let nxtBuf = 1 - curBuf
                _ = try mtpHprev.withUnsafeMutableBufferPointer { hpp in
                    try qkvSave.withUnsafeMutableBufferPointer { qsp in
                        try convSave.withUnsafeMutableBufferPointer { csp in
                            try baSave.withUnsafeMutableBufferPointer { bsp in
                                try stepBatch(dIds, computeLastLogits: false, saveAllHidden: hpp.baseAddress!,
                                              targetStateBuf: nxtBuf, qkvSave: qsp.baseAddress!,
                                              convSave: csp.baseAddress!, baSave: bsp.baseAddress!)
                            }
                        }
                    }
                }
                // Batched final norm and batched full lm_head (SMMLA, one DRAM weight read for all TV tokens).
                mtpHprev.withUnsafeBufferPointer { hpp in
                    verifyHn.withUnsafeMutableBufferPointer { hnp in
                        for t in 0..<TV {
                            ant_llm_rms_norm(hpp.baseAddress! + t * W, weights.finalNorm, 0, weights.eps, Int32(W), hnp.baseAddress! + t * W)
                        }
                    }
                }
                verifyHn.withUnsafeBufferPointer { hnp in
                    verifyLogits.withUnsafeMutableBufferPointer { vlp in
                        tvXq.withUnsafeMutableBufferPointer { xqp in
                            tvXs.withUnsafeMutableBufferPointer { xsp in
                                matmul(weights.head, hnp.baseAddress!, n: TV, into: vlp.baseAddress!, ldy: s.vocab, xq: xqp.baseAddress!, xs: xsp.baseAddress!,
                                       rowwise: true)
                            }
                        }
                    }
                }
                if let observe = verifyRowsObserverForTesting {
                    verifyLogits.withUnsafeBufferPointer { observe(position, dIds, $0) }
                }
                let tv1 = ant_now()
                verifySec += (tv1 - td1)

                // The target picks at each verified position in turn, as plain decoding would, and keeps a draft only
                // when it is the pick there. It stops at the first pick no draft matched (the bonus token), at a stop
                // token, at maxTokens, or when onToken says so.
                var a = 0
                var hitStop = false
                try verifyLogits.withUnsafeBufferPointer { vlp in
                    for t in 0..<TV {
                        let row = UnsafeBufferPointer(start: vlp.baseAddress! + t * s.vocab, count: s.vocab)
                        guard Picker.allFinite(row) else { throw NonFiniteLogits(step: out.count) }
                        let tok = picker.pick(row)
                        pOut[t] = tok
                        if stops.contains(tok) { hitStop = true; break }
                        out.append(tok)
                        addExtraTok(tok)
                        if let onToken, !onToken(tok) { halted = true; break }
                        if out.count >= maxTokens { break }
                        if t < mtpK && tok == dIds[t + 1] { a += 1 } else { break }
                    }
                }
                totalDrafted += mtpK
                totalAccepted += a
                totalRounds += 1
                stopped = hitStop

                if a == mtpK {
                    curBuf = nxtBuf
                    needRollback = false
                } else {
                    needRollback = true
                    rbAcc = a + 1
                }
                position += a + 1
                curTok = pOut[a]
                if hitStop || halted || out.count >= maxTokens { break }

                catchToks = []
                catchToks.reserveCapacity(a + 1)
                for j in 0..<a { catchToks.append(dIds[j + 1]) }
                catchToks.append(curTok)
                catchPos0 = position - a
            }
            if needRollback {
                runRollback(rbAcc)
            }
        }
        let t2 = ant_now()
        var stats = Qwen35MTPStats(tokens: out, prefillSeconds: t1 - t0, decodeSeconds: t2 - t1,
                                   draftSeconds: draftSec, verifySeconds: verifySec,
                                   totalRounds: totalRounds, totalDrafted: totalDrafted, totalAccepted: totalAccepted)
        stats.stopped = stopped
        return stats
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
