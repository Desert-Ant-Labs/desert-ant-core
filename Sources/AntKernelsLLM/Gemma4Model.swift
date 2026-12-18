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

public final class Gemma4Model: @unchecked Sendable {
    public let weights: Gemma4Weights
    public let threads: Int
    private let pool: Pool
    private let maxContext: Int
    public private(set) var kvCapacity: Int
    private var kvCapacities: [Int]
    public private(set) var position: Int = 0
    private var kvWrittenThrough: Int = 0

    private var kCache: [[Float]]
    private var vCache: [[Float]]

    // Reusable single-step scratch buffers (zero per-token / per-layer heap allocations)
    private var hBuf: [Float]
    private var hnBuf: [Float]
    private var yBuf: [Float]
    private var yNormBuf: [Float]
    private var pleRawBuf: [Float]
    private var pleProjOutBuf: [Float]
    private var pleCombinedBuf: [Float]
    private var pleSliceBuf: [Float]
    private var qkvBuf: [Float]
    private var qBuf: [Float]
    private var attBuf: [Float]
    private var guBuf: [Float]
    private var mlpBuf: [Float]
    private var pgBuf: [Float]
    private var scoresBuf: [Float]
    private var xqBuf: [Int8]
    /// Off by default. On x86 CPUs without AVX-512 (and on Arm outside Apple platforms) single-token products round the
    /// activations to int8 per 32 values; tests that hold a GPU to the CPU's arithmetic turn that off.
    var exactActivations = false
    private var xsBuf: [Float]

    package var kvCacheElementCount: Int {
        kCache.reduce(0) { $0 + $1.count } + vCache.reduce(0) { $0 + $1.count }
    }

    public init(path: String, context: Int = 2048, threads: Int = 0) throws {
        let w = try Gemma4Weights(path: path)
        self.weights = w
        let n = threads > 0 ? threads : max(1, Int(ant_cpu_big_cores()))
        self.pool = Pool(threads: n)
        self.threads = pool.threads
        let ctx = min(max(1, context), w.shape.maxPositions)
        self.maxContext = ctx
        let initCap = AntLLMKVDefaults.initialCapacity(for: ctx)
        self.kvCapacity = initCap

        let firstShared = w.shape.firstKVShared
        let caps = (0..<firstShared).map { i in
            (!w.layers[i].isGlobal && w.shape.slideWindow > 0) ? min(ctx, w.shape.slideWindow) : initCap
        }
        self.kvCapacities = caps
        self.kCache = (0..<firstShared).map { i in
            [Float](repeating: 0, count: caps[i] * w.shape.kvHeads * w.layers[i].headDim)
        }
        self.vCache = (0..<firstShared).map { i in
            [Float](repeating: 0, count: caps[i] * w.shape.kvHeads * w.layers[i].headDim)
        }

        let s = w.shape
        let W = s.width, pleDim = s.pleDim, pleTot = s.layers * pleDim
        let maxHD = max(s.slideHeadDim, s.globalHeadDim)
        let maxFF = w.layers.map(\.layerFF).max() ?? s.ff
        let maxCols = max(W, max(s.heads * maxHD, max(maxFF, pleDim)))
        let scoreCap = max(initCap, caps.max() ?? initCap)
        self.hBuf = [Float](repeating: 0, count: W)
        self.hnBuf = [Float](repeating: 0, count: W)
        self.yBuf = [Float](repeating: 0, count: W)
        self.yNormBuf = [Float](repeating: 0, count: W)
        self.pleRawBuf = [Float](repeating: 0, count: pleTot)
        self.pleProjOutBuf = [Float](repeating: 0, count: pleTot)
        self.pleCombinedBuf = [Float](repeating: 0, count: pleTot)
        self.pleSliceBuf = [Float](repeating: 0, count: pleDim)
        self.qkvBuf = [Float](repeating: 0, count: (s.heads + 2 * s.kvHeads) * maxHD)
        self.qBuf = [Float](repeating: 0, count: s.heads * maxHD)
        self.attBuf = [Float](repeating: 0, count: s.heads * maxHD)
        self.guBuf = [Float](repeating: 0, count: 2 * maxFF)
        self.mlpBuf = [Float](repeating: 0, count: maxFF)
        self.pgBuf = [Float](repeating: 0, count: pleDim)
        self.scoresBuf = [Float](repeating: 0, count: s.heads * scoreCap)
        self.xqBuf = [Int8](repeating: 0, count: maxCols)
        self.xsBuf = [Float](repeating: 0, count: max(1, maxCols / 32))
    }

    private func ensureKVCapacity(_ needed: Int) {
        if needed <= kvCapacity { return }
        let newCap = AntLLMKVDefaults.nextCapacity(current: kvCapacity, needed: needed, maxContext: maxContext)
        let s = weights.shape
        let firstShared = s.firstKVShared
        for i in 0..<firstShared {
            let ly = weights.layers[i]
            if !ly.isGlobal && s.slideWindow > 0 { continue }
            let rowElems = s.kvHeads * ly.headDim
            let validCount = position * rowElems
            var newK = [Float](repeating: 0, count: newCap * rowElems)
            var newV = [Float](repeating: 0, count: newCap * rowElems)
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
            kvCapacities[i] = newCap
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
        let firstShared = s.firstKVShared
        for i in 0..<firstShared {
            let ly = weights.layers[i]
            if !ly.isGlobal && s.slideWindow > 0 { continue }
            kvCapacities[i] = clamped
            kCache[i] = [Float](repeating: 0, count: clamped * s.kvHeads * ly.headDim)
            vCache[i] = [Float](repeating: 0, count: clamped * s.kvHeads * ly.headDim)
        }
        let scoreCap = max(clamped, kvCapacities.max() ?? clamped)
        scoresBuf = [Float](repeating: 0, count: s.heads * scoreCap)
        kvCapacity = clamped
    }

    public func reset() {
        position = 0
        kvWrittenThrough = 0
        if kvCapacity > AntLLMKVDefaults.resetShrinkThreshold {
            let initCap = AntLLMKVDefaults.initialCapacity(for: maxContext)
            let s = weights.shape
            let firstShared = s.firstKVShared
            for i in 0..<firstShared {
                let ly = weights.layers[i]
                if !ly.isGlobal && s.slideWindow > 0 { continue }
                kvCapacities[i] = initCap
                kCache[i] = [Float](repeating: 0, count: initCap * s.kvHeads * ly.headDim)
                vCache[i] = [Float](repeating: 0, count: initCap * s.kvHeads * ly.headDim)
            }
            let scoreCap = max(initCap, kvCapacities.max() ?? initCap)
            scoresBuf = [Float](repeating: 0, count: s.heads * scoreCap)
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
            for i in 0..<s.firstKVShared where !weights.layers[i].isGlobal {
                try AntLLMKVDefaults.validateSlidingWindowRewind(
                    currentPosition: written,
                    newPosition: newPosition,
                    slideWindow: s.slideWindow,
                    ringCapacity: kvCapacities[i]
                )
            }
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
        let xq: UnsafeMutablePointer<Int8>? = exactActivations ? nil : xq
        let xs: UnsafeMutablePointer<Float>? = exactActivations ? nil : xs
        if let xq, let xs { ant_llm_quant_x(x, Int32(n), Int32(mat.cols), xq, xs) }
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

    private func runSingleLayer(_ i: Int, pos: Int) {
        let s = weights.shape
        let ly = weights.layers[i]
        let W = s.width, pleDim = s.pleDim
        let hd = ly.headDim, kvSrc = ly.prevKV
        let invFreq = ly.isGlobal ? weights.invGlobal : weights.invSlide

        hBuf.withUnsafeBufferPointer { hp in
            hnBuf.withUnsafeMutableBufferPointer { hnp in
                ant_llm_rms_norm(hp.baseAddress!, ly.inNorm, 0, weights.eps, Int32(W), hnp.baseAddress!)
            }
        }

        if ly.hasKV {
            matvec(ly.qkv!, hnBuf, into: &qkvBuf)
            for hi in 0..<s.heads {
                let off = hi * hd
                qkvBuf.withUnsafeBufferPointer { qp in
                    qBuf.withUnsafeMutableBufferPointer { dst in
                        ant_llm_rms_norm(qp.baseAddress! + off, ly.qNorm, 0, weights.eps, Int32(hd), dst.baseAddress! + off)
                        ant_llm_rope_apply(dst.baseAddress! + off, Int32(hd), Int32(hd), invFreq, Int32(pos))
                    }
                }
            }
            let kvCap = kvCapacities[kvSrc]
            let writeSlot = pos % kvCap
            for kvh in 0..<s.kvHeads {
                let kSrc = (s.heads + kvh) * hd
                let vSrc = (s.heads + s.kvHeads + kvh) * hd
                let cacheOff = (writeSlot * s.kvHeads + kvh) * hd
                qkvBuf.withUnsafeBufferPointer { qp in
                    kCache[kvSrc].withUnsafeMutableBufferPointer { kp in
                        ant_llm_rms_norm(qp.baseAddress! + kSrc, ly.kNorm!, 0, weights.eps, Int32(hd), kp.baseAddress! + cacheOff)
                        ant_llm_rope_apply(kp.baseAddress! + cacheOff, Int32(hd), Int32(hd), invFreq, Int32(pos))
                    }
                    vCache[kvSrc].withUnsafeMutableBufferPointer { vp in
                        ant_llm_rms_norm(qp.baseAddress! + vSrc, nil, 0, weights.eps, Int32(hd), vp.baseAddress! + cacheOff)
                    }
                }
            }
        } else {
            matvec(ly.q!, hnBuf, into: &qkvBuf)
            for hi in 0..<s.heads {
                let off = hi * hd
                qkvBuf.withUnsafeBufferPointer { qp in
                    qBuf.withUnsafeMutableBufferPointer { dst in
                        ant_llm_rms_norm(qp.baseAddress! + off, ly.qNorm, 0, weights.eps, Int32(hd), dst.baseAddress! + off)
                        ant_llm_rope_apply(dst.baseAddress! + off, Int32(hd), Int32(hd), invFreq, Int32(pos))
                    }
                }
            }
        }

        let kvCap = kvCapacities[kvSrc]
        let window = ly.isGlobal ? 0 : s.slideWindow
        let first = (window > 0 && pos >= window) ? (pos - window + 1) : 0
        let span = pos - first + 1
        qBuf.withUnsafeBufferPointer { qp in
            kCache[kvSrc].withUnsafeBufferPointer { kp in
                vCache[kvSrc].withUnsafeBufferPointer { vp in
                    attBuf.withUnsafeMutableBufferPointer { aop in
                        scoresBuf.withUnsafeMutableBufferPointer { sp in
                            if threads == 1 || span < 32 {
                                ant_llm_attn_decode_range(qp.baseAddress!, kp.baseAddress!, vp.baseAddress!, nil,
                                                          aop.baseAddress!, sp.baseAddress!,
                                                          Int32(s.heads), Int32(s.kvHeads), Int32(hd),
                                                          Int32(first), Int32(span), Int32(kvCap),
                                                          1.0, 0, Int32(s.heads))
                            } else {
                                pool.parallelFor(s.heads) { h0, h1 in
                                    ant_llm_attn_decode_range(qp.baseAddress!, kp.baseAddress!, vp.baseAddress!, nil,
                                                              aop.baseAddress!, sp.baseAddress!,
                                                              Int32(s.heads), Int32(s.kvHeads), Int32(hd),
                                                              Int32(first), Int32(span), Int32(kvCap),
                                                              1.0, Int32(h0), Int32(h1))
                                }
                            }
                        }
                    }
                }
            }
        }

        matvec(ly.o, attBuf, into: &yBuf)
        yBuf.withUnsafeBufferPointer { yp in
            yNormBuf.withUnsafeMutableBufferPointer { ynp in
                ant_llm_rms_norm(yp.baseAddress!, ly.postAttNorm, 0, weights.eps, Int32(W), ynp.baseAddress!)
            }
        }
        for j in 0..<W { hBuf[j] += yNormBuf[j] }

        hBuf.withUnsafeBufferPointer { hp in
            hnBuf.withUnsafeMutableBufferPointer { hnp in
                ant_llm_rms_norm(hp.baseAddress!, ly.preFFNorm, 0, weights.eps, Int32(W), hnp.baseAddress!)
            }
        }
        matvec(ly.gateUp, hnBuf, into: &guBuf)
        guBuf.withUnsafeBufferPointer { gp in
            mlpBuf.withUnsafeMutableBufferPointer { mp in
                ant_llm_geglu(gp.baseAddress!, mp.baseAddress!, 1, Int32(ly.layerFF))
            }
        }
        matvec(ly.down, mlpBuf, into: &yBuf)
        yBuf.withUnsafeBufferPointer { yp in
            yNormBuf.withUnsafeMutableBufferPointer { ynp in
                ant_llm_rms_norm(yp.baseAddress!, ly.postFFNorm, 0, weights.eps, Int32(W), ynp.baseAddress!)
            }
        }
        for j in 0..<W { hBuf[j] += yNormBuf[j] }

        matvec(ly.pleGate, hBuf, into: &pgBuf)
        let pleOff = i * pleDim
        for j in 0..<pleDim {
            let x = pgBuf[j]
            let g = 0.5 * x * (1.0 + tanhf(0.7978845608 * (x + 0.044715 * x * x * x)))
            pgBuf[j] = g * pleCombinedBuf[pleOff + j]
        }
        matvec(ly.pleProj, pgBuf, into: &yBuf)
        yBuf.withUnsafeBufferPointer { yp in
            yNormBuf.withUnsafeMutableBufferPointer { ynp in
                ant_llm_rms_norm(yp.baseAddress!, ly.postPLENorm, 0, weights.eps, Int32(W), ynp.baseAddress!)
            }
        }
        let sc = ly.scalar
        for j in 0..<W { hBuf[j] = (hBuf[j] + yNormBuf[j]) * sc }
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

        let W = s.width, pleDim = s.pleDim, pleTot = s.layers * pleDim
        let embScale = sqrtf(Float(W))
        let pleScale = sqrtf(Float(pleDim))
        let projScale = 1.0 / embScale
        let invSqrt2 = 1.0 / sqrtf(2.0)

        var headC = weights.head.cMat()
        hBuf.withUnsafeMutableBufferPointer { ant_llm_dequant_row(&headC, Int32(tokenId), $0.baseAddress!) }
        for i in 0..<W { hBuf[i] *= embScale }

        pleRawBuf.withUnsafeMutableBufferPointer {
            ant_llm_dequant_row_q8(weights.pleEmbedQ8, weights.pleEmbedScales, Int32(pleTot), Int32(tokenId), $0.baseAddress!)
        }
        for i in 0..<pleTot { pleRawBuf[i] *= pleScale }

        matvec(weights.pleProj, hBuf, into: &pleProjOutBuf)
        for l in 0..<s.layers {
            let off = l * pleDim
            for j in 0..<pleDim { pleSliceBuf[j] = pleProjOutBuf[off + j] * projScale }
            pleSliceBuf.withUnsafeBufferPointer { sp in
                pleCombinedBuf.withUnsafeMutableBufferPointer { cp in
                    ant_llm_rms_norm(sp.baseAddress!, weights.pleNorm, 0, weights.eps, Int32(pleDim), cp.baseAddress! + off)
                }
            }
            for j in 0..<pleDim { pleCombinedBuf[off + j] = (pleCombinedBuf[off + j] + pleRawBuf[off + j]) * invSqrt2 }
        }

        let pos = position
        for i in 0..<s.layers {
            if !computeLogits && !weights.layers[i].hasKV { break }
            runSingleLayer(i, pos: pos)
        }

        position += 1
        kvWrittenThrough = max(kvWrittenThrough, position)
        guard computeLogits else { return [] }

        hBuf.withUnsafeBufferPointer { hp in
            hnBuf.withUnsafeMutableBufferPointer { hnp in
                ant_llm_rms_norm(hp.baseAddress!, weights.finalNorm, 0, weights.eps, Int32(W), hnp.baseAddress!)
            }
        }
        var logits = [Float](repeating: 0, count: s.vocab)
        matvec(weights.head, hnBuf, into: &logits)
        if weights.softcap > 0 {
            let cap = weights.softcap, invCap = 1.0 / cap
            for i in 0..<s.vocab { logits[i] = cap * tanhf(logits[i] * invCap) }
        }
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

        let W = s.width, pleDim = s.pleDim, pleTot = s.layers * pleDim
        let maxHD = max(s.slideHeadDim, s.globalHeadDim)
        let maxFF = weights.layers.map(\.layerFF).max() ?? s.ff
        let embScale = sqrtf(Float(W))
        let pleScale = sqrtf(Float(pleDim))
        let projScale = 1.0 / embScale
        let invSqrt2 = 1.0 / sqrtf(2.0)
        let pos0 = position

        var h = [Float](repeating: 0, count: T * W)
        var hn = [Float](repeating: 0, count: T * W)
        var y = [Float](repeating: 0, count: T * W)
        var pleRaw = [Float](repeating: 0, count: T * pleTot)
        var pleProjOut = [Float](repeating: 0, count: T * pleTot)
        var pleCombined = [Float](repeating: 0, count: T * pleTot)
        var qkv = [Float](repeating: 0, count: T * (s.heads + 2 * s.kvHeads) * maxHD)
        var qOnly = [Float](repeating: 0, count: T * s.heads * maxHD)
        var att = [Float](repeating: 0, count: T * s.heads * maxHD)
        var gu = [Float](repeating: 0, count: T * 2 * maxFF)
        var mlp = [Float](repeating: 0, count: T * maxFF)
        var pg = [Float](repeating: 0, count: T * pleDim)
        let maxCols = max(W, max(s.heads * maxHD, max(maxFF, pleDim)))
        let np = (T + 1) / 2
        let nTiles = (np + 3) / 4
        var xq = [Int8](repeating: 0, count: nTiles * (maxCols / 32) * 256)
        var xs = [Float](repeating: 0, count: nTiles * (maxCols / 32) * 8)

        for tok in tokens {
            guard tok >= 0 && tok < s.vocab else {
                throw AntKernelsError.format("token \(tok) outside vocab 0..<\(s.vocab)")
            }
        }
        var headC = weights.head.cMat()
        h.withUnsafeMutableBufferPointer { hp in
            pleRaw.withUnsafeMutableBufferPointer { pp in
                for t in 0..<T {
                    let tok = tokens[t]
                    ant_llm_dequant_row(&headC, Int32(tok), hp.baseAddress! + t * W)
                    for j in 0..<W { hp[t * W + j] *= embScale }
                    ant_llm_dequant_row_q8(weights.pleEmbedQ8, weights.pleEmbedScales, Int32(pleTot), Int32(tok), pp.baseAddress! + t * pleTot)
                    for j in 0..<pleTot { pp[t * pleTot + j] *= pleScale }
                }
            }
        }

        h.withUnsafeBufferPointer { hp in
            pleProjOut.withUnsafeMutableBufferPointer { pp in
                xq.withUnsafeMutableBufferPointer { xqp in
                    xs.withUnsafeMutableBufferPointer { xsp in
                        matmul(weights.pleProj, hp.baseAddress!, n: T, into: pp.baseAddress!, ldy: pleTot,
                               xq: xqp.baseAddress!, xs: xsp.baseAddress!)
                    }
                }
            }
        }
        for t in 0..<T {
            let base = t * pleTot
            for l in 0..<s.layers {
                let off = base + l * pleDim
                for j in 0..<pleDim { pleSliceBuf[j] = pleProjOut[off + j] * projScale }
                pleSliceBuf.withUnsafeBufferPointer { sp in
                    pleCombined.withUnsafeMutableBufferPointer { cp in
                        ant_llm_rms_norm(sp.baseAddress!, weights.pleNorm, 0, weights.eps, Int32(pleDim), cp.baseAddress! + off)
                    }
                }
                for j in 0..<pleDim { pleCombined[off + j] = (pleCombined[off + j] + pleRaw[off + j]) * invSqrt2 }
            }
        }

        let firstShared = s.firstKVShared
        for i in 0..<firstShared {
            let ly = weights.layers[i]
            let hd = ly.headDim, kvSrc = ly.prevKV
            let invFreq = ly.isGlobal ? weights.invGlobal : weights.invSlide
            let qDim = s.heads * hd
            let qkvDim = (s.heads + 2 * s.kvHeads) * hd

            h.withUnsafeBufferPointer { hp in
                hn.withUnsafeMutableBufferPointer { hnp in
                    for t in 0..<T {
                        ant_llm_rms_norm(hp.baseAddress! + t * W, ly.inNorm, 0, weights.eps, Int32(W), hnp.baseAddress! + t * W)
                    }
                }
            }

            hn.withUnsafeBufferPointer { hnp in
                qkv.withUnsafeMutableBufferPointer { qkvp in
                    xq.withUnsafeMutableBufferPointer { xqp in
                        xs.withUnsafeMutableBufferPointer { xsp in
                            matmul(ly.qkv!, hnp.baseAddress!, n: T, into: qkvp.baseAddress!, ldy: qkvDim,
                                   xq: xqp.baseAddress!, xs: xsp.baseAddress!)
                        }
                    }
                }
            }

            let kvCap = kvCapacities[kvSrc]
            let window = ly.isGlobal ? 0 : s.slideWindow
            let wrapsWindow = !ly.isGlobal && (pos0 + T > kvCap)
            qkv.withUnsafeBufferPointer { qp in
                qOnly.withUnsafeMutableBufferPointer { qop in
                    kCache[kvSrc].withUnsafeMutableBufferPointer { kp in
                        vCache[kvSrc].withUnsafeMutableBufferPointer { vp in
                            for t in 0..<T {
                                let pos = pos0 + t
                                let row = qp.baseAddress! + t * qkvDim
                                let qDst = qop.baseAddress! + t * qDim
                                for hi in 0..<s.heads {
                                    let off = hi * hd
                                    ant_llm_rms_norm(row + off, ly.qNorm, 0, weights.eps, Int32(hd), qDst + off)
                                    ant_llm_rope_apply(qDst + off, Int32(hd), Int32(hd), invFreq, Int32(pos))
                                }
                            }
                            if !wrapsWindow {
                                for t in 0..<T {
                                    let pos = pos0 + t
                                    let row = qp.baseAddress! + t * qkvDim
                                    let writeSlot = pos % kvCap
                                    for kvh in 0..<s.kvHeads {
                                        let kSrc = (s.heads + kvh) * hd
                                        let vSrc = (s.heads + s.kvHeads + kvh) * hd
                                        let cacheOff = (writeSlot * s.kvHeads + kvh) * hd
                                        ant_llm_rms_norm(row + kSrc, ly.kNorm!, 0, weights.eps, Int32(hd), kp.baseAddress! + cacheOff)
                                        ant_llm_rope_apply(kp.baseAddress! + cacheOff, Int32(hd), Int32(hd), invFreq, Int32(pos))
                                        ant_llm_rms_norm(row + vSrc, nil, 0, weights.eps, Int32(hd), vp.baseAddress! + cacheOff)
                                    }
                                }
                                att.withUnsafeMutableBufferPointer { aop in
                                    scoresBuf.withUnsafeMutableBufferPointer { sp in
                                        if threads == 1 {
                                            ant_llm_attn_prefill_range(qop.baseAddress!, kp.baseAddress!, vp.baseAddress!, nil,
                                                                       aop.baseAddress!, sp.baseAddress!,
                                                                       Int32(T), Int32(pos0), Int32(s.heads), Int32(s.kvHeads), Int32(hd),
                                                                       Int32(window), Int32(kvCap), 1.0, 0, Int32(s.heads))
                                        } else {
                                            pool.parallelFor(s.heads) { h0, h1 in
                                                ant_llm_attn_prefill_range(qop.baseAddress!, kp.baseAddress!, vp.baseAddress!, nil,
                                                                           aop.baseAddress!, sp.baseAddress!,
                                                                           Int32(T), Int32(pos0), Int32(s.heads), Int32(s.kvHeads), Int32(hd),
                                                                           Int32(window), Int32(kvCap), 1.0, Int32(h0), Int32(h1))
                                            }
                                        }
                                    }
                                }
                            } else {
                                // Sliding-window cache wraps within this chunk: write each position's K/V and run its
                                // attention before later tokens overwrite older ring slots still needed by earlier queries.
                                att.withUnsafeMutableBufferPointer { aop in
                                    scoresBuf.withUnsafeMutableBufferPointer { sp in
                                        for t in 0..<T {
                                            let pos = pos0 + t
                                            let row = qp.baseAddress! + t * qkvDim
                                            let writeSlot = pos % kvCap
                                            for kvh in 0..<s.kvHeads {
                                                let kSrc = (s.heads + kvh) * hd
                                                let vSrc = (s.heads + s.kvHeads + kvh) * hd
                                                let cacheOff = (writeSlot * s.kvHeads + kvh) * hd
                                                ant_llm_rms_norm(row + kSrc, ly.kNorm!, 0, weights.eps, Int32(hd), kp.baseAddress! + cacheOff)
                                                ant_llm_rope_apply(kp.baseAddress! + cacheOff, Int32(hd), Int32(hd), invFreq, Int32(pos))
                                                ant_llm_rms_norm(row + vSrc, nil, 0, weights.eps, Int32(hd), vp.baseAddress! + cacheOff)
                                            }
                                            let qTok = qop.baseAddress! + t * qDim
                                            let aTok = aop.baseAddress! + t * qDim
                                            if threads == 1 {
                                                ant_llm_attn_prefill_range(qTok, kp.baseAddress!, vp.baseAddress!, nil,
                                                                           aTok, sp.baseAddress!,
                                                                           1, Int32(pos), Int32(s.heads), Int32(s.kvHeads), Int32(hd),
                                                                           Int32(window), Int32(kvCap), 1.0, 0, Int32(s.heads))
                                            } else {
                                                pool.parallelFor(s.heads) { h0, h1 in
                                                    ant_llm_attn_prefill_range(qTok, kp.baseAddress!, vp.baseAddress!, nil,
                                                                               aTok, sp.baseAddress!,
                                                                               1, Int32(pos), Int32(s.heads), Int32(s.kvHeads), Int32(hd),
                                                                               Int32(window), Int32(kvCap), 1.0, Int32(h0), Int32(h1))
                                                }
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
                y.withUnsafeMutableBufferPointer { yp in
                    xq.withUnsafeMutableBufferPointer { xqp in
                        xs.withUnsafeMutableBufferPointer { xsp in
                            matmul(ly.o, ap.baseAddress!, n: T, into: yp.baseAddress!, ldy: W,
                                   xq: xqp.baseAddress!, xs: xsp.baseAddress!)
                        }
                    }
                }
            }
            for t in 0..<T {
                y.withUnsafeBufferPointer { yp in
                    yNormBuf.withUnsafeMutableBufferPointer { ynp in
                        ant_llm_rms_norm(yp.baseAddress! + t * W, ly.postAttNorm, 0, weights.eps, Int32(W), ynp.baseAddress!)
                    }
                }
                let base = t * W
                for j in 0..<W { h[base + j] += yNormBuf[j] }
            }

            h.withUnsafeBufferPointer { hp in
                hn.withUnsafeMutableBufferPointer { hnp in
                    for t in 0..<T {
                        ant_llm_rms_norm(hp.baseAddress! + t * W, ly.preFFNorm, 0, weights.eps, Int32(W), hnp.baseAddress! + t * W)
                    }
                }
            }
            hn.withUnsafeBufferPointer { hnp in
                gu.withUnsafeMutableBufferPointer { gp in
                    xq.withUnsafeMutableBufferPointer { xqp in
                        xs.withUnsafeMutableBufferPointer { xsp in
                            matmul(ly.gateUp, hnp.baseAddress!, n: T, into: gp.baseAddress!, ldy: 2 * ly.layerFF,
                                   xq: xqp.baseAddress!, xs: xsp.baseAddress!)
                        }
                    }
                }
            }
            gu.withUnsafeBufferPointer { gp in
                mlp.withUnsafeMutableBufferPointer { mp in
                    ant_llm_geglu(gp.baseAddress!, mp.baseAddress!, Int32(T), Int32(ly.layerFF))
                }
            }
            mlp.withUnsafeBufferPointer { mp in
                y.withUnsafeMutableBufferPointer { yp in
                    xq.withUnsafeMutableBufferPointer { xqp in
                        xs.withUnsafeMutableBufferPointer { xsp in
                            matmul(ly.down, mp.baseAddress!, n: T, into: yp.baseAddress!, ldy: W,
                                   xq: xqp.baseAddress!, xs: xsp.baseAddress!)
                        }
                    }
                }
            }
            for t in 0..<T {
                y.withUnsafeBufferPointer { yp in
                    yNormBuf.withUnsafeMutableBufferPointer { ynp in
                        ant_llm_rms_norm(yp.baseAddress! + t * W, ly.postFFNorm, 0, weights.eps, Int32(W), ynp.baseAddress!)
                    }
                }
                let base = t * W
                for j in 0..<W { h[base + j] += yNormBuf[j] }
            }

            h.withUnsafeBufferPointer { hp in
                pg.withUnsafeMutableBufferPointer { pgp in
                    xq.withUnsafeMutableBufferPointer { xqp in
                        xs.withUnsafeMutableBufferPointer { xsp in
                            matmul(ly.pleGate, hp.baseAddress!, n: T, into: pgp.baseAddress!, ldy: pleDim,
                                   xq: xqp.baseAddress!, xs: xsp.baseAddress!)
                        }
                    }
                }
            }
            for t in 0..<T {
                let pOff = t * pleDim
                let cOff = t * pleTot + i * pleDim
                for j in 0..<pleDim {
                    let x = pg[pOff + j]
                    let g = 0.5 * x * (1.0 + tanhf(0.7978845608 * (x + 0.044715 * x * x * x)))
                    pg[pOff + j] = g * pleCombined[cOff + j]
                }
            }
            pg.withUnsafeBufferPointer { pgp in
                y.withUnsafeMutableBufferPointer { yp in
                    xq.withUnsafeMutableBufferPointer { xqp in
                        xs.withUnsafeMutableBufferPointer { xsp in
                            matmul(ly.pleProj, pgp.baseAddress!, n: T, into: yp.baseAddress!, ldy: W,
                                   xq: xqp.baseAddress!, xs: xsp.baseAddress!)
                        }
                    }
                }
            }
            let sc = ly.scalar
            for t in 0..<T {
                y.withUnsafeBufferPointer { yp in
                    yNormBuf.withUnsafeMutableBufferPointer { ynp in
                        ant_llm_rms_norm(yp.baseAddress! + t * W, ly.postPLENorm, 0, weights.eps, Int32(W), ynp.baseAddress!)
                    }
                }
                let base = t * W
                for j in 0..<W { h[base + j] = (h[base + j] + yNormBuf[j]) * sc }
            }
        }

        position += T
        kvWrittenThrough = max(kvWrittenThrough, position)
        guard computeLastLogits else { return [] }

        // KV-shared layers (!ly.hasKV) never write KV cache, so only the final token needs them.
        let lastH = (T - 1) * W
        for j in 0..<W { hBuf[j] = h[lastH + j] }
        let lastPle = (T - 1) * pleTot
        for j in 0..<pleTot { pleCombinedBuf[j] = pleCombined[lastPle + j] }
        let lastPos = pos0 + T - 1
        for i in firstShared..<s.layers {
            runSingleLayer(i, pos: lastPos)
        }

        hBuf.withUnsafeBufferPointer { hp in
            hnBuf.withUnsafeMutableBufferPointer { hnp in
                ant_llm_rms_norm(hp.baseAddress!, weights.finalNorm, 0, weights.eps, Int32(W), hnp.baseAddress!)
            }
        }
        var logits = [Float](repeating: 0, count: s.vocab)
        matvec(weights.head, hnBuf, into: &logits)
        if weights.softcap > 0 {
            let cap = weights.softcap, invCap = 1.0 / cap
            for i in 0..<s.vocab { logits[i] = cap * tanhf(logits[i] * invCap) }
        }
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
