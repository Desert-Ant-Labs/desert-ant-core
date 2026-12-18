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

public struct DiffusionGemmaOptions: Sendable, Equatable {
    public var canvasLength: Int
    public var maxDenoisingSteps: Int
    public var entropyBound: Float
    public var temperatureStart: Float
    public var temperatureEnd: Float
    public var confidenceThreshold: Float
    public var stabilityThreshold: Int
    public var earlyEosStop: Bool
    public var seed: UInt64

    public init(
        canvasLength: Int = 256,
        maxDenoisingSteps: Int = 48,
        entropyBound: Float = 0.1,
        temperatureStart: Float = 0.8,
        temperatureEnd: Float = 0.4,
        confidenceThreshold: Float = 0.005,
        stabilityThreshold: Int = 1,
        earlyEosStop: Bool = true,
        seed: UInt64 = 42
    ) {
        self.canvasLength = canvasLength
        self.maxDenoisingSteps = maxDenoisingSteps
        self.entropyBound = entropyBound
        self.temperatureStart = temperatureStart
        self.temperatureEnd = temperatureEnd
        self.confidenceThreshold = confidenceThreshold
        self.stabilityThreshold = stabilityThreshold
        self.earlyEosStop = earlyEosStop
        self.seed = seed
    }
}

public struct DiffusionGemmaStepEvent: Sendable, Equatable {
    public let canvasIndex: Int
    public let step: Int
    public let maxSteps: Int
    public let committedTokens: [Int]
    public let draftTokens: [Int]
    public let acceptedMask: [Bool]
    public let meanEntropy: Float
    public let tokensAcceptedThisStep: Int
    public let isFinalStep: Bool
}

public struct DiffusionGemmaStats: Sendable, Equatable {
    public let promptTokens: Int
    public let generatedTokens: Int
    public let canvasesCompleted: Int
    public let denoisingSteps: Int
    public let prefillSeconds: Double
    public let decodeSeconds: Double

    public var tokensPerForward: Double {
        denoisingSteps > 0 ? Double(generatedTokens) / Double(denoisingSteps) : 0
    }
}

/// Shared multi-canvas Entropy-Bound block-diffusion sampler used across CPU and Vulkan backends.
package func runDiffusionGemmaGenerate(
    shape s: DiffusionGemmaShape,
    prompt: [Int],
    maxTokens: Int,
    sampling: Sampling,
    stop: Set<Int>?,
    resetCache: Bool,
    diffusion: DiffusionGemmaOptions,
    onDiffusionStep: ((DiffusionGemmaStepEvent) -> Bool)?,
    onToken: ((Int) -> Bool)?,
    resetFn: () -> Void,
    encodeFn: ([Int]) throws -> Void,
    denoiseStepFn: ([Int], Bool, Float, UInt64, Bool) throws -> (argmax: [Int], sampled: [Int], entropies: [Float])
) throws -> (generation: Generation, stats: DiffusionGemmaStats) {
    if resetCache { resetFn() }
    let L = min(s.canvasLength, max(1, diffusion.canvasLength > 0 ? diffusion.canvasLength : s.canvasLength))
    let maxNew = max(0, maxTokens)
    let stopSet = stop ?? Set([1, 106, 50, s.eos])
    let maxSteps = max(1, diffusion.maxDenoisingSteps)
    let tMax: Float
    let tMin: Float
    let effectiveSeed: UInt64
    switch sampling {
    case .greedy:
        tMax = diffusion.temperatureStart
        tMin = diffusion.temperatureEnd
        effectiveSeed = diffusion.seed
    case .topP(_, _, let temperature, let seed):
        if temperature > 0 {
            tMax = temperature
            tMin = min(temperature, diffusion.temperatureEnd)
        } else {
            tMax = diffusion.temperatureStart
            tMin = diffusion.temperatureEnd
        }
        effectiveSeed = seed
    }

    let tPrefill0 = ant_now()
    try encodeFn(prompt)
    let prefillSec = ant_now() - tPrefill0

    if maxNew == 0 {
        let stats = DiffusionGemmaStats(
            promptTokens: prompt.count, generatedTokens: 0,
            canvasesCompleted: 0, denoisingSteps: 0,
            prefillSeconds: prefillSec, decodeSeconds: 0
        )
        let gen = Generation(
            tokens: [], stopped: false, promptTokens: prompt.count,
            prefillSeconds: prefillSec, decodeSeconds: 0
        )
        return (gen, stats)
    }

    var rngState: UInt64 = effectiveSeed ^ 0x9E37_79B9_7F4A_7C15
    func nextU64() -> UInt64 {
        rngState = rngState &* 6364136223846793005 &+ 1442695040888963407
        return rngState
    }
    func randomCanvas() -> [Int] {
        var c = [Int](repeating: 0, count: L)
        for i in 0..<L { c[i] = Int(nextU64() % UInt64(s.vocab)) }
        return c
    }

    let maxCanvases = max(1, (maxNew + L - 1) / L)
    let tDec0 = ant_now()
    var generated: [Int] = []
    var stopped = false
    var cancelled = false
    var totalSteps = 0
    var canvasesDone = 0
    var prevFullCanvas: [Int]? = nil

    for canvasIdx in 0..<maxCanvases {
        if let prev = prevFullCanvas {
            try encodeFn(prev)
        }
        var currentCanvas = randomCanvas()
        var argmaxCanvas = currentCanvas
        var prevArgmaxHistory: [[Int]] = []
        var hasSC = false
        var committedCount = 0
        var canvasCommittedTokens: [Int] = []
        var stepsThisCanvas = 0

        for stepRev in stride(from: maxSteps, through: 1, by: -1) {
            let temp = tMin + (tMax - tMin) * (Float(stepRev) / Float(maxSteps))
            let (newArgmax, denoiserSample, entropies) = try denoiseStepFn(
                currentCanvas, hasSC, temp, nextU64(), stepRev > 1
            )
            stepsThisCanvas += 1
            totalSteps += 1
            hasSC = true

            // Entropy-bound acceptance: sort entropies ascending, accept prefix where cumsum(H) - H_i <= entropyBound
            var order = Array(0..<L)
            order.sort { entropies[$0] < entropies[$1] }
            var accepted = [Bool](repeating: false, count: L)
            var cumsum: Float = 0
            var acceptedCount = 0
            for idx in order {
                let h = entropies[idx]
                cumsum += h
                if cumsum - h <= diffusion.entropyBound {
                    accepted[idx] = true
                    acceptedCount += 1
                } else {
                    break
                }
            }

            // Freeze already-committed prefix positions so emitted tokens never change on later steps
            var frozenArgmax = newArgmax
            for i in 0..<canvasCommittedTokens.count where i < L {
                frozenArgmax[i] = canvasCommittedTokens[i]
                accepted[i] = true
            }

            // Update canvas for next step, keeping committed prefix positions fixed
            var nextCanvas = [Int](repeating: 0, count: L)
            for i in 0..<L {
                if i < canvasCommittedTokens.count {
                    nextCanvas[i] = canvasCommittedTokens[i]
                } else {
                    nextCanvas[i] = accepted[i] ? denoiserSample[i] : Int(nextU64() % UInt64(s.vocab))
                }
            }
            currentCanvas = nextCanvas

            // Adaptive stopping (full canvas)
            let meanH = entropies.reduce(0, +) / Float(L)
            let isStable: Bool
            if diffusion.stabilityThreshold == 0 {
                isStable = true
            } else {
                isStable = (prevArgmaxHistory.count == diffusion.stabilityThreshold)
                    && prevArgmaxHistory.allSatisfy { $0 == frozenArgmax }
                prevArgmaxHistory.append(frozenArgmax)
                if prevArgmaxHistory.count > diffusion.stabilityThreshold {
                    prevArgmaxHistory.removeFirst()
                }
            }
            argmaxCanvas = frozenArgmax
            let fullConverged = (isStable && meanH < diffusion.confidenceThreshold) || (stepRev == 1)

            // Early EOS prefix-complete check (ABI_CONTRACT section 2.4.2)
            var earlyEosIndex: Int? = nil
            if diffusion.earlyEosStop, let e = frozenArgmax.firstIndex(where: { stopSet.contains($0) }) {
                let prefixConfident = (0...e).allSatisfy { accepted[$0] && entropies[$0] <= diffusion.entropyBound }
                if prefixConfident || fullConverged {
                    earlyEosIndex = e
                }
            }
            let isFinalStep = fullConverged || (earlyEosIndex != nil)

            // Advance monotonic committed prefix cursor (ABI_CONTRACT section 2.4.1)
            let targetCommit: Int
            if isFinalStep {
                targetCommit = earlyEosIndex.map { $0 + 1 } ?? L
            } else {
                var k = committedCount
                while k < L && accepted[k] && entropies[k] <= diffusion.entropyBound {
                    k += 1
                }
                targetCommit = k
            }

            // Emit newly committed tokens in strict order, stopping before any stop token or maxTokens
            var hitStopInEmit = false
            if targetCommit > committedCount {
                for pos in committedCount..<targetCommit {
                    let tok = argmaxCanvas[pos]
                    if stopSet.contains(tok) {
                        stopped = true
                        hitStopInEmit = true
                        break
                    }
                    if generated.count >= maxNew {
                        break
                    }
                    generated.append(tok)
                    canvasCommittedTokens.append(tok)
                    if let cb = onToken, !cb(tok) {
                        cancelled = true
                        break
                    }
                }
                committedCount = targetCommit
            }

            if let stepCb = onDiffusionStep {
                let ev = DiffusionGemmaStepEvent(
                    canvasIndex: canvasIdx,
                    step: stepsThisCanvas,
                    maxSteps: maxSteps,
                    committedTokens: canvasCommittedTokens,
                    draftTokens: argmaxCanvas,
                    acceptedMask: accepted,
                    meanEntropy: meanH,
                    tokensAcceptedThisStep: acceptedCount,
                    isFinalStep: isFinalStep || hitStopInEmit || cancelled || generated.count >= maxNew
                )
                if !stepCb(ev) {
                    cancelled = true
                }
            }

            if hitStopInEmit || cancelled || generated.count >= maxNew || isFinalStep {
                break
            }
        }

        canvasesDone += 1
        if stopped || cancelled || generated.count >= maxNew {
            break
        }
        var finalizedCanvas = argmaxCanvas
        for i in 0..<canvasCommittedTokens.count where i < L {
            finalizedCanvas[i] = canvasCommittedTokens[i]
        }
        prevFullCanvas = finalizedCanvas
    }

    let decodeSec = ant_now() - tDec0
    let stats = DiffusionGemmaStats(
        promptTokens: prompt.count,
        generatedTokens: generated.count,
        canvasesCompleted: canvasesDone,
        denoisingSteps: totalSteps,
        prefillSeconds: prefillSec,
        decodeSeconds: decodeSec
    )
    let gen = Generation(
        tokens: generated,
        stopped: stopped && !cancelled,
        promptTokens: prompt.count,
        prefillSeconds: prefillSec,
        decodeSeconds: decodeSec
    )
    return (gen, stats)
}

public final class DiffusionGemmaModel: @unchecked Sendable {
    public let weights: DiffusionGemmaWeights
    public let threads: Int
    public let maxContext: Int
    public private(set) var kvCapacity: Int
    public let maxChunk: Int
    public private(set) var position: Int = 0
    public private(set) var lastDiffusionStats: DiffusionGemmaStats? = nil

    private let pool: Pool
    private var kvCaps: [Int]
    private var kCache: [[Float]]
    private var vCache: [[Float]]
    private var kvWrittenThrough: Int = 0

    package var kvCacheElementCount: Int {
        kCache.reduce(0) { $0 + $1.count } + vCache.reduce(0) { $0 + $1.count }
    }
    package var globalKVAllocatedBytes: Int {
        var total = 0
        for (i, ly) in weights.layers.enumerated() where ly.isGlobal || weights.shape.slideWindow <= 0 {
            total += (kCache[i].count + vCache[i].count) * MemoryLayout<Float>.stride
        }
        return total
    }

    // Persistent diffusion buffers across steps
    private var hBuf: [Float]
    private var embBuf: [Float]
    private var softEmbBuf: [Float]
    private var hnBuf: [Float]
    private var hn2Buf: [Float]
    private var routerInBuf: [Float]
    private var routerLogitsBuf: [Float]
    private var yBuf: [Float]
    private var y1Buf: [Float]
    private var qkvBuf: [Float]
    private var qBuf: [Float]
    private var attBuf: [Float]
    private var guBuf: [Float]
    private var mlpBuf: [Float]
    private var topIdxBuf: [Int32]
    private var topWtsBuf: [Float]
    private var moeOutBuf: [Float]
    private var xqBuf: [Int8]
    /// Off by default. On x86 CPUs without AVX-512 (and on Arm outside Apple platforms) single-token products round the
    /// activations to int8 per 32 values; tests that hold a GPU to the CPU's arithmetic turn that off.
    var exactActivations = false
    private var xsBuf: [Float]
    private var lastLogits: [Float] = []
    private var headBlockLogits: [Float]
    private let headBlockTokens = 16
    private let scTopMax = 512

    public init(path: String, context maxCtx: Int = 2048, threads: Int = 0) throws {
        let w = try DiffusionGemmaWeights(path: path)
        let s = w.shape
        self.weights = w
        let n = threads > 0 ? threads : max(1, Int(ant_cpu_big_cores()))
        self.pool = Pool(threads: n)
        self.threads = pool.threads
        let clampedCtx = min(max(max(128, s.canvasLength * 2), maxCtx), s.maxPositions)
        let initCap = AntLLMKVDefaults.initialCapacity(for: clampedCtx)
        let chunk = min(clampedCtx, max(256, s.canvasLength))
        self.maxContext = clampedCtx
        self.kvCapacity = initCap
        self.maxChunk = chunk

        var caps: [Int] = []
        var kc: [[Float]] = []
        var vc: [[Float]] = []
        caps.reserveCapacity(s.layers)
        kc.reserveCapacity(s.layers)
        vc.reserveCapacity(s.layers)
        for ly in w.layers {
            let cap = (!ly.isGlobal && s.slideWindow > 0) ? min(clampedCtx, s.slideWindow + chunk) : initCap
            caps.append(cap)
            let count = cap * ly.kvHeads * ly.headDim
            kc.append([Float](repeating: 0, count: count))
            vc.append([Float](repeating: 0, count: count))
        }
        self.kvCaps = caps
        self.kCache = kc
        self.vCache = vc

        let W = s.width
        let maxQkvRows = max((s.heads + 2 * s.slideKVHeads) * s.slideHeadDim,
                             (s.heads + s.fullKVHeads) * s.fullHeadDim)
        let maxAttnCols = max(s.heads * s.slideHeadDim, s.heads * s.fullHeadDim)
        let maxCols = max(W, max(maxAttnCols, max(s.sharedFF, s.moeFF)))
        let np = (chunk + 1) / 2
        let nTiles = (np + 3) / 4

        self.hBuf = [Float](repeating: 0, count: chunk * W)
        self.embBuf = [Float](repeating: 0, count: chunk * W)
        self.softEmbBuf = [Float](repeating: 0, count: s.canvasLength * W)
        self.hnBuf = [Float](repeating: 0, count: chunk * W)
        self.hn2Buf = [Float](repeating: 0, count: chunk * W)
        self.routerInBuf = [Float](repeating: 0, count: chunk * W)
        self.routerLogitsBuf = [Float](repeating: 0, count: chunk * s.experts)
        self.yBuf = [Float](repeating: 0, count: chunk * W)
        self.y1Buf = [Float](repeating: 0, count: chunk * W)
        self.qkvBuf = [Float](repeating: 0, count: chunk * maxQkvRows)
        self.qBuf = [Float](repeating: 0, count: chunk * maxAttnCols)
        self.attBuf = [Float](repeating: 0, count: chunk * maxAttnCols)
        self.guBuf = [Float](repeating: 0, count: chunk * 2 * s.sharedFF)
        self.mlpBuf = [Float](repeating: 0, count: chunk * s.sharedFF)
        self.topIdxBuf = [Int32](repeating: 0, count: chunk * s.topK)
        self.topWtsBuf = [Float](repeating: 0, count: chunk * s.topK)
        self.moeOutBuf = [Float](repeating: 0, count: chunk * s.topK * W)
        self.xqBuf = [Int8](repeating: 0, count: max(chunk * maxCols, nTiles * (maxCols / 32) * 256))
        self.xsBuf = [Float](repeating: 0, count: max(chunk * max(1, maxCols / 32), nTiles * (maxCols / 32) * 8))
        self.headBlockLogits = [Float](repeating: 0, count: min(s.canvasLength, headBlockTokens) * s.vocab)
    }

    private func ensureKVCapacity(_ needed: Int) {
        if needed <= kvCapacity { return }
        let newCap = AntLLMKVDefaults.nextCapacity(current: kvCapacity, needed: needed, maxContext: maxContext)
        let s = weights.shape
        let copyPos = min(position, kvCapacity)
        for (i, ly) in weights.layers.enumerated() {
            if !ly.isGlobal && s.slideWindow > 0 { continue }
            let rowElems = ly.kvHeads * ly.headDim
            let validCount = max(0, copyPos) * rowElems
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
            kvCaps[i] = newCap
        }
        kvCapacity = newCap
    }

    package func resetKVCapacityForTesting(_ cap: Int) throws {
        guard position == 0 else {
            throw AntKernelsError.format("cannot set test KV capacity when position != 0")
        }
        let clamped = min(maxContext, max(1, cap))
        let s = weights.shape
        for (i, ly) in weights.layers.enumerated() {
            if !ly.isGlobal && s.slideWindow > 0 { continue }
            let count = clamped * ly.kvHeads * ly.headDim
            kvCaps[i] = clamped
            kCache[i] = [Float](repeating: 0, count: count)
            vCache[i] = [Float](repeating: 0, count: count)
        }
        kvCapacity = clamped
        kvWrittenThrough = 0
    }

    public func reset() {
        position = 0
        kvWrittenThrough = 0
        if kvCapacity > AntLLMKVDefaults.resetShrinkThreshold {
            let initCap = AntLLMKVDefaults.initialCapacity(for: maxContext)
            if initCap < kvCapacity {
                let s = weights.shape
                for (i, ly) in weights.layers.enumerated() {
                    if !ly.isGlobal && s.slideWindow > 0 { continue }
                    let count = initCap * ly.kvHeads * ly.headDim
                    kvCaps[i] = initCap
                    kCache[i] = [Float](repeating: 0, count: count)
                    vCache[i] = [Float](repeating: 0, count: count)
                }
                kvCapacity = initCap
            }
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
        let ringHigh = max(position, kvWrittenThrough)
        if s.slideWindow > 0 && newPosition < ringHigh {
            for (i, ly) in weights.layers.enumerated() where !ly.isGlobal {
                let ringCap = kvCaps[i]
                if ringCap > 0 && ringHigh > ringCap {
                    let oldestIntact = ringHigh - ringCap
                    let firstNeeded = max(0, newPosition - s.slideWindow)
                    if firstNeeded < oldestIntact {
                        throw AntKernelsError.format(
                            "cannot rewind from position \(ringHigh) to \(newPosition): sliding window \(s.slideWindow) " +
                            "needs position \(firstNeeded), but ring buffer (capacity \(ringCap)) overwrote positions < \(oldestIntact)"
                        )
                    }
                }
            }
        }
        position = newPosition
    }

    @inline(__always)
    private static func hashU01(_ seed: UInt64, _ t: Int, _ v: Int) -> Float {
        var x = seed ^ (UInt64(t) &* 0x9E37_79B9_7F4A_7C15) ^ (UInt64(v) &* 0xBF58_476D_1CE4_E5B9)
        x ^= x >> 30
        x = x &* 0xBF58_476D_1CE4_E5B9
        x ^= x >> 27
        x = x &* 0x94D0_49BB_1331_11EB
        x ^= x >> 31
        let u = Float((x >> 40) & 0x00FF_FFFF) * (1.0 / 16777216.0)
        return max(1e-7, min(1.0 - 1e-7, u))
    }

    private func matmul(_ mat: AntLLMMatrix, _ x: UnsafePointer<Float>, n: Int,
                        into y: UnsafeMutablePointer<Float>, ldy: Int,
                        accumulate: Bool = false) {
        var cm = mat.cMat()
        let rows = mat.rows
        let acc: Int32 = accumulate ? 1 : 0
        xqBuf.withUnsafeMutableBufferPointer { xqp in
            xsBuf.withUnsafeMutableBufferPointer { xsp in
                let xq = exactActivations ? nil : xqp.baseAddress, xs = exactActivations ? nil : xsp.baseAddress
                if let xq, let xs { ant_llm_quant_x(x, Int32(n), Int32(mat.cols), xq, xs) }
                if threads == 1 || rows < 64 {
                    ant_llm_matmul_rows_q8x(&cm, x, xq, xs,
                                            Int32(n), y, Int32(ldy), 0, Int32(rows), acc)
                } else {
                    let align = 32
                    let slices = (rows + align - 1) / align
                    pool.parallelFor(slices) { a, b in
                        let r0 = a * align
                        let r1 = min(rows, b * align)
                        if r0 < r1 {
                            var local = cm
                            ant_llm_matmul_rows_q8x(&local, x, xq, xs,
                                                    Int32(n), y, Int32(ldy), Int32(r0), Int32(r1), acc)
                        }
                    }
                }
            }
        }
    }

    private func embedTokens(_ tokens: ArraySlice<Int>, into dst: inout [Float]) throws {
        let s = weights.shape
        let W = s.width
        let embScale = weights.embedScale
        let T = tokens.count
        let startIdx = tokens.startIndex
        for t in 0..<T {
            let tok = tokens[startIdx + t]
            guard tok >= 0 && tok < s.vocab else {
                throw AntKernelsError.format("token \(tok) outside vocab 0..<\(s.vocab)")
            }
        }
        var headC = weights.head.cMat()
        dst.withUnsafeMutableBufferPointer { dp in
            let base = dp.baseAddress!
            for t in 0..<T {
                let tok = tokens[startIdx + t]
                let row = base + t * W
                ant_llm_dequant_row(&headC, Int32(tok), row)
                for j in 0..<W { row[j] *= embScale }
            }
        }
    }

    private func runLayers(T: Int, pos0: Int, isDecoder: Bool) {
        let s = weights.shape
        let W = s.width
        let E = s.experts
        let K = s.topK
        let eps = weights.eps
        let invSqrtW = 1.0 / sqrtf(Float(W))

        for i in 0..<s.layers {
            let ly = weights.layers[i]
            let hd = ly.headDim
            let kvh = ly.kvHeads
            let gqa = s.heads / kvh
            let qDim = s.heads * hd
            let qkvRows = (s.heads + (ly.isGlobal ? 1 : 2) * kvh) * hd
            let invFreq = ly.isGlobal ? weights.invGlobal : weights.invSlide
            let kvCap = kvCaps[i]
            let window = ly.isGlobal ? 0 : s.slideWindow

            // 1. Input RMSNorm
            hBuf.withUnsafeBufferPointer { hp in
                hnBuf.withUnsafeMutableBufferPointer { hnp in
                    let hBase = hp.baseAddress!, hnBase = hnp.baseAddress!
                    if threads == 1 || T < 4 {
                        for t in 0..<T {
                            ant_llm_rms_norm(hBase + t * W, ly.inNorm, 0, weights.eps, Int32(W), hnBase + t * W)
                        }
                    } else {
                        pool.parallelFor(T) { a, b in
                            for t in a..<b {
                                ant_llm_rms_norm(hBase + t * W, ly.inNorm, 0, weights.eps, Int32(W), hnBase + t * W)
                            }
                        }
                    }
                }
            }

            // 2. QKV projection
            hnBuf.withUnsafeBufferPointer { hnp in
                qkvBuf.withUnsafeMutableBufferPointer { qkvp in
                    matmul(ly.qkv, hnp.baseAddress!, n: T, into: qkvp.baseAddress!, ldy: qkvRows)
                }
            }

            // 3. QK-norm + V-unscaled-norm + RoPE -> qBuf, kCache[i], vCache[i]
            qkvBuf.withUnsafeBufferPointer { qp in
                qBuf.withUnsafeMutableBufferPointer { qop in
                    kCache[i].withUnsafeMutableBufferPointer { kp in
                        vCache[i].withUnsafeMutableBufferPointer { vp in
                            let qkvBase = qp.baseAddress!
                            let qBase = qop.baseAddress!
                            let kBase = kp.baseAddress!
                            let vBase = vp.baseAddress!
                            let body: (Int, Int) -> Void = { a, b in
                                for t in a..<b {
                                    let pos = pos0 + t
                                    let row = qkvBase + t * qkvRows
                                    let qDst = qBase + t * qDim
                                    for hi in 0..<s.heads {
                                        let off = hi * hd
                                        ant_llm_rms_norm(row + off, ly.qNorm, 0, eps, Int32(hd), qDst + off)
                                        ant_llm_rope_apply(qDst + off, Int32(hd), Int32(hd), invFreq, Int32(pos))
                                    }
                                    let slot = pos % kvCap
                                    for kh in 0..<kvh {
                                        let kSrc = (s.heads + kh) * hd
                                        let vSrc = ly.isGlobal ? kSrc : ((s.heads + kvh + kh) * hd)
                                        let cacheOff = (slot * kvh + kh) * hd
                                        ant_llm_rms_norm(row + kSrc, ly.kNorm, 0, eps, Int32(hd), kBase + cacheOff)
                                        ant_llm_rope_apply(kBase + cacheOff, Int32(hd), Int32(hd), invFreq, Int32(pos))
                                        ant_llm_rms_norm(row + vSrc, nil, 0, eps, Int32(hd), vBase + cacheOff)
                                    }
                                }
                            }
                            if threads == 1 || T < 4 {
                                body(0, T)
                            } else {
                                pool.parallelFor(T, body)
                            }
                        }
                    }
                }
            }

            // 4. Attention (causal for encode, bidirectional for denoiseStep, scale = 1.0)
            qBuf.withUnsafeBufferPointer { qop in
                kCache[i].withUnsafeBufferPointer { kp in
                    vCache[i].withUnsafeBufferPointer { vp in
                        attBuf.withUnsafeMutableBufferPointer { aop in
                            let qBase = qop.baseAddress!
                            let kBase = kp.baseAddress!
                            let vBase = vp.baseAddress!
                            let aBase = aop.baseAddress!
                            let totalJobs = s.heads * T
                            let body: (Int, Int) -> Void = { a, b in
                                var scores = [Float](repeating: 0, count: max(1, pos0 + T))
                                for job in a..<b {
                                    let h = job / T
                                    let t = job % T
                                    let kh = h / gqa
                                    let qpos = pos0 + t
                                    let qmin: Int
                                    if window > 0 {
                                        if isDecoder {
                                            qmin = max(0, pos0 - window)
                                        } else {
                                            qmin = qpos >= window ? (qpos - window + 1) : 0
                                        }
                                    } else {
                                        qmin = 0
                                    }
                                    let qmax = isDecoder ? (pos0 + T - 1) : qpos
                                    let span = qmax - qmin + 1
                                    if scores.count < span { scores = [Float](repeating: 0, count: span) }
                                    let qPtr = qBase + t * qDim + h * hd
                                    var mx: Float = -.infinity
                                    for idx in 0..<span {
                                        let slot = (qmin + idx) % kvCap
                                        let kPtr = kBase + (slot * kvh + kh) * hd
                                        var dot: Float = 0
                                        var d = 0
                                        while d + 3 < hd {
                                            dot += qPtr[d] * kPtr[d]
                                                 + qPtr[d + 1] * kPtr[d + 1]
                                                 + qPtr[d + 2] * kPtr[d + 2]
                                                 + qPtr[d + 3] * kPtr[d + 3]
                                            d += 4
                                        }
                                        while d < hd {
                                            dot += qPtr[d] * kPtr[d]
                                            d += 1
                                        }
                                        scores[idx] = dot
                                        if dot > mx { mx = dot }
                                    }
                                    var sum: Float = 0
                                    for idx in 0..<span {
                                        let e = expf(scores[idx] - mx)
                                        scores[idx] = e
                                        sum += e
                                    }
                                    let invSum = 1.0 / max(sum, 1e-12)
                                    let oPtr = aBase + t * qDim + h * hd
                                    for d in 0..<hd { oPtr[d] = 0 }
                                    for idx in 0..<span {
                                        let wt = scores[idx] * invSum
                                        let slot = (qmin + idx) % kvCap
                                        let vPtr = vBase + (slot * kvh + kh) * hd
                                        var d = 0
                                        while d + 3 < hd {
                                            oPtr[d]     += wt * vPtr[d]
                                            oPtr[d + 1] += wt * vPtr[d + 1]
                                            oPtr[d + 2] += wt * vPtr[d + 2]
                                            oPtr[d + 3] += wt * vPtr[d + 3]
                                            d += 4
                                        }
                                        while d < hd {
                                            oPtr[d] += wt * vPtr[d]
                                            d += 1
                                        }
                                    }
                                }
                            }
                            if threads == 1 || totalJobs < 4 {
                                body(0, totalJobs)
                            } else {
                                pool.parallelFor(totalJobs, body)
                            }
                        }
                    }
                }
            }

            // 5. O projection -> yBuf
            attBuf.withUnsafeBufferPointer { ap in
                yBuf.withUnsafeMutableBufferPointer { yp in
                    matmul(ly.o, ap.baseAddress!, n: T, into: yp.baseAddress!, ldy: W)
                }
            }

            // 6. Residual add: H += rms_norm(yBuf, postAttNorm)
            hBuf.withUnsafeMutableBufferPointer { hp in
                yBuf.withUnsafeBufferPointer { yp in
                    let hBase = hp.baseAddress!, yBase = yp.baseAddress!
                    let body: (Int, Int) -> Void = { a, b in
                        var tmp = [Float](repeating: 0, count: W)
                        tmp.withUnsafeMutableBufferPointer { tp in
                            let tPtr = tp.baseAddress!
                            for t in a..<b {
                                ant_llm_rms_norm(yBase + t * W, ly.postAttNorm, 0, eps, Int32(W), tPtr)
                                let hPtr = hBase + t * W
                                for j in 0..<W { hPtr[j] += tPtr[j] }
                            }
                        }
                    }
                    if threads == 1 || T < 4 { body(0, T) } else { pool.parallelFor(T, body) }
                }
            }

            // 7. Pre-FF norms for Shared MLP (hnBuf), MoE (hn2Buf), and Router (routerInBuf)
            hBuf.withUnsafeBufferPointer { hp in
                hnBuf.withUnsafeMutableBufferPointer { hnp in
                    hn2Buf.withUnsafeMutableBufferPointer { hn2p in
                        routerInBuf.withUnsafeMutableBufferPointer { rp in
                            let hBase = hp.baseAddress!
                            let hnBase = hnp.baseAddress!
                            let hn2Base = hn2p.baseAddress!
                            let rBase = rp.baseAddress!
                            let body: (Int, Int) -> Void = { a, b in
                                for t in a..<b {
                                    let x = hBase + t * W
                                    ant_llm_rms_norm(x, ly.preFFNorm, 0, eps, Int32(W), hnBase + t * W)
                                    ant_llm_rms_norm(x, ly.preFFNorm2, 0, eps, Int32(W), hn2Base + t * W)
                                    let rDst = rBase + t * W
                                    ant_llm_rms_norm(x, ly.routerScale, 0, eps, Int32(W), rDst)
                                    for j in 0..<W { rDst[j] *= invSqrtW }
                                }
                            }
                            if threads == 1 || T < 4 { body(0, T) } else { pool.parallelFor(T, body) }
                        }
                    }
                }
            }

            // 8. Shared MLP: GateUp -> GeGLU -> Down -> y1Buf
            hnBuf.withUnsafeBufferPointer { hnp in
                guBuf.withUnsafeMutableBufferPointer { gup in
                    matmul(ly.mlpGateUp, hnp.baseAddress!, n: T, into: gup.baseAddress!, ldy: 2 * s.sharedFF)
                }
            }
            guBuf.withUnsafeBufferPointer { gup in
                mlpBuf.withUnsafeMutableBufferPointer { mp in
                    ant_llm_geglu(gup.baseAddress!, mp.baseAddress!, Int32(T), Int32(s.sharedFF))
                }
            }
            mlpBuf.withUnsafeBufferPointer { mp in
                y1Buf.withUnsafeMutableBufferPointer { y1p in
                    matmul(ly.mlpDown, mp.baseAddress!, n: T, into: y1p.baseAddress!, ldy: W)
                }
            }

            // 9. Router projection + Top-K softmax + per-expert scale
            routerInBuf.withUnsafeBufferPointer { rp in
                routerLogitsBuf.withUnsafeMutableBufferPointer { rlp in
                    matmul(ly.routerProj, rp.baseAddress!, n: T, into: rlp.baseAddress!, ldy: E)
                }
            }
            routerLogitsBuf.withUnsafeBufferPointer { rlp in
                topIdxBuf.withUnsafeMutableBufferPointer { ip in
                    topWtsBuf.withUnsafeMutableBufferPointer { wp in
                        let rlBase = rlp.baseAddress!, iBase = ip.baseAddress!, wBase = wp.baseAddress!
                        for t in 0..<T {
                            let iDst = iBase + t * K
                            let wDst = wBase + t * K
                            ant_llm_topk_route(rlBase + t * E, Int32(E), Int32(K), 1, iDst, wDst)
                            for k in 0..<K {
                                wDst[k] *= ly.routerPerExpertScale[Int(iDst[k])]
                            }
                        }
                    }
                }
            }

            // 10. Grouped MoE: bucket (tok, slot) by expert ID, run batched matmul per active expert
            var expertBuckets = [[(tok: Int, slot: Int)]](repeating: [], count: E)
            for t in 0..<T {
                for k in 0..<K {
                    let eid = Int(topIdxBuf[t * K + k])
                    expertBuckets[eid].append((t, k))
                }
            }
            var activeExperts: [Int] = []
            activeExperts.reserveCapacity(min(E, T * K))
            for e in 0..<E where !expertBuckets[e].isEmpty {
                activeExperts.append(e)
            }

            let moeFF = s.moeFF
            let exact = exactActivations
            hn2Buf.withUnsafeBufferPointer { hn2p in
                moeOutBuf.withUnsafeMutableBufferPointer { mop in
                    let xBase = hn2p.baseAddress!
                    let moBase = mop.baseAddress!
                    let runExpertChunk: (Int, Int) -> Void = { a, b in
                        var maxCnt = 1
                        for idx in a..<b {
                            let c = expertBuckets[activeExperts[idx]].count
                            if c > maxCnt { maxCnt = c }
                        }
                        let np = (maxCnt + 1) / 2
                        let nTiles = (np + 3) / 4
                        let maxCols = max(W, moeFF)
                        var locIn = [Float](repeating: 0, count: maxCnt * W)
                        var locGU = [Float](repeating: 0, count: maxCnt * 2 * moeFF)
                        var locAct = [Float](repeating: 0, count: maxCnt * moeFF)
                        var locOut = [Float](repeating: 0, count: maxCnt * W)
                        var locXq = [Int8](repeating: 0, count: max(maxCnt * maxCols, nTiles * (maxCols / 32) * 256))
                        var locXs = [Float](repeating: 0, count: max(maxCnt * max(1, maxCols / 32), nTiles * (maxCols / 32) * 8))

                        locIn.withUnsafeMutableBufferPointer { inP in
                            locGU.withUnsafeMutableBufferPointer { guP in
                                locAct.withUnsafeMutableBufferPointer { actP in
                                    locOut.withUnsafeMutableBufferPointer { outP in
                                        locXq.withUnsafeMutableBufferPointer { xqP in
                                            locXs.withUnsafeMutableBufferPointer { xsP in
                                                let xq = exact ? nil : xqP.baseAddress, xs = exact ? nil : xsP.baseAddress
                                                for idx in a..<b {
                                                    let eid = activeExperts[idx]
                                                    let pairs = expertBuckets[eid]
                                                    let cnt = pairs.count
                                                    for m in 0..<cnt {
                                                        let tok = pairs[m].tok
                                                        (inP.baseAddress! + m * W).update(from: xBase + tok * W, count: W)
                                                    }
                                                    var guMat = ly.expertsGateUp.slice(rowStart: eid * 2 * moeFF, rows: 2 * moeFF, expertIndex: eid)
                                                    if let xq, let xs { ant_llm_quant_x(inP.baseAddress!, Int32(cnt), Int32(W), xq, xs) }
                                                    ant_llm_matmul_rows_q8x(&guMat, inP.baseAddress!, xq, xs,
                                                                            Int32(cnt), guP.baseAddress!, Int32(2 * moeFF), 0, Int32(2 * moeFF), 0)
                                                    ant_llm_geglu(guP.baseAddress!, actP.baseAddress!, Int32(cnt), Int32(moeFF))

                                                    var dnMat = ly.expertsDown.slice(rowStart: eid * W, rows: W, expertIndex: eid)
                                                    if let xq, let xs { ant_llm_quant_x(actP.baseAddress!, Int32(cnt), Int32(moeFF), xq, xs) }
                                                    ant_llm_matmul_rows_q8x(&dnMat, actP.baseAddress!, xq, xs,
                                                                            Int32(cnt), outP.baseAddress!, Int32(W), 0, Int32(W), 0)

                                                    for m in 0..<cnt {
                                                        let (tok, slot) = pairs[m]
                                                        let dst = moBase + (tok * K + slot) * W
                                                        dst.update(from: outP.baseAddress! + m * W, count: W)
                                                    }
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                    if threads == 1 || activeExperts.count <= 1 {
                        runExpertChunk(0, activeExperts.count)
                    } else {
                        pool.parallelFor(activeExperts.count, runExpertChunk)
                    }
                }
            }

            // 11. FFN Combine: H = (H + rms_norm(rms_norm(y1, postFFNorm1) + rms_norm(y2, postFFNorm2), postFFNorm)) * scalar
            hBuf.withUnsafeMutableBufferPointer { hp in
                y1Buf.withUnsafeBufferPointer { y1p in
                    moeOutBuf.withUnsafeBufferPointer { mop in
                        topWtsBuf.withUnsafeBufferPointer { wp in
                            let hBase = hp.baseAddress!
                            let y1Base = y1p.baseAddress!
                            let moBase = mop.baseAddress!
                            let wBase = wp.baseAddress!
                            let scalar = ly.scalar
                            let body: (Int, Int) -> Void = { a, b in
                                var v2 = [Float](repeating: 0, count: W)
                                var n1 = [Float](repeating: 0, count: W)
                                var n2 = [Float](repeating: 0, count: W)
                                var comb = [Float](repeating: 0, count: W)
                                var nComb = [Float](repeating: 0, count: W)
                                v2.withUnsafeMutableBufferPointer { v2p in
                                    n1.withUnsafeMutableBufferPointer { n1p in
                                        n2.withUnsafeMutableBufferPointer { n2p in
                                            comb.withUnsafeMutableBufferPointer { cp in
                                                nComb.withUnsafeMutableBufferPointer { ncp in
                                                    for t in a..<b {
                                                        let mBase = moBase + t * K * W
                                                        for j in 0..<W { v2p[j] = 0 }
                                                        for k in 0..<K {
                                                            let wt = wBase[t * K + k]
                                                            let src = mBase + k * W
                                                            for j in 0..<W { v2p[j] = fmaf(wt, src[j], v2p[j]) }
                                                        }
                                                        ant_llm_rms_norm(y1Base + t * W, ly.postFFNorm1, 0, eps, Int32(W), n1p.baseAddress!)
                                                        ant_llm_rms_norm(v2p.baseAddress!, ly.postFFNorm2, 0, eps, Int32(W), n2p.baseAddress!)
                                                        for j in 0..<W { cp[j] = n1p[j] + n2p[j] }
                                                        ant_llm_rms_norm(cp.baseAddress!, ly.postFFNorm, 0, eps, Int32(W), ncp.baseAddress!)
                                                        let hPtr = hBase + t * W
                                                        for j in 0..<W { hPtr[j] = (hPtr[j] + ncp[j]) * scalar }
                                                    }
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                            if threads == 1 || T < 4 { body(0, T) } else { pool.parallelFor(T, body) }
                        }
                    }
                }
            }
        }
    }

    /// Causal encoder pass: embeds `tokens`, runs all layers causally, writes KV cache, advances `position`.
    public func encode(tokens: [Int]) throws {
        guard !tokens.isEmpty else { return }
        var idx = 0
        try pool.withCaller(pinned: true, always: true) {
            while idx < tokens.count {
                let end = min(tokens.count, idx + maxChunk)
                let T = end - idx
                guard position + T <= maxContext else {
                    throw AntKernelsError.format("position \(position + T) exceeds maxContext \(maxContext)")
                }
                ensureKVCapacity(position + T)
                try embedTokens(tokens[idx..<end], into: &hBuf)
                runLayers(T: T, pos0: position, isDecoder: false)
                position += T
                kvWrittenThrough = max(kvWrittenThrough, position)
                idx = end
            }
        }
    }

    /// Alias for `encode(tokens:)` to match prompt prefill naming.
    public func prefill(tokens: [Int]) throws {
        try encode(tokens: tokens)
    }

    /// Return the normalized final hidden state for verification after `encode` or `denoiseStep`.
    public func readFinalNormedHidden(T: Int) throws -> [Float] {
        let W = weights.shape.width
        guard T > 0, T <= maxChunk else {
            throw AntKernelsError.format("invalid hidden token count \(T)")
        }
        var out = [Float](repeating: 0, count: T * W)
        hBuf.withUnsafeBufferPointer { hp in
            out.withUnsafeMutableBufferPointer { op in
                for t in 0..<T {
                    ant_llm_rms_norm(hp.baseAddress! + t * W, weights.finalNorm, 0, weights.eps, Int32(W), op.baseAddress! + t * W)
                }
            }
        }
        return out
    }

    /// One bidirectional diffusion denoising step on a canvas of length `<= weights.shape.canvasLength`.
    public func denoiseStep(
        canvas: [Int],
        hasSelfCond: Bool,
        temperature: Float,
        rngSeed: UInt64,
        computeNextSoftEmbed: Bool = true,
        materializeLogits: Bool = false
    ) throws -> (argmax: [Int], sampled: [Int], entropies: [Float]) {
        let s = weights.shape
        let T = canvas.count
        let W = s.width
        let V = s.vocab
        guard T > 0, T <= s.canvasLength else {
            throw AntKernelsError.format("canvas length \(T) must be in 1...\(s.canvasLength)")
        }
        guard position + T <= maxContext else {
            throw AntKernelsError.format("position \(position) + canvas \(T) exceeds maxContext \(maxContext)")
        }
        ensureKVCapacity(position + T)

        var argmax = [Int](repeating: 0, count: T)
        var sampled = [Int](repeating: 0, count: T)
        var entropies = [Float](repeating: 0, count: T)

        if materializeLogits && lastLogits.count < T * V {
            lastLogits = [Float](repeating: 0, count: T * V)
        }

        try pool.withCaller(pinned: true, always: true) {
            // 1. Embed canvas tokens -> embBuf
            try embedTokens(canvas[0..<T], into: &embBuf)

            // 2. Self-conditioning MLP
            if hasSelfCond {
                softEmbBuf.withUnsafeBufferPointer { sep in
                    hnBuf.withUnsafeMutableBufferPointer { hnp in
                        let seBase = sep.baseAddress!, hnBase = hnp.baseAddress!
                        for t in 0..<T {
                            ant_llm_rms_norm(seBase + t * W, weights.scPreNorm, 0, weights.eps, Int32(W), hnBase + t * W)
                        }
                    }
                }
                hnBuf.withUnsafeBufferPointer { hnp in
                    guBuf.withUnsafeMutableBufferPointer { gup in
                        matmul(weights.scGateUp, hnp.baseAddress!, n: T, into: gup.baseAddress!, ldy: 2 * s.sharedFF)
                    }
                }
                guBuf.withUnsafeBufferPointer { gup in
                    mlpBuf.withUnsafeMutableBufferPointer { mp in
                        ant_llm_geglu(gup.baseAddress!, mp.baseAddress!, Int32(T), Int32(s.sharedFF))
                    }
                }
                mlpBuf.withUnsafeBufferPointer { mp in
                    yBuf.withUnsafeMutableBufferPointer { yp in
                        matmul(weights.scDown, mp.baseAddress!, n: T, into: yp.baseAddress!, ldy: W)
                    }
                }
            }

            // Combine emb (+ scOut if hasSelfCond) and apply unscaled RMSNorm -> hBuf
            embBuf.withUnsafeBufferPointer { ep in
                yBuf.withUnsafeBufferPointer { yp in
                    hBuf.withUnsafeMutableBufferPointer { hp in
                        let eBase = ep.baseAddress!, yBase = yp.baseAddress!, hBase = hp.baseAddress!
                        var tmp = [Float](repeating: 0, count: W)
                        tmp.withUnsafeMutableBufferPointer { tp in
                            let tPtr = tp.baseAddress!
                            for t in 0..<T {
                                let ePtr = eBase + t * W
                                if hasSelfCond {
                                    let yPtr = yBase + t * W
                                    for j in 0..<W { tPtr[j] = ePtr[j] + yPtr[j] }
                                } else {
                                    for j in 0..<W { tPtr[j] = ePtr[j] }
                                }
                                ant_llm_rms_norm(tPtr, nil, 0, weights.eps, Int32(W), hBase + t * W)
                            }
                        }
                    }
                }
            }

            // 3. Transformer layers (bidirectional inside canvas)
            runLayers(T: T, pos0: position, isDecoder: true)
            kvWrittenThrough = max(kvWrittenThrough, position + T)

            // 4. Final RMSNorm -> hnBuf
            hBuf.withUnsafeBufferPointer { hp in
                hnBuf.withUnsafeMutableBufferPointer { hnp in
                    let hBase = hp.baseAddress!, hnBase = hnp.baseAddress!
                    for t in 0..<T {
                        ant_llm_rms_norm(hBase + t * W, weights.finalNorm, 0, weights.eps, Int32(W), hnBase + t * W)
                    }
                }
            }

            // 5-7. LM Head + Softcap + Temperature + Argmax + Gumbel + Exact Entropy + Sparse Soft-Embed
            let softcap = weights.softcap
            let invSoftcap: Float = softcap > 0 ? (1.0 / softcap) : 0
            let invTemp: Float = 1.0 / max(temperature, 1e-4)
            let embScale = weights.embedScale
            let headBase = weights.head.cMat()
            let scTop = scTopMax

            var t0 = 0
            while t0 < T {
                let tb = min(headBlockTokens, T - t0)
                hnBuf.withUnsafeBufferPointer { hnp in
                    headBlockLogits.withUnsafeMutableBufferPointer { lp in
                        matmul(weights.head, hnp.baseAddress! + t0 * W, n: tb, into: lp.baseAddress!, ldy: V)
                    }
                }

                // Process each token in the block in parallel
                headBlockLogits.withUnsafeMutableBufferPointer { lp in
                    argmax.withUnsafeMutableBufferPointer { ap in
                        sampled.withUnsafeMutableBufferPointer { sp in
                            entropies.withUnsafeMutableBufferPointer { ep in
                                softEmbBuf.withUnsafeMutableBufferPointer { sep in
                                    let logBase = lp.baseAddress!
                                    let aBase = ap.baseAddress!
                                    let sBase = sp.baseAddress!
                                    let eBase = ep.baseAddress!
                                    let seBase = sep.baseAddress!
                                    let processTok: (Int, Int) -> Void = { a, b in
                                        var rowEmb = computeNextSoftEmbed ? [Float](repeating: 0, count: W) : []
                                        var scIdx = computeNextSoftEmbed ? [Int](repeating: 0, count: scTop) : []
                                        var scProb = computeNextSoftEmbed ? [Float](repeating: 0, count: scTop) : []
                                        var localHead = headBase
                                        for localT in a..<b {
                                            let tokIdx = t0 + localT
                                            let row = logBase + localT * V
                                            var bestV: Float = -.infinity
                                            var bestG: Float = -.infinity
                                            var bestI = 0
                                            var bestGI = 0
                                            for v in 0..<V {
                                                var x = row[v]
                                                if softcap > 0 {
                                                    let c = max(-15.0, min(15.0, x * invSoftcap))
                                                    x = tanhf(c) * softcap
                                                }
                                                x *= invTemp
                                                row[v] = x
                                                if x > bestV { bestV = x; bestI = v }
                                                let u = Self.hashU01(rngSeed, tokIdx, v)
                                                let g = x - logf(-logf(u))
                                                if g > bestG { bestG = g; bestGI = v }
                                            }
                                            aBase[tokIdx] = bestI
                                            sBase[tokIdx] = bestGI

                                            var sumE: Double = 0
                                            var sumED: Double = 0
                                            var cnt = 0
                                            if computeNextSoftEmbed {
                                                scIdx[0] = bestI
                                                scProb[0] = 1.0
                                                cnt = 1
                                            }
                                            for v in 0..<V {
                                                let d = row[v] - bestV
                                                let e = expf(d)
                                                sumE += Double(e)
                                                sumED += Double(e) * Double(d)
                                                if computeNextSoftEmbed && v != bestI && d > -6.0 && cnt < scTop {
                                                    scIdx[cnt] = v
                                                    scProb[cnt] = e
                                                    cnt += 1
                                                }
                                            }
                                            let Z = Float(sumE)
                                            let totED = Float(sumED)
                                            eBase[tokIdx] = max(0.0, logf(Z) - totED / Z)

                                            if computeNextSoftEmbed {
                                                var subSum: Float = 0
                                                for k in 0..<cnt { subSum += scProb[k] }
                                                let invSub = subSum > 0 ? (1.0 / subSum) : 1.0
                                                let dst = seBase + tokIdx * W
                                                for j in 0..<W { dst[j] = 0 }
                                                rowEmb.withUnsafeMutableBufferPointer { rep in
                                                    let rPtr = rep.baseAddress!
                                                    for k in 0..<cnt {
                                                        let pk = scProb[k] * invSub * embScale
                                                        ant_llm_dequant_row(&localHead, Int32(scIdx[k]), rPtr)
                                                        for j in 0..<W { dst[j] = fmaf(pk, rPtr[j], dst[j]) }
                                                    }
                                                }
                                            }
                                        }
                                    }
                                    if threads == 1 || tb < 2 {
                                        processTok(0, tb)
                                    } else {
                                        pool.parallelFor(tb, processTok)
                                    }
                                }
                            }
                        }
                    }
                }

                if materializeLogits {
                    headBlockLogits.withUnsafeBufferPointer { lp in
                        lastLogits.withUnsafeMutableBufferPointer { dst in
                            (dst.baseAddress! + t0 * V).update(from: lp.baseAddress!, count: tb * V)
                        }
                    }
                }
                t0 += tb
            }
        }

        return (argmax, sampled, entropies)
    }

    /// Read top-k logits for position `pos` (call after `denoiseStep(..., materializeLogits: true)`).
    public func topLogits(at pos: Int, k: Int = 5) -> [(Int, Float)] {
        let V = weights.shape.vocab
        guard pos >= 0, (pos + 1) * V <= lastLogits.count, k > 0 else { return [] }
        var best = [(Int, Float)](repeating: (-1, -Float.infinity), count: k)
        let base = pos * V
        for v in 0..<V {
            let val = lastLogits[base + v]
            if val > best[k - 1].1 {
                best[k - 1] = (v, val)
                var j = k - 1
                while j > 0 && best[j].1 > best[j - 1].1 {
                    best.swapAt(j, j - 1)
                    j -= 1
                }
            }
        }
        return best
    }

    /// Full multi-canvas block-diffusion generation matching ABI_CONTRACT.md and Google's Entropy-Bound sampler.
    public func generate(
        prompt: [Int],
        maxTokens: Int,
        sampling: Sampling = .greedy,
        stop: Set<Int>? = nil,
        resetCache: Bool = true,
        diffusion: DiffusionGemmaOptions = .init(),
        onDiffusionStep: ((DiffusionGemmaStepEvent) -> Bool)? = nil,
        onToken: ((Int) -> Bool)? = nil
    ) throws -> Generation {
        let (gen, stats) = try runDiffusionGemmaGenerate(
            shape: weights.shape,
            prompt: prompt,
            maxTokens: maxTokens,
            sampling: sampling,
            stop: stop,
            resetCache: resetCache,
            diffusion: diffusion,
            onDiffusionStep: onDiffusionStep,
            onToken: onToken,
            resetFn: { self.reset() },
            encodeFn: { try self.encode(tokens: $0) },
            denoiseStepFn: { canvas, hasSC, temp, seed, computeSE in
                try self.denoiseStep(
                    canvas: canvas, hasSelfCond: hasSC, temperature: temp,
                    rngSeed: seed, computeNextSoftEmbed: computeSE
                )
            }
        )
        self.lastDiffusionStats = stats
        return gen
    }
}
