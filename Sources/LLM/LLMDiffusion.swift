#if canImport(AntKernels)
import AntKernels
#if canImport(AntKernelsLLM)
import AntKernelsLLM
#endif
#if os(Android)
// Not Foundation on Android: it links ICU into the library. The tokenizer and chat templates use the host's regex
// and JSON there instead.
import FoundationEssentials
#else
import Foundation
#endif

/// Container family identifier for DiffusionGemma `.antk` weight files (`0x8000_000C`).
public let diffusionGemmaFamilyID: UInt32 = 0x8000_000C

/// Sampling and denoising parameters for block-diffusion language models such as DiffusionGemma.
public struct LLMDiffusionOptions: Sendable, Equatable {
    public static let defaultCanvasLength = 256
    public static let supportedCanvasLengths: [Int] = [64, 128, 256]
    public static let `default` = LLMDiffusionOptions()

    /// Number of parallel token slots denoised per canvas (64, 128, or 256).
    public var canvasLength: Int
    /// Maximum denoising iterations per canvas before finalizing the block.
    public var maxDenoisingSteps: Int
    /// Cumulative Shannon entropy budget for the Entropy-Bound sampler.
    public var entropyBound: Float
    /// Initial sampling temperature at step 1 of each canvas.
    public var temperatureStart: Float
    /// Final sampling temperature at the last denoising step of each canvas.
    public var temperatureEnd: Float
    /// Mean token entropy threshold for adaptive convergence stopping.
    public var confidenceThreshold: Float
    /// Consecutive unchanged argmax steps required before adaptive stopping triggers.
    public var stabilityThreshold: Int
    /// Stop denoising a canvas as soon as an EOS token and all preceding slots are accepted.
    public var earlyEosStop: Bool
    /// Deterministic RNG seed for initial canvas noise, renoising, and categorical sampling.
    public var seed: UInt64

    public init(
        canvasLength: Int = defaultCanvasLength,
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

    /// Validates diffusion parameters against supported bounds and an optional model canvas limit.
    public func validate(maxCanvasLength: Int? = nil) throws {
        guard canvasLength > 0 else {
            throw LLMError.invalidInput("canvasLength must be positive, got \(canvasLength)")
        }
        if let limit = maxCanvasLength {
            guard canvasLength <= limit else {
                throw LLMError.invalidInput("canvasLength \(canvasLength) exceeds model canvas limit \(limit)")
            }
            if limit >= 256 && !Self.supportedCanvasLengths.contains(canvasLength) {
                throw LLMError.invalidInput("canvasLength must be one of \(Self.supportedCanvasLengths), got \(canvasLength)")
            }
        } else if !Self.supportedCanvasLengths.contains(canvasLength) {
            throw LLMError.invalidInput("canvasLength must be one of \(Self.supportedCanvasLengths), got \(canvasLength)")
        }
        guard maxDenoisingSteps >= 1 else {
            throw LLMError.invalidInput("maxDenoisingSteps must be at least 1, got \(maxDenoisingSteps)")
        }
        guard entropyBound.isFinite && entropyBound >= 0 else {
            throw LLMError.invalidInput("entropyBound must be finite and non-negative, got \(entropyBound)")
        }
        guard temperatureStart.isFinite && temperatureStart >= 0 else {
            throw LLMError.invalidInput("temperatureStart must be finite and non-negative, got \(temperatureStart)")
        }
        guard temperatureEnd.isFinite && temperatureEnd >= 0 else {
            throw LLMError.invalidInput("temperatureEnd must be finite and non-negative, got \(temperatureEnd)")
        }
        guard confidenceThreshold.isFinite && confidenceThreshold >= 0 else {
            throw LLMError.invalidInput("confidenceThreshold must be finite and non-negative, got \(confidenceThreshold)")
        }
        guard stabilityThreshold >= 0 else {
            throw LLMError.invalidInput("stabilityThreshold must be non-negative, got \(stabilityThreshold)")
        }
    }

    /// Linear temperature decay from `temperatureStart` on step 1 down to `temperatureEnd`.
    public func temperature(atStep step: Int) -> Float {
        guard maxDenoisingSteps > 1 else { return temperatureEnd }
        let clamped = min(max(1, step), maxDenoisingSteps)
        let stepsRemaining = Float(maxDenoisingSteps - clamped + 1)
        return temperatureEnd + (temperatureStart - temperatureEnd) * (stepsRemaining / Float(maxDenoisingSteps))
    }
}

/// Progress snapshot emitted after each denoising step when a caller registers an `onDiffusionStep` callback.
public struct LLMDiffusionEvent: Sendable, Equatable {
    public let canvasIndex: Int
    public let step: Int
    public let maxSteps: Int
    public let committedTokens: [Int]
    public let committedText: String
    public let draftTokens: [Int]
    public let draftText: String
    public let acceptedMask: [Bool]
    public let meanEntropy: Float
    public let tokensAcceptedThisStep: Int
    public let isFinalStep: Bool

    public init(
        canvasIndex: Int,
        step: Int,
        maxSteps: Int,
        committedTokens: [Int],
        committedText: String = "",
        draftTokens: [Int],
        draftText: String = "",
        acceptedMask: [Bool],
        meanEntropy: Float,
        tokensAcceptedThisStep: Int,
        isFinalStep: Bool
    ) {
        self.canvasIndex = canvasIndex
        self.step = step
        self.maxSteps = maxSteps
        self.committedTokens = committedTokens
        self.committedText = committedText
        self.draftTokens = draftTokens
        self.draftText = draftText
        self.acceptedMask = acceptedMask
        self.meanEntropy = meanEntropy
        self.tokensAcceptedThisStep = tokensAcceptedThisStep
        self.isFinalStep = isFinalStep
    }

    /// Decodes a single canvas's tokens to visible text (stateless helper for canvas 0 / unit tests).
    /// Multi-canvas generations use `LLMDiffusionCanvasFilter` to track reasoning spans across canvases.
    package static func decodeVisibleText(
        _ tokens: [Int],
        tokenizer: LLMTokenizer?,
        canvasIndex: Int,
        promptTokens: [Int] = []
    ) -> String {
        let filter = LLMDiffusionCanvasFilter(tokenizer: tokenizer, promptTokens: promptTokens)
        return filter.decodeSlice(tokens, canvasIndex: canvasIndex)
    }
}

/// Stateful per-generation filter that decodes diffusion canvas slices to visible text, omitting
/// leading reasoning channels strictly by token ID (such as Gemma 4 / DiffusionGemma's
/// `<|channel>...<channel|>`, `<think>...</think>`, or `<|content_thinking|>...<|end_message|>`)
/// across one or more canvases. Never scans ordinary decoded text, so literal tags or words like
/// `"thought"` in real answers are never deleted or truncated.
package final class LLMDiffusionCanvasFilter: @unchecked Sendable {
    private static let tokenPairs: [(open: String, close: String)] = [
        ("<|channel>", "<channel|>"),
        ("<think>", "</think>"),
        ("<|content_thinking|>", "<|end_message|>"),
    ]

    private let tokenizer: LLMTokenizer?
    private let pairs: [(open: Int, close: Int)]
    /// Closing token ID awaited when the prompt prefilled an opener or an earlier canvas finalized
    /// while still inside a reasoning channel.
    private var openCloseID: Int?
    private var finalizedCanvasIndex: Int = -1
    private var currentCanvasIndex: Int = -1
    private var currentCommittedTokens: [Int] = []

    package init(tokenizer: LLMTokenizer?, promptTokens: [Int] = []) {
        self.tokenizer = tokenizer
        if let tokenizer {
            let resolved: [(open: Int, close: Int)] = Self.tokenPairs.compactMap { openTag, closeTag in
                guard let openID = tokenizer.tokenID(for: openTag),
                      let closeID = tokenizer.tokenID(for: closeTag) else { return nil }
                return (openID, closeID)
            }
            self.pairs = resolved
            // Detect whether the prompt's trailing generation prefix left a reasoning channel open
            // (for example Gemma 4 after a tool response ending with `<|channel>thought\n`, or Qwen
            // ending with `<think>\n`). Require the opener to sit at the tail of `promptTokens`
            // (at most whitespace or `"thought"` after it) so an opener appearing inside an earlier
            // user message cannot suppress a normal reply.
            var latestOpenIdx = -1
            var pendingClose: Int? = nil
            for (openID, closeID) in resolved {
                if let lastOpen = promptTokens.lastIndex(of: openID) {
                    let lastClose = promptTokens.lastIndex(of: closeID) ?? -1
                    if lastOpen > lastClose && lastOpen > latestOpenIdx {
                        let tail = Array(promptTokens[(lastOpen + 1)...])
                        let tailText = tokenizer.decode(tail).trimmingCharacters(in: .whitespacesAndNewlines)
                        if tail.count <= 4 && (tailText.isEmpty || tailText == "thought") {
                            latestOpenIdx = lastOpen
                            pendingClose = closeID
                        }
                    }
                }
            }
            self.openCloseID = pendingClose
        } else {
            self.pairs = []
            self.openCloseID = nil
        }
    }

    package func decode(
        committedTokens: [Int],
        draftTokens: [Int],
        canvasIndex: Int,
        isFinalStep: Bool
    ) -> (committedText: String, draftText: String) {
        if canvasIndex > currentCanvasIndex && currentCanvasIndex > finalizedCanvasIndex {
            finalizeCanvas(tokens: currentCommittedTokens, canvasIndex: currentCanvasIndex)
        }
        currentCanvasIndex = canvasIndex
        currentCommittedTokens = committedTokens

        let committedText = decodeSlice(committedTokens, canvasIndex: canvasIndex)
        let draftText = decodeSlice(draftTokens, canvasIndex: canvasIndex)

        if isFinalStep {
            finalizeCanvas(tokens: committedTokens, canvasIndex: canvasIndex)
        }
        return (committedText, draftText)
    }

    package func decodeSlice(_ tokens: [Int], canvasIndex: Int) -> String {
        guard let tokenizer, !tokens.isEmpty else { return "" }

        // 1. Inside an open reasoning channel (prefilled by prompt or carried from an earlier canvas).
        if let closeID = openCloseID {
            guard let closeIdx = tokens.firstIndex(of: closeID) else { return "" }
            let tail = Array(tokens[(closeIdx + 1)...])
            return tail.isEmpty ? "" : Self.stripLeadingNewlines(tokenizer.decode(tail))
        }

        // 2. Canvas 0: strip a leading reasoning channel only when opened by its opener token ID.
        if canvasIndex == 0, let first = tokens.first {
            for (openID, closeID) in pairs where first == openID {
                guard let closeIdx = tokens.firstIndex(of: closeID) else { return "" }
                let tail = Array(tokens[(closeIdx + 1)...])
                return tail.isEmpty ? "" : Self.stripLeadingNewlines(tokenizer.decode(tail))
            }
        }

        // 3. Normal answer tokens stay untouched.
        return tokenizer.decode(tokens)
    }

    private func finalizeCanvas(tokens: [Int], canvasIndex: Int) {
        finalizedCanvasIndex = canvasIndex
        if let closeID = openCloseID {
            if tokens.contains(closeID) { openCloseID = nil }
            return
        }
        guard canvasIndex == 0, let first = tokens.first else { return }
        for (openID, closeID) in pairs where first == openID {
            if !tokens.contains(closeID) { openCloseID = closeID }
            return
        }
    }

    private static func stripLeadingNewlines(_ s: String) -> String {
        var idx = s.startIndex
        while idx < s.endIndex && (s[idx] == "\n" || s[idx] == "\r") {
            idx = s.index(after: idx)
        }
        return String(s[idx...])
    }
}

/// Diffusion-specific throughput and convergence metrics from a completed generation.
public struct LLMDiffusionMetrics: Sendable, Equatable {
    public let tokensPerForward: Double
    public let denoisingSteps: Int
    public let canvasesCompleted: Int
    public let meanStepMilliseconds: Double

    public init(
        tokensPerForward: Double,
        denoisingSteps: Int,
        canvasesCompleted: Int,
        meanStepMilliseconds: Double = 0
    ) {
        self.tokensPerForward = tokensPerForward
        self.denoisingSteps = denoisingSteps
        self.canvasesCompleted = canvasesCompleted
        self.meanStepMilliseconds = meanStepMilliseconds
    }
}

/// Which draft proposed the tokens in a speculative call. A struct rather than an enum, so a later release can name a
/// new draft without breaking a `switch` over the ones here.
public struct LLMSpeculativeMethod: RawRepresentable, Hashable, Sendable, CustomStringConvertible {
    public let rawValue: String
    public init(rawValue: String) { self.rawValue = rawValue }
    public var description: String { rawValue }

    /// The model's own multi-token prediction head (Qwen3.5, Qwen4, Inkling).
    public static let mtp = LLMSpeculativeMethod(rawValue: "mtp")
    /// An EAGLE-3 draft head.
    public static let eagle3 = LLMSpeculativeMethod(rawValue: "eagle3")
    /// A Gemma 4 assistant draft.
    public static let assistant = LLMSpeculativeMethod(rawValue: "assistant")
    /// A DFlash-2 block-diffusion draft head (Muse Glimmer 1.5).
    public static let dflash = LLMSpeculativeMethod(rawValue: "dflash")
}

/// Timing and throughput summary from the most recent generation call on a session.
public struct LLMGenerationStats: Sendable, Equatable {
    public let promptTokens: Int
    public let generatedTokens: Int
    public let prefillSeconds: Double
    public let decodeSeconds: Double
    public let diffusion: LLMDiffusionMetrics?
    /// Verify rounds speculative decoding ran: each checks a run of drafted tokens in one forward pass. 0 when the
    /// call did not speculate.
    public let verifySteps: Int
    /// Tokens the draft proposed across those rounds.
    public let draftedTokens: Int
    /// Drafted tokens the model accepted, each one a token it did not have to decode on its own.
    public let acceptedDraftTokens: Int
    /// Which draft proposed the tokens when speculative decoding ran: `.mtp`, `.eagle3` or `.assistant`. nil when it
    /// did not run, or when the backend can't say which draft it used.
    public let speculativeMethod: LLMSpeculativeMethod?
    /// Whether speculative decoding ran in this call. false when it didn't: `LLMOptions.speculative` was off, the
    /// model has no draft, or the backend backed off. nil when the backend can't say, as with a CUDA library from
    /// kernels v0.1.1 or earlier.
    public let usedSpeculation: Bool?
    /// The share of drafted tokens the model accepted, or nil when nothing was drafted.
    public var draftAcceptance: Double? {
        draftedTokens > 0 ? Double(acceptedDraftTokens) / Double(draftedTokens) : nil
    }
    public var timeToFirstToken: Double { prefillSeconds }
    public var totalTokens: Int { promptTokens + generatedTokens }
    public var prefillTokensPerSecond: Double {
        prefillSeconds > 0 ? Double(promptTokens) / prefillSeconds : 0
    }
    public var tokensPerSecond: Double {
        decodeSeconds > 0 ? Double(generatedTokens) / decodeSeconds : 0
    }
    public var tokensPerForward: Double? { diffusion?.tokensPerForward }
    public var denoisingSteps: Int? { diffusion?.denoisingSteps }
    public var canvasesCompleted: Int? { diffusion?.canvasesCompleted }

    public init(
        promptTokens: Int,
        generatedTokens: Int,
        prefillSeconds: Double,
        decodeSeconds: Double,
        diffusion: LLMDiffusionMetrics? = nil,
        verifySteps: Int = 0,
        draftedTokens: Int = 0,
        acceptedDraftTokens: Int = 0,
        speculativeMethod: LLMSpeculativeMethod? = nil,
        speculationReported: Bool = true
    ) {
        self.promptTokens = promptTokens
        self.generatedTokens = generatedTokens
        self.prefillSeconds = prefillSeconds
        self.decodeSeconds = decodeSeconds
        self.diffusion = diffusion
        self.verifySteps = verifySteps
        self.draftedTokens = draftedTokens
        self.acceptedDraftTokens = acceptedDraftTokens
        self.speculativeMethod = verifySteps > 0 ? speculativeMethod : nil
        self.usedSpeculation = verifySteps > 0 ? true : (speculationReported ? false : nil)
    }
}

/// Shape metadata read directly from a DiffusionGemma `.antk` container's 16-word `shape` entry.
package struct DiffusionGemmaContainerShape: Sendable, Equatable {
    package let layers: Int
    package let width: Int
    package let vocab: Int
    package let maxPositions: Int
    package let heads: Int
    package let slideKVHeads: Int
    package let fullKVHeads: Int
    package let slideHeadDim: Int
    package let fullHeadDim: Int
    package let sharedFF: Int
    package let moeFF: Int
    package let experts: Int
    package let topK: Int
    package let slideWindow: Int
    package let canvasLength: Int
    package let eos: Int

    package static func read(atPath path: String) throws -> DiffusionGemmaContainerShape {
        guard let bytes = AntContainer.entryBytes(atPath: path, name: "shape") else {
            throw LLMError.loadFailed("DiffusionGemma container missing shape entry at \(path)")
        }
        guard bytes.count == 16 * 4 else {
            throw LLMError.loadFailed("DiffusionGemma shape entry holds \(bytes.count) bytes, expected 64")
        }
        let words: [Int] = (0..<16).map { idx in
            let o = idx * 4
            let v = UInt32(bytes[o])
                | (UInt32(bytes[o + 1]) << 8)
                | (UInt32(bytes[o + 2]) << 16)
                | (UInt32(bytes[o + 3]) << 24)
            return Int(v)
        }
        let shape = DiffusionGemmaContainerShape(
            layers: words[0], width: words[1], vocab: words[2], maxPositions: words[3],
            heads: words[4], slideKVHeads: words[5], fullKVHeads: words[6],
            slideHeadDim: words[7], fullHeadDim: words[8],
            sharedFF: words[9], moeFF: words[10], experts: words[11], topK: words[12],
            slideWindow: words[13], canvasLength: words[14], eos: words[15]
        )
        guard shape.layers > 0, shape.width > 0, shape.width % 32 == 0,
              shape.vocab > 0, shape.vocab % 4 == 0, shape.maxPositions > 0,
              shape.heads > 0, shape.slideKVHeads > 0, shape.fullKVHeads > 0,
              shape.heads % shape.slideKVHeads == 0, shape.heads % shape.fullKVHeads == 0,
              shape.slideHeadDim > 0, shape.fullHeadDim > 0,
              shape.sharedFF > 0, shape.moeFF > 0,
              shape.experts > 0, shape.topK > 0, shape.topK <= shape.experts,
              shape.slideWindow > 0, shape.canvasLength > 0,
              shape.eos >= 0, shape.eos < shape.vocab else {
            throw LLMError.loadFailed("invalid DiffusionGemma shape \(words)")
        }
        return shape
    }
}

/// Output from a single bidirectional denoising forward pass over a canvas.
package struct DiffusionStepResult: Sendable {
    package let argmaxTokens: [Int]
    package let sampledTokens: [Int]
    package let entropies: [Float]

    package init(argmaxTokens: [Int], sampledTokens: [Int], entropies: [Float]) {
        self.argmaxTokens = argmaxTokens
        self.sampledTokens = sampledTokens
        self.entropies = entropies
    }
}

/// Minimal backend-agnostic interface for running block-diffusion encode and denoise steps.
package protocol DiffusionStepRunner: AnyObject, Sendable {
    var vocabSize: Int { get }
    var maxCanvasLength: Int { get }
    var maxContext: Int { get }
    var position: Int { get }
    var backend: LLMBackend { get }

    func reset()
    func encode(tokens: [Int]) throws
    func denoiseStep(
        canvas: [Int],
        hasSelfCond: Bool,
        temperature: Float,
        rngSeed: UInt64,
        computeNextSoftEmbed: Bool
    ) throws -> DiffusionStepResult
}

/// Coordinates multi-canvas block-diffusion decoding, Entropy-Bound acceptance, monotonic committed-prefix
/// streaming, early EOS termination, and diffusion stats collection.
package final class DiffusionGenerationCoordinator: @unchecked Sendable {
    package let runner: any DiffusionStepRunner
    package private(set) var lastMetrics: LLMDiffusionMetrics?

    package init(runner: any DiffusionStepRunner) {
        self.runner = runner
    }

    package var position: Int { runner.position }
    package var backend: LLMBackend { runner.backend }

    package func reset() {
        runner.reset()
        lastMetrics = nil
    }

    /// Computes Entropy-Bound acceptance mask: sort entropies ascending and accept while `cumsum(H) - H_i <= bound`.
    package static func acceptByEntropyBound(entropies: [Float], bound: Float) -> (mask: [Bool], count: Int) {
        let count = entropies.count
        var order = Array(0..<count)
        order.sort { a, b in
            if entropies[a] != entropies[b] { return entropies[a] < entropies[b] }
            return a < b
        }
        var accepted = [Bool](repeating: false, count: count)
        var cumsum: Float = 0
        var acceptedCount = 0
        for idx in order {
            let h = entropies[idx]
            cumsum += h
            if cumsum - h <= bound {
                accepted[idx] = true
                acceptedCount += 1
            } else {
                break
            }
        }
        return (accepted, acceptedCount)
    }

    package func generate(
        prompt: [Int],
        maxTokens: Int,
        stop: Set<Int>,
        resetCache: Bool,
        options: LLMDiffusionOptions,
        tokenizer: LLMTokenizer?,
        onDiffusionStep: ((LLMDiffusionEvent) -> Bool)?,
        onToken: ((Int) -> Bool)?
    ) throws -> (generation: Generation, metrics: LLMDiffusionMetrics) {
        try options.validate(maxCanvasLength: runner.maxCanvasLength)
        guard !prompt.isEmpty else {
            throw LLMError.invalidInput("prompt cannot be empty")
        }
        guard maxTokens >= 0 else {
            throw LLMError.invalidInput("maxTokens must be non-negative")
        }

        if resetCache { runner.reset() }
        lastMetrics = nil

        let tPrefill0 = Date().timeIntervalSinceReferenceDate
        try runner.encode(tokens: prompt)
        let prefillSec = Date().timeIntervalSinceReferenceDate - tPrefill0

        if maxTokens == 0 {
            let metrics = LLMDiffusionMetrics(tokensPerForward: 0, denoisingSteps: 0, canvasesCompleted: 0, meanStepMilliseconds: 0)
            lastMetrics = metrics
            let gen = Generation(tokens: [], stopped: false, promptTokens: prompt.count,
                                 prefillSeconds: prefillSec, decodeSeconds: 0)
            return (gen, metrics)
        }

        let activeL = min(options.canvasLength, runner.maxCanvasLength)
        let vocab = runner.vocabSize
        let maxCanvases = max(1, (maxTokens + activeL - 1) / activeL)

        var rngState: UInt64 = options.seed ^ 0x9E37_79B9_7F4A_7C15
        func nextU64() -> UInt64 {
            rngState = rngState &* 6364136223846793005 &+ 1442695040888963407
            return rngState
        }
        func randomCanvas() -> [Int] {
            var c = [Int](repeating: 0, count: activeL)
            for i in 0..<activeL {
                c[i] = Int(nextU64() % UInt64(max(1, vocab)))
            }
            return c
        }

        let tDec0 = Date().timeIntervalSinceReferenceDate
        var generated: [Int] = []
        var totalSteps = 0
        var canvasesDone = 0
        var stopped = false
        var cancelled = false
        var lastFinalizedCanvas: [Int]? = nil
        let canvasFilter = LLMDiffusionCanvasFilter(tokenizer: tokenizer, promptTokens: prompt)

        for canvasIdx in 0..<maxCanvases {
            if let prev = lastFinalizedCanvas {
                try runner.encode(tokens: prev)
            }

            var currentCanvas = randomCanvas()
            var committedTokens: [Int] = []
            var committedCount = 0
            var argmaxCanvas = currentCanvas
            var prevArgmaxHistory: [[Int]] = []
            var hasSC = false
            var hitStopInCanvas = false

            for step in 1...options.maxDenoisingSteps {
                let temp = options.temperature(atStep: step)
                let stepResult = try runner.denoiseStep(
                    canvas: currentCanvas,
                    hasSelfCond: hasSC,
                    temperature: temp,
                    rngSeed: nextU64(),
                    computeNextSoftEmbed: step < options.maxDenoisingSteps
                )
                guard stepResult.argmaxTokens.count == activeL,
                      stepResult.sampledTokens.count == activeL,
                      stepResult.entropies.count == activeL else {
                    throw LLMError.invalidInput("diffusion step output length mismatch (expected \(activeL))")
                }

                totalSteps += 1
                hasSC = true

                let (acceptedMask, acceptedCount) = Self.acceptByEntropyBound(
                    entropies: stepResult.entropies,
                    bound: options.entropyBound
                )
                let meanH = stepResult.entropies.reduce(0, +) / Float(activeL)
                let isStable: Bool
                if options.stabilityThreshold == 0 {
                    isStable = true
                } else {
                    isStable = (prevArgmaxHistory.count == options.stabilityThreshold)
                        && prevArgmaxHistory.allSatisfy { $0 == stepResult.argmaxTokens }
                    prevArgmaxHistory.append(stepResult.argmaxTokens)
                    if prevArgmaxHistory.count > options.stabilityThreshold {
                        prevArgmaxHistory.removeFirst()
                    }
                }
                argmaxCanvas = stepResult.argmaxTokens

                // Lock accepted contiguous prefix (never mutating already committed positions).
                var nextCanvas = [Int](repeating: 0, count: activeL)
                for i in 0..<activeL {
                    if i < committedCount {
                        nextCanvas[i] = committedTokens[i]
                    } else if acceptedMask[i] {
                        nextCanvas[i] = stepResult.sampledTokens[i]
                    } else {
                        nextCanvas[i] = Int(nextU64() % UInt64(max(1, vocab)))
                    }
                }
                currentCanvas = nextCanvas

                // Advance contiguous confident prefix starting at committedCount.
                // Entropy-Bound accepts one exploratory token past the budget (`cumsum - h <= bound`),
                // so require `entropies[pos] <= entropyBound` before permanently committing a slot to `onToken`.
                var newCommittedCount = committedCount
                while newCommittedCount < activeL
                    && acceptedMask[newCommittedCount]
                    && stepResult.entropies[newCommittedCount] <= options.entropyBound {
                    newCommittedCount += 1
                }

                // Check early EOS stop: all positions 0...eosPos are accepted (or committed).
                var earlyEosTriggered = false
                var eosCutoff = newCommittedCount
                if options.earlyEosStop {
                    for pos in committedCount..<newCommittedCount {
                        if stop.contains(nextCanvas[pos]) {
                            earlyEosTriggered = true
                            eosCutoff = pos
                            break
                        }
                    }
                }

                let converged = (isStable && meanH < options.confidenceThreshold)
                let isFinalStep = earlyEosTriggered || converged || (step == options.maxDenoisingSteps)

                // Emit newly committed prefix tokens in order without duplicates.
                let emitLimit: Int
                if earlyEosTriggered {
                    emitLimit = eosCutoff
                } else if isFinalStep {
                    // On final step, finalize the entire canvas from argmax/committed tokens up to first stop.
                    emitLimit = activeL
                } else {
                    emitLimit = newCommittedCount
                }

                if emitLimit > committedCount {
                    for pos in committedCount..<emitLimit {
                        let tok = (pos < newCommittedCount) ? nextCanvas[pos] : argmaxCanvas[pos]
                        if stop.contains(tok) {
                            hitStopInCanvas = true
                            stopped = true
                            break
                        }
                        if generated.count >= maxTokens {
                            break
                        }
                        committedTokens.append(tok)
                        generated.append(tok)
                        committedCount = committedTokens.count
                        if let onToken, !onToken(tok) {
                            cancelled = true
                            break
                        }
                        if generated.count >= maxTokens {
                            break
                        }
                    }
                }

                if earlyEosTriggered {
                    hitStopInCanvas = true
                    stopped = true
                }

                let reachedMax = generated.count >= maxTokens
                let finalFlag = isFinalStep || hitStopInCanvas || reachedMax || cancelled

                if let onDiffusionStep {
                    var draftView = argmaxCanvas
                    for i in 0..<min(committedTokens.count, activeL) {
                        draftView[i] = committedTokens[i]
                    }
                    let (committedText, draftText) = canvasFilter.decode(
                        committedTokens: committedTokens,
                        draftTokens: draftView,
                        canvasIndex: canvasIdx,
                        isFinalStep: finalFlag
                    )
                    let event = LLMDiffusionEvent(
                        canvasIndex: canvasIdx,
                        step: step,
                        maxSteps: options.maxDenoisingSteps,
                        committedTokens: committedTokens,
                        committedText: committedText,
                        draftTokens: draftView,
                        draftText: draftText,
                        acceptedMask: acceptedMask,
                        meanEntropy: meanH,
                        tokensAcceptedThisStep: acceptedCount,
                        isFinalStep: finalFlag
                    )
                    if !onDiffusionStep(event) {
                        cancelled = true
                    }
                }

                if finalFlag || cancelled {
                    break
                }
            }

            canvasesDone += 1
            if hitStopInCanvas || generated.count >= maxTokens || cancelled {
                break
            }
            // Prepare finalized canvas for causal KV cache encoding before next canvas.
            var finalized = argmaxCanvas
            for i in 0..<min(committedTokens.count, activeL) {
                finalized[i] = committedTokens[i]
            }
            lastFinalizedCanvas = finalized
        }

        let decodeSec = Date().timeIntervalSinceReferenceDate - tDec0
        let genCount = min(generated.count, maxTokens)
        let tpf = totalSteps > 0 ? Double(genCount) / Double(totalSteps) : 0
        let msStep = totalSteps > 0 ? (decodeSec * 1000.0) / Double(totalSteps) : 0
        let metrics = LLMDiffusionMetrics(
            tokensPerForward: tpf,
            denoisingSteps: totalSteps,
            canvasesCompleted: canvasesDone,
            meanStepMilliseconds: msStep
        )
        lastMetrics = metrics

        let gen = Generation(
            tokens: Array(generated.prefix(genCount)),
            stopped: stopped,
            promptTokens: prompt.count,
            prefillSeconds: prefillSec,
            decodeSeconds: decodeSec
        )
        return (gen, metrics)
    }
}
#endif
