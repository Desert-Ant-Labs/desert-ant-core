import DesertAnt

/// The tokenizer vocab and one ready session per export. The entry point for
/// custom deployments; the public Swift API loads assets itself.
///
/// On Apple both graphs live in one multifunction asset, so the two sessions
/// share a file and are told apart by function name.
@_spi(ClipBindings)
public struct ModelAssets: Sendable {
    /// Contents of `clip_tokenizer.bin` (the XLM-R unigram vocab).
    public let tokenizer: [UInt8]
    /// Per-sentence saliency + start/end probabilities.
    let selector: any InferenceSession
    /// Per-span quality score.
    let scorer: any InferenceSession
    /// Each session's tensor names.
    let select: ClipModel.Export
    let score: ClipModel.Export
    /// Whether the sessions are the Ant Kernels', whose outputs are checked to be finite.
    let antKernels: Bool

    /// Bindings entry point: build from already-constructed sessions plus the
    /// sidecar.
    @_spi(ClipBindings)
    public init(tokenizer: [UInt8], selector: any InferenceSession, scorer: any InferenceSession) {
        self.init(tokenizer: tokenizer, selector: selector, scorer: scorer, select: ClipModel.selector, score: ClipModel.scorer,
                  antKernels: false)
    }

    /// The browser's entry point: both halves on one Ant Kernels session, as on Linux and Android.
    @_spi(ClipBindings)
    public init(tokenizer: [UInt8], antKernels session: any InferenceSession) throws {
        guard session.inputWidth(ClipModel.antSelector.inputs[0]) != nil else { throw ClipError.modelNotFound }
        self.init(tokenizer: tokenizer, selector: session, scorer: session, select: ClipModel.antSelector,
                  score: ClipModel.antScorer, antKernels: true)
    }

    init(tokenizer: [UInt8], selector: any InferenceSession, scorer: any InferenceSession, select: ClipModel.Export,
         score: ClipModel.Export, antKernels: Bool) {
        self.tokenizer = tokenizer
        self.selector = selector
        self.scorer = scorer
        self.select = select
        self.score = score
        self.antKernels = antKernels
    }

    /// Build from a resolved model directory: read the sidecar and let the core
    /// pick this platform's session for each export.
    ///
    /// Where ``ClipModel/antKernelsTargets`` include the device, one session on the Ant Kernels' file runs both
    /// halves, with no other runtime to stand in: a file that doesn't load, or a CPU whose self-test fails, throws
    /// ``ClipError/unsupported(_:)``.
    static func clip(files: StoredModel, computeUnits: ComputeUnits?) async throws -> ModelAssets {
        let tokenizer = try files.read(ClipModel.tokenizer)
        #if os(Linux) || os(Android) || os(Windows)
        if ClipModel.antKernelsTargets.includesCurrent {
            guard files.exists(ClipModel.antKernels) else { throw ClipError.modelNotFound }
            let session: any InferenceSession
            do {
                session = try await files.inferenceSession(model: ClipModel.antKernels, sdk: ClipModel.sdkInfo)
            } catch let error as InferenceError {
                throw ClipError.unsupported(error.message)
            } catch {
                throw ClipError.unsupported("\(ClipModel.antKernels) didn't load on the Ant Kernels: \(error)")
            }
            guard session.inputWidth(ClipModel.antSelector.inputs[0]) != nil else {
                throw ClipError.unsupported("\(ClipModel.antKernels) is not a text encoder")
            }
            return ModelAssets(tokenizer: tokenizer, selector: session, scorer: session, select: ClipModel.antSelector,
                               score: ClipModel.antScorer, antKernels: true)
        }
        #endif
        let sessions = try await files.policySessions(
            [ClipModel.selector, ClipModel.scorer].map { CoreMLGraph($0.file, function: $0.function) },
            policy: ClipModel.runtimePolicy, requested: computeUnits,
            model: ClipModel.id, sdk: ClipModel.sdkInfo)
        return ModelAssets(tokenizer: tokenizer, selector: sessions[0], scorer: sessions[1], select: ClipModel.selector,
                           score: ClipModel.scorer, antKernels: false)
    }
}

extension StoredModel {
    /// Open one half of the pipeline: the file, and the function inside it when
    /// the artifact carries more than one.
    ///
    /// Core ML raises nothing when the function name is missing: it loads the
    /// default function, so both halves become the selector, surfacing later as
    /// a prediction failure about a missing `score`. Off Apple the name is `nil`
    /// and this is an ordinary per-file load.
    func session(_ export: ClipModel.Export,
                 computeUnits: ComputeUnits) async throws -> any InferenceSession {
        try await inferenceSession(model: export.file, computeUnits: computeUnits,
                                   functionName: export.function, sdk: ClipModel.sdkInfo)
    }
}

public extension Clips {
    /// The published model repository.
    static var modelRepo: String { ClipModel.repo }
    /// The model revision this SDK is built against (pinned; not configurable).
    static var modelRevision: String { ClipModel.revision }
}
