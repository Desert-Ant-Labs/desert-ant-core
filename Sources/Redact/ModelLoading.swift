import DesertAnt

/// The sidecar files plus a ready inference session. The entry point for custom
/// deployments; the public Swift API loads assets itself.
@_spi(RedactBindings)
public struct ModelAssets: Sendable {
    /// Contents of `redact_tokenizer.bin` (compact SentencePiece vocab).
    public let tokenizer: [UInt8]
    /// Contents of `labels.json` (BIOES id->label map).
    public let labelsJSON: String
    /// The platform's ready-to-run session for the model artifact.
    let session: any InferenceSession
    /// Whether the session is the Ant Kernels', which take `ids` and `mask` and whose logits are checked to be finite.
    let antKernels: Bool

    /// Bindings entry point: build from an already-constructed session (e.g. the
    /// wasm host's `JSInferenceSession`) plus the sidecars.
    @_spi(RedactBindings)
    public init(tokenizer: [UInt8], labelsJSON: String, session: any InferenceSession, antKernels: Bool = false) {
        self.tokenizer = tokenizer
        self.labelsJSON = labelsJSON
        self.session = session
        self.antKernels = antKernels
    }

    /// Build from a resolved model directory: read the sidecars, then where RedactModel/antKernelsTargets include
    /// the device, a session on the Ant Kernels' file with no other runtime to stand in (a file that doesn't load, or
    /// a CPU whose self-test fails, throws RedactError/unsupported(_:)); elsewhere the core picks this platform's
    /// session for the artifact.
    static func redact(files: StoredModel, computeUnits: ComputeUnits = .all) async throws -> ModelAssets {
        #if os(Linux) || os(Android) || os(Windows)
        if RedactModel.antKernelsTargets.includesCurrent {
            guard files.exists(RedactModel.antKernels) else { throw RedactError.resourceMissing }
            let session: any InferenceSession
            do {
                session = try await files.inferenceSession(model: RedactModel.antKernels, sdk: RedactModel.sdkInfo)
            } catch let error as InferenceError {
                throw RedactError.unsupported(error.message)
            } catch {
                throw RedactError.unsupported("\(RedactModel.antKernels) didn't load on the Ant Kernels: \(error)")
            }
            guard session.inputWidth("ids") != nil else {
                throw RedactError.unsupported("\(RedactModel.antKernels) is not a text encoder")
            }
            return ModelAssets(tokenizer: try files.read(RedactModel.tokenizer), labelsJSON: try files.readString(RedactModel.labels),
                               session: session, antKernels: true)
        }
        #endif
        return ModelAssets(
            tokenizer: try files.read(RedactModel.tokenizer),
            labelsJSON: try files.readString(RedactModel.labels),
            session: try await files.policySession(
                RedactModel.artifact, policy: RedactModel.runtimePolicy, requested: computeUnits,
                model: RedactModel.id, sdk: RedactModel.sdkInfo))
    }
}

public extension Redact {
    /// The published model repository.
    static var modelRepo: String { RedactModel.repo }
    /// The model revision this SDK is built against (pinned; not configurable).
    static var modelRevision: String { RedactModel.revision }
}
