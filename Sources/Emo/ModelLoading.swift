import DesertAnt

/// The sidecar metadata, the semantic tokenizer bytes, and a ready inference
/// session. The entry point for custom deployments; the public Swift API loads
/// assets itself.
@_spi(EmoBindings)
public struct ModelAssets: Sendable {
    /// Contents of `emo_meta.json` (labels + featurizer/tokenizer constants).
    public let metaJSON: String
    /// Contents of `emo_tokenizer.bin` (the pruned-unigram semantic tokenizer).
    public let tokenizer: [UInt8]
    /// The platform's ready-to-run session for the model artifact.
    let session: any InferenceSession

    /// Bindings entry point: build from an already-constructed session (e.g. the
    /// wasm host's `JSInferenceSession`) plus the sidecars.
    @_spi(EmoBindings)
    public init(metaJSON: String, tokenizer: [UInt8], session: any InferenceSession) {
        self.metaJSON = metaJSON
        self.tokenizer = tokenizer
        self.session = session
    }

    /// Build from a resolved model directory: read the sidecars, then on Android, Linux and Windows open the Ant Kernels'
    /// file, with no other runtime to stand in (a device outside ``EmoModel/antKernelsTargets``, a file that doesn't
    /// load, or a CPU whose self-test fails throws ``EmoError/unsupported(_:)``); elsewhere let the core pick this
    /// platform's session for the artifact.
    static func emo(files: StoredModel, computeUnits: ComputeUnits = .all) async throws -> ModelAssets {
        let metaJSON = try files.readString(EmoModel.meta)
        let tokenizer = try files.read(EmoModel.tokenizer)
        #if os(Linux) || os(Android) || os(Windows)
        return ModelAssets(metaJSON: metaJSON, tokenizer: tokenizer, session: try antKernelsSession(files: files))
        #else
        return ModelAssets(
            metaJSON: metaJSON, tokenizer: tokenizer,
            session: try await files.policySession(
                EmoModel.artifact, policy: EmoModel.runtimePolicy, requested: computeUnits,
                model: EmoModel.id, sdk: EmoModel.sdkInfo))
        #endif
    }

    #if os(Linux) || os(Android) || os(Windows)
    /// One thread: a suggestion is about 60us of kernels, and on the farm's Zen 4 a single thread was within 8us of
    /// the fastest count while the runner's default took 50% longer.
    static func antKernelsSession(files: StoredModel) throws -> any InferenceSession {
        guard EmoModel.antKernelsTargets.includesCurrent else {
            throw EmoError.unsupported("the Ant Kernels have no Emo path for this platform and architecture")
        }
        guard files.exists(EmoModel.antKernels) else { throw EmoError.modelNotFound }
        #if canImport(AntKernels)
        let session: any InferenceSession
        do {
            session = licensed(try AntSession(modelPath: files.path(EmoModel.antKernels), options: AntOptions(threads: 1)),
                               sdk: EmoModel.sdkInfo)
        } catch let error as InferenceError {
            throw EmoError.unsupported(error.message)
        } catch {
            throw EmoError.unsupported("\(EmoModel.antKernels) didn't load on the Ant Kernels: \(error)")
        }
        guard session.inputWidth("ids") != nil, session.inputWidth("ngram_buckets") != nil else {
            throw EmoError.unsupported("\(EmoModel.antKernels) is not Emo's text file")
        }
        return session
        #else
        throw EmoError.unsupported("this build has no Ant Kernels")
        #endif
    }
    #endif
}

public extension Emo {
    /// The published model repository.
    static var modelRepo: String { EmoModel.repo }
    /// The model revision this SDK is built against (pinned; not configurable).
    static var modelRevision: String { EmoModel.revision }
}
