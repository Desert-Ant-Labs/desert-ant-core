import DesertAnt

/// The sidecar files, the embedding table, and a ready inference session. The
/// entry point for custom deployments; the public Swift API loads assets itself.
@_spi(GistBindings)
public struct ModelAssets: Sendable {
    /// Contents of `gist_tokenizer.bin` (the pruned-unigram semantic tokenizer).
    public let tokenizer: [UInt8]
    /// The quantized potion embedding table.
    public let embedding: [UInt8]
    /// Contents of `gist_embedding.json` (the table's shape and scale).
    public let embeddingMetaJSON: String
    /// Contents of `gist_config.json` (featurizer/head constants).
    public let configJSON: String
    /// Contents of `taxonomy.json` (slug -> display name).
    public let taxonomyJSON: String
    /// The platform's ready-to-run session for the model artifact.
    let session: any InferenceSession
    /// Whether the session is the Ant Kernels', which holds the embedding table and pool itself: it takes `ids`,
    /// `mask` and `ngrams`, and `embedding` is empty.
    let antKernels: Bool

    /// Bindings entry point: build from an already-constructed session (e.g. the
    /// wasm host's `JSInferenceSession`) plus the sidecars.
    @_spi(GistBindings)
    public init(tokenizer: [UInt8], embedding: [UInt8], embeddingMetaJSON: String,
                configJSON: String, taxonomyJSON: String, session: any InferenceSession) {
        self.tokenizer = tokenizer
        self.embedding = embedding
        self.embeddingMetaJSON = embeddingMetaJSON
        self.configJSON = configJSON
        self.taxonomyJSON = taxonomyJSON
        self.session = session
        self.antKernels = false
    }

    /// Bindings entry point for the Ant Kernels: a session on Gist's `.antk`, which holds the table and the pool, plus
    /// the sidecars it still needs.
    @_spi(GistBindings)
    public init(tokenizer: [UInt8], configJSON: String, taxonomyJSON: String, antKernels session: any InferenceSession) {
        self.tokenizer = tokenizer
        self.embedding = []
        self.embeddingMetaJSON = ""
        self.configJSON = configJSON
        self.taxonomyJSON = taxonomyJSON
        self.session = session
        self.antKernels = true
    }

    /// Build from a resolved model directory: read the sidecars and let the core
    /// pick this platform's session for the selected variant.
    /// Off Apple, a session on the Ant Kernels' file, with no other runtime to stand in: a file that doesn't load, a
    /// CPU whose self-test fails, or the web, throws ``GistError/unsupported(_:)``.
    static func gist(files: StoredModel, variant: GistVariant, computeUnits: ComputeUnits = .all) async throws -> ModelAssets {
        #if os(WASI)
        throw GistError.unsupported(GistError.noBrowserPath)
        #elseif os(Linux) || os(Android) || os(Windows)
        guard GistModel.antKernelsTargets.includesCurrent else {
            throw GistError.unsupported("the Ant Kernels have no build for this CPU")
        }
        guard files.exists(variant.antKernels) else { throw GistError.modelNotFound }
        let session: any InferenceSession
        do {
            session = try await files.inferenceSession(model: variant.antKernels, sdk: GistModel.sdkInfo)
        } catch let error as InferenceError {
            throw GistError.unsupported(error.message)
        } catch {
            throw GistError.unsupported("\(variant.antKernels) didn't load on the Ant Kernels: \(error)")
        }
        guard session.inputWidth("ngrams") != nil else {
            throw GistError.unsupported("\(variant.antKernels) has no ngrams input, so it isn't Gist's network")
        }
        return ModelAssets(tokenizer: try files.read(variant.tokenizer), configJSON: try files.readString(variant.config),
                           taxonomyJSON: try files.readString(variant.taxonomy), antKernels: session)
        #else
        return ModelAssets(
            tokenizer: try files.read(variant.tokenizer),
            embedding: try files.read(variant.embedding),
            embeddingMetaJSON: try files.readString(variant.embeddingMeta),
            configJSON: try files.readString(variant.config),
            taxonomyJSON: try files.readString(variant.taxonomy),
            session: try await files.policySession(
                variant.artifact, policy: variant.runtimePolicy, requested: computeUnits,
                model: GistModel.id, sdk: GistModel.sdkInfo))
        #endif
    }
}

public extension Gist {
    /// The published model repository.
    static var modelRepo: String { GistModel.repo }
    /// The model revision this SDK is built against (pinned; not configurable).
    /// The two variants can share a directory.
    static var modelRevision: String { GistModel.revision }
}
