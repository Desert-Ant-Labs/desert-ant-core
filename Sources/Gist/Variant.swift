import DesertAnt

/// Which published gist model to load.
///
/// The default multilingual model covers 36 topics across 101 languages (~74 MB).
/// The English-only build is the same 36 topics and the same classifier head at
/// ~15 MB, for apps that only ever see English/Latin text. **Other scripts are
/// not covered**: non-Latin input degrades to noise.
public enum GistVariant: String, Sendable, Equatable, CaseIterable, Identifiable {
    /// The full model: 36 topics, 101 languages (~74 MB). The SDK default.
    case multilingual
    /// English-only: same 36 topics and head, ~15 MB. English/Latin text only.
    case english

    public var id: String { rawValue }

    /// The variant a `Gist` uses unless told otherwise.
    public static let `default` = GistVariant.multilingual

    /// Filename prefix for the English sidecars and generated program.
    public var pathPrefix: String { self == .english ? "en_" : "" }

    public var tokenizer: String { pathPrefix + "gist_tokenizer.bin" }
    public var embedding: String { pathPrefix + "gist_embedding.i8" }
    public var embeddingMeta: String { pathPrefix + "gist_embedding.json" }
    public var config: String { pathPrefix + "gist_config.json" }
    public var taxonomy: String { pathPrefix + "taxonomy.json" }
    /// The Core ML program the SDK builds on Apple platforms.
    public var coreML: String { pathPrefix + "gist.mlmodelc" }
    /// The Ant Kernels' file: the embedding table, its mean and L2 normalize, the n-gram features after it and the
    /// head, in one text file with no layers. It holds the table, so the Ant path downloads no `gist_embedding.i8`.
    public var antKernels: String { self == .english ? "ant/gist-en.antk" : "ant/gist.antk" }
    /// The Ant Kernels' file's SHA-256 at ``GistModel/revision``: the store refuses other bytes after a download, and
    /// the load refuses them before opening, with ``GistError/unsupported(_:)``.
    public var antKernelsSHA256: String {
        self == .english ? "619662bf6769277b6f94bea497a0815e409fa4e59a203c6af10963c9b4a36e48"
                         : "b51a13a6787950ad44af7b157ad46554d28104cf2cd07e042b6f8e1ef092f4f6"
    }

    /// Apple builds the embedding table and its metadata from the Ant Kernels file.
    public var sidecars: [String] { [tokenizer, embedding, embeddingMeta, config, taxonomy] }

    /// The runnable artifact for `platform`: Core ML on Apple, the Ant Kernels' file everywhere else. The web has no
    /// Ant path yet and refuses with ``GistError/unsupported(_:)``.
    public func artifact(for platform: ModelPlatform) -> String {
        platform == .apple ? coreML : antKernels
    }

    /// What the Ant path needs: the file, the tokenizer, the config and the taxonomy.
    public var antKernelsFiles: [String] { [antKernels, tokenizer, config, taxonomy] }

    /// The artifact for the platform being built for.
    public var artifact: String { artifact(for: .current) }

    /// The browser reads the same weights through the ant-web catalog.
    public var files: [ModelPlatform: [String]] { [.apple: antKernelsFiles] }
    public var runtimeFiles: [ModelRuntime: [String]] { [.antKernels: antKernelsFiles] }

    /// This variant's slice of the model repo: the same repo and pinned revision
    /// as the catalog entry, but only this variant's files, so choosing one
    /// variant never downloads the other.
    public var distribution: ModelDistribution { distribution(revision: GistModel.revision) }

    /// The same slice pinned to an explicit repo `revision`. Each revision
    /// caches separately.
    public func distribution(revision: String) -> ModelDistribution {
        ModelDistribution(repo: GistModel.repo, revision: revision, files: files, runtimeFiles: runtimeFiles,
                          antKernelsTargets: GistModel.antKernelsTargets, sha256: [antKernels: antKernelsSHA256])
    }
}
