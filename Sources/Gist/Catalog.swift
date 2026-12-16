import DesertAnt

/// The gist model: on-device content topic tagging.
public enum GistModel: ModelDeclaration {
    public static let id = "gist"
    public static let product = "Gist"
    public static let revision = "v2.3.0"
    public static let sdkVersion = "7.0.1"
    public static let summary = "Multilingual on-device content topic tagging across a 36-topic taxonomy."

    /// Use `Gist(variant: .english)` to download the smaller English model.
    public static let variant = GistVariant.default

    /// Pruned-unigram semantic tokenizer.
    public static let tokenizer = variant.tokenizer
    /// Quantized potion embedding table, plus the JSON describing its shape.
    public static let embedding = variant.embedding
    public static let embeddingMeta = variant.embeddingMeta
    /// Featurizer/head constants (n-gram buckets, threshold, dimensions).
    public static let config = variant.config
    /// Slug -> display name for the 36 topics.
    public static let taxonomy = variant.taxonomy
    /// The classifier head the SDK builds on Apple platforms.
    public static let coreML = variant.coreML
    /// The Ant Kernels' file.
    public static let antKernels = variant.antKernels
    /// Gist runs on the Ant Kernels on every CPU off Apple, with no other runtime: a device that can't run them gets
    /// ``GistError/unsupported(_:)``. The web refuses the same way until the Ant Kernels' browser build carries Gist.
    public static let antKernelsTargets: AntKernelsTargets = [.linuxAndAndroid, .windowsX86_64, .windowsArm64]
    public static let sha256: [String: String] = [antKernels: variant.antKernelsSHA256]
    public static func refusal(_ reason: String) -> any Error { GistError.unsupported(reason) }

    /// Sidecars every platform needs alongside the artifact.
    public static let sidecars = variant.sidecars

    public static let files: [ModelPlatform: [String]] = variant.files
    public static let runtimeFiles: [ModelRuntime: [String]] = variant.runtimeFiles

    public static func artifact(for platform: ModelPlatform) -> String {
        variant.artifact(for: platform)
    }
}
