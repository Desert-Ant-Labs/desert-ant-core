import DesertAnt

/// The emo model: on-device emoji suggestion.
public enum EmoModel: ModelDeclaration {
    public static let id = "emo"
    public static let product = "Emo"
    public static let revision = "v0.8.0"
    public static let sdkVersion = "7.0.1"
    public static let summary = "Multilingual on-device emoji suggestion."

    /// Labels plus the featurizer/tokenizer constants.
    public static let meta = "emo_meta.json"
    /// Pruned-unigram semantic tokenizer.
    public static let tokenizer = "emo_tokenizer.bin"
    /// The Core ML program the SDK builds on Apple platforms.
    public static let coreML = "emo.mlmodelc"

    /// The Ant Kernels' file (10.3 MB, text family, container version 4): the n-gram bag, the transformer with its
    /// attention pool, and the head, every matrix int8. Android, Linux and Windows run Emo on it alone.
    public static let antKernels = "ant/emo.antk"
    /// Where Emo runs on the Ant Kernels; a device outside these, and the web until the browser runs the Ant Kernels,
    /// gets ``EmoError/unsupported(_:)``.
    public static let antKernelsTargets: AntKernelsTargets = [.linuxAndAndroid, .windowsX86_64, .windowsArm64]

    /// Sidecars every platform needs alongside the artifact.
    public static let sidecars = [meta, tokenizer]
    private static let inputs = [antKernels] + sidecars

    /// Android, Linux and Windows download the Ant Kernels' file and the sidecars, and nothing else.
    public static let runtimeFiles: [ModelRuntime: [String]] = [.antKernels: inputs]
    /// The Ant Kernels' file as v0.8.0 published it. The store refuses other bytes after a download, and the load
    /// refuses them before opening the file, cached or placed in a directory, as ``EmoError/unsupported(_:)``.
    public static let sha256 = [antKernels: "80018fcb9e891c8e00213975550cbef377a5323d7259f5db8dbc15a57cd0666b"]
    public static func refusal(_ reason: String) -> any Error { EmoError.unsupported(reason) }

    public static let files: [ModelPlatform: [String]] = [
        .apple: inputs,
    ]

    /// Core ML reads the tokens as `sem_ids` and a float `sem_mask`; the Ant Kernels' file reads them as `ids` and an
    /// int32 `mask`. The n-gram inputs are the same in both.
    public static func artifact(for platform: ModelPlatform) -> String {
        platform == .apple ? coreML : antKernels
    }
}
