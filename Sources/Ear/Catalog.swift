import DesertAnt

/// The ear model: on-device spoken language identification.
///
/// Every platform runs the same graph shape (log-mel in, language logits out)
/// because the frontend is Swift rather than part of the artifact; see
/// `Frontend.swift` for why.
public enum EarModel: ModelDeclaration {
    public static let id = "ear"
    public static let product = "Ear"
    public static let revision = "v0.2.1"
    public static let sdkVersion = "7.0.0"
    public static let summary = "On-device spoken language identification across 102 languages."

    /// Artifact names describe roles rather than the network behind them, so
    /// replacing the detector is a new upload rather than an SDK change.
    ///
    /// Core ML keys its Neural Engine cache by path, so the generated program needs a stable name.
    public static let coreML = "ear.mlmodelc"

    /// Sidecars: the language codes in head order, the geometry the frontend
    /// refuses to hardcode, and the mel filterbank. The filterbank ships as a
    /// table rather than being rebuilt in Swift because the reference filters
    /// are slaney-normalized librosa output, and reimplementing that is a source
    /// of silent drift for the sake of 64 KB.
    public static let languages = "languages.json"
    public static let meta = "ear_meta.json"
    public static let melFilters = "mel_filters.f32"

    /// The Ant Kernels' file: the same network, f16 weights, f32 activations. Its function `ear` takes `image`
    /// `[1, 1, mels, frames]`, the log-mel the frontend computes, and gives `logits` `[1, 103, 1, 1]`.
    public static let antKernels = "ant/ear.antk"
    /// The browser runs the same weights through `@desert-ant-labs/ant-web`.
    public static let antKernelsTargets: AntKernelsTargets = [.linuxAndAndroid, .windowsX86_64, .windowsArm64]

    private static let sidecars = [languages, meta, melFilters]
    private static let inputs = [antKernels] + sidecars

    /// The Ant Kernels file's SHA-256, checked after download and before every load.
    public static let sha256: [String: String] = [
        antKernels: "ae8bf7fd096c98735ab168a3a2b33ae434ba14a28da1a263f95b24e5b0786454",
    ]

    public static let files: [ModelPlatform: [String]] = [.apple: inputs]

    /// The Ant Kernels' file and the sidecars, where ``antKernelsTargets`` include the device.
    public static var runtimeFiles: [ModelRuntime: [String]] { [.antKernels: inputs] }

    public static func artifact(for platform: ModelPlatform) -> String {
        platform == .apple ? coreML : antKernels
    }
}
