import DesertAnt

/// Word-timestamp refinement for any transcript: Core ML on Apple, the Ant Kernels on Linux, Android and Windows; no
/// web, the cascade is two graphs.
public enum AlignModel: ModelDeclaration {
    public static let id = "align"
    public static let product = "Align"
    public static let revision = "v1.2.0"
    public static let sdkVersion = "7.0.0"
    public static let summary = "Word-timestamp refinement for any transcript, on device."

    /// Coarse cascade stage in the Core ML cache.
    public static let coarse = "align-coarse.mlmodelc"
    /// Fine cascade stage in the Core ML cache.
    public static let fine = "align-fine.mlmodelc"

    /// Both stages for the Ant Kernels in one file (family 9, audiocnn, f32), written by align-training's
    /// `tools/export_antkernels.py` from the same checkpoints. It is Align's only runtime wherever ``antKernelsTargets``
    /// include the device; anywhere else off Apple, Align is unsupported.
    public static let antKernels = "ant/align.antk"
    public static let antKernelsTargets: AntKernelsTargets = [.linuxAndAndroid, .windowsX86_64, .windowsArm64]
    /// The file's stage names, which name each stage's logits output.
    public static let coarseStage = "coarse"
    public static let fineStage = "fine"

    /// Frontend geometry, language table and cascade widths.
    public static let config = "refiner_config.json"
    /// `n_mels * bins` little-endian float32, no header.
    public static let melFilters = "mel_filters.bin"
    /// The gradient-boosted correction policy, in the `ALGN` binary format.
    public static let calibratorFile = "calibrator.bin"

    /// Sidecars the refiner needs alongside the two stages.
    public static let sidecars = [config, melFilters, calibratorFile]
    private static let inputs = [antKernels] + sidecars

    /// The Core ML program calls its logits output `var_155` and the Ant Kernels call it `logits`.
    public static let coreMLOutput = "var_155"
    public static let antOutput = "logits"
    /// Which of the two a stage session returns, by the platform whose artifact it opened.
    public static func outputName(for platform: ModelPlatform) -> String {
        platform == .apple ? coreMLOutput : antOutput
    }

    public static let files: [ModelPlatform: [String]] = [
        .apple: inputs,
    ]

    /// Linux, Android and Windows, on arm64 and x86_64, download the Ant Kernels' file and the sidecars.
    public static let runtimeFiles: [ModelRuntime: [String]] = [.antKernels: inputs]
    /// The Ant Kernels' file as v1.2.0 published it. The store refuses other bytes after a download, and the load
    /// refuses them before opening the file, cached or placed in a directory, as ``AlignError/unsupported(_:)``.
    public static let sha256 = [antKernels: "dac3e24c325d620b885a397c274a9507b108a9eb116b6c48ee5eebe6bd5aeb90"]
    public static func refusal(_ reason: String) -> any Error { AlignError.unsupported(reason) }

    /// The cascade's first stage, per platform.
    public static func coarseArtifact(for platform: ModelPlatform) -> String {
        platform == .apple ? coarse : antKernels
    }

    /// The cascade's second stage, per platform.
    public static func fineArtifact(for platform: ModelPlatform) -> String {
        platform == .apple ? fine : antKernels
    }

    /// The cascade runs coarse-then-fine; the coarse stage is the entry point.
    public static func artifact(for platform: ModelPlatform) -> String { coarseArtifact(for: platform) }
}
