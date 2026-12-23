import DesertAnt

/// The uhm model: on-device filler-word detection ("uh", "um", "hmm", ...)
/// with one prediction every 20 ms. Apple builds the detector from `ant/uhm.antk` and
/// uses a separate SoundAnalysis classifier for filler types.
/// The browser runs `ant/uhm.antk` through `@desert-ant-labs/ant-web`.
public enum UhmModel: ModelDeclaration {
    public static let id = "uhm"
    public static let product = "Uhm"
    public static let revision = "v1.2.1"
    public static let sdkVersion = "7.1.1"
    public static let summary = "On-device filler-word detection: frame-precise \"uh\"/\"um\"/\"hmm\" spans."

    /// The SDK default. A caller-selected tier (`Uhm(quality:)`) downloads
    /// through ``Uhm/Quality``: tooling and the shared test fixture expect the
    /// catalog entry to describe one default artifact.
    public static let quality = Uhm.Quality.default.resolved

    public static let coreML = quality.coreML
    public static let antKernels = quality.antKernels
    /// The Ant Kernels file's SHA-256 at `revision`, checked after download and before every load.
    public static let sha256: [String: String] = [
        antKernels: "3441714ceede0a4c4ec4f3192fb84880f3838f0315df6c333190ff2ed9e5055a",
    ]
    public static let antKernelsTargets: AntKernelsTargets = [.linuxAndAndroid, .windowsX86_64, .windowsArm64]

    /// What a WebAssembly core built without `DAL_WASM_ANT` reports as
    /// ``UhmError/unsupported(_:)``. The browser build runs Uhm through ant-web.
    package static let webUnsupported = "the browser build has no Ant Kernels yet"

    /// The conventional name of a Core AI asset supplied by the app.
    public static let coreAI = quality.coreAI
    public static let runtimeFiles: [ModelRuntime: [String]] = quality.runtimeFiles

    /// The ~13 KB per-filler type-labeler head (SoundAnalysis, Apple-only),
    /// downloaded alongside the detector on Apple.
    public static let labeler = "UhmLabel.mlmodel"

    /// The detector's constants (window length, frame hop, thresholds) live in
    /// `Detector.swift`, so there are no config sidecars.
    public static let files: [ModelPlatform: [String]] = quality.files

    public static func artifact(for platform: ModelPlatform) -> String {
        quality.artifact(for: platform)
    }
}
