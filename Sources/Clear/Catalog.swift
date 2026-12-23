import DesertAnt

/// The clear model: on-device speech enhancement (DeepFilterNet3).
public enum ClearModel: ModelDeclaration {
    public static let id = "clear"
    public static let product = "Clear"
    public static let revision = "v0.4.1"
    public static let sdkVersion = "7.1.0"
    public static let summary = "On-device speech enhancement: denoise, dereverb, and loudness-normalize."

    /// The SDK default. The repo also publishes `clear-natural`, which a caller
    /// selects with `Clear(variant:)` and which downloads through ``ModelVariant``:
    /// tooling and the shared test fixture expect the catalog entry to describe
    /// one default artifact.
    public static let variant = ModelVariant.default
    /// The Core ML program the SDK builds on Apple platforms.
    public static let coreML = variant.coreML
    /// The weights for every platform.
    public static let antKernels = variant.antKernels

    /// No sidecars: the DSP front end (`DSP.swift`/`Features.swift`) carries the
    /// constants that would otherwise be a metadata file.
    public static let files: [ModelPlatform: [String]] = variant.files
    /// The conventional name of a Core AI asset supplied by the app.
    public static let coreAI = variant.coreAI
    public static let runtimeFiles: [ModelRuntime: [String]] = variant.runtimeFiles
    public static let antKernelsTargets: AntKernelsTargets = ModelVariant.antKernelsTargets
    /// The default variant's file only, like `files`: each variant's distribution pins its own.
    public static let sha256: [String: String] = ModelVariant.sha256.filter { $0.key == variant.antKernels }

    /// A pinned file with other bytes is ``ClearError/unsupported(_:)``: Clear opens only the files it published.
    public static func refusal(_ reason: String) -> any Error { ClearError.unsupported(reason) }

    public static func artifact(for platform: ModelPlatform) -> String {
        variant.artifact(for: platform)
    }
}
