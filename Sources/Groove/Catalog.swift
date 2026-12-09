import DesertAnt

/// The groove model: beats, bars, drum hits, sections and energy of a song.
///
/// Every platform runs the same graph (30 s of log-mel in, per-frame logits
/// out) because the frontend and everything after the network are Swift.
public enum GrooveModel: ModelDeclaration {
    public static let id = "groove"
    public static let product = "Groove"
    public static let revision = "v1.0.0"
    public static let sdkVersion = "6.1.0"
    public static let summary = "On-device music analysis: beats, bars, tempo, drum hits, sections and energy."

    /// The Apple artifact is a compiled Core ML program, not an `.mlpackage`.
    /// Core ML keys its specialized Neural Engine program cache on the compiled
    /// model's path, so an `.mlpackage` would recompile on every launch.
    public static let coreML = "groove.mlmodelc"
    public static let liteRT = "groove.tflite"

    /// Sidecars: the geometry and settings the SDK refuses to hardcode, and the
    /// mel filterbank as a table, so the frontend uses the exact filters
    /// instead of rebuilding them.
    public static let meta = "groove_meta.json"
    public static let melFilters = "mel_filters.f32"

    private static let sidecars = [meta, melFilters]

    public static let files: [ModelPlatform: [String]] = [
        .apple: [coreML + "/"] + sidecars,
        .android: [liteRT] + sidecars,
        .linux: [liteRT] + sidecars,
        .windows: [liteRT] + sidecars,
        .web: [liteRT] + sidecars,
    ]

    public static func artifact(for platform: ModelPlatform) -> String {
        platform == .apple ? coreML : liteRT
    }
}
