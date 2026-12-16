import DesertAnt

/// The groove model: beats, bars, drum hits, sections and energy of a song.
///
/// Every platform runs the same network over 30 s windows of log-mel, because
/// the frontend and everything after the network are Swift. Apple platforms
/// run it on Core ML. Linux, Android and Windows (arm64 and x86-64) run
/// ``antKernels`` on the Ant Kernels, with no other runtime to stand in: a
/// device whose kernels can't run the file gets
/// ``GrooveError/unsupported(_:)``. The browser runs the same file through
/// `@desert-ant-labs/ant-web`.
public enum GrooveModel: ModelDeclaration {
    public static let id = "groove"
    public static let product = "Groove"
    public static let revision = "v1.1.0"
    public static let sdkVersion = "7.0.1"
    public static let summary = "On-device music analysis: beats, bars, tempo, drum hits, sections and energy."

    /// Core ML keys its Neural Engine cache by path, so the generated program needs a stable name.
    public static let coreML = "groove.mlmodelc"
    /// Groove's image transformer file for the Ant Kernels: the window as a
    /// one-channel image, mels as rows and frames as columns, to per-frame
    /// `events` and `sections`.
    public static let antKernels = "ant/groove.antk"
    public static let antKernelsTargets: AntKernelsTargets = [.linuxAndAndroid, .windowsX86_64, .windowsArm64]

    /// Sidecars: the geometry and settings the SDK refuses to hardcode, and the
    /// mel filterbank as a table, so the frontend uses the exact filters
    /// instead of rebuilding them.
    public static let meta = "groove_meta.json"
    public static let melFilters = "mel_filters.f32"

    private static let sidecars = [meta, melFilters]
    private static let inputs = [antKernels] + sidecars

    /// Each platform's default files. Linux, Android and Windows download ``runtimeFiles``.
    public static let files: [ModelPlatform: [String]] = [.apple: inputs]

    public static let runtimeFiles: [ModelRuntime: [String]] = [.antKernels: inputs]

    /// The Ant Kernels file's SHA-256, checked after download and before every load.
    public static let sha256: [String: String] = [
        antKernels: "e7f6c0fb6634e43a1126d18237e89129c7beb94a4a26f864ead394102eff4da4",
    ]

    /// The network file a platform runs: Core ML on Apple, the Ant Kernels' file everywhere else.
    public static func artifact(for platform: ModelPlatform) -> String {
        platform == .apple ? coreML : antKernels
    }
}
