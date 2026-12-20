import DesertAnt

/// Who identifies who spoke when. Apple builds two graphs per window length and a voice
/// graph from the same two Ant Kernels files the other platforms run directly.
public enum WhoModel: ModelDeclaration {
    public static let id = "who"
    public static let product = "Who"
    public static let revision = "v0.3.5"
    public static let sdkVersion = "7.0.3"
    public static let summary = "On-device speaker labeling: per-person turns with timestamps."

    public static let variant = ModelVariant.default

    /// Sidecars at the repo root include the geometry, the two filterbanks' filters as tables, and
    /// the embedding layer the voices go through.
    public static let meta = "who_meta.json"
    public static let melBanks = "who_mel_banks.f32"
    public static let voiceBanks = "who_voice_banks.f32"
    public static let embedding = "who_embed.f16"

    public static let sidecars = [meta, melBanks, voiceBanks, embedding]

    public static let files: [ModelPlatform: [String]] = variant.files

    /// The Ant Kernels' files: `ant/who.antk` (every window's encoder and query graph, Q8) and `ant/voice.antk` (the
    /// voice graph's trunk).
    public static let antKernels = "ant/who.antk"
    public static let antKernelsVoice = "ant/voice.antk"
    /// Each Ant file's sha256 at ``revision``. The store refuses other bytes after a download, and the load refuses
    /// them before a session opens, cached or placed in a directory, with ``refusal(_:)``. Filled when the files publish.
    public static let sha256: [String: String] = [
        antKernels: "87e9f486fda1da7e166f237aa576f759a209e32c8e706b77526e5d71fa5b1f4d",
        antKernelsVoice: "4533d18cc26b9683cf7f559b88ade80bf2e4782e6d0f5e1b437510eb94f127f9",
    ]
    /// A file Who can't open, such as a pinned file with other bytes: ``WhoError/unsupported(_:)``.
    public static func refusal(_ reason: String) -> any Error { WhoError.unsupported(reason) }
    /// The Ant path runs on arm64 and x86-64 Linux, Android and Windows. Apple keeps Core ML. The browser runs the same
    /// files through `@desert-ant-labs/ant-web`.
    public static let antKernelsTargets: AntKernelsTargets = [.linuxAndAndroid, .windowsX86_64, .windowsArm64]
    /// What a WebAssembly core built without `DAL_WASM_ANT` reports in ``WhoError/unsupported(_:)``. The browser build
    /// runs Who through ant-web.
    public static let webUnsupported = "Who doesn't run in the browser yet; on a server, use @desert-ant-labs/who/native"
    public static var runtimeFiles: [ModelRuntime: [String]] { variant.runtimeFiles }
    public static let osFloor = OSFloor.multifunction

    public static func artifact(for platform: ModelPlatform) -> String {
        variant.artifact(for: platform)
    }
}
