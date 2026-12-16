import DesertAnt

/// The redact model: multilingual on-device PII detection.
public enum RedactModel: ModelDeclaration {
    public static let id = "redact"
    public static let product = "Redact"
    public static let revision = "v0.4.3"
    public static let sdkVersion = "7.0.1"
    public static let summary = "Multilingual on-device PII detection and redaction."

    /// Compact SentencePiece vocab.
    public static let tokenizer = "redact_tokenizer.bin"
    /// BIOES id -> label map.
    public static let labels = "labels.json"
    /// The Core ML program the SDK builds on Apple platforms.
    public static let coreML = "redact.mlmodelc"
    /// The Ant Kernels' file (int8, 25.1MB): the tagger's one function, `tag`, gives `logits` [1, T, 89] over every
    /// kept token from `ids` and `mask`, positions 0..<T as in the other exports.
    public static let antKernels = "ant/redact.antk"
    /// Where its Ant path runs: Linux, Android and Windows, on arm64 and x86_64.
    public static let antKernelsTargets: AntKernelsTargets = [.linuxAndAndroid, .windowsX86_64, .windowsArm64]

    /// Sidecars every platform needs alongside the artifact.
    public static let sidecars = [tokenizer, labels]
    private static let inputs = [antKernels] + sidecars

    /// Off Apple, Redact runs on the Ant Kernels only: a device they can't run on gets `RedactError.unsupported`.
    public static var runtimeFiles: [ModelRuntime: [String]] { [.antKernels: inputs] }

    /// The Ant Kernels file's SHA-256, checked after download and before every load.
    public static let sha256: [String: String] = [
        antKernels: "8ddfc24a46cb656ad681313e6accc4433ec330e6b56be743706aaedfd8cb9f34",
    ]

    /// Apple builds the Core ML program from these files. The browser uses the ant-web catalog.
    public static let files: [ModelPlatform: [String]] = [.apple: inputs]

    /// What a WebAssembly core built without `DAL_WASM_ANT` reports in `RedactError.unsupported`. The browser build runs
    /// Redact through ant-web.
    @_spi(RedactBindings) public static let browserUnsupported = "Redact doesn't run in the browser yet"

    /// Core ML's package on Apple, else the Ant Kernels' file. Core ML takes a fixed window of 256 with baked
    /// position ids; the Ant file takes the window's tokens unpadded.
    public static func artifact(for platform: ModelPlatform) -> String {
        platform == .apple ? coreML : antKernels
    }
}
