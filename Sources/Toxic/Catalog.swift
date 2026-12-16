import DesertAnt

/// Toxic runs on Core ML on Apple platforms and on the Ant Kernels elsewhere.
/// All platforms use the same tokenizer and `toxic_meta.json`.
public enum ToxicModel: ModelDeclaration {
    public static let id = "toxic"
    public static let product = "Toxic"
    public static let revision = "v0.2.3"
    public static let sdkVersion = "7.0.1"
    public static let summary = "On-device hate-speech triage in 35 languages."

    /// The tokenizer as the SDK reads it, shared by every runtime: the pieces, the merges and the added tokens.
    public static let tokenizer = "toxic_tokenizer.bin"
    /// The embedding table as the SDK reads it, shared by every runtime: the SDK looks a text's rows up itself and
    /// feeds the graph embeddings, so the graph has no lookup and runs on the Neural Engine whole.
    public static let table = "toxic_table.bin"
    /// Per runtime folder: the graph's input and output names, the heads in output order, the tokenizer's
    /// window and special ids, the default threshold per head.
    public static let meta = "toxic_meta.json"

    /// The generated program and the shared metadata have different paths.
    public static let coreMLDirectory = "coreml-mixed"
    public static let antMetaDirectory = "."

    public static func directory(for platform: ModelPlatform) -> String { antMetaDirectory }

    /// The platform's meta, relative to the repo root.
    public static func meta(for platform: ModelPlatform) -> String {
        meta
    }

    /// The Ant Kernels' file (container family 3, the pre-LN trunk): the 4-bit table inside, every other matrix int8
    /// with a scale per row. It takes `ids` and `mask`, int32 `[1, 128]`, and returns `probabilities`, `[1, 11]`.
    public static let antKernels = "ant/toxic.antk"
    /// The Ant Kernels' file as ``revision`` published it, the bytes that passed the accuracy bar. The store refuses
    /// other bytes after a download, and the load refuses them before opening the file, cached or placed in a
    /// directory, as ``ToxicError/unsupported(_:)``.
    public static let sha256 = [antKernels: "44995c948b675569a27341197a173a5e60c55dd0e9d9925cf9998fcb3a6d16c6"]
    public static func refusal(_ reason: String) -> any Error { ToxicError.unsupported(reason) }
    /// Linux and Android (arm64 and x86-64) and Windows (x86-64 and arm64): the Ant Kernels are Toxic's only runtime
    /// there. The browser and other devices get `ToxicError.unsupported`.
    public static let antKernelsTargets: AntKernelsTargets = [.linuxAndAndroid, .windowsX86_64, .windowsArm64]
    /// The SDK extracts the token table from the weights when it builds the Core ML program.
    private static let inputs = [antKernels, meta, tokenizer]
    public static let files: [ModelPlatform: [String]] = [.apple: inputs]
    public static let runtimeFiles: [ModelRuntime: [String]] = [.antKernels: inputs]

    /// The Core ML program on Apple (it takes `embeddings`, `[1, 128, 384]`, and a float `attention_mask`, the SDK
    /// looking the rows up in ``table``), the Ant Kernels' file everywhere else.
    public static func artifact(for platform: ModelPlatform) -> String {
        platform == .apple ? "\(coreMLDirectory)/\(id).mlmodelc" : antKernels
    }

    /// Why Toxic can't run on this device, or nil where it can: Apple, the browser's Ant Kernels core, and the Ant Kernels' targets.
    public static var unsupportedHere: String? {
        #if os(WASI) && DAL_WASM_ANT
        return nil
        #else
        if files[.current] != nil || antKernelsTargets.includesCurrent { return nil }
        return ModelPlatform.current == .web
            ? "Toxic doesn't run in the browser in this SDK"
            : "Toxic has no runtime on this device: it runs on Apple platforms, on Linux and Android (arm64 and x86-64) and on Windows"
        #endif
    }

    /// The Core ML program targets iOS 18 and macOS 15.
    public static let osFloor = OSFloor.multifunction
}
