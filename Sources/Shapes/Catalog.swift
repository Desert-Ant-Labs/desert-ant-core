import DesertAnt

/// The shapes model: on-device shape recognition from a few strokes of ink.
public enum ShapesModel: ModelDeclaration {
    public static let id = "shapes"
    public static let product = "Shapes"
    public static let revision = "v2.3.0"
    public static let sdkVersion = "7.1.0"
    public static let summary = "On-device shape recognition for pen, touch and mouse input."

    /// Per build folder: the kinds, the input steps, where each kind's numbers
    /// sit in the outputs, and the residual gates.
    public static let meta = "shapes_meta.json"

    /// The Ant Kernels' file: the same 4-bit palettes as the Core ML build, every weight its trained value (0.76 MB).
    public static let antKernels = "ant/shapes.antk"
    /// Its Ant path runs on arm64 and x86-64 Linux, Android and Windows. Apple keeps Core ML, and the web has no
    /// Shapes path yet: resolving there throws `ModelStoreError.unsupportedPlatform`.
    public static let antKernelsTargets: AntKernelsTargets = [.linuxAndAndroid, .windowsX86_64, .windowsArm64]

    /// The metadata at the repo root describes both the native and the generated graphs.
    public static func directory(for platform: ModelPlatform) -> String { "." }

    public static func meta(for platform: ModelPlatform) -> String {
        meta
    }

    /// Every build takes `x` [1, 256, C] (the drawing as `Ink` prepares it, C
    /// the meta's channels) and `stroke` [1, 256] (each point's stroke index),
    /// and returns `kind_logits` [1, 18] and `numbers` [1, 125] (every kind's
    /// template numbers, laid out in the meta).
    public static func artifact(for platform: ModelPlatform) -> String {
        platform == .apple ? "coreml-palette4/\(id).mlmodelc" : antKernels
    }

    private static let inputs = [antKernels, meta]
    public static let files: [ModelPlatform: [String]] = [.apple: inputs]
    public static let runtimeFiles: [ModelRuntime: [String]] = [.antKernels: inputs]
}
