import DesertAnt

/// The clip model: on-device selection of a transcript's best moments.
///
/// Two graphs: a per-sentence *selector* (saliency plus start/end probabilities,
/// which propose candidate spans) and a per-span *scorer*. They are separate
/// because the selector also reads five discourse scalars the scorer does not.
/// `artifact(for:)` names the selector's file, since the shared declaration is
/// single-artifact; ``selector(for:)`` and ``scorer(for:)`` name the function
/// inside the file as well as the file.
public enum ClipModel: ModelDeclaration {
    public static let id = "clips"
    public static let product = "Clips"
    public static let revision = "v0.2.1"
    /// The two functions share a Core ML program on iOS 18 and later.
    public static let osFloor = OSFloor.multifunction

    /// No published npm/Maven package (see `docs/development.md`: a model with an
    /// npm package must run real inference in headless Chromium, and this one
    /// needs two sessions, which the wasm host cannot give it). Nothing
    /// cross-checks this the way `ModelCatalogTests` checks emo and redact; keep
    /// it in step with `packages/clips-*` if they land.
    public static let sdkVersion = "7.0.3"
    public static let summary = "Short clips and highlights from talking video and audio: podcasts, interviews, meetings. On-device."

    /// Both functions share the encoder weights. The selector reads 128 tokens and the scorer reads 256.
    public static let stem = "clips"

    /// XLM-R SentencePiece **Unigram** vocab in the compact binary
    /// `Tokenizer.swift` reads. Token ids must match training exactly, so the
    /// vocab ships with the model rather than being reconstructed.
    public static let tokenizer = "clip_tokenizer.bin"

    /// Half of the pipeline: the artifact to open, and which function inside it
    /// to run when it carries more than one graph. A file name alone does not
    /// identify a model on Core ML.
    ///
    /// The tensor names are the graph's own, in the order the pipeline uses them
    /// (selector: ids, mask, disc -> saliency, start_p, end_p; scorer: ids, mask
    /// -> score).
    public struct Export: Sendable, Equatable {
        /// Path relative to the prepared folder, where Apple platforms open the generated program.
        public let file: String
        /// The Core ML function to load, or `nil` for a single-graph artifact.
        public let function: String?
        /// Input tensor names, in pipeline order.
        public let inputs: [String]
        /// Output tensor names, in pipeline order.
        public let outputs: [String]
    }

    /// The generated Core ML program holds the shared encoder once for both functions.
    ///
    /// Reaching a function needs `MLModelConfiguration.functionName`, which
    /// ``Export/function`` carries to `Sources/Inference/CoreMLSession.swift`.
    /// Without it Core ML silently loads the default function, so both halves of
    /// the pipeline would be the selector.
    public static let coreML = "\(stem).mlmodelc"
    public static let selectFunction = "select"
    public static let scoreFunction = "score"

    /// The Ant Kernels' file (int8): both functions over one trunk, stored once, as in the Core ML package. Its tensors keep the Core ML names, and the outputs asked for pick the function.
    public static let antKernels = "ant/\(stem).antk"

    /// Sidecars every platform needs alongside the artifacts.
    public static let sidecars = [tokenizer]
    private static let inputs = [antKernels] + sidecars

    /// Linux, Android and x86_64 Windows run Clips on the Ant Kernels only: a device they can't run on gets
    /// `ClipError.unsupported`.
    public static var runtimeFiles: [ModelRuntime: [String]] { [.antKernels: inputs] }
    /// Its Ant path runs on Linux and Android, and on x86_64 Windows, where its selections match the other x86 hosts'.
    public static let antKernelsTargets: AntKernelsTargets = [.linuxAndAndroid, .windowsX86_64]

    public static let files: [ModelPlatform: [String]] = [.apple: inputs]

    /// The per-sentence selector: the first half of the pipeline, and what the
    /// shared declaration considers *the* model.
    public static func selector(for platform: ModelPlatform) -> Export {
        platform == .apple
            ? Export(file: coreML, function: selectFunction,
                     inputs: ["ids", "mask", "disc"], outputs: ["saliency", "start_p", "end_p"])
            : antSelector
    }

    /// The span scorer, the second half of the pipeline. On Apple this is the
    /// same file as ``selector(for:)`` under a different function.
    public static func scorer(for platform: ModelPlatform) -> Export {
        platform == .apple
            ? Export(file: coreML, function: scoreFunction,
                     inputs: ["ids", "mask"], outputs: ["score"])
            : antScorer
    }

    /// The two halves on the Ant Kernels: one file, the function picked by the outputs asked for.
    static let antSelector = Export(file: antKernels, function: nil, inputs: ["ids", "mask", "disc"],
                                    outputs: ["saliency", "start_p", "end_p"])
    static let antScorer = Export(file: antKernels, function: nil, inputs: ["ids", "mask"], outputs: ["score"])

    /// Core ML's package on Apple, else the Ant Kernels' file.
    public static func artifact(for platform: ModelPlatform) -> String {
        platform == .apple ? coreML : antKernels
    }

    /// The two halves for the platform being built for.
    public static var selector: Export { selector(for: .current) }
    public static var scorer: Export { scorer(for: .current) }
}
