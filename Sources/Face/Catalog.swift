import DesertAnt

/// The face model: a face detector and a face embedder, downloaded on their own.
///
/// The detector finds faces and five landmarks on the photo scaled into a
/// 768 x 768 letterbox. The embedder turns a face, aligned on its landmarks to a
/// 128 x 128 crop, into a 128-number faceprint. `FaceDetector` and Eye download
/// the detector alone; `Face` downloads both. On Apple platforms the two graphs
/// are Core ML programs, every op on the Neural Engine; on Linux, Android and
/// Windows (arm64 and x86-64) each is an Ant Kernels file.
public enum FaceModel: ModelDeclaration {
    public static let id = "face"
    public static let product = "Face"
    public static let revision = "v1.1.0"
    public static let sdkVersion = "7.1.0"
    public static let summary = "On-device face matching across a photo library or through a video."

    /// The embedder this SDK's faceprints come from. Faceprints from different embedders don't compare.
    public static let faceprintModel = "face-1"

    /// The detector: Core ML on Apple, Ant Kernels elsewhere.
    public static func detector(for platform: ModelPlatform) -> String {
        platform == .apple ? "face_detect.mlmodelc" : antDetector
    }

    /// The embedder: Core ML on Apple, Ant Kernels elsewhere.
    public static func embedder(for platform: ModelPlatform) -> String {
        platform == .apple ? "face.mlmodelc" : antEmbedder
    }

    /// The Ant Kernels' detector (f16 weights, 7.6 MB).
    public static let antDetector = "ant/face_detect.antk"
    /// The Ant Kernels' embedder (int8, 9.6 MB).
    public static let antEmbedder = "ant/face.antk"
    /// These platforms run the weights directly. Apple builds both Core ML programs from them.
    public static let antKernelsTargets: AntKernelsTargets = [.linuxAndAndroid, .windowsX86_64, .windowsArm64]

    /// On arm64 and x86-64, a graph's Ant Kernels file. Where ``antKernelsTargets`` include the device
    /// it is the graph's only runtime: a missing file or one that fails to load throws `FaceError.unsupported`.
    static func runtimeFiles(_ ant: String) -> [ModelRuntime: [String]] {
        #if arch(arm64) || arch(x86_64)
        [.antKernels: [ant]]
        #else
        [:]
        #endif
    }

    /// Both graphs' Ant Kernels files: what the whole model (``distribution``) downloads where the Ant Kernels run.
    public static var runtimeFiles: [ModelRuntime: [String]] {
        runtimeFiles(antDetector).merging(runtimeFiles(antEmbedder)) { $0 + $1 }
    }

    public static let files: [ModelPlatform: [String]] = [
        .apple: [antDetector, antEmbedder],
    ]

    public static func artifact(for platform: ModelPlatform) -> String { detector(for: platform) }

    /// The detector's files alone: what `FaceDetector` and Eye download.
    public static var detectorFiles: ModelDistribution {
        ModelDistribution(repo: repo, revision: revision, files: [.apple: [antDetector]],
                          runtimeFiles: runtimeFiles(antDetector), antKernelsTargets: antKernelsTargets)
    }

    /// The embedder's files alone, which `Face` downloads beside the detector's.
    public static var embedderFiles: ModelDistribution {
        ModelDistribution(repo: repo, revision: revision, files: [.apple: [antEmbedder]],
                          runtimeFiles: runtimeFiles(antEmbedder), antKernelsTargets: antKernelsTargets)
    }

    struct Graph {
        let input: String
        let outputs: [String]
        /// The input as `[1, H, W, 3]` pixels in `0...255` (an Ant Kernels file), not `[1, 3, H, W]` in `0...1`.
        var pixels = false
    }

    /// The Ant Kernels files' graphs: `image` pixels, the detector's four heads by name, the embedder's `scores`.
    static let antDetectorGraph = Graph(input: "image", outputs: ["heatmap", "size", "offset", "landmarks"], pixels: true)
    static let antEmbedderGraph = Graph(input: "image", outputs: ["scores"], pixels: true)

    static func detectorGraph(for platform: ModelPlatform) -> Graph {
        platform == .apple
            ? Graph(input: "image", outputs: ["heatmap", "size", "offset", "landmarks"])
            : antDetectorGraph
    }

    static func embedderGraph(for platform: ModelPlatform) -> Graph {
        platform == .apple
            ? Graph(input: "image", outputs: ["embedding"])
            : antEmbedderGraph
    }
}
