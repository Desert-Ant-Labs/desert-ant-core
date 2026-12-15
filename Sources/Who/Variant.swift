import DesertAnt

/// The precision of Who's weights. The Ant Kernels files contain int8 weights on every platform.
public enum ModelVariant: String, Sendable, Equatable, CaseIterable, Identifiable {
    /// Retained for apps that stored a precision choice. No fp16 Ant Kernels weights are available.
    case fp16
    case int8

    public var id: String { rawValue }
    public static let `default` = ModelVariant.int8
    public func isAvailable(on platform: ModelPlatform) -> Bool { self == .int8 }

    /// The graphs every variant directory holds: an encoder and a query graph per window, named by the
    /// window's 10 ms frames, so 60 s and 300 s, and the voice graph that joins the pieces, named by its
    /// window's filterbank frames.
    public static let graphs = ["encoder_6000", "queries_6000", "encoder_30000", "queries_30000", "voice_3256"]

    /// All platforms share the filterbanks, embedding layer and metadata.
    public func directory(for platform: ModelPlatform) -> String { "." }

    /// The generated Core ML program on Apple, or the weights the native kernels run directly.
    public func file(_ graph: String, for platform: ModelPlatform) -> String {
        if platform == .apple { return "coreml-\(rawValue)/\(graph).mlmodelc" }
        return graph.hasPrefix("voice_") ? WhoModel.antKernelsVoice : WhoModel.antKernels
    }

    /// A graph's file on this platform.
    public func compiled(_ graph: String) -> String { file(graph, for: .current) }

    /// The first graph the loader opens.
    public func artifact(for platform: ModelPlatform) -> String {
        platform == .apple ? file(Self.graphs[0], for: platform) : WhoModel.antKernels
    }

    private var inputs: [String] {
        [WhoModel.antKernels, WhoModel.antKernelsVoice] + WhoModel.sidecars
    }

    public var files: [ModelPlatform: [String]] { self == .int8 ? [.apple: inputs] : [:] }
    public var runtimeFiles: [ModelRuntime: [String]] { self == .int8 ? [.antKernels: inputs] : [:] }

    public var distribution: ModelDistribution { distribution(revision: WhoModel.revision) }

    /// The same at an explicit repo `revision` (a tag, a branch or a commit hash). Each revision caches separately.
    public func distribution(revision: String) -> ModelDistribution {
        ModelDistribution(repo: WhoModel.repo, revision: revision, files: files, runtimeFiles: runtimeFiles,
                          antKernelsTargets: WhoModel.antKernelsTargets,
                          sha256: revision == WhoModel.revision ? WhoModel.sha256 : [:])
    }
}
