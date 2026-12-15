import DesertAnt

/// The variant's name is also the stem of its Ant Kernels file.
public enum ModelVariant: String, Sendable, Equatable, CaseIterable, Identifiable {
    /// Studio: the more aggressive denoise/dereverb. The SDK default.
    case clearStudio = "clear-studio"
    /// Natural: lighter touch, keeps more of the room.
    case clearNatural = "clear-natural"

    public var id: String { rawValue }

    /// The variant a `Clear` uses unless told otherwise.
    public static let `default` = ModelVariant.clearStudio

    public var displayName: String {
        switch self {
        case .clearStudio: "clear-studio"
        case .clearNatural: "clear-natural"
        }
    }

    /// The Core ML program the SDK builds on Apple platforms.
    public var coreML: String { "\(rawValue).mlmodelc" }
    /// The weights for this variant on every platform.
    public var antKernels: String { "ant/\(rawValue).antk" }
    /// The conventional name of a Core AI asset supplied by the app.
    public var coreAI: String { "\(rawValue).aimodel" }

    /// The runnable artifact for `platform`: Core ML on Apple, the Ant Kernels' file everywhere else.
    public func artifact(for platform: ModelPlatform) -> String {
        platform == .apple ? coreML : antKernels
    }

    public func artifact(for runtime: ModelRuntime) -> String {
        switch runtime {
        case .coreML: coreML
        case .coreAI: coreAI
        case .antKernels: antKernels
        }
    }

    public var runtimeFiles: [ModelRuntime: [String]] { [.antKernels: [antKernels]] }

    /// Where Clear runs natively on the Ant Kernels (browser runs through `@desert-ant-labs/ant-web`).
    public static let antKernelsTargets: AntKernelsTargets = [.linuxAndAndroid, .windowsX86_64, .windowsArm64]

    /// The Ant Kernels files' SHA-256, checked after download and before every load.
    public static let sha256: [String: String] = [
        "ant/clear-studio.antk": "14dc205f5c1c1b82d278f6c63aafe76db1ce2676cc80302db9078a5ce1e8cdab",
        "ant/clear-natural.antk": "6284cd9ffc4037ac34e9bb364ded9bfa3e2bcf95d2de8076f2b59f5e9b785405",
    ]

    /// The artifact for the platform being built for.
    public var artifact: String { artifact(for: ModelPlatform.current) }

    public var files: [ModelPlatform: [String]] { [.apple: [antKernels]] }

    /// This variant's slice of the model repo: the same repo and pinned
    /// revision as the catalog entry, but only this variant's files, so
    /// choosing one variant never downloads the other.
    public var distribution: ModelDistribution { distribution(revision: ClearModel.revision) }

    /// The same slice pinned to an explicit repo `revision` (a tag like
    /// `v0.2.0`, a branch, or a commit hash). Each revision caches separately.
    public func distribution(revision: String) -> ModelDistribution {
        let pins = revision == ClearModel.revision ? Self.sha256.filter { $0.key == antKernels } : [:]
        return ModelDistribution(repo: ClearModel.repo, revision: revision, files: files, runtimeFiles: runtimeFiles,
                                 antKernelsTargets: Self.antKernelsTargets, sha256: pins)
    }

    /// The variant an artifact path belongs to, by its file name
    /// (`.../clear-natural.mlmodelc` -> `.clearNatural`), or nil for a custom or
    /// renamed export.
    public static func inferred(fromPath path: String) -> ModelVariant? {
        let name = path.split(separator: "/").last.map(String.init) ?? path
        return allCases.first { name.hasPrefix($0.rawValue) }
    }
}
