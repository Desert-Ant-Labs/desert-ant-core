// Like clear's `ModelVariant`, a quality selects its own slice of the model repo,
// so choosing one tier never downloads the other.

import DesertAnt

extension Uhm {
    /// The detector tier to use.
    public enum Quality: Sendable, Equatable, Hashable, CaseIterable {
        /// The distilled DistilHuBERT model (smaller, faster, more precise;
        /// uhm-swift's Pro tier, published here as `uhm`).
        case high
        /// Resolves to ``high``, the only published tier.
        case auto

        /// The tier a `Uhm` uses unless told otherwise.
        public static let `default` = Quality.auto

        /// The concrete tier `self` selects (`auto` resolves; the others are
        /// themselves).
        public var resolved: Quality { self == .auto ? .high : self }

        /// The artifact stem on the Hub for the resolved tier.
        var stem: String { "uhm" }

        /// The Core ML program the SDK builds on Apple platforms.
        public var coreML: String { "\(stem).mlmodelc" }

        /// The conventional name of a Core AI asset supplied by the app.
        public var coreAI: String { "\(stem).aimodel" }

        public var antKernels: String { "ant/\(stem).antk" }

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

        /// SoundAnalysis uses a separate classifier to label each filler on Apple platforms.
        public var files: [ModelPlatform: [String]] { [.apple: [antKernels, UhmModel.labeler]] }

        public var runtimeFiles: [ModelRuntime: [String]] { [.antKernels: [antKernels]] }

        /// This tier's slice of the model repo: the same repo and pinned
        /// revision as the catalog entry, but only this tier's files.
        public var distribution: ModelDistribution {
            ModelDistribution(repo: UhmModel.repo, revision: UhmModel.revision, files: files,
                              runtimeFiles: runtimeFiles, antKernelsTargets: UhmModel.antKernelsTargets,
                              sha256: UhmModel.sha256)
        }

        /// The tier an artifact path belongs to, by its file name
        /// (`.../uhm.mlmodelc` -> `.high`), or nil if the name is not a
        /// published tier (a custom or renamed export).
        public static func inferred(fromPath path: String) -> Quality? {
            let name = path.split(separator: "/").last.map(String.init) ?? path
            return name.hasPrefix("uhm.") ? .high : nil
        }
    }
}
