#if canImport(AntKernels)
import AntKernels
#if canImport(AntKernelsLLM)
import AntKernelsLLM
#endif
import Foundation
import ModelStore

public enum LLMOrigin: String, Sendable, Equatable, Hashable {
    case converted
    case desertAnt
}

public struct LLMDescriptor: Sendable, Equatable, Hashable, Identifiable {
    public let id: String
    public let displayName: String
    public let family: AntLLMFamily
    public let origin: LLMOrigin
    public let upstreamModel: String?
    public let upstreamLicense: String
    public let repo: String?
    public let revision: String?
    public let file: String?
    public let sha256: String?
    public let chatFormat: LLMChatFormat
    public let tokenizerFile: String?
    public let approximateBytes: UInt64
    public let estimatedMemoryBytes: UInt64
    public let estimatedDirtyMemoryBytes: UInt64
    public let minimumMemoryBytes: UInt64
    public let isDiffusion: Bool

    public init(id: String, displayName: String? = nil, family: AntLLMFamily, origin: LLMOrigin = .converted,
                upstreamModel: String? = nil, upstreamLicense: String,
                repo: String? = nil, revision: String? = nil, file: String? = nil, sha256: String? = nil,
                chatFormat: LLMChatFormat? = nil, tokenizerFile: String? = "tokenizer.json",
                approximateBytes: UInt64 = 0, estimatedMemoryBytes: UInt64 = 0,
                estimatedDirtyMemoryBytes: UInt64 = 0, minimumMemoryBytes: UInt64 = 0,
                isDiffusion: Bool? = nil) {
        self.id = id
        self.displayName = displayName ?? id
        self.family = family
        self.origin = origin
        self.upstreamModel = upstreamModel
        self.upstreamLicense = upstreamLicense
        self.repo = repo
        self.revision = revision
        self.file = file
        self.sha256 = sha256
        self.chatFormat = chatFormat ?? LLMChatFormat.defaultFormat(for: family)
        self.tokenizerFile = tokenizerFile
        self.approximateBytes = approximateBytes
        let resolvedEstimated = estimatedMemoryBytes > 0 ? estimatedMemoryBytes : approximateBytes
        self.estimatedMemoryBytes = resolvedEstimated
        if estimatedDirtyMemoryBytes > 0 {
            self.estimatedDirtyMemoryBytes = estimatedDirtyMemoryBytes
        } else if resolvedEstimated > 0 {
            self.estimatedDirtyMemoryBytes = min(resolvedEstimated, max(256 * 1_048_576, resolvedEstimated / 8))
        } else {
            self.estimatedDirtyMemoryBytes = 0
        }
        self.minimumMemoryBytes = minimumMemoryBytes
        #if ANTKERNELS_HAS_DIFFUSION_GEMMA
        self.isDiffusion = isDiffusion ?? (family == .diffusionGemma)
        #else
        self.isDiffusion = isDiffusion ?? false
        #endif
    }

    public var formattedDownloadSize: String {
        let gb = Double(approximateBytes) / 1_073_741_824.0
        if gb >= 10.0 { return String(format: "%.0fGB", gb) }
        return String(format: "%.1fGB", gb)
    }

    #if !os(Android) && !os(WASI)
    public func isDownloaded(cacheRoot: String? = nil) -> Bool {
        guard let repo, let revision, let file else { return false }
        let store = ModelStore(cacheRoot: cacheRoot)
        let shaMap = sha256.map { [file: $0] } ?? [:]
        return store.isDownloaded(ModelSpec(repo: repo, revision: revision, files: downloadFiles(file), sha256: shaMap))
    }
    #endif

    public static let gemma4E2B = LLMDescriptor(
        id: "gemma4-e2b-nl4",
        displayName: "Gemma 4 E2B",
        family: .gemma4,
        origin: .converted,
        upstreamModel: "google/gemma-4-E2B-it",
        upstreamLicense: "Apache-2.0",
        repo: "desert-ant-labs/gemma4-e2b",
        revision: "v0.2.0",
        file: "ant/gemma4-e2b-nl4.antk",
        sha256: "47e0e28fbcb8b408710f8d432246818ebb519f0be7096b0d7f6ff263686f8668",
        approximateBytes: 3_782_819_840,
        estimatedMemoryBytes: 1_900_000_000,
        estimatedDirtyMemoryBytes: 250 * 1_048_576,
        minimumMemoryBytes: 6 * 1_073_741_824
    )

    public static let gemma4E4B = LLMDescriptor(
        id: "gemma4-e4b-nl4",
        displayName: "Gemma 4 E4B",
        family: .gemma4,
        origin: .converted,
        upstreamModel: "google/gemma-4-E4B-it",
        upstreamLicense: "Apache-2.0",
        repo: "desert-ant-labs/gemma4-e4b",
        revision: "v0.2.0",
        file: "ant/gemma4-e4b-nl4.antk",
        sha256: "c7246c3ac51f32bdd001f9edbb33e0d5a3abbe81a9eb05689f858821dee27c02",
        approximateBytes: 5_612_978_208,
        estimatedMemoryBytes: 3_200_000_000,
        estimatedDirtyMemoryBytes: 350 * 1_048_576,
        minimumMemoryBytes: 8 * 1_073_741_824
    )

    public static let qwen35_4B = LLMDescriptor(
        id: "qwen35-4b-nl4",
        displayName: "Qwen3.5 4B",
        family: .qwen35,
        origin: .converted,
        upstreamModel: "Qwen/Qwen3.5-4B",
        upstreamLicense: "Apache-2.0",
        repo: "desert-ant-labs/qwen35-4b",
        revision: "v0.2.0",
        file: "ant/qwen35-4b-nl4.antk",
        sha256: "5f139ea8679cab6cd7f0d0e4f04c5b99f2b404d305ed83ef5819d5f2f09c9798",
        approximateBytes: 2_376_581_120,
        estimatedMemoryBytes: 2_900_000_000,
        estimatedDirtyMemoryBytes: 400 * 1_048_576,
        minimumMemoryBytes: 6 * 1_073_741_824
    )

    public static let qwen35_9BSilver = LLMDescriptor(
        id: "qwen35-9b-silver",
        displayName: "Qwen3.5 9B Silver",
        family: .qwen35,
        origin: .converted,
        upstreamModel: "Qwen/Qwen3.5-9B",
        upstreamLicense: "Apache-2.0",
        repo: "desert-ant-labs/qwen35-9b",
        revision: "v0.1.0",
        file: "ant/qwen35-9b-silver.antk",
        sha256: "296e1b54c7d10984c314dc3622fbd7a62fa3f6515ad04f5c5f62a4666c7329ff",
        approximateBytes: 4_785_012_736,
        estimatedMemoryBytes: 5_400_000_000,
        estimatedDirtyMemoryBytes: 512 * 1_048_576,
        minimumMemoryBytes: 8 * 1_073_741_824
    )

    public static let qwen4_35B_A3B = LLMDescriptor(
        id: "qwen4-35b-a3b-nl4",
        displayName: "Qwen4 35B-A3B",
        family: .hybrid,
        origin: .converted,
        upstreamModel: "Qwen/Qwen4-35B-A3B",
        upstreamLicense: "Apache-2.0",
        repo: "desert-ant-labs/qwen4-35b-a3b",
        revision: "v0.1.2",
        file: "ant/qwen4-m3.antk",
        sha256: "4c4b6a9f239b0b6d97c62607d48902f75ec0ffa7a030a5dd0c8f94d3a6484ba8",
        approximateBytes: 26_913_648_640,
        estimatedMemoryBytes: 27_500_000_000,
        estimatedDirtyMemoryBytes: 1_536 * 1_048_576,
        minimumMemoryBytes: 32 * 1_073_741_824
    )

    public static let inkling2Mini = LLMDescriptor(
        id: "inkling-2-mini",
        displayName: "Inkling-2-Mini",
        family: .inkling,
        origin: .converted,
        upstreamModel: "thinkingmachines/Inkling-2-Mini",
        upstreamLicense: "Apache-2.0",
        repo: "desert-ant-labs/inkling-2-mini",
        revision: "v0.2.0",
        file: "ant/inkling2-mini-nv4-nl4.antk",
        sha256: "8a7ce5ac51b4c61a30583080bf5365f1d1e7ccd4e85d15ba1702a3be42d45a97",
        approximateBytes: 17_535_156_256,
        estimatedMemoryBytes: 18_500_000_000,
        estimatedDirtyMemoryBytes: 1_536 * 1_048_576,
        minimumMemoryBytes: 24 * 1_073_741_824
    )

    public static let ministral3_3B = LLMDescriptor(
        id: "ministral3-3b-nl4",
        displayName: "Ministral 3 3B",
        family: .dense,
        origin: .converted,
        upstreamModel: "mistralai/Ministral-3-3B-Instruct-2512-BF16",
        upstreamLicense: "Apache-2.0",
        repo: "desert-ant-labs/ministral3-3b",
        revision: "v0.2.0",
        file: "ant/ministral3-3b-nl4.antk",
        sha256: "85de9b998338bb1b3c7bd19a2f9c34672814b5b9bf77b0c78f8d2bf49e005835",
        chatFormat: .mistral,
        approximateBytes: 1_946_746_912,
        estimatedMemoryBytes: 2_400_000_000,
        estimatedDirtyMemoryBytes: 450 * 1_048_576,
        minimumMemoryBytes: 4 * 1_073_741_824
    )

    public static let diffusionGemma26B = LLMDescriptor(
        id: "diffusion-gemma-26b-nl4",
        displayName: "DiffusionGemma 26B-A4B",
        family: .diffusionGemma,
        origin: .converted,
        upstreamModel: "google/diffusiongemma-26B-A4B-it",
        upstreamLicense: "Apache-2.0",
        repo: "desert-ant-labs/diffusiongemma-26b-a4b",
        revision: "v0.1.0",
        file: "ant/diffusiongemma-26b-a4b-nl4.antk",
        sha256: "ba16588d796c43d9e1c7b24a9e776a8f273a0b095aa98c6dbcc702bd585166f4",
        chatFormat: .gemma4,
        approximateBytes: 14_225_604_608,
        estimatedMemoryBytes: 16_214_000_000,
        estimatedDirtyMemoryBytes: 600 * 1_048_576,
        minimumMemoryBytes: 24 * 1_073_741_824,
        isDiffusion: true
    )

    public static let diffusionGemma26BSilver: LLMDescriptor = {
        #if ANTKERNELS_HAS_DIFFUSION_GEMMA
        let fam: AntLLMFamily = .diffusionGemma
        #else
        let fam: AntLLMFamily = .gemma4
        #endif
        return LLMDescriptor(
            id: "diffusion-gemma-26b-silver",
            displayName: "DiffusionGemma 26B-A4B Silver",
            family: fam,
            origin: .converted,
            upstreamModel: "google/diffusiongemma-26B-A4B-it",
            upstreamLicense: "Apache-2.0",
            chatFormat: .gemma4,
            approximateBytes: 12_208_000_000,
            estimatedMemoryBytes: 13_100_000_000,
            estimatedDirtyMemoryBytes: 600 * 1_048_576,
            minimumMemoryBytes: 16 * 1_073_741_824,
            isDiffusion: true
        )
    }()

    // A curated download replaces the previous revision only once both files are installed.
    // Custom containers may carry their own tokenizer.
    func downloadFiles(_ weight: String) -> [String] {
        guard let tokenizerFile, Self.curated.contains(self) else { return [weight] }
        return [weight, tokenizerFile]
    }

    public static let curated: [LLMDescriptor] = [
        gemma4E2B, gemma4E4B, ministral3_3B, qwen35_4B, qwen35_9BSilver, inkling2Mini, diffusionGemma26B, qwen4_35B_A3B
    ]
}
#endif
