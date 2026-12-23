#if canImport(AntKernels)
import AntKernels
#if canImport(AntKernelsLLM)
import AntKernelsLLM
#endif
#if os(Android)
// Not Foundation on Android: it links ICU into the library. The tokenizer and chat templates use the host's regex
// and JSON there instead.
import FoundationEssentials
#else
import Foundation
#endif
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
    /// Whether the pinned model file embeds a vision encoder for image inputs.
    public let supportsVision: Bool
    /// The longest context the model file allows; 0 when unknown.
    public let maxPositions: Int
    /// K and V values the KV caches keep per context token, over every cache that grows with the context (the
    /// sliding-window layers' fixed rings aren't counted); 0 when unknown. `estimatedMemoryBytes` leaves them out.
    public let kvValuesPerToken: UInt64
    /// What the model takes on CUDA besides its KV caches, where that differs from `estimatedMemoryBytes`; 0 when it
    /// doesn't.
    public let cudaMemoryBytes: UInt64

    public init(id: String, displayName: String? = nil, family: AntLLMFamily, origin: LLMOrigin = .converted,
                upstreamModel: String? = nil, upstreamLicense: String,
                repo: String? = nil, revision: String? = nil, file: String? = nil, sha256: String? = nil,
                chatFormat: LLMChatFormat? = nil, tokenizerFile: String? = "tokenizer.json",
                approximateBytes: UInt64 = 0, estimatedMemoryBytes: UInt64 = 0,
                estimatedDirtyMemoryBytes: UInt64 = 0, minimumMemoryBytes: UInt64 = 0,
                isDiffusion: Bool? = nil, maxPositions: Int = 0, kvValuesPerToken: UInt64 = 0,
                cudaMemoryBytes: UInt64 = 0, supportsVision: Bool = false) {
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
        self.maxPositions = maxPositions
        self.kvValuesPerToken = kvValuesPerToken
        self.cudaMemoryBytes = cudaMemoryBytes
        #if ANTKERNELS_HAS_DIFFUSION_GEMMA
        self.isDiffusion = isDiffusion ?? (family == .diffusionGemma)
        #else
        self.isDiffusion = isDiffusion ?? false
        #endif
        self.supportsVision = supportsVision
    }

    /// The download in decimal GB, as the model pages and Finder show it: 10.67GB.
    public var formattedDownloadSize: String { Self.formatMemory(approximateBytes) }

    #if !os(WASI)
    /// The store curated downloads go to. Android has no default cache folder, so there `cacheRoot` must name the
    /// app's, and the host's HTTP stack fetches the files.
    package static func modelStore(cacheRoot: String?) throws -> ModelStore {
        #if os(Android)
        try ModelStore.platformDefault(cacheRoot: cacheRoot)
        #else
        ModelStore(cacheRoot: cacheRoot)
        #endif
    }

    public func isDownloaded(cacheRoot: String? = nil) -> Bool {
        guard let repo, let revision, let file, let store = try? Self.modelStore(cacheRoot: cacheRoot) else { return false }
        let shaMap = sha256.map { [file: $0] } ?? [:]
        return store.isDownloaded(ModelSpec(repo: repo, revision: revision, files: downloadFiles(file), sha256: shaMap))
    }
    #endif

    public static let gemma4E2BStandard = LLMDescriptor(
        id: "gemma4-e2b-nl4",
        displayName: "Gemma 4 E2B",
        family: .gemma4,
        origin: .converted,
        upstreamModel: "google/gemma-4-E2B-it",
        upstreamLicense: "Apache-2.0",
        repo: "desert-ant-labs/gemma4-e2b",
        revision: "v0.2.2",
        file: "ant/gemma4-e2b-nl4.antk",
        sha256: "cea52028faef50c7506ac5dfc7dd728ec665d411a2aa5d1e410cbdb234d02593",
        approximateBytes: 3_896_049_696,
        estimatedMemoryBytes: 1_900_000_000,
        estimatedDirtyMemoryBytes: 250 * 1_048_576,
        minimumMemoryBytes: 6 * 1_073_741_824,
        maxPositions: 131072,
        // 3 full-attention layers that own a cache, 1 KV head of 512, K and V.
        kvValuesPerToken: 3072
    )

    public static let gemma4E4BStandard = LLMDescriptor(
        id: "gemma4-e4b-nl4",
        displayName: "Gemma 4 E4B",
        family: .gemma4,
        origin: .converted,
        upstreamModel: "google/gemma-4-E4B-it",
        upstreamLicense: "Apache-2.0",
        repo: "desert-ant-labs/gemma4-e4b",
        revision: "v0.2.1",
        file: "ant/gemma4-e4b-nl4.antk",
        sha256: "bb42ae3e63bcfb66d0796d9bb06e6762415c70ebd389f39ebd17e5a4d6dac3be",
        approximateBytes: 5_754_568_736,
        estimatedMemoryBytes: 3_200_000_000,
        estimatedDirtyMemoryBytes: 350 * 1_048_576,
        // 8GB devices: an 8GB iPhone reports 7.5GiB of physical memory.
        minimumMemoryBytes: 7_784_628_224,
        maxPositions: 131072,
        // 4 full-attention layers that own a cache, 2 KV heads of 512, K and V.
        kvValuesPerToken: 8192
    )

    public static let qwen35_4BStandard = LLMDescriptor(
        id: "qwen35-4b-nl4",
        displayName: "Qwen3.5 4B",
        family: .qwen35,
        origin: .converted,
        upstreamModel: "Qwen/Qwen3.5-4B",
        upstreamLicense: "Apache-2.0",
        repo: "desert-ant-labs/qwen35-4b",
        revision: "v0.2.3",
        file: "ant/qwen35-4b-nl4.antk",
        sha256: "3616efe13f325b7ae02ef931900c723606826b0f6ced7ba16f460bdea49e8df9",
        approximateBytes: 2_805_530_624,
        estimatedMemoryBytes: 2_900_000_000,
        estimatedDirtyMemoryBytes: 400 * 1_048_576,
        minimumMemoryBytes: 6 * 1_073_741_824,
        maxPositions: 262144,
        // 8 full-attention layers and the MTP layer, 4 KV heads of 256, K and V.
        kvValuesPerToken: 18432,
        supportsVision: true
    )

    public static let qwen35_9BSilver = LLMDescriptor(
        id: "qwen35-9b-silver",
        displayName: "Qwen3.5 9B Silver",
        family: .qwen35,
        origin: .converted,
        upstreamModel: "Qwen/Qwen3.5-9B",
        upstreamLicense: "Apache-2.0",
        repo: "desert-ant-labs/qwen35-9b",
        revision: "v0.2.3",
        file: "ant/qwen35-9b-silver.antk",
        sha256: "685e071cf449facb70b206a4db4f1776ee20c2d3244a1f377f81d726cd7e8c06",
        approximateBytes: 5_380_112_384,
        estimatedMemoryBytes: 5_500_000_000,
        estimatedDirtyMemoryBytes: 512 * 1_048_576,
        minimumMemoryBytes: 8 * 1_073_741_824,
        maxPositions: 262144,
        // 8 full-attention layers and the MTP layer, 4 KV heads of 256, K and V.
        kvValuesPerToken: 18432,
        supportsVision: true
    )

    public static let qwen35_9BStandard = LLMDescriptor(
        id: "qwen35-9b-nl4",
        displayName: "Qwen3.5 9B",
        family: .qwen35,
        origin: .converted,
        upstreamModel: "Qwen/Qwen3.5-9B",
        upstreamLicense: "Apache-2.0",
        repo: "desert-ant-labs/qwen35-9b",
        revision: "v0.2.3",
        file: "ant/qwen35-9b-nl4.antk",
        sha256: "9aba819043cd6fbba20174c973a5913acaef4116427bfc3a2acd7f74100ed683",
        approximateBytes: 5_682_102_272,
        estimatedMemoryBytes: 6_000_000_000,
        estimatedDirtyMemoryBytes: 512 * 1_048_576,
        minimumMemoryBytes: 12 * 1_073_741_824,
        maxPositions: 262144,
        // 8 full-attention layers and the MTP layer, 4 KV heads of 256, K and V.
        kvValuesPerToken: 18432,
        supportsVision: true
    )

    public static let qwen4_35B_A3BStandard = LLMDescriptor(
        id: "qwen4-35b-a3b-nl4",
        displayName: "Qwen4 35B-A3B",
        family: .hybrid,
        origin: .converted,
        upstreamModel: "Qwen/Qwen4-35B-A3B",
        upstreamLicense: "Apache-2.0",
        repo: "desert-ant-labs/qwen4-35b-a3b",
        revision: "v0.2.4",
        file: "ant/qwen4-m3.antk",
        sha256: "6b24dcdbdaf5ba5fe42dfbb768e47a4456e9a0d260326b19c37ec96cca5f3054",
        approximateBytes: 27_885_502_464,
        // The file and 0.76GB of CUDA buffers, measured at a 32768-token context.
        estimatedMemoryBytes: 28_159_000_000,
        estimatedDirtyMemoryBytes: 1_536 * 1_048_576,
        minimumMemoryBytes: 32 * 1_073_741_824,
        maxPositions: 1048576,
        // 10 full-attention layers, 2 KV heads of 256, K and V (the MTP head uses a fixed 4096-slot ring).
        kvValuesPerToken: 10240,
        supportsVision: true
    )

    public static let inkling2MiniStandard = LLMDescriptor(
        id: "inkling-2-mini",
        displayName: "Inkling-2-Mini",
        family: .inkling,
        origin: .converted,
        upstreamModel: "thinkingmachines/Inkling-2-Mini",
        upstreamLicense: "Apache-2.0",
        repo: "desert-ant-labs/inkling-2-mini",
        revision: "v0.2.4",
        file: "ant/inkling2-mini-nv4-nl4.antk",
        sha256: "6f868a50343d9dd132cb064dd3fe4d0e933551898e5a737bd81512344a5c8ed9",
        approximateBytes: 18_120_245_248,
        // Includes the 40 fixed sliding-window rings; only the 8 full-attention visits and MTP grow with context.
        estimatedMemoryBytes: 19_200_000_000,
        estimatedDirtyMemoryBytes: 1_536 * 1_048_576,
        minimumMemoryBytes: 24 * 1_073_741_824,
        maxPositions: 1048576,
        // 8 full-attention layer visits (4 layers, 2 of them run 3 times), 8 KV heads of 128, and the MTP head's 3 layers, K and V.
        kvValuesPerToken: 22528,
        supportsVision: true
    )

    public static let museGlimmer15Standard = LLMDescriptor(
        id: "muse-glimmer-15",
        displayName: "Muse Glimmer 1.5",
        family: .museGlimmer,
        origin: .converted,
        upstreamModel: "meta-models/Muse-Glimmer-1.5-30B-NVFP4",
        upstreamLicense: "Apache-2.0",
        repo: "desert-ant-labs/muse-glimmer-1.5",
        revision: "v0.1.0",
        file: "ant/muse-glimmer-1.5-nv4.antk",
        sha256: "835a7535310559d5e789657640e73a36bfd19e3943a0216ec0aae7511a5d1c88",
        chatFormat: .museGlimmer,
        approximateBytes: 15_677_947_936,
        // Native NVFP4 weights plus the 39 fixed FP16 sliding-window rings and runtime scratch.
        estimatedMemoryBytes: 16_500_000_000,
        estimatedDirtyMemoryBytes: 1_024 * 1_048_576,
        minimumMemoryBytes: 24 * 1_073_741_824,
        maxPositions: 1048576,
        // 13 global NoPE layers (Q8_0 on Metal/CUDA/CPU), 2 KV heads of 128, K and V.
        kvValuesPerToken: 6656
    )

    public static let ministral3_3BStandard = LLMDescriptor(
        id: "ministral3-3b-nl4",
        displayName: "Ministral 3 3B",
        family: .dense,
        origin: .converted,
        upstreamModel: "mistralai/Ministral-3-3B-Instruct-2512-BF16",
        upstreamLicense: "Apache-2.0",
        repo: "desert-ant-labs/ministral3-3b",
        revision: "v0.2.1",
        file: "ant/ministral3-3b-nl4.antk",
        sha256: "962bb674764ac0d98ad16916bc5cfe7be0e38d96301757430fced1532b25ec6f",
        chatFormat: .mistral,
        approximateBytes: 2_063_826_944,
        estimatedMemoryBytes: 2_400_000_000,
        estimatedDirtyMemoryBytes: 450 * 1_048_576,
        minimumMemoryBytes: 4 * 1_073_741_824,
        maxPositions: 262144,
        // 26 layers, 8 KV heads of 128, K and V.
        kvValuesPerToken: 53248
    )

    public static let diffusionGemma26BStandard = LLMDescriptor(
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
        isDiffusion: true,
        maxPositions: 262144,
        // 5 full-attention layers, 2 KV heads of 512, K and V.
        kvValuesPerToken: 10240,
        // Silver's CUDA allocations measured 16.26GB on an RTX 5090 at a 2048-token context, its caches 0.04GB of
        // that; this file is 2.85GB larger. The kernels' next DiffusionGemma CUDA path changes both.
        cudaMemoryBytes: 19_080_000_000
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
            repo: "desert-ant-labs/diffusiongemma-26b-a4b",
            revision: "v0.2.1",
            file: "ant/diffusiongemma-26b-a4b-silver.antk",
            sha256: "aed8f686199ff7dbd66a0c0b060ddde58548bb4c1e46debac4357151d0d96021",
            chatFormat: .gemma4,
            approximateBytes: 11_370_856_448,
            estimatedMemoryBytes: 13_100_000_000,
            estimatedDirtyMemoryBytes: 600 * 1_048_576,
            minimumMemoryBytes: 16 * 1_073_741_824,
            isDiffusion: true,
            maxPositions: 262144,
            // 5 full-attention layers, 2 KV heads of 512, K and V.
            kvValuesPerToken: 10240,
            // CUDA allocations measured 16.26GB on an RTX 5090 at a 2048-token context (13.03GB on an Ada GPU), the
            // caches 0.04GB of that. The kernels' next DiffusionGemma CUDA path changes it.
            cudaMemoryBytes: 16_220_000_000
        )
    }()

    // Desert Ant Silver editions, the ones apps and the CLI download by default. They keep each model's family and
    // chat format and ship in the same Hub repo as the Standard file. A file that changed in v0.2.1 pins that tag; a
    // file whose bytes did not change keeps the tag it was first published under, so a cached copy stays valid.

    public static let gemma4E2BSilver = LLMDescriptor(
        id: "gemma4-e2b-silver",
        displayName: "Gemma 4 E2B Silver",
        family: .gemma4,
        origin: .converted,
        upstreamModel: "google/gemma-4-E2B-it",
        upstreamLicense: "Apache-2.0",
        repo: "desert-ant-labs/gemma4-e2b",
        revision: "v0.2.2",
        file: "ant/gemma4-e2b-silver.antk",
        sha256: "f0b1916e945c21365ef8416e3d17246cc5d6f1d00e442a79b131c3ef64278b40",
        approximateBytes: 3_761_569_824,
        estimatedMemoryBytes: 1_700_000_000,
        estimatedDirtyMemoryBytes: 250 * 1_048_576,
        minimumMemoryBytes: 4 * 1_073_741_824,
        maxPositions: 131072,
        // 3 full-attention layers that own a cache, 1 KV head of 512, K and V.
        kvValuesPerToken: 3072
    )

    public static let gemma4E4BSilver = LLMDescriptor(
        id: "gemma4-e4b-silver",
        displayName: "Gemma 4 E4B Silver",
        family: .gemma4,
        origin: .converted,
        upstreamModel: "google/gemma-4-E4B-it",
        upstreamLicense: "Apache-2.0",
        repo: "desert-ant-labs/gemma4-e4b",
        revision: "v0.2.2",
        file: "ant/gemma4-e4b-silver.antk",
        sha256: "35e4f9aa35a9114e1f3ccaade28c4f7233499d411ef0bb6eb2f15666ed1ada74",
        approximateBytes: 5_587_451_936,
        estimatedMemoryBytes: 3_100_000_000,
        estimatedDirtyMemoryBytes: 350 * 1_048_576,
        minimumMemoryBytes: 6 * 1_073_741_824,
        maxPositions: 131072,
        // 4 full-attention layers that own a cache, 2 KV heads of 512, K and V.
        kvValuesPerToken: 8192
    )

    public static let ministral3_3BSilver = LLMDescriptor(
        id: "ministral3-3b-silver",
        displayName: "Ministral 3 3B Silver",
        family: .dense,
        origin: .converted,
        upstreamModel: "mistralai/Ministral-3-3B-Instruct-2512-BF16",
        upstreamLicense: "Apache-2.0",
        repo: "desert-ant-labs/ministral3-3b",
        revision: "v0.2.2",
        file: "ant/ministral-3-3b-silver.antk",
        sha256: "1f0fe700f7b7d595fe14a8f5db15119f49add105f944b8af039472e872383591",
        chatFormat: .mistral,
        approximateBytes: 1_843_625_984,
        estimatedMemoryBytes: 2_100_000_000,
        estimatedDirtyMemoryBytes: 450 * 1_048_576,
        minimumMemoryBytes: 3 * 1_073_741_824,
        maxPositions: 262144,
        // 26 layers, 8 KV heads of 128, K and V.
        kvValuesPerToken: 53248
    )

    public static let qwen35_4BSilver = LLMDescriptor(
        id: "qwen35-4b-silver",
        displayName: "Qwen3.5 4B Silver",
        family: .qwen35,
        origin: .converted,
        upstreamModel: "Qwen/Qwen3.5-4B",
        upstreamLicense: "Apache-2.0",
        repo: "desert-ant-labs/qwen35-4b",
        revision: "v0.2.3",
        file: "ant/qwen35-4b-silver.antk",
        sha256: "51f17be44e4caa90bac726d44f345cababb68e18c78d0253b954b2852c2aa571",
        approximateBytes: 2_663_972_864,
        estimatedMemoryBytes: 2_750_000_000,
        estimatedDirtyMemoryBytes: 400 * 1_048_576,
        minimumMemoryBytes: 4 * 1_073_741_824,
        maxPositions: 262144,
        // 8 full-attention layers and the MTP layer, 4 KV heads of 256, K and V.
        kvValuesPerToken: 18432,
        supportsVision: true
    )

    public static let inkling2MiniSilver = LLMDescriptor(
        id: "inkling-2-mini-silver",
        displayName: "Inkling-2-Mini Silver",
        family: .inkling,
        origin: .converted,
        upstreamModel: "thinkingmachines/Inkling-2-Mini",
        upstreamLicense: "Apache-2.0",
        repo: "desert-ant-labs/inkling-2-mini",
        revision: "v0.2.4",
        file: "ant/inkling-2-mini-silver.antk",
        sha256: "ee7b89473642cdaa2341e70913def8140df2053a84304654d2c2c7f46106c657",
        approximateBytes: 12_716_687_360,
        // Includes the 40 fixed sliding-window rings; only the 8 full-attention visits and MTP grow with context.
        estimatedMemoryBytes: 13_900_000_000,
        estimatedDirtyMemoryBytes: 1_536 * 1_048_576,
        minimumMemoryBytes: 16 * 1_073_741_824,
        maxPositions: 1048576,
        // 8 full-attention layer visits (4 layers, 2 of them run 3 times), 8 KV heads of 128, and the MTP head's 3 layers, K and V.
        kvValuesPerToken: 22528,
        supportsVision: true
    )

    public static let qwen4_35B_A3BSilver = LLMDescriptor(
        id: "qwen4-35b-a3b-silver",
        displayName: "Qwen4 35B-A3B Silver",
        family: .hybrid,
        origin: .converted,
        upstreamModel: "Qwen/Qwen4-35B-A3B",
        upstreamLicense: "Apache-2.0",
        repo: "desert-ant-labs/qwen4-35b-a3b",
        revision: "v0.2.4",
        file: "ant/qwen4-35b-a3b-silver.antk",
        sha256: "923d3fd62e2c641a6269444acbae2a5637c0284eec6735983850dfef0a33ddcd",
        approximateBytes: 24_724_373_504,
        // The file and 0.76GB of CUDA buffers, measured at a 32768-token context.
        estimatedMemoryBytes: 25_000_000_000,
        estimatedDirtyMemoryBytes: 1_536 * 1_048_576,
        minimumMemoryBytes: 32 * 1_073_741_824,
        maxPositions: 1048576,
        // 10 full-attention layers, 2 KV heads of 256, K and V (the MTP head uses a fixed 4096-slot ring).
        kvValuesPerToken: 10240,
        supportsVision: true
    )

    public static let museGlimmer15Silver = LLMDescriptor(
        id: "muse-glimmer-15-silver",
        displayName: "Muse Glimmer 1.5 Silver",
        family: .museGlimmer,
        origin: .converted,
        upstreamModel: "meta-models/Muse-Glimmer-1.5-30B-NVFP4",
        upstreamLicense: "Apache-2.0",
        repo: "desert-ant-labs/muse-glimmer-1.5",
        revision: "v0.1.0",
        file: "ant/muse-glimmer-1.5-silver.antk",
        sha256: "9f7b6ddbeb465266e3f09a5a8c4c1f969d75d8e5f8f34b811988713fdbfa7676",
        chatFormat: .museGlimmer,
        approximateBytes: 17_444_536_320,
        // Native NVFP4 weights with baked-in NVFP4 DFlash-2 draft head plus sliding-window rings and scratch.
        estimatedMemoryBytes: 18_500_000_000,
        estimatedDirtyMemoryBytes: 1_280 * 1_048_576,
        minimumMemoryBytes: 24 * 1_073_741_824,
        maxPositions: 1048576,
        // 13 global NoPE layers (Q8_0 on Metal/CUDA/CPU), 2 KV heads of 128, K and V.
        kvValuesPerToken: 6656
    )

    // The presets apps name without an edition load the Silver one. `.<model>Standard` loads the Standard (NL4) file,
    // and `.<model>Silver` stays as another name for the default.
    public static let gemma4E2B = gemma4E2BSilver
    public static let gemma4E4B = gemma4E4BSilver
    public static let ministral3_3B = ministral3_3BSilver
    public static let qwen35_4B = qwen35_4BSilver
    public static let qwen35_9B = qwen35_9BSilver
    public static let inkling2Mini = inkling2MiniSilver
    public static let diffusionGemma26B = diffusionGemma26BSilver
    public static let qwen4_35B_A3B = qwen4_35B_A3BSilver
    public static let museGlimmer15 = museGlimmer15Silver

    /// The Standard edition of each model, in the order of `silver`.
    public static let standard: [LLMDescriptor] = [
        gemma4E2BStandard, gemma4E4BStandard, ministral3_3BStandard, qwen35_4BStandard, qwen35_9BStandard,
        inkling2MiniStandard, diffusionGemma26BStandard, qwen4_35B_A3BStandard, museGlimmer15Standard
    ]

    /// The Silver edition of each model, in the order of `standard`.
    public static let silver: [LLMDescriptor] = [
        gemma4E2BSilver, gemma4E4BSilver, ministral3_3BSilver, qwen35_4BSilver, qwen35_9BSilver, inkling2MiniSilver,
        diffusionGemma26BSilver, qwen4_35B_A3BSilver, museGlimmer15Silver
    ]

    // A curated download replaces the previous revision only once both files are installed.
    // Custom containers may carry their own tokenizer.
    func downloadFiles(_ weight: String) -> [String] {
        guard let tokenizerFile, Self.standard.contains(self) || Self.silver.contains(self) else { return [weight] }
        return [weight, tokenizerFile]
    }

    /// The default edition of each curated model, Silver, which `recommended()` picks from.
    public static let curated: [LLMDescriptor] = silver
}
#endif
