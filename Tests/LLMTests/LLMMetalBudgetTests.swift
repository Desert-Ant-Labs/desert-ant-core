#if canImport(AntKernels)
import AntKernels
#if canImport(AntKernelsLLM)
import AntKernelsLLM
#endif
import Foundation
#if canImport(Metal)
import Metal
#endif
@testable import LLM
import Testing

/// What a Metal model needs from the GPU's working set at a context, on the shapes of the published files, against what
/// a 16GB M1 and a 32GB M4 measured.
@Suite struct LLMMetalBudgetTests {
    /// recommendedMaxWorkingSetSize on a 16GB M1 and on a 32GB M4.
    static let m1: UInt64 = 12_713_115_648
    static let m4: UInt64 = 26_800_603_136

    static let diffusionGemmaTypes: [UInt8] = (0..<30).map { $0 % 6 == 5 ? 1 : 0 }
    static let qwen4Types: [UInt8] = (0..<40).map { $0 % 4 == 3 ? 1 : 0 }

    /// The "shape" words and "layer_types" of diffusiongemma-26b-a4b-silver.antk (v0.2.1).
    static let diffusionGemmaSilver = LLMMetalBudget(
        family: diffusionGemmaFamilyID,
        shape: [30, 2816, 262144, 262144, 16, 8, 2, 256, 512, 2112, 704, 128, 8, 1024, 256, 1],
        layerTypes: diffusionGemmaTypes, hasMTP: false, residentBytes: 11_370_856_448)!
    static let diffusionGemmaNL4 = LLMMetalBudget(
        family: diffusionGemmaFamilyID,
        shape: [30, 2816, 262144, 262144, 16, 8, 2, 256, 512, 2112, 704, 128, 8, 1024, 256, 106],
        layerTypes: diffusionGemmaTypes, hasMTP: false, residentBytes: 14_225_604_608)!
    /// The budget as a Mac's kernels grow it, from 4096 positions, whatever platform runs the test: the fixtures model
    /// Macs, and on iOS the caches start at 2048.
    static func onAMac(_ b: LLMMetalBudget) -> LLMMetalBudget {
        LLMMetalBudget(residentBytes: b.residentBytes, scratchBytes: b.scratchBytes, caches: b.caches,
                       ropeBytesPerPosition: b.ropeBytesPerPosition, maxPositions: b.maxPositions,
                       growsFrom: b.growsFrom == nil ? nil : 4096,
                       growsBufferByBuffer: b.growsBufferByBuffer,
                       sharedGrowthBytesPerPosition: b.sharedGrowthBytesPerPosition,
                       pagedKV: b.pagedKV)
    }

    /// inkling-2-mini-silver.antk (v0.2.3): 24 layers, layers 6-17 run three passes, so 48 visits with a cache each, and MTP.
    static let inklingShape = [24, 2304, 201024, 200058, 32768, 24, 8, 128, 16, 1024, 1024, 4, 6, 128, 8, 1152, 6, 18, 3, 64, 200006, 199999]
    static let inklingTypes: [UInt8] = (0..<24).map { $0 % 6 == 5 ? 0 : 1 }
    static let inklingSilver = onAMac(LLMMetalBudget(
        family: AntLLMFamily.inkling.rawValue,
        shape: inklingShape,
        layerTypes: inklingTypes, hasMTP: true, residentBytes: LLMDescriptor.inkling2MiniSilver.approximateBytes)!)
    /// Historical 10.67GB (v0.2.1/v0.2.2) file size used to test the 4096-to-7424 cache-growth boundary on a 16GB M1.
    static let inklingSilverV022 = onAMac(LLMMetalBudget(
        family: AntLLMFamily.inkling.rawValue,
        shape: inklingShape,
        layerTypes: inklingTypes, hasMTP: true, residentBytes: 10_674_192_384)!)
    static let qwen4Shape = [40, 2048, 248320, 1_048_576, 3, 4, 256, 16, 2, 256, 64, 16, 32, 128, 128, 4, 256, 8, 512, 512, 4,
                             128, 2048, 4, 1, 3, 16, 128, 160003584, 4, 248044]
    static let qwen4Silver = onAMac(LLMMetalBudget(family: AntLLMFamily.hybrid.rawValue, shape: qwen4Shape,
                                                   layerTypes: qwen4Types, hasMTP: true,
                                                   residentBytes: LLMDescriptor.qwen4_35B_A3BSilver.approximateBytes)!)
    static let qwen4Standard = onAMac(LLMMetalBudget(family: AntLLMFamily.hybrid.rawValue, shape: qwen4Shape,
                                                     layerTypes: qwen4Types, hasMTP: true,
                                                     residentBytes: LLMDescriptor.qwen4_35B_A3BStandard.approximateBytes)!)
    static let museGlimmerShape = [52, 6656, 202048, 1_048_576, 32, 2, 128, 128, 19968, 2048, 200001, 200001, 0]
    static let museGlimmerTypes: [UInt8] = (0..<52).map { $0 % 4 == 3 ? 1 : 0 }
    // Matches meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant (29586efd): 5 sliding layers, conv_kernel=2,
    // conv_group=16, selector_rank=256, selector_top_k=16, window=2048, flags=dflash2 | 5 sliding bits.
    static let museGlimmerDFlashShape = [5, 6656, 32, 8, 128, 19968, 16, 5, 201818, 2, 16, 256, 16, 2048, 202048, 0x001F_0001]
    static let museGlimmerStandard = onAMac(LLMMetalBudget(
        family: museGlimmerFamilyID, shape: museGlimmerShape, layerTypes: museGlimmerTypes, hasMTP: false,
        residentBytes: LLMDescriptor.museGlimmer15Standard.approximateBytes)!)
    static let museGlimmerSilver = onAMac(LLMMetalBudget(
        family: museGlimmerFamilyID, shape: museGlimmerShape, layerTypes: museGlimmerTypes, hasMTP: false,
        dflashShape: museGlimmerDFlashShape, residentBytes: LLMDescriptor.museGlimmer15Silver.approximateBytes)!)

    /// Measured on a 16GB M1: DiffusionGemma Silver runs on Metal at 1024, 4096, 8192 and 16384 tokens, and runs out of
    /// GPU memory on its first generate at 32768 and at the default of 65536. Its Metal model allocates its whole
    /// context at open; the 4096-aligned budget picks 20480 (matching `docs/llm.md`).
    @Test func diffusionGemmaSilverOnA16GBM1RunsAt20480() throws {
        let b = Self.diffusionGemmaSilver
        for c in [1024, 4096, 8192, 16384, 20480] { #expect(b.fits(context: c, workingSet: Self.m1), "\(c)") }
        #expect(!b.fits(context: 32768, workingSet: Self.m1))
        #expect(!b.fits(context: 65536, workingSet: Self.m1))
        // No context set: largest 4096-aligned context below default that fits (20480, documented in docs/llm.md).
        let fitted = try #require(b.context(requested: nil, defaultContext: 65536, workingSet: Self.m1))
        #expect(fitted == 20_480)
        #expect(b.fits(context: fitted, workingSet: Self.m1))
        #expect(!b.fits(context: fitted + 4096, workingSet: Self.m1))
        #expect(b.cappedNote(context: fitted, defaultContext: 65536, workingSet: Self.m1).contains("not the default 65536"))
        // A context the caller set runs as set or not at all, and the refusal names the largest that fits.
        #expect(b.context(requested: 16384, defaultContext: 65536, workingSet: Self.m1) == 16384)
        #expect(b.context(requested: 32768, defaultContext: 65536, workingSet: Self.m1) == nil)
        let largest = try #require(b.largestFittingContext(below: 32768, workingSet: Self.m1))
        #expect(largest >= 16384 && largest < 32768 && largest % 256 == 0)
        #expect(b.fits(context: largest, workingSet: Self.m1) && !b.fits(context: largest + 256, workingSet: Self.m1))
        let why = b.refusal(context: 32768, workingSet: Self.m1, contextWasSet: true)
        #expect(why.contains("a context of 32768 tokens") && why.contains("the largest context that fits is \(largest) tokens"),
                "\(why)")
        // On a 32GB M4 the default fits.
        #expect(b.context(requested: nil, defaultContext: 131072, workingSet: Self.m4) == 131072)
    }

    /// Measured on a 16GB M1: DiffusionGemma NL4 runs out of GPU memory. It doesn't fit even at 4096 tokens, so load
    /// refuses it under .metal and .auto runs it on the CPU.
    @Test func diffusionGemmaNL4DoesNotFitA16GBM1AtAnyContext() {
        let b = Self.diffusionGemmaNL4
        #expect(b.context(requested: nil, defaultContext: 65536, workingSet: Self.m1) == nil)
        #expect(b.refusal(context: 4096, workingSet: Self.m1, contextWasSet: false).contains("smallest context of 4096"))
    }

    /// Inkling's Metal model grows every visit's cache to the whole context as a conversation grows. The 12.37GB v0.2.3
    /// Silver file (with 822MB minimum caches and 512MiB headroom = 13.73GB) exceeds a 16GB M1's 12.71GB working set,
    /// so it falls back to CPU on a 16GB Mac and runs at 32768 tokens on a 32GB M4. With the earlier 10.67GB file size,
    /// 4096 fit while growing from 4096 to 7424 held both cache sets and exceeded the 16GB M1 working set.
    @Test func inklingSilverOnA16GBM1StartsAt4096() {
        let v023 = Self.inklingSilver
        #expect(v023.caches.count == 49)
        #expect(v023.context(requested: nil, defaultContext: 32768, workingSet: Self.m1) == nil)
        #expect(v023.context(requested: nil, defaultContext: 32768, workingSet: Self.m4) == 32768)

        let b = Self.inklingSilverV022
        #expect(b.context(requested: nil, defaultContext: 32768, workingSet: Self.m1) == 4096)
        #expect(b.context(requested: 32768, defaultContext: 32768, workingSet: Self.m1) == nil)
        #expect(b.capacityBeforeLastGrowth(4096) == nil)
        #expect(b.capacityBeforeLastGrowth(7424) == 4096)
        #expect(b.neededBytes(context: 7424) == b.residentBytes + b.contextBytes(7424) + b.contextBytes(4096)
            + LLMMetalBudget.headroom)
        // The final caches at 7424 fit beside the file; the growth from 4096 that reaches them doesn't.
        #expect(b.residentBytes + b.contextBytes(7424) + LLMMetalBudget.headroom <= Self.m1)
        #expect(b.context(requested: 7424, defaultContext: 32768, workingSet: Self.m1) == nil)
        #expect(b.largestFittingContext(below: 32768, workingSet: Self.m1) == 4096)
        #expect(b.context(requested: nil, defaultContext: 32768, workingSet: Self.m4) == 32768)
        // Caches that start at 2048, as on iOS, hold 2048 beside 4096 on their way there.
        let fromHalf = LLMMetalBudget(residentBytes: b.residentBytes, caches: b.caches, maxPositions: b.maxPositions,
                                      growsFrom: 2048)
        #expect(fromHalf.capacityBeforeLastGrowth(4096) == 2048)
        #expect(fromHalf.capacityBeforeLastGrowth(2048) == nil)
    }

    /// Growing caches double up to 65,536 and step linearly by +32,768 above it, matching AntLLMKVDefaults.
    @Test func growthScheduleSwitchesToLinearPast65536() {
        let mac = LLMMetalBudget(
            residentBytes: 1_000_000,
            caches: [LLMMetalBudget.Cache(bytesPerPosition: 1024, ring: nil)],
            maxPositions: 1_048_576,
            growsFrom: 4096
        )
        #expect(mac.capacityBeforeLastGrowth(4096) == nil)
        #expect(mac.capacityBeforeLastGrowth(8192) == 4096)
        #expect(mac.capacityBeforeLastGrowth(32_768) == 16_384)
        #expect(mac.capacityBeforeLastGrowth(65_536) == 32_768)
        #expect(mac.capacityBeforeLastGrowth(65_537) == 65_536)
        #expect(mac.capacityBeforeLastGrowth(98_304) == 65_536)
        #expect(mac.capacityBeforeLastGrowth(98_305) == 98_304)
        #expect(mac.capacityBeforeLastGrowth(131_072) == 98_304)
        #expect(mac.capacityBeforeLastGrowth(1_048_576) == 1_015_808)

        let ios = LLMMetalBudget(
            residentBytes: 1_000_000,
            caches: [LLMMetalBudget.Cache(bytesPerPosition: 1024, ring: nil)],
            maxPositions: 1_048_576,
            growsFrom: 2048
        )
        #expect(ios.capacityBeforeLastGrowth(2048) == nil)
        #expect(ios.capacityBeforeLastGrowth(4096) == 2048)
        #expect(ios.capacityBeforeLastGrowth(65_536) == 32_768)
        #expect(ios.capacityBeforeLastGrowth(131_072) == 98_304)
        #expect(ios.capacityBeforeLastGrowth(1_048_576) == 1_015_808)
    }

    /// DiffusionGemma allocates its whole context at open, so nothing grows and the context's caches are all it needs.
    @Test func diffusionGemmaCachesNeverGrow() {
        let b = Self.diffusionGemmaSilver
        #expect(b.growsFrom == nil && b.capacityBeforeLastGrowth(16384) == nil)
        #expect(b.neededBytes(context: 16384) == b.residentBytes + b.contextBytes(16384) + LLMMetalBudget.headroom)
    }

    /// Measured on a 32GB M4: Qwen4 Silver (with Wave 1 vision weights) uses Q8 KV (1088 B/pos + 34 B/pos
    /// sparse indexer per full layer), growing gIdxScores (64 B/pos), persistent GDN + MTP recurrent state
    /// (251.25 MiB), and buffer-by-buffer growth, so 96K fits safely on a 32GB M4 (3x larger than 32K) and
    /// 360K+ fits on a 36GB M4 Max. Standard still exceeds a 32GB M4's 26.8GB working set and falls back to CPU.
    @Test func qwen4OnA32GBM4() throws {
        #expect(Self.qwen4Silver.growsBufferByBuffer)
        #expect(Self.qwen4Silver.context(requested: nil, defaultContext: 65536, workingSet: Self.m4) == 65536)
        #expect(Self.qwen4Silver.context(requested: nil, defaultContext: 98_304, workingSet: Self.m4) == 98_304)
        let maxOn32GB = try #require(Self.qwen4Silver.context(requested: nil, defaultContext: 1_048_576, workingSet: Self.m4))
        #expect(maxOn32GB >= 98_304 && maxOn32GB % 4096 == 0)
        #expect(Self.qwen4Silver.fits(context: maxOn32GB, workingSet: Self.m4))
        #expect(!Self.qwen4Silver.fits(context: maxOn32GB + 4096, workingSet: Self.m4))
        let note32GB = Self.qwen4Silver.cappedNote(context: maxOn32GB, defaultContext: 1_048_576, workingSet: Self.m4)
        #expect(note32GB.contains("Context is \(maxOn32GB) tokens, not the model's 1048576-token maximum"))
        #expect(note32GB.contains("available GPU memory"))
        // On a 36GB M4 Max (~30GB Metal working set), 360K+ fits cleanly; on a 64GB Mac (~48GB working set), full 1M fits.
        let m4Max36GB: UInt64 = 30_000_000_000
        let maxOn36GB = try #require(Self.qwen4Silver.context(requested: nil, defaultContext: 1_048_576, workingSet: m4Max36GB))
        #expect(maxOn36GB >= 327_680 && maxOn36GB % 4096 == 0)
        let mac64GB: UInt64 = 48_000_000_000
        #expect(Self.qwen4Silver.context(requested: nil, defaultContext: 1_048_576, workingSet: mac64GB) == 1_048_576)
        // Sparse-indexed SSD-paged KV enables full 1M context on a 32GB M4 (~32K+ hot GPU pool, counting
        // full-layer transient pools held during growth) when disk has headroom, refuses when SSD space is
        // tight, and stays off on a 64GB Mac where 1M already fits purely in GPU memory.
        let hotOn32GB = try #require(Self.qwen4Silver.pagedHotTokens(forContext: 1_048_576, workingSet: Self.m4, freeDiskBytes: 100 << 30))
        #expect(hotOn32GB >= 32_768 && hotOn32GB % 4096 == 0)
        #expect(Self.qwen4Silver.pagedNeededGPUBytes(context: 1_048_576, hotTokens: hotOn32GB) <= Self.m4)
        #expect(Self.qwen4Silver.pagedNeededGPUBytes(context: 1_048_576, hotTokens: hotOn32GB + 4096) > Self.m4)
        // Verify hot pool growth transient accounts for all 10 full-attention layers simultaneously.
        let deltaGrow = Self.qwen4Silver.pagedNeededGPUBytes(context: 1_048_576, hotTokens: 8192)
            - Self.qwen4Silver.pagedNeededGPUBytes(context: 1_048_576, hotTokens: 4096)
        #expect(deltaGrow == UInt64(10) * 1088 * (4096 + 4096))
        #expect(Self.qwen4Silver.pagedHotTokens(forContext: 1_048_576, workingSet: Self.m4, freeDiskBytes: 15_000_000_000) == nil)
        #expect(Self.qwen4Silver.pagedHotTokens(forContext: 1_048_576, workingSet: mac64GB, freeDiskBytes: 100 << 30) == nil)
        let pagedNote = Self.qwen4Silver.pagedKVNote(context: 1_048_576, hotTokens: hotOn32GB, workingSet: Self.m4)
        #expect(pagedNote.contains("available GPU memory") && pagedNote.contains("pages older context to SSD up to 1M tokens."))
        #expect(Self.qwen4Standard.context(requested: nil, defaultContext: 32768, workingSet: Self.m4) == nil)
        // At 1M context the MTP draft head stays on its fixed 4096-slot FP16 ring (8 MiB),
        // the 10 full-attention layers use Q8 KV (1088 B/pos) + sparse indexer (34 B/pos), and gIdxScores uses 64 B/pos.
        let tenFull = UInt64(10) * 1_048_576 * (1088 + 34)
        let idxScores = UInt64(1_048_576) * 64
        let mtpRing = UInt64(4096) * 2048
        #expect(Self.qwen4Silver.contextBytes(1_048_576) == tenFull + idxScores + mtpRing)
    }

    @Test func metalDefaultContextTargetAimsForMaxContextOnLazyDesktopModels() {
        let desktop32 = LLMDeviceCapabilities(totalMemoryBytes: 32 << 30, freeDiskBytes: 200 << 30, hasMetal: true,
                                              gpuMemoryBytes: Self.m4, isConstrainedMobileOS: false)
        let desktop16 = LLMDeviceCapabilities(totalMemoryBytes: 16 << 30, freeDiskBytes: 200 << 30, hasMetal: true,
                                              gpuMemoryBytes: Self.m1, isConstrainedMobileOS: false)
        let desktop8 = LLMDeviceCapabilities(totalMemoryBytes: 8 << 30, freeDiskBytes: 200 << 30, hasMetal: true,
                                             gpuMemoryBytes: 6 << 30, isConstrainedMobileOS: false)
        let mobile12 = LLMDeviceCapabilities(totalMemoryBytes: 12 << 30, freeDiskBytes: 100 << 30, hasMetal: true,
                                             gpuMemoryBytes: 8 << 30, isConstrainedMobileOS: true)

        // Lazy-growing Metal models aim for full maxPositions on desktop Macs (>= 16GB), clamped by LLMMetalBudget.
        #expect(LLM.metalDefaultContextTarget(forFamilyID: AntLLMFamily.hybrid.rawValue, maxPositions: 1_048_576, growsFrom: 4096, capabilities: desktop32) == 1_048_576)
        #expect(LLM.metalDefaultContextTarget(forFamilyID: AntLLMFamily.qwen35.rawValue, maxPositions: 262_144, growsFrom: 4096, capabilities: desktop32) == 262_144)
        #expect(LLM.metalDefaultContextTarget(forFamilyID: AntLLMFamily.inkling.rawValue, maxPositions: 32_768, growsFrom: 4096, capabilities: desktop32) == 32_768)
        #expect(LLM.metalDefaultContextTarget(forFamilyID: AntLLMFamily.qwen35.rawValue, maxPositions: 262_144, growsFrom: 4096, capabilities: desktop16) == 262_144)
        // 8GB Macs, fixed-allocation models (growsFrom == nil), and mobile devices keep conservative defaults.
        #expect(LLM.metalDefaultContextTarget(forFamilyID: AntLLMFamily.qwen35.rawValue, maxPositions: 262_144, growsFrom: 4096, capabilities: desktop8) == 16_384)
        #expect(LLM.metalDefaultContextTarget(forFamilyID: diffusionGemmaFamilyID, maxPositions: 262_144, growsFrom: nil, capabilities: desktop32) == 131_072)
        #expect(LLM.metalDefaultContextTarget(forFamilyID: AntLLMFamily.hybrid.rawValue, maxPositions: 1_048_576, growsFrom: 2048, capabilities: mobile12) == 8_192)
    }

    @Test func largestFittingContextHandlesNonAlignedLimitsAndCorruptHybridShapes() {
        let simple = LLMMetalBudget(
            residentBytes: 0,
            caches: [LLMMetalBudget.Cache(bytesPerPosition: 1024, ring: nil)],
            maxPositions: 131_072,
            growsFrom: nil
        )
        // Exact non-256-aligned limits must still find the largest 256-aligned context strictly below `limit`.
        let ws256 = simple.neededBytes(context: 256)
        #expect(simple.largestFittingContext(below: 257, workingSet: ws256) == 256)
        let ws8192 = simple.neededBytes(context: 8192)
        #expect(simple.largestFittingContext(below: 8193, workingSet: ws8192) == 8192)
        let ws65536 = simple.neededBytes(context: 65_536)
        #expect(simple.largestFittingContext(below: 65_537, workingSet: ws65536) == 65_536)

        // Corrupt `.hybrid` shapes (out-of-range idxGroup / idxDim or overflowing GDN conv/delta dimensions)
        // must return nil instead of trapping on / 0 or UInt64 overflow.
        var badGroup = Self.qwen4Shape
        badGroup[23] = Int(clamping: Int64(4_000_000_000))
        #expect(LLMMetalBudget(family: AntLLMFamily.hybrid.rawValue, shape: badGroup, layerTypes: Self.qwen4Types, hasMTP: true, residentBytes: 1 << 20) == nil)
        var badDim = Self.qwen4Shape
        badDim[21] = Int(clamping: Int64(4_000_000_000))
        #expect(LLMMetalBudget(family: AntLLMFamily.hybrid.rawValue, shape: badDim, layerTypes: Self.qwen4Types, hasMTP: true, residentBytes: 1 << 20) == nil)
        var badDelta = Self.qwen4Shape
        badDelta[12] = 1 << 24
        badDelta[13] = 1 << 24
        badDelta[14] = 1 << 24
        #expect(LLMMetalBudget(family: AntLLMFamily.hybrid.rawValue, shape: badDelta, layerTypes: Self.qwen4Types, hasMTP: true, residentBytes: 1 << 20) == nil)
        var badConv = Self.qwen4Shape
        badConv[11] = 1 << 24
        badConv[13] = 1 << 24
        badConv[15] = 1 << 24
        #expect(LLMMetalBudget(family: AntLLMFamily.hybrid.rawValue, shape: badConv, layerTypes: Self.qwen4Types, hasMTP: true, residentBytes: 1 << 20) == nil)
    }

    /// checkCompatibility adds each catalog model's KV caches at 4096 tokens, the count load(path:) makes from the file.
    @Test func catalogMinimumContextBytesMatchThePublishedShapes() {
        func id(_ id: String) -> UInt64 {
            LLMDescriptor(id: id, family: .qwen35, upstreamLicense: "Apache-2.0").metalMinimumContextBytes
        }
        #expect(id("diffusion-gemma-26b-silver") == Self.diffusionGemmaSilver.contextBytes(4096))
        #expect(id("diffusion-gemma-26b-nl4") == Self.diffusionGemmaNL4.contextBytes(4096))
        #expect(id("inkling-2-mini-silver") == Self.inklingSilver.contextBytes(4096))
        // The v0.2.1 Standard file carries the same head as Silver, so its caches at 4096 match.
        #expect(id("inkling-2-mini") == Self.inklingSilver.contextBytes(4096))
        #expect(LLMDescriptor.museGlimmer15Standard.metalMinimumContextBytes
            == Self.museGlimmerStandard.contextBytes(4096) + Self.museGlimmerStandard.scratchBytes)
        #expect(LLMDescriptor.museGlimmer15Silver.metalMinimumContextBytes
            == Self.museGlimmerSilver.contextBytes(4096) + Self.museGlimmerSilver.scratchBytes)
        #expect(id("qwen4-35b-a3b-nl4") == Self.qwen4Standard.contextBytes(4096) + Self.qwen4Standard.scratchBytes)
        #expect(id("qwen4-35b-a3b-silver") == Self.qwen4Silver.contextBytes(4096) + Self.qwen4Silver.scratchBytes)
        #expect(id("someone-elses-model") == 0)

        // DiffusionGemma Silver's v0.2.1 file with its KV caches at 4096 tokens fits the M1, so checkCompatibility
        // keeps it on Metal, as load(path:) does; NL4 goes to the CPU.
        let m1 = LLMDeviceCapabilities(totalMemoryBytes: 16 << 30, freeDiskBytes: 200 << 30, hasMetal: true,
                                       gpuMemoryBytes: Self.m1, isConstrainedMobileOS: false)
        func dg(_ id: String, _ bytes: UInt64) -> LLMDescriptor {
            LLMDescriptor(id: id, family: .gemma4, upstreamLicense: "Apache-2.0", approximateBytes: bytes,
                          estimatedMemoryBytes: bytes / 2, isDiffusion: true)
        }
        #expect(dg("diffusion-gemma-26b-silver", 11_370_856_448)
            .checkCompatibility(on: m1, preferredBackend: .metal, alreadyDownloaded: true) == .supported(backend: .metal))
        let nl4 = dg("diffusion-gemma-26b-nl4", 14_225_604_608).checkCompatibility(on: m1, alreadyDownloaded: true)
        #expect(nl4 == .supported(backend: .cpu))
        // The catalog's own descriptors give the same answers.
        #expect(LLMDescriptor.diffusionGemma26BSilver
            .checkCompatibility(on: m1, preferredBackend: .metal, alreadyDownloaded: true) == .supported(backend: .metal))
        #expect(LLMDescriptor.diffusionGemma26BStandard.checkCompatibility(on: m1, alreadyDownloaded: true) != .supported(backend: .metal))
    }

    /// Sizes and needs print in decimal GB, as the docs, model pages and Finder show file sizes, with enough decimals
    /// that a figure and the working set it's weighed against never read as the same number. A device's own memory
    /// prints as it is sold.
    @Test func memoryFiguresKeepTheirDifference() {
        #expect(LLMDescriptor.formatMemory(10_674_192_384) == "10.67GB")
        #expect(LLMDescriptor.formatMemory(Self.m1) == "12.71GB")
        #expect(LLMDescriptor.formatMemory(1_500_000_000) == "1.5GB")
        #expect(LLMDescriptor.formatMemory(17_000_000_000) == "17GB")
        #expect(LLMDescriptor.formatMemory(400_000_000) == "400MB")
        #expect(LLMDescriptor.formatDeviceMemory(16 << 30) == "16GB")
        #expect(LLMDescriptor.formatDeviceMemory(8_240_000_000) == "8GB")
        #expect(LLMDescriptor.diffusionGemma26BSilver.formattedDownloadSize == "11.37GB")
        let why = Self.inklingSilverV022.refusal(context: 7424, workingSet: Self.m1, contextWasSet: true)
        #expect(why == "Model file is 10.67GB and with a context of 7424 tokens needs 13.52GB, more than this GPU's 12.71GB "
                + "Metal working set; the largest context that fits is 4096 tokens", "\(why)")
        #expect(LLMDescriptor.metalWorkingSetRefusal(fileBytes: 11_370_856_448, workingSet: 11_500_000_000)
                == "Model file is 11.37GB and with headroom needs 11.91GB, more than this GPU's 11.5GB Metal working set")
    }

    /// Shape words out of range get no budget rather than overflowing its arithmetic, and the load still fails with
    /// the model's own error.
    @Test func aCorruptDenseShapeGetsNoBudget() throws {
        let dense = AntLLMFamily.dense.rawValue
        func budget(_ sh: [Int]) -> LLMMetalBudget? {
            LLMMetalBudget(family: dense, shape: sh, layerTypes: [], hasMTP: false, residentBytes: 1 << 20)
        }
        let huge = Int(clamping: Int64(4_000_000_000))
        #expect(budget([1, 0, 0, 32, 0, huge, huge, 0]) == nil)
        #expect(budget([1, 0, 0, 32, 0, -1, 128, 0]) == nil)
        #expect(budget([1, 0, 0, 32, 0, 1 << 20, 1 << 20, 0]) == nil)
        #expect(budget([1, 0, 0, -32, 0, 8, 128, 0]) == nil)
        #expect(budget([2, 64, 16, 32, 4, 2, 128, 64])?.caches.count == 2)

        let words: [UInt32] = [1, 0, 0, 32, 0, 4_000_000_000, 4_000_000_000, 0]
        let path = try LLMModuleTests.writeAntk(family: dense, entries: [("shape", LLMModuleTests.dataOf(words))])
        defer { try? FileManager.default.removeItem(atPath: path) }
        #expect(LLMMetalBudget(path: path, residentBytes: 1 << 20) == nil)
        #expect(throws: (any Error).self) { _ = try LLM.load(path: path, context: 32, checkHardware: false) }
    }

    /// A corrupt Inkling shape gets no budget, so the model's own open refuses the file, rather than the budget
    /// listing a cache for each of 100M layer visits first.
    @Test func aCorruptInklingShapeGetsNoBudget() throws {
        func shape(layers: Int, coreEnd: Int, passes: Int) -> [Int] {
            [layers, 32, 16, 16, 32, 2, 1, 128, 0, 0, 0, 4, 0, 4, 2, 32, 0, coreEnd, passes, 0, 1, 0]
        }
        let family = AntLLMFamily.inkling.rawValue
        func budget(_ sh: [Int]) -> LLMMetalBudget? {
            LLMMetalBudget(family: family, shape: sh, layerTypes: [], hasMTP: false, residentBytes: 1 << 20)
        }
        #expect(budget(shape(layers: 1, coreEnd: 100_000, passes: 1000)) == nil)
        #expect(budget(shape(layers: 4, coreEnd: 4, passes: 1_000_000)) == nil)
        #expect(budget(shape(layers: 4096, coreEnd: 4096, passes: 2)) == nil)
        #expect(budget(shape(layers: 1_000_000, coreEnd: 0, passes: 1)) == nil)
        #expect(budget(shape(layers: 4, coreEnd: 2, passes: 3))?.caches.count == 8)

        let words = shape(layers: 1, coreEnd: 100_000, passes: 1000).map { UInt32($0) }
        let path = try LLMModuleTests.writeAntk(family: family, entries: [("shape", LLMModuleTests.dataOf(words))])
        defer { try? FileManager.default.removeItem(atPath: path) }
        #expect(LLMMetalBudget(path: path, residentBytes: 1 << 20) == nil)
        #expect {
            _ = try LLM.load(path: path, context: 32, checkHardware: false)
        } throws: { error in
            guard case LLMError.loadFailed(let why) = error else { return false }
            return why.contains("invalid inkling shape")
        }
    }

    #if os(macOS)
    /// A load with checkHardware off opens Metal sessions past the working set too, as it lets the load through.
    @Test func checkHardwareOffReachesTheMetalOpen() throws {
        guard MTLCreateSystemDefaultDevice() != nil else { return }
        let path = try LLMModuleTests.makeTinyDense()
        defer { try? FileManager.default.removeItem(atPath: path) }
        // 1MB holds the file but not the 512MiB of headroom, so every context is refused.
        try LLM.$metalWorkingSetForTesting.withValue(1_000_000) {
            #expect {
                _ = try LLM.load(path: path, context: 32, backend: .metal)
            } throws: { error in
                guard case LLMError.incompatibleHardware = error else { return false }
                return true
            }
            let llm = try LLM.load(path: path, context: 32, backend: .metal, checkHardware: false)
            #expect(try llm.session().backend == .metal)
            #expect(try llm.session(backend: .metal).backend == .metal)
        }
    }

    /// Loads a model with no `context:` under `metalWorkingSetForTesting` to exercise the Metal default-context
    /// wiring: large working sets target `maxPositions`, tight ones cap with a note, and CPU sessions stay capped at
    /// `recommendedDefaultContext` rather than inheriting the Metal ceiling.
    @Test func metalLoadDefaultContextAndCPUSessionCap() throws {
        guard MTLCreateSystemDefaultDevice() != nil else { return }
        let maxPos = 131_072
        let path = try LLMModuleTests.makeTinyDense(maxPositions: maxPos)
        defer { try? FileManager.default.removeItem(atPath: path) }
        let expectedTarget = LLM.metalDefaultContextTarget(
            forFamilyID: AntLLMFamily.dense.rawValue,
            maxPositions: maxPos,
            growsFrom: 4096
        )
        let recommended = LLM.recommendedDefaultContext(
            forFamilyID: AntLLMFamily.dense.rawValue,
            maxPositions: maxPos
        )

        // Generous working set: gets full target with no cap note, while an explicit CPU session stays at `recommended`.
        try LLM.$metalWorkingSetForTesting.withValue(4 << 30) {
            let llm = try LLM.load(path: path, backend: .auto)
            #expect(llm.defaultContext == expectedTarget)
            #expect(llm.defaultContextNote == nil)
            let cpuSession = try llm.session(backend: .cpu)
            #expect(cpuSession.backend == .cpu)
            #expect(cpuSession.contextLength == min(recommended, expectedTarget))
        }

        // Tight working set: fits strictly less than `expectedTarget` on any Mac (8GB or 16GB+),
        // so load caps below target and sets a note.
        if expectedTarget >= 8192,
           let budget = LLMMetalBudget(path: path, residentBytes: LLM.metalResidentBytes(path: path) ?? 0) {
            let tightCtx = 4096
            let tightWS = budget.neededBytes(context: tightCtx) + 4096
            try LLM.$metalWorkingSetForTesting.withValue(tightWS) {
                let llm = try LLM.load(path: path, backend: .auto)
                #expect(llm.defaultContext == tightCtx)
                #expect(llm.defaultContextNote != nil)
                let cpuSession = try llm.session(backend: .cpu)
                #expect(cpuSession.contextLength == tightCtx)
            }
        }
    }

    @Test func sessionDefaultFallsBackToInMemoryMetalWhenPagedDiskDrops() {
        // When load enabled SSD paging for 1M with a 96K in-memory fallback and free disk space later drops,
        // implicit Metal-capable sessions fall back to 96K instead of failing .metal or dropping .auto to CPU.
        for backend in [LLMBackendPreference.auto, .metal, .gpu] {
            #expect(LLM.resolveSessionDefaultContext(
                requestedContext: nil,
                chosenBackend: backend,
                defaultContext: 1_048_576,
                nonMetalDefaultContext: 65_536,
                metalInMemoryFallback: 98_304,
                metalContextRefused: { true }
            ) == 98_304)
        }
        // When paging is still available, default stays at 1M.
        #expect(LLM.resolveSessionDefaultContext(
            requestedContext: nil,
            chosenBackend: .auto,
            defaultContext: 1_048_576,
            nonMetalDefaultContext: 65_536,
            metalInMemoryFallback: 98_304,
            metalContextRefused: { false }
        ) == 1_048_576)
        // Explicit context and .cpu sessions keep their own rules.
        #expect(LLM.resolveSessionDefaultContext(
            requestedContext: 524_288,
            chosenBackend: .metal,
            defaultContext: 1_048_576,
            nonMetalDefaultContext: 65_536,
            metalInMemoryFallback: 98_304,
            metalContextRefused: { true }
        ) == 524_288)
        #expect(LLM.resolveSessionDefaultContext(
            requestedContext: nil,
            chosenBackend: .cpu,
            defaultContext: 1_048_576,
            nonMetalDefaultContext: 65_536,
            metalInMemoryFallback: 98_304,
            metalContextRefused: { true }
        ) == 65_536)
    }

    @Test func contextPolicySupportsInMemoryMaxUpToExactAndConflictChecks() throws {
        guard MTLCreateSystemDefaultDevice() != nil else { return }
        let maxPos = 131_072
        let path = try LLMModuleTests.makeTinyDense(maxPositions: maxPos)
        defer { try? FileManager.default.removeItem(atPath: path) }

        // Passing both context and contextPolicy must throw invalidInput.
        #expect {
            _ = try LLM.load(path: path, context: 4096, contextPolicy: .auto)
        } throws: { error in
            guard case LLMError.invalidInput = error else { return false }
            return true
        }
        #expect {
            _ = try LLM.load(path: path, contextPolicy: .upTo(0))
        } throws: { error in
            guard case LLMError.invalidInput = error else { return false }
            return true
        }

        // .upTo caps cleanly, clamps values above maxPositions, and steps down on a tight working set without throwing.
        try LLM.$metalWorkingSetForTesting.withValue(4 << 30) {
            let capped = try LLM.load(path: path, contextPolicy: .upTo(16_384), backend: .auto)
            #expect(capped.defaultContext == 16_384)
            #expect(capped.defaultContextNote == nil)

            let clamped = try LLM.load(path: path, contextPolicy: .upTo(1_048_576), backend: .auto)
            #expect(clamped.defaultContext == maxPos)

            let ramMax = try LLM.load(path: path, contextPolicy: .inMemoryMax, backend: .auto)
            #expect(ramMax.defaultContext == maxPos)
            #expect(!LLMContextPolicy.inMemoryMax.allowsPagedKV)
            #expect(!LLMContextPolicy.upTo(16_384).allowsPagedKV)
            #expect(LLMContextPolicy.auto.allowsPagedKV)
            #expect(LLMContextPolicy.exact(16_384).allowsPagedKV)

            let exact = try LLM.load(path: path, contextPolicy: .exact(12_288), backend: .auto)
            #expect(exact.defaultContext == 12_288)
        }

        if let budget = LLMMetalBudget(path: path, residentBytes: LLM.metalResidentBytes(path: path) ?? 0) {
            let tightWS = budget.neededBytes(context: 8192) + 4096
            try LLM.$metalWorkingSetForTesting.withValue(tightWS) {
                let stepped = try LLM.load(path: path, contextPolicy: .upTo(32_768), backend: .auto)
                #expect(stepped.defaultContext == 8192)
                #expect(!stepped.allowPagedKV)
                let steppedNote = try #require(stepped.defaultContextNote)
                #expect(steppedNote.contains("not the requested limit of 32768"), "got: \(steppedNote)")
                #expect(!steppedNote.contains("not the default 32768"), "got: \(steppedNote)")

                let steppedAboveMax = try LLM.load(path: path, contextPolicy: .upTo(1_048_576), backend: .auto)
                #expect(steppedAboveMax.defaultContext == 8192)
                #expect(!steppedAboveMax.allowPagedKV)
                let aboveMaxNote = try #require(steppedAboveMax.defaultContextNote)
                #expect(aboveMaxNote.contains("not the model's \(maxPos)-token maximum"), "got: \(aboveMaxNote)")

                let ramTight = try LLM.load(path: path, contextPolicy: .inMemoryMax, backend: .auto)
                #expect(ramTight.defaultContext == 8192)
                #expect(!ramTight.allowPagedKV)
                let ramNote = try #require(ramTight.defaultContextNote)
                #expect(ramNote.contains("not the model's \(maxPos)-token maximum"), "got: \(ramNote)")

                let autoLoaded = try LLM.load(path: path, contextPolicy: .auto, backend: .auto)
                #expect(autoLoaded.allowPagedKV)
            }
        }
    }
    #endif

    @Test func policyContextAndNoteSizesCUDAAndVulkanGPUsCorrectly() throws {
        // Ministral 3 3B Silver: ~2.1GB base, 53248 kvValuesPerToken (106,496 B/tok FP16 on CUDA), maxPositions 262,144.
        let desc = LLMDescriptor.ministral3_3BSilver
        let cuda24GB = LLMDeviceCapabilities(
            totalMemoryBytes: 32 << 30,
            hasCUDA: true,
            gpuMemoryBytes: 24 << 30,
            isConstrainedMobileOS: false
        )
        let cuda48GB = LLMDeviceCapabilities(
            totalMemoryBytes: 64 << 30,
            hasCUDA: true,
            gpuMemoryBytes: 48 << 30,
            isConstrainedMobileOS: false
        )
        let cudaTight = LLMDeviceCapabilities(
            totalMemoryBytes: 32 << 30,
            hasCUDA: true,
            // Fits 16K + 512MiB headroom (~4.38GB <= 4.5GB), does NOT fit 20K + 512MiB (~4.82GB > 4.5GB).
            gpuMemoryBytes: 4_500_000_000,
            isConstrainedMobileOS: false
        )
        let cudaUnknown = LLMDeviceCapabilities(
            totalMemoryBytes: 32 << 30,
            hasCUDA: true,
            gpuMemoryBytes: nil,
            isConstrainedMobileOS: false
        )

        // 1. .inMemoryMax on 48GB CUDA exceeds the 32K static table and reaches full 262,144 with no note.
        let (max48, max48Note) = desc.policyContextAndNote(policy: .inMemoryMax, on: cuda48GB, backends: [.cuda])
        #expect(max48 == desc.maxPositions)
        #expect(max48Note == nil)

        // 2. .inMemoryMax on 24GB CUDA leaves at least 512MiB discreteGPUHeadroom free and reports max-context note.
        let (max24, max24Note) = desc.policyContextAndNote(policy: .inMemoryMax, on: cuda24GB, backends: [.cuda])
        let max24Val = try #require(max24)
        #expect(max24Val > 131_072 && max24Val < desc.maxPositions)
        #expect(desc.estimatedMemoryBytes(on: .cuda, context: max24Val) + LLMDescriptor.discreteGPUHeadroom <= 24 << 30)
        let max24NoteStr = try #require(max24Note)
        #expect(max24NoteStr.contains("not the model's \(desc.maxPositions)-token maximum"), "got: \(max24NoteStr)")

        // 3. .upTo(4096) on a tight GPU that fits 16K runs at 4096 with NO stale gpuNote.
        let (cap4k, cap4kNote) = desc.policyContextAndNote(policy: .upTo(4096), on: cudaTight, backends: [.cuda])
        #expect(cap4k == 4096)
        #expect(cap4kNote == nil)

        // 4. .upTo(65_536) on 24GB CUDA exceeds the 32K static table and runs at 65,536 with no note.
        let (cap64k, cap64kNote) = desc.policyContextAndNote(policy: .upTo(65_536), on: cuda24GB, backends: [.cuda])
        #expect(cap64k == 65_536)
        #expect(cap64kNote == nil)

        // 5. .upTo(65_536) on a tight 4.5GB GPU steps down to 16,384 (leaving 512MiB headroom) and cites requested limit.
        let (capTight, capTightNote) = desc.policyContextAndNote(policy: .upTo(65_536), on: cudaTight, backends: [.cuda])
        #expect(capTight == 16_384)
        #expect(desc.estimatedMemoryBytes(on: .cuda, context: 16_384) + LLMDescriptor.discreteGPUHeadroom <= 4_500_000_000)
        let capTightNoteStr = try #require(capTightNote)
        #expect(capTightNoteStr.contains("not the requested limit of 65536"), "got: \(capTightNoteStr)")
        #expect(!capTightNoteStr.contains("not the default"), "got: \(capTightNoteStr)")

        // 6. Unknown VRAM under .upTo(4096) cites "the requested limit of 4096 tokens, unchecked".
        let (unkCap, unkCapNote) = desc.policyContextAndNote(policy: .upTo(4096), on: cudaUnknown, backends: [.cuda])
        #expect(unkCap == 4096)
        let unkCapNoteStr = try #require(unkCapNote)
        #expect(unkCapNoteStr.contains("requested limit of 4096 tokens, unchecked"), "got: \(unkCapNoteStr)")
        #expect(!unkCapNoteStr.contains("the default"), "got: \(unkCapNoteStr)")

        // 7. CPU sessions never inherit a CUDA/Vulkan GPU-sized ceiling from .inMemoryMax or .upTo.
        let cpuBoundMax = LLM.resolveDefaultContexts(
            backend: .cuda,
            policy: .inMemoryMax,
            maxPositions: desc.maxPositions,
            recommended: 32_768,
            metalDefaultContext: nil,
            metalContextNote: nil,
            nonMetalGPUContext: max48
        )
        #expect(cpuBoundMax.defaultContext == desc.maxPositions)
        #expect(cpuBoundMax.nonMetalDefaultContext == 32_768)

        let cpuBoundUpToLarge = LLM.resolveDefaultContexts(
            backend: .cuda,
            policy: .upTo(65_536),
            maxPositions: desc.maxPositions,
            recommended: 32_768,
            metalDefaultContext: nil,
            metalContextNote: nil,
            nonMetalGPUContext: cap64k
        )
        #expect(cpuBoundUpToLarge.defaultContext == 65_536)
        #expect(cpuBoundUpToLarge.nonMetalDefaultContext == 32_768)

        let cpuBoundUpToSmall = LLM.resolveDefaultContexts(
            backend: .cuda,
            policy: .upTo(8_192),
            maxPositions: desc.maxPositions,
            recommended: 32_768,
            metalDefaultContext: nil,
            metalContextNote: nil,
            nonMetalGPUContext: 8_192
        )
        #expect(cpuBoundUpToSmall.defaultContext == 8_192)
        #expect(cpuBoundUpToSmall.nonMetalDefaultContext == 8_192)

        // 8. Shared-memory Vulkan (RADV): .inMemoryMax stays wholly in GPU memory when possible (binary
        // search instead of halving) and stays bounded by the static default when experts already spill.
        let radv32 = LLMDeviceCapabilities(
            totalMemoryBytes: 32 << 30,
            hasVulkan: true,
            vulkanSharesSystemMemory: true,
            gpuMemoryBytes: 18 << 30,
            gpuDeviceName: "AMD Radeon 780M Graphics (RADV PHOENIX)",
            isConstrainedMobileOS: false
        )
        // DiffusionGemma NL4 fits .whole on 18GB RADV up to ~100K+; binary search finds the exact 4K-aligned .whole max.
        let dg = LLMDescriptor.diffusionGemma26BStandard
        let (dgMax, dgNote) = dg.policyContextAndNote(policy: .inMemoryMax, on: radv32, backends: [.vulkan])
        let dgMaxVal = try #require(dgMax)
        #expect(dg.sharedGPUFit(on: radv32, context: dgMaxVal) == .whole)
        #expect(dg.sharedGPUFit(on: radv32, context: dgMaxVal + 4096) != .whole)
        #expect(dgNote != nil)

        // Qwen4 Silver never fits .whole on 18GB RADV (spills experts); .inMemoryMax stays bounded by static default.
        let q4Desc = LLMDescriptor.qwen4_35B_A3BSilver
        let (q4VkMax, q4VkNote) = q4Desc.policyContextAndNote(policy: .inMemoryMax, on: radv32, backends: [.vulkan])
        let q4VkMaxVal = try #require(q4VkMax)
        #expect(q4VkMaxVal <= q4Desc.defaultContext(on: radv32))
        #expect(q4VkNote != nil)

        // 9. Non-spilling model on shared-memory Vulkan uses sharedGPUHeadroom (2GiB) and system headroom.
        let (m3VkMax, m3VkNote) = desc.policyContextAndNote(policy: .inMemoryMax, on: radv32, backends: [.vulkan])
        let m3VkMaxVal = try #require(m3VkMax)
        #expect(m3VkMaxVal >= desc.loadContext(on: radv32, backend: .vulkan))
        #expect(desc.estimatedMemoryBytes(on: .vulkan, context: m3VkMaxVal)
            + LLMDescriptor.sharedGPUHeadroom(budget: 18 << 30) <= 18 << 30)
        #expect(desc.estimatedMemoryBytes(on: .vulkan, context: m3VkMaxVal)
            + LLMDescriptor.sharedSystemHeadroom <= 32 << 30)
        #expect(m3VkNote != nil)

        // 10. Monotonicity on nearly full discrete GPUs: .inMemoryMax and .upTo never drop below .auto.
        let cuda16GB = LLMDeviceCapabilities(
            totalMemoryBytes: 32 << 30,
            hasCUDA: true,
            gpuMemoryBytes: 16 << 30,
            isConstrainedMobileOS: false
        )
        let glimmer = LLMDescriptor.museGlimmer15Standard
        let glimmerAuto = glimmer.loadContext(on: cuda16GB, backend: .cuda)
        let (glimmerMax, _) = glimmer.policyContextAndNote(policy: .inMemoryMax, on: cuda16GB, backends: [.cuda])
        #expect(try #require(glimmerMax) >= glimmerAuto)
        let (glimmerUpTo, _) = glimmer.policyContextAndNote(policy: .upTo(131_072), on: cuda16GB, backends: [.cuda])
        #expect(try #require(glimmerUpTo) >= min(glimmerAuto, 131_072))

        // Nearly full card where usableVRAM after 512MiB headroom holds < 4096 tokens still stays >= .auto (4096).
        let cudaBarely4K = LLMDeviceCapabilities(
            totalMemoryBytes: 32 << 30,
            hasCUDA: true,
            gpuMemoryBytes: desc.estimatedMemoryBytes(on: .cuda, context: 4096) + (256 << 20),
            isConstrainedMobileOS: false
        )
        let autoBarely = desc.loadContext(on: cudaBarely4K, backend: .cuda)
        let (maxBarely, _) = desc.policyContextAndNote(policy: .inMemoryMax, on: cudaBarely4K, backends: [.cuda])
        #expect(autoBarely == 4096)
        #expect(try #require(maxBarely) >= autoBarely)

        // Shared-memory RADV GPU where a model fits .whole at < 4096 tokens (e.g. Inkling 2 Mini Silver at 15GiB
        // budget / 30GiB RAM) takes the spill path rather than returning a tiny sub-4K window below .auto.
        let radv15 = LLMDeviceCapabilities(
            totalMemoryBytes: 30 << 30,
            hasVulkan: true,
            vulkanSharesSystemMemory: true,
            gpuMemoryBytes: 15 << 30,
            gpuDeviceName: "AMD Radeon 780M Graphics (RADV PHOENIX)",
            isConstrainedMobileOS: false
        )
        let ink = LLMDescriptor.inkling2MiniSilver
        let inkAuto = ink.loadContext(on: radv15, backend: .vulkan)
        let (inkMax, _) = ink.policyContextAndNote(policy: .inMemoryMax, on: radv15, backends: [.vulkan])
        #expect(try #require(inkMax) >= inkAuto)
        let (inkUpTo, _) = ink.policyContextAndNote(policy: .upTo(65_536), on: radv15, backends: [.vulkan])
        #expect(try #require(inkUpTo) >= min(inkAuto, 65_536))

        // 11. Constrained mobile OS (Android explicit Vulkan) stays capped at the mobile static default.
        let android12GB = LLMDeviceCapabilities(
            totalMemoryBytes: 12 << 30,
            hasVulkan: true,
            vulkanSharesSystemMemory: true,
            gpuMemoryBytes: 8 << 30,
            isConstrainedMobileOS: true
        )
        let mobileDef = desc.defaultContext(on: android12GB)
        #expect(mobileDef == 4096)
        let (mobMax, mobMaxNote) = desc.policyContextAndNote(policy: .inMemoryMax, on: android12GB, backends: [.vulkan])
        #expect(mobMax == mobileDef)
        #expect(mobMaxNote == nil)
        let (mobUpLarge, _) = desc.policyContextAndNote(policy: .upTo(16_384), on: android12GB, backends: [.vulkan])
        #expect(mobUpLarge == mobileDef)
        let (mobUpSmall, mobUpSmallNote) = desc.policyContextAndNote(policy: .upTo(2048), on: android12GB, backends: [.vulkan])
        #expect(mobUpSmall == 2048)
        #expect(mobUpSmallNote == nil)

        // 12. Hybrid paged-KV budget still respects allowsPagedKV == false for .inMemoryMax and .upTo.
        let q4 = Self.qwen4Silver
        #expect(q4.pagedHotTokens(forContext: 1_048_576, workingSet: Self.m4, freeDiskBytes: 200 << 30) != nil)
        #expect(!LLMContextPolicy.inMemoryMax.allowsPagedKV)
        #expect(!LLMContextPolicy.upTo(131_072).allowsPagedKV)
        let capNote = q4.cappedNote(context: 16_384, defaultContext: 131_072, workingSet: Self.m4, isRequestedLimit: true)
        #expect(capNote.contains("not the requested limit of 131072"), "got: \(capNote)")
    }
}
#endif
