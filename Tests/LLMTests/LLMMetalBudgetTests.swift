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
                       growsFrom: b.growsFrom == nil ? nil : 4096)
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
    /// context at open.
    @Test func diffusionGemmaSilverOnA16GBM1RunsAt16384() throws {
        let b = Self.diffusionGemmaSilver
        for c in [1024, 4096, 8192, 16384] { #expect(b.fits(context: c, workingSet: Self.m1), "\(c)") }
        #expect(!b.fits(context: 32768, workingSet: Self.m1))
        #expect(!b.fits(context: 65536, workingSet: Self.m1))
        // No context set: the largest power of two from the default down that fits.
        #expect(b.context(requested: nil, defaultContext: 65536, workingSet: Self.m1) == 16384)
        #expect(b.cappedNote(context: 16384, defaultContext: 65536, workingSet: Self.m1).contains("not the default 65536"))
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

    /// Measured on a 32GB M4: Qwen4 Silver decodes at 40-42 tok/s; Standard opens, then its first command buffer
    /// fails out of GPU memory.
    @Test func qwen4OnA32GBM4() {
        #expect(Self.qwen4Silver.context(requested: nil, defaultContext: 32768, workingSet: Self.m4) == 32768)
        #expect(Self.qwen4Standard.context(requested: nil, defaultContext: 32768, workingSet: Self.m4) == nil)
        // At 1M context the MTP draft head stays on its fixed 4096-slot ring (8 MiB) instead of scaling to 2 GiB.
        let tenFull = UInt64(10) * 1_048_576 * 2048
        let mtpRing = UInt64(4096) * 2048
        let rope = UInt64(1_048_576) * 64 * 4
        #expect(Self.qwen4Silver.contextBytes(1_048_576) == tenFull + mtpRing + rope)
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
        #expect(id("qwen4-35b-a3b-nl4") == Self.qwen4Standard.contextBytes(4096))
        #expect(id("qwen4-35b-a3b-silver") == Self.qwen4Silver.contextBytes(4096))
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
    #endif
}
#endif
