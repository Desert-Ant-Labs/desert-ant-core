#if canImport(AntKernels)
import AntKernels
#if canImport(AntKernelsLLM)
import AntKernelsLLM
#endif
import Foundation
@testable import LLM
import Testing

/// The fit check on a Vulkan GPU that shares system memory, where Qwen4, Inkling and DiffusionGemma keep the expert
/// layers that don't fit the GPU in host memory and run them on the CPU.
@Suite
struct LLMSharedGPUFitTests {
    static let gib: UInt64 = 1_073_741_824

    /// A 32GB machine with a Radeon 780M on Linux: 31,127,068kB of RAM, and RADV's heaps, a 1GiB carve-out and a
    /// 14.84GiB GTT, which the kernels plan against.
    static let ram780M: UInt64 = 31_127_068 * 1024
    static let budget780M: UInt64 = 1_073_741_824 + 15_937_056_768

    static func machine(ram: UInt64 = ram780M, gpu: UInt64? = budget780M, shared: Bool = true,
                        hasCUDA: Bool = false,
                        deviceName: String? = "AMD Radeon 780M Graphics (RADV PHOENIX)") -> LLMDeviceCapabilities {
        LLMDeviceCapabilities(totalMemoryBytes: ram, availableMemoryBytes: ram * 3 / 4, freeDiskBytes: 500 * gib,
                              hasCUDA: hasCUDA, hasVulkan: true, vulkanSharesSystemMemory: shared, gpuMemoryBytes: gpu,
                              gpuDeviceName: deviceName, isConstrainedMobileOS: false)
    }

    @Test func onlyEnginesWithACPUExpertPathCanLeaveExpertsInHostMemory() {
        let spill = (LLMDescriptor.standard + LLMDescriptor.silver).filter(\.vulkanSpillsToHost).map(\.id).sorted()
        #expect(spill == ["diffusion-gemma-26b-nl4", "diffusion-gemma-26b-silver", "inkling-2-mini",
                          "inkling-2-mini-silver", "qwen4-35b-a3b-nl4", "qwen4-35b-a3b-silver"])
        for d in LLMDescriptor.standard + LLMDescriptor.silver {
            #expect((d.vulkanSharedFootprint != nil) == d.vulkanSpillsToHost, "\(d.id)")
            if let f = d.vulkanSharedFootprint { #expect(f.floor < (f.whole ?? d.estimatedMemoryBytes) / 4, "\(d.id)") }
        }
    }

    /// Every Standard and Silver model on the 780M machine under `.auto`, with the context a load with none set picks.
    /// 7.0.1 ran Qwen4 Silver, Inkling and DiffusionGemma on the CPU or called them too large; now they run on the GPU,
    /// Inkling Standard with part of it in host memory. The models that already fit are unchanged, and Qwen4 Standard,
    /// which the shared GPU memory can't hold beside the system, falls back to the CPU under `.auto` and is refused on
    /// `.vulkan` and `.gpu`.
    @Test func everyModelOnA32GBMachineWithARadeon780M() {
        let caps = Self.machine()
        var picks: [String] = []
        for d in LLMDescriptor.standard + LLMDescriptor.silver {
            let compat = d.checkCompatibility(on: caps, alreadyDownloaded: true)
            guard let backend = compat.backend else { picks.append("\(d.id) refused"); continue }
            let host = d.hostMemoryBytes(on: caps, backend: backend) ?? 0
            let ctx = d.loadContext(on: caps, backend: backend)
            picks.append("\(d.id) \(backend.rawValue) \(ctx)\(host > 0 ? " partly" : "")")
        }
        #expect(picks.sorted() == [
            "diffusion-gemma-26b-nl4 vulkan 4096", "diffusion-gemma-26b-silver vulkan 65536",
            "gemma4-e2b-nl4 vulkan 65536", "gemma4-e2b-silver vulkan 65536",
            "gemma4-e4b-nl4 vulkan 65536", "gemma4-e4b-silver vulkan 65536",
            "inkling-2-mini vulkan 32768 partly", "inkling-2-mini-silver vulkan 16384",
            "ministral3-3b-nl4 vulkan 16384", "ministral3-3b-silver vulkan 16384",
            "muse-glimmer-15 vulkan 65536", "muse-glimmer-15-silver cpu 65536",
            "qwen35-4b-nl4 vulkan 32768", "qwen35-4b-silver vulkan 32768",
            "qwen35-9b-nl4 vulkan 32768", "qwen35-9b-silver vulkan 32768",
            "qwen4-35b-a3b-nl4 cpu 32768", "qwen4-35b-a3b-silver vulkan 32768 partly",
        ], "\(picks)")
        // The explicit GPU choices agree, and no reason for the CPU is left.
        for d in [LLMDescriptor.qwen4_35B_A3BSilver, .inkling2MiniSilver] {
            #expect(d.checkCompatibility(on: caps, preferredBackend: .vulkan, alreadyDownloaded: true).backend == .vulkan)
            #expect(d.checkCompatibility(on: caps, preferredBackend: .gpu, alreadyDownloaded: true).backend == .vulkan)
            #expect(d.autoCPUReason(on: caps, context: nil) == nil)
        }
        // Qwen4 Silver runs its default 32768 tokens on Vulkan with some experts in host memory; at 65536 it exceeds
        // the 32GB machine's system memory beside the 6GiB headroom and falls back to the CPU.
        let qwen4 = LLMDescriptor.qwen4_35B_A3BSilver
        #expect(qwen4.loadContextAndNote(on: caps, backend: .vulkan) == (nil, nil))
        #expect((qwen4.hostMemoryBytes(on: caps, backend: .vulkan, context: 32768) ?? 0) > 0)
        #expect(qwen4.checkCompatibility(on: caps, context: 65536).backend == .cpu)
        let inklingFitted = LLMDescriptor.inkling2MiniSilver.loadContextAndNote(on: caps, backend: .vulkan)
        #expect(inklingFitted.0 == 16384)
        #expect(inklingFitted.1?.hasPrefix("Context is 16384 tokens, not the default 32768:") == true)
        #expect(LLMDescriptor.qwen4_35B_A3BStandard.checkCompatibility(on: caps, preferredBackend: .vulkan).reason?
            .hasPrefix("Qwen4 35B-A3B needs 33.93GB of system memory, which this Vulkan GPU shares") == true)
        #expect(LLMDescriptor.qwen4_35B_A3BStandard.checkCompatibility(on: caps, preferredBackend: .gpu).reason?
            .hasPrefix("Qwen4 35B-A3B needs 33.93GB of system memory, which this Vulkan GPU shares") == true)
    }

    /// A 16GB laptop with an integrated RADV GPU: Inkling Silver now meets its 16GB minimum, refuses Vulkan because the
    /// shared memory can't hold it beside 6GiB of headroom, and runs on the CPU under `.auto` and `.cpu`.
    @Test func a16GBLaptopRunsInklingSilverOnTheCPU() {
        let caps = Self.machine(ram: 15_600_000_000, gpu: 8 * Self.gib)
        let inkling = LLMDescriptor.inkling2MiniSilver
        #expect(inkling.checkCompatibility(on: caps, alreadyDownloaded: true).backend == .cpu)
        #expect(inkling.checkCompatibility(on: caps, preferredBackend: .cpu, alreadyDownloaded: true).backend == .cpu)
        #expect(inkling.checkCompatibility(on: caps, preferredBackend: .vulkan, alreadyDownloaded: true).reason?
            .contains("of system memory, which this Vulkan GPU shares") == true)
        #expect(inkling.autoCPUReason(on: caps, context: nil)?.hasSuffix(", so it runs on the CPU") == true)
    }

    /// The machine's memory as Linux reports it, less the 780M's carve-out, meets a 32GB minimum; a 24GB machine doesn't.
    @Test func aMinimumIsTheMemoryAMachineIsSoldWith() {
        #expect(LLMDescriptor.meetsMinimumMemory(32 * Self.gib, capabilities: Self.machine()))
        #expect(!LLMDescriptor.meetsMinimumMemory(32 * Self.gib, capabilities: Self.machine(ram: 24 * Self.gib)))
        #expect(!LLMDescriptor.meetsMinimumMemory(32 * Self.gib, capabilities: Self.machine(ram: 27 * Self.gib)))
        let phone = LLMDeviceCapabilities(totalMemoryBytes: 31 * Self.gib, isConstrainedMobileOS: true)
        #expect(!LLMDescriptor.meetsMinimumMemory(32 * Self.gib, capabilities: phone))
        let refused = LLMDescriptor.qwen4_35B_A3BSilver.checkCompatibility(on: Self.machine(ram: 24 * Self.gib))
        #expect(refused.reason == "Qwen4 35B-A3B Silver needs at least 32GB memory (device has 24GB)")
    }

    /// A model the system memory can't hold beside its caches and the system is refused on the GPU, while `.auto` and
    /// `.cpu` still run on the CPU when `meetsMinimumMemory` passes.
    @Test func aModelTooLargeForTheSystemMemoryIsRefusedOnTheGPU() {
        let qwen4 = LLMDescriptor.qwen4_35B_A3BSilver
        let small = Self.machine(ram: 22 * Self.gib, gpu: 12 * Self.gib)
        guard case .tooLargeForMemory(let why)? = qwen4.sharedGPUFit(on: small, context: 4096) else {
            Issue.record("Qwen4 Silver fits 22GiB of shared memory"); return
        }
        #expect(why.hasPrefix("Qwen4 35B-A3B Silver needs ") && why.contains("of system memory, which this Vulkan GPU shares"))
        // A 16GB machine with a 2GiB BIOS carve-out (13.9GiB reported, below the 14GiB 7/8 floor) is refused by
        // meetsMinimumMemory, and sharedGPUFit also refuses its GPU; a 28.5GiB machine meets Qwen4 Silver's 32GiB
        // minimum, refuses Vulkan, and runs on the CPU.
        let sixteen = Self.machine(ram: 14_587_304 * 1024, gpu: 9 * Self.gib)
        let inkling = LLMDescriptor.inkling2MiniSilver
        #expect(!inkling.checkCompatibility(on: sixteen, alreadyDownloaded: true).isSupported)
        if case .tooLargeForMemory? = inkling.sharedGPUFit(on: sixteen, context: 4096) {} else {
            Issue.record("Inkling Silver fits a 16GB machine's shared memory")
        }
        let tight32 = Self.machine(ram: 29 * Self.gib, gpu: 14 * Self.gib)
        let qwen4Standard = LLMDescriptor.qwen4_35B_A3BStandard
        #expect(!qwen4Standard.checkCompatibility(on: tight32, preferredBackend: .vulkan, alreadyDownloaded: true).isSupported)
        #expect(qwen4Standard.checkCompatibility(on: tight32, alreadyDownloaded: true).backend == .cpu)
    }

    /// When not even the part that has to stay on the GPU fits what it can address, `.auto` runs on the CPU and says
    /// why, and the explicit choices are refused with the same reason.
    @Test func aGPUThatCantHoldEvenTheRestIsRefusedVisibly() {
        let caps = Self.machine(gpu: Self.gib)
        let qwen4 = LLMDescriptor.qwen4_35B_A3BSilver
        #expect(qwen4.checkCompatibility(on: caps, alreadyDownloaded: true).backend == .cpu)
        let refused = qwen4.checkCompatibility(on: caps, preferredBackend: .vulkan, alreadyDownloaded: true)
        #expect(refused.reason?.hasPrefix("Even with its experts in host memory, Qwen4 35B-A3B Silver needs") == true,
                "\(String(describing: refused.reason))")
        #expect(qwen4.autoCPUReason(on: caps, context: nil)?.hasSuffix(", so it runs on the CPU") == true)
        #expect(qwen4.hostMemoryBytes(on: caps, backend: .vulkan) == nil)
    }

    /// A family that can't spill keeps the rule it had: the whole model on the GPU, and on a shared GPU a file larger
    /// than half the system memory runs on the CPU.
    @Test func aFamilyThatCantSpillKeepsItsRule() {
        let big = LLMDescriptor(id: "big-gemma4", family: .gemma4, upstreamLicense: "Apache-2.0",
                                approximateBytes: 9 * Self.gib, estimatedMemoryBytes: 9 * Self.gib)
        let caps = Self.machine(ram: 16 * Self.gib, gpu: 12 * Self.gib)
        #expect(big.sharedGPUFit(on: caps, context: 4096) == nil)
        #expect(big.checkCompatibility(on: caps, alreadyDownloaded: true).backend == .cpu)
        #expect(big.checkCompatibility(on: caps, preferredBackend: .vulkan, alreadyDownloaded: true).backend == .vulkan)
        let tight = Self.machine(gpu: 6 * Self.gib)
        #expect(big.checkCompatibility(on: tight, preferredBackend: .vulkan, alreadyDownloaded: true).reason?
            .contains("GPU memory for Vulkan with its smallest context of 4096 tokens") == true)
    }

    /// A discrete GPU with the 780M's figure is unchanged: Qwen4 and Inkling don't fit it whole, so `.auto` runs them on
    /// the CPU, as before.
    @Test func aDiscreteGPUIsUnchanged() {
        let caps = Self.machine(gpu: 11 * Self.gib, shared: false)
        for d in [LLMDescriptor.qwen4_35B_A3BSilver, .inkling2MiniSilver, .diffusionGemma26BSilver] {
            #expect(d.sharedGPUFit(on: caps, context: 4096) == nil)
            #expect(d.checkCompatibility(on: caps, alreadyDownloaded: true).backend == .cpu, "\(d.id)")
            #expect(d.hostMemoryBytes(on: caps, backend: .vulkan) == 0)
        }
        #expect(LLMDescriptor.qwen35_9BSilver.checkCompatibility(on: caps, alreadyDownloaded: true).backend == .vulkan)
    }

    /// A Mac is unchanged: Metal keeps each model whole in the working set.
    @Test func aMacIsUnchanged() {
        let mac = LLMDeviceCapabilities(totalMemoryBytes: 32 * Self.gib, freeDiskBytes: 500 * Self.gib, hasMetal: true,
                                        gpuMemoryBytes: 26_800_595_000, isConstrainedMobileOS: false)
        #expect(LLMDescriptor.qwen4_35B_A3BSilver.checkCompatibility(on: mac, alreadyDownloaded: true).backend == .metal)
        #expect(LLMDescriptor.qwen4_35B_A3BStandard.checkCompatibility(on: mac, alreadyDownloaded: true).backend == .cpu)
        #expect(LLMDescriptor.qwen4_35B_A3BSilver.hostMemoryBytes(on: mac, backend: .metal) == 0)
    }

    /// Intel integrated GPUs on Linux and Windows integrated GPUs keep the conservative whole-fit and half-of-memory
    /// rules until measured, and a workstation with both CUDA and an integrated RADV iGPU runs on CUDA.
    @Test func unmeasuredDriversAndCUDAWorkstationsKeepTheirRules() {
        let intel = Self.machine(gpu: 12 * Self.gib, deviceName: "Intel(R) Arc(TM) Graphics (MTL)")
        let windows = Self.machine(gpu: 12 * Self.gib, deviceName: "AMD Radeon(TM) 780M Graphics")
        for caps in [intel, windows] {
            #expect(!caps.supportsSharedGPUSpill)
            #expect(LLMDescriptor.qwen4_35B_A3BSilver.sharedGPUFit(on: caps, context: 4096) == nil)
            #expect(LLMDescriptor.qwen4_35B_A3BSilver.checkCompatibility(on: caps, alreadyDownloaded: true).backend == .cpu)
        }
        let cudaBox = Self.machine(ram: Self.ram780M, gpu: 32 * Self.gib, shared: true, hasCUDA: true,
                                   deviceName: "NVIDIA GeForce RTX 5090")
        #expect(!cudaBox.supportsSharedGPUSpill)
        #expect(LLMDescriptor.qwen4_35B_A3BStandard.checkCompatibility(on: cudaBox, alreadyDownloaded: true).backend == .cuda)
    }

    #if canImport(CAntGPU)
    /// Summed-heap budgeting applies only to integrated RADV devices on Linux; discrete, Intel and Windows devices take
    /// the largest device-local heap.
    @Test func vulkanHeapBudgetSumsOnlyOnLinuxRADV() {
        let heaps: [(size: UInt64, flags: UInt32)] = [
            (size: 10 * Self.gib, flags: 1),
            (size: 6 * Self.gib, flags: 0),
        ]
        #expect(LLMVulkanMemory.countsEveryHeap(integrated: true, deviceName: "AMD Radeon 780M Graphics (RADV PHOENIX)", osAllows: true))
        #expect(!LLMVulkanMemory.countsEveryHeap(integrated: false, deviceName: "AMD Radeon RX 7900 XTX (RADV NAVI31)", osAllows: true))
        #expect(!LLMVulkanMemory.countsEveryHeap(integrated: true, deviceName: "Intel(R) Arc(TM) Graphics (MTL)", osAllows: true))
        #expect(!LLMVulkanMemory.countsEveryHeap(integrated: true, deviceName: "AMD Radeon 780M Graphics (RADV PHOENIX)", osAllows: false))
        #expect(LLMVulkanMemory.selectHeapBudget(heaps: heaps, sumAllHeaps: true) == 16 * Self.gib)
        #expect(LLMVulkanMemory.selectHeapBudget(heaps: heaps, sumAllHeaps: false) == 10 * Self.gib)
        #expect(LLMVulkanMemory.selectHeapBudget(heaps: [(0, 1)], sumAllHeaps: false) == nil)
    }

    /// Path-based `sharedGPUModel`, `autoCPUReason`, `vulkanMemoryRefusal` and `sharedGPUContext` agree with the
    /// descriptor rules without mutating process-wide probe state.
    @Test func pathBasedSharedGPUHelpersMatchDescriptorRules() throws {
        let url = FileManager.default.temporaryDirectory.appendingPathComponent("qwen4-sparse-\(UUID().uuidString).antk")
        FileManager.default.createFile(atPath: url.path, contents: nil)
        defer { try? FileManager.default.removeItem(at: url) }
        let fh = try FileHandle(forWritingTo: url)
        try fh.truncate(atOffset: LLMDescriptor.qwen4_35B_A3BSilver.approximateBytes)
        try fh.close()

        let radv32 = LLMVulkanHealth.DeviceProbe(
            deviceName: "AMD Radeon 780M Graphics (RADV PHOENIX)",
            sharesSystemMemory: true,
            budgetBytes: Self.budget780M,
            systemMemoryBytes: Self.ram780M,
            osAllowsSharedSpill: true
        )
        #expect(LLMVulkanHealth.sharedGPUModel(path: url.path, probe: radv32)?.0.id == LLMDescriptor.qwen4_35B_A3BSilver.id)
        #expect(LLMVulkanHealth.sharedGPUModel(path: url.path, probe: radv32, osAllows: false) == nil)
        #expect(LLMVulkanHealth.autoCPUReason(path: url.path, context: nil, probe: radv32) == nil)
        #expect(LLMVulkanHealth.vulkanMemoryRefusal(path: url.path, context: nil, probe: radv32) == nil)
        #expect(LLMVulkanHealth.sharedGPUContext(path: url.path, defaultContext: 32768, probe: radv32) == nil)
        let radv32Full = LLMVulkanHealth.DeviceProbe(
            deviceName: "AMD Radeon 780M Graphics (RADV PHOENIX)",
            sharesSystemMemory: true,
            budgetBytes: Self.budget780M,
            systemMemoryBytes: 32 * Self.gib,
            osAllowsSharedSpill: true
        )
        #expect(LLMVulkanHealth.sharedGPUContext(path: url.path, defaultContext: 65536, probe: radv32Full) == nil)

        let inklingUrl = FileManager.default.temporaryDirectory
            .appendingPathComponent("inkling-sparse-\(UUID().uuidString).antk")
        FileManager.default.createFile(atPath: inklingUrl.path, contents: nil)
        defer { try? FileManager.default.removeItem(at: inklingUrl) }
        let inklingFh = try FileHandle(forWritingTo: inklingUrl)
        try inklingFh.truncate(atOffset: LLMDescriptor.inkling2MiniSilver.approximateBytes)
        try inklingFh.close()
        let fitted = LLMVulkanHealth.sharedGPUContext(path: inklingUrl.path, defaultContext: 32768, probe: radv32)
        #expect(fitted?.0 == 16384)
        #expect(fitted?.1.hasPrefix("Context is 16384 tokens, not the default 32768:") == true)

        let radv22 = LLMVulkanHealth.DeviceProbe(
            deviceName: "AMD Radeon 780M Graphics (RADV PHOENIX)",
            sharesSystemMemory: true,
            budgetBytes: 12 * Self.gib,
            systemMemoryBytes: 22 * Self.gib,
            osAllowsSharedSpill: true
        )
        #expect(LLMVulkanHealth.autoCPUReason(path: url.path, context: nil, probe: radv22)?
            .contains("of system memory, which this Vulkan GPU shares") == true)
        #expect(LLMVulkanHealth.vulkanMemoryRefusal(path: url.path, context: nil, probe: radv22)?
            .contains("of system memory, which this Vulkan GPU shares") == true)

        let intel32 = LLMVulkanHealth.DeviceProbe(
            deviceName: "Intel(R) Arc(TM) Graphics (MTL)",
            sharesSystemMemory: true,
            budgetBytes: 12 * Self.gib,
            systemMemoryBytes: Self.ram780M,
            osAllowsSharedSpill: true
        )
        #expect(LLMVulkanHealth.sharedGPUModel(path: url.path, probe: intel32) == nil)
        #expect(LLMVulkanHealth.autoCPUReason(path: url.path, context: nil, probe: intel32) ==
                "the model file is larger than half the system memory, which this Vulkan GPU shares")
        #expect(LLMVulkanHealth.vulkanMemoryRefusal(path: url.path, context: nil, probe: intel32) == nil)

        // On an 8GB Intel/Windows/Android integrated GPU (7.4GiB reported), a 2.5GB file (< memory / 2, > memory - 6GiB)
        // is neither pushed off Vulkan nor refused by a 6GiB rule, matching checkCompatibility.
        let smallUrl = FileManager.default.temporaryDirectory.appendingPathComponent("small-sparse-\(UUID().uuidString).antk")
        FileManager.default.createFile(atPath: smallUrl.path, contents: nil)
        defer { try? FileManager.default.removeItem(at: smallUrl) }
        let smallFh = try FileHandle(forWritingTo: smallUrl)
        try smallFh.truncate(atOffset: 2_500_000_000)
        try smallFh.close()
        let intel8 = LLMVulkanHealth.DeviceProbe(
            deviceName: "Intel(R) UHD Graphics",
            sharesSystemMemory: true,
            budgetBytes: 4 * Self.gib,
            systemMemoryBytes: 7_945_689_497,
            osAllowsSharedSpill: false
        )
        #expect(LLMVulkanHealth.autoCPUReason(path: smallUrl.path, context: nil, probe: intel8) == nil)
        #expect(LLMVulkanHealth.vulkanMemoryRefusal(path: smallUrl.path, context: nil, probe: intel8) == nil)

        let inkUrl = FileManager.default.temporaryDirectory.appendingPathComponent("inkling-sparse-\(UUID().uuidString).antk")
        FileManager.default.createFile(atPath: inkUrl.path, contents: nil)
        defer { try? FileManager.default.removeItem(at: inkUrl) }
        let inkFh = try FileHandle(forWritingTo: inkUrl)
        try inkFh.truncate(atOffset: LLMDescriptor.inkling2MiniSilver.approximateBytes)
        try inkFh.close()
        let radv16 = LLMVulkanHealth.DeviceProbe(
            deviceName: "AMD Radeon 780M Graphics (RADV PHOENIX)",
            sharesSystemMemory: true,
            budgetBytes: 10 * Self.gib,
            systemMemoryBytes: 15 * Self.gib,
            osAllowsSharedSpill: true
        )
        #expect(LLMVulkanHealth.vulkanMemoryRefusal(path: inkUrl.path, context: nil, probe: radv16)?
            .contains("of system memory, which this Vulkan GPU shares") == true)
        #expect(LLMVulkanHealth.autoCPUReason(path: inkUrl.path, context: nil, probe: radv16)?
            .contains("of system memory, which this Vulkan GPU shares") == true)

        let intel16 = LLMVulkanHealth.DeviceProbe(
            deviceName: "Intel(R) Arc(TM) Graphics (MTL)",
            sharesSystemMemory: true,
            budgetBytes: 8 * Self.gib,
            systemMemoryBytes: 15 * Self.gib,
            osAllowsSharedSpill: true
        )
        #expect(LLMVulkanHealth.vulkanMemoryRefusal(path: inkUrl.path, context: nil, probe: intel16) == nil)
        #expect(LLMVulkanHealth.autoCPUReason(path: inkUrl.path, context: nil, probe: intel16) ==
                "the model file is larger than half the system memory, which this Vulkan GPU shares")
    }

    #if os(Linux) && !os(WASI)
    /// End-to-end `LLM.load(path:)` and `llm.session(backend:)` under a task-local synthetic Vulkan probe: `.auto`
    /// never throws on an 8GB integrated device with a 2.5GB file or on a 16GB RADV device with an 11.37GB spill-capable
    /// file, while explicit `.vulkan` and `.gpu` throw `LLMError.incompatibleHardware` on the 16GB RADV shortfall.
    @Test func loadAndSessionHonorSharedGPUScopeAndAutoFallback() throws {
        let physical = ProcessInfo.processInfo.physicalMemory
        if physical >= 4 * Self.gib {
            let densePath = try LLMModuleTests.makeTinyDense(tied: true)
            defer { try? FileManager.default.removeItem(atPath: densePath) }
            let fh = try FileHandle(forUpdating: URL(fileURLWithPath: densePath))
            try fh.truncate(atOffset: 2_500_000_000)
            try fh.close()

            let intel8 = LLMVulkanHealth.DeviceProbe(
                deviceName: "Intel(R) UHD Graphics",
                sharesSystemMemory: true,
                budgetBytes: 4 * Self.gib,
                systemMemoryBytes: 7_945_689_497,
                osAllowsSharedSpill: false
            )
            try LLMVulkanHealth.$probeForTesting.withValue(.some(intel8)) {
                let loaded = try LLM.load(path: densePath, context: 32, threads: 2, backend: .auto)
                if LLMVulkanContext.isAvailable && !LLM.isCUDAAvailable && LLMVulkanHealth.refusedReason == nil {
                    #expect(loaded.info.backend == .vulkan)
                }
            }
        }

        #if ANTKERNELS_HAS_DIFFUSION_GEMMA
        if physical >= 13 * Self.gib {
            let dgPath = try LLMModuleTests.makeTinyDiffusionGemma()
            defer { try? FileManager.default.removeItem(atPath: dgPath) }
            let fh = try FileHandle(forUpdating: URL(fileURLWithPath: dgPath))
            try fh.truncate(atOffset: LLMDescriptor.diffusionGemma26BSilver.approximateBytes)
            try fh.close()

            let radv16 = LLMVulkanHealth.DeviceProbe(
                deviceName: "AMD Radeon 780M Graphics (RADV PHOENIX)",
                sharesSystemMemory: true,
                budgetBytes: 10 * Self.gib,
                systemMemoryBytes: 15 * Self.gib,
                osAllowsSharedSpill: true
            )
            try LLMVulkanHealth.$probeForTesting.withValue(.some(radv16)) {
                let autoLoaded = try LLM.load(path: dgPath, context: 32, threads: 2, backend: .auto)
                if !LLM.isCUDAAvailable {
                    #expect(autoLoaded.info.backend == .cpu)
                }
                if LLMVulkanContext.isAvailable && !LLM.isCUDAAvailable {
                    for pref in [LLMBackendPreference.vulkan, .gpu] {
                        #expect {
                            _ = try LLM.load(path: dgPath, context: 32, threads: 2, backend: pref)
                        } throws: { err in
                            if case LLMError.incompatibleHardware = err { return true }
                            return false
                        }
                        #expect {
                            _ = try autoLoaded.session(context: 32, backend: pref)
                        } throws: { err in
                            if case LLMError.incompatibleHardware = err { return true }
                            return false
                        }
                    }
                }
            }
        }
        #endif
    }
    #endif
    #endif
}
#endif
