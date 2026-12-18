#if canImport(AntKernels)
import AntKernels
#if canImport(AntKernelsLLM)
import AntKernelsLLM
#endif
import Foundation
@testable import LLM
import Testing

/// A Vulkan GPU that opens and then stops answering: the failure reads as a device error, never as invalid input;
/// `.auto` hands a session whose first call failed to the CPU and leaves the GPU for the rest of the process; an
/// explicit `.vulkan` still throws. Serialized: the refusal and the fault injection are process-wide.
@Suite(.serialized) struct LLMVulkanFallbackTests {
    struct Failure: Error, CustomStringConvertible { let description: String }

    /// Sets or, with nil, removes an environment variable. Windows has no setenv; its _putenv_s removes a variable set
    /// to "", which the kernels read as unset either way.
    static func setEnv(_ name: String, _ value: String?) {
        #if os(Windows)
        _ = _putenv_s(name, value ?? "")
        #else
        if let value { setenv(name, value, 1) } else { unsetenv(name) }
        #endif
    }

    @Test func aLostDeviceOrATimeoutReadsAsADeviceFailure() {
        func failure(_ text: String) -> String? { LLMVulkanHealth.deviceFailure(in: Failure(description: text)) }
        #expect(failure("Qwen3.5 Vulkan prefill failed (-6)") != nil)
        #expect(failure("Dense Vulkan EAGLE-3 step failed (-12)") != nil)
        #expect(failure("Gemma4 Vulkan prefill failed (ag_status(rawValue: -6))") != nil)
        #expect(failure("Hybrid Vulkan decode timed out after 10s") != nil)
        // Other Vulkan failures, and failures elsewhere, keep their own meaning.
        #expect(failure("Qwen3.5 Vulkan prefill failed (-7)") == nil)
        #expect(failure("Qwen3.5 Vulkan prefill failed (-4)") == nil)
        #expect(failure("CUDA step failed (-6)") == nil)
        #expect(failure("12 prompt tokens + 30 decode exceeds context 32") == nil)
    }

    @Test func autoStopsSayingAModelFitsOnAVulkanGPUItGaveUpOn() {
        let gib: UInt64 = 1 << 30
        let vulkan = LLMDeviceCapabilities(totalMemoryBytes: 16 * gib, availableMemoryBytes: 12 * gib,
                                           freeDiskBytes: 100 * gib, hasVulkan: true, isConstrainedMobileOS: false)
        let skipped = LLMDeviceCapabilities(totalMemoryBytes: 16 * gib, availableMemoryBytes: 12 * gib,
                                            freeDiskBytes: 100 * gib, hasVulkan: true, autoSkipsVulkan: true,
                                            isConstrainedMobileOS: false)
        let model = LLMDescriptor.qwen35_4B
        #expect(model.checkCompatibility(on: vulkan, alreadyDownloaded: true).backend == .vulkan)
        #expect(model.checkCompatibility(on: skipped, alreadyDownloaded: true).backend == .cpu)
        #expect(model.checkCompatibility(on: skipped, preferredBackend: .vulkan, alreadyDownloaded: true).backend == .vulkan)
    }

    /// A 16GB machine with an integrated GPU that reports 13.9GiB: Inkling 2 Mini Silver (10.67GB) opened on its Vulkan
    /// GPU in 36s and then ran out of memory on the first prefill, where the CPU ran it. Gemma 4 E4B Standard (5.75GB)
    /// runs on that GPU.
    static let integrated13_9GiB: UInt64 = 14_587_304 * 1024
    /// Inkling 2 Mini Silver and Gemma 4 E4B Standard, as the catalog describes them.
    static let inklingSilver = LLMDescriptor(
        id: "inkling-2-mini-silver", family: .inkling, upstreamLicense: "Apache-2.0", approximateBytes: 10_674_192_384,
        estimatedMemoryBytes: 11_500_000_000, minimumMemoryBytes: 16 << 30)
    static let e4bStandard = LLMDescriptor(
        id: "gemma4-e4b-nl4", family: .gemma4, upstreamLicense: "Apache-2.0", approximateBytes: 5_754_568_736,
        estimatedMemoryBytes: 3_200_000_000, minimumMemoryBytes: 7_784_628_224)

    @Test func autoRunsAFileLargerThanHalfTheMemoryOnTheCPUWhenTheGPUSharesIt() {
        let inkling = Self.inklingSilver.approximateBytes
        let e4b = Self.e4bStandard.approximateBytes
        let memory = Self.integrated13_9GiB
        #expect(LLMVulkanHealth.autoPrefersCPU(fileBytes: inkling, systemMemoryBytes: memory, sharesSystemMemory: true))
        #expect(!LLMVulkanHealth.autoPrefersCPU(fileBytes: e4b, systemMemoryBytes: memory, sharesSystemMemory: true))
        // A discrete GPU has memory of its own: the rule leaves it alone.
        #expect(!LLMVulkanHealth.autoPrefersCPU(fileBytes: inkling, systemMemoryBytes: memory, sharesSystemMemory: false))
    }

    @Test func theCheckReportsTheCPUForAFileTooLargeForAnIntegratedGPU() {
        let gib: UInt64 = 1 << 30
        func machine(_ memory: UInt64, shared: Bool, vram: UInt64? = nil) -> LLMDeviceCapabilities {
            LLMDeviceCapabilities(totalMemoryBytes: memory, availableMemoryBytes: memory * 3 / 4, freeDiskBytes: 100 * gib,
                                  hasVulkan: true, vulkanSharesSystemMemory: shared, gpuMemoryBytes: vram,
                                  isConstrainedMobileOS: false)
        }
        let integrated = machine(Self.integrated13_9GiB, shared: true)
        #expect(Self.e4bStandard.checkCompatibility(on: integrated, alreadyDownloaded: true).backend == .vulkan)
        // Inkling 2 Mini Silver's 16GiB minimum refuses this machine before any backend is chosen.
        #expect(!Self.inklingSilver.checkCompatibility(on: integrated, alreadyDownloaded: true).isSupported)
        let integrated16 = machine(16 * gib, shared: true)
        #expect(Self.inklingSilver.checkCompatibility(on: integrated16, alreadyDownloaded: true).backend == .cpu)
        #expect(Self.inklingSilver.checkCompatibility(on: integrated16, preferredBackend: .vulkan,
                                                                     alreadyDownloaded: true).backend == .vulkan)
        let discrete = machine(16 * gib, shared: false, vram: 24 * gib)
        #expect(Self.inklingSilver.checkCompatibility(on: discrete, alreadyDownloaded: true).backend == .vulkan)
    }

    #if canImport(CAntGPU)
    @Test func aGPUTheKernelsHaventValidatedIsNamedInTheError() {
        #expect(LLMVulkanHealth.unvalidatedGPU(fromOpenError: "Adreno (TM) 810: not yet validated for LLMs; choose it by index to run anyway")
                == "This device's GPU (Adreno (TM) 810) isn't validated for LLMs yet; use the CPU")
        #expect(LLMVulkanHealth.unvalidatedGPU(fromOpenError: "no usable Vulkan GPU (2 devices listed)") == nil)
    }

    /// An explicit `.vulkan` that finds no GPU says why, in the kernels' words, instead of only that none is available:
    /// that the kernels passed over every device, or that the one they picked failed to open. `.gpu` names the reason too.
    @Test func anExplicitVulkanRequestCarriesTheKernelsReason() {
        let v3d = LLMVulkanHealth.VulkanOpenFailure.skipped("V3D 7.1: Broadcom V3D is too slow for LLMs; choose it by index to run anyway")
        #expect(LLMVulkanHealth.vulkanRequestRefusal(v3d, available: "cpu")
                == "Vulkan backend requested, but no Vulkan GPU opened on this device (V3D 7.1: Broadcom V3D is too slow for LLMs; available: cpu)")
        #expect(LLMVulkanHealth.vulkanSkipNote(v3d) == "Vulkan: V3D 7.1: Broadcom V3D is too slow for LLMs")
        #expect(LLMVulkanHealth.vulkanRequestRefusal(
            .skipped("llvmpipe (LLVM 20.1.2, 256 bits): a CPU implementation of Vulkan; choose it by index to run anyway"), available: "cpu")
                == "Vulkan backend requested, but no Vulkan GPU opened on this device (llvmpipe (LLVM 20.1.2, 256 bits): a CPU implementation of Vulkan; available: cpu)")
        #expect(LLMVulkanHealth.vulkanRequestRefusal(.skipped("Mali-G715: not yet validated for LLMs; choose it by index to run anyway"),
                                                     available: "cpu")
                == "This device's GPU (Mali-G715) isn't validated for LLMs yet; use the CPU")
        #expect(LLMVulkanHealth.vulkanRequestRefusal(.skipped(""), available: "cpu")
                == "Vulkan backend requested, but no Vulkan GPU opened on this device (available: cpu)")
        #expect(LLMVulkanHealth.vulkanRequestRefusal(.failed("vkCreateDevice failed (-3)"), available: "cpu")
                == "Vulkan backend requested, but opening the Vulkan GPU failed: vkCreateDevice failed (-3) (available: cpu)")
        #expect(LLMVulkanHealth.vulkanSkipNote(.failed("vkCreateDevice failed (-3)")) == "Vulkan: opening the GPU failed: vkCreateDevice failed (-3)")
    }

    /// On a machine with a Vulkan GPU. AG_FENCE_TIMEOUT=1, the kernels' test switch, reads every finished submission
    /// as one that didn't finish in 10s, the way a Raspberry Pi 5's V3D fails. The switch is process-wide, so the test
    /// runs only on request, alone: `ANT_TEST_VULKAN_FAULTS=1 swift test --filter autoRetriesAFirstCall`.
    @Test(.enabled(if: ProcessInfo.processInfo.environment["ANT_TEST_VULKAN_FAULTS"] == "1",
                   "sets a process-wide Vulkan fault switch; run it alone"))
    func autoRetriesAFirstCallOnTheCPUWhenTheGPUStopsResponding() throws {
        let path = try LLMModuleTests.makeTinyQwen35()
        defer { try? FileManager.default.removeItem(atPath: path) }
        LLMVulkanHealth.reset()
        defer { LLMVulkanHealth.reset(); Self.setEnv("AG_FENCE_TIMEOUT", nil) }
        let llm = try LLM.load(path: path, context: 32, threads: 2, checkHardware: false)
        let options = LLMOptions(maxTokens: 4)
        let reference = try llm.session(backend: .cpu).generate(prompt: [1, 2], options: options).tokens

        let session = try llm.session(backend: .auto)
        guard session.backend == .vulkan else { return }  // no Vulkan GPU here, or .auto chose another
        // The Vulkan model is freed before the CPU one opens.
        weak var vulkanModel = session.engineObjectForTesting
        #expect(vulkanModel != nil)
        var vulkanModelAliveAtCPUOpen: Bool?
        session.cpuFallbackWillOpenForTesting = { vulkanModelAliveAtCPUOpen = vulkanModel != nil }
        Self.setEnv("AG_FENCE_TIMEOUT", "1")
        var seen: [Int] = []
        let gen = try session.generate(prompt: [1, 2], options: options, onToken: { seen.append($0); return true })
        Self.setEnv("AG_FENCE_TIMEOUT", nil)
        #expect(vulkanModelAliveAtCPUOpen == false)
        #expect(gen.tokens == reference)
        #expect(seen == reference)
        #expect(session.backend == .cpu)
        #expect(session.backendFallbackReason?.contains("stopped responding") == true)
        #expect(LLMVulkanHealth.refusedReason != nil)

        // Later .auto sessions in this process open on the CPU; an explicit .vulkan still opens the GPU and throws
        // a device error when it stops answering.
        #expect(try llm.session(backend: .auto).backend == .cpu)
        #expect(try LLM.load(path: path, context: 32, threads: 2, checkHardware: false).info.backend == .cpu)
        let explicit = try llm.session(backend: .vulkan)
        #expect(explicit.backend == .vulkan)
        Self.setEnv("AG_FENCE_TIMEOUT", "1")
        #expect {
            _ = try explicit.generate(prompt: [1, 2], options: options)
        } throws: { error in
            guard case LLMError.unsupportedBackend(let reason) = error else { return false }
            return reason.contains("stopped responding")
        }
    }
    #endif
}
#endif
