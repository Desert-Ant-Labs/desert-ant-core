#if canImport(AntKernels)
import AntKernels
#endif
#if canImport(AntKernelsLLM)
import AntKernelsLLM
#endif
#if os(Android)
// Not Foundation on Android: it links ICU into the library. The tokenizer and chat templates use the host's regex
// and JSON there instead.
import FoundationEssentials
import Regex
#else
import Foundation
#endif

/// Whether `.auto` still trusts this process's Vulkan GPU. A GPU that opens but stops answering on a session's first
/// call (device lost, or a submission past its deadline) is left for the rest of the process: `.auto` opens later
/// sessions on the CPU, and a compatibility check stops reporting that it fits on Vulkan. An explicit `.vulkan` still
/// opens it and throws when it fails.
enum LLMVulkanHealth {
    struct DeviceProbe: Sendable, Equatable {
        let deviceName: String
        let sharesSystemMemory: Bool
        let budgetBytes: UInt64?
        let systemMemoryBytes: UInt64
        var osAllowsSharedSpill: Bool = LLMDeviceCapabilities.hostOSAllowsSharedVulkanSpill
    }

    // NSLock rather than Mutex, which needs macOS 15 and iOS 18.
    private static let lock = LLMLock()
    nonisolated(unsafe) private static var refusal: String?
    nonisolated(unsafe) private static var cachedProbe: DeviceProbe?

    /// Task-scoped Vulkan device probe override for unit tests; never visible to sibling test suites.
    @TaskLocal static var probeForTesting: DeviceProbe??

    /// Whether `.auto` may pick a Vulkan GPU on this platform at all. Not on Android: no phone GPU's Vulkan LLM path
    /// has been validated, so `.auto` runs the CPU kernels there and `.vulkan` opts in.
    static var autoConsidersVulkan: Bool {
        #if os(Android)
        false
        #else
        true
        #endif
    }

    /// Why `.auto` stopped using the Vulkan GPU, or nil while it still does.
    static var refusedReason: String? { lock.withLock { refusal } }

    /// Records that `.auto` stops using the Vulkan GPU. True the first time, so the caller logs it once.
    @discardableResult
    static func refuse(_ reason: String) -> Bool {
        lock.withLock {
            guard refusal == nil else { return false }
            refusal = reason
            return true
        }
    }

    /// Clears the refusal and cached device probe, for tests.
    static func reset() {
        lock.withLock {
            refusal = nil
            cachedProbe = nil
        }
    }

    /// Whether `.auto` picks the CPU over a Vulkan GPU that shares system memory (an integrated or UMA GPU) for a model
    /// file of `fileBytes`: when the file is larger than half the reported system memory. Such a GPU opens a model that
    /// size slowly and then runs out of memory on its first call, where the CPU runs it.
    static func autoPrefersCPU(fileBytes: UInt64, systemMemoryBytes: UInt64, sharesSystemMemory: Bool) -> Bool {
        sharesSystemMemory && systemMemoryBytes > 0 && fileBytes > systemMemoryBytes / 2
    }

    #if canImport(CAntGPU)
    /// Whether the Vulkan device named `deviceName` shares system memory: every listed device of that name is
    /// integrated, not discrete. False when the listing fails or has no such device.
    static func sharesSystemMemory(deviceName: String) -> Bool {
        guard !deviceName.isEmpty, case .success(let devices) = GPUDevice.list() else { return false }
        let named = devices.filter { $0.name == deviceName }
        return !named.isEmpty && named.allSatisfy { !$0.discrete }
    }

    /// Why no Vulkan GPU opens on this device, in the kernels' words: the kernels passed over every device (a GPU they
    /// haven't validated or that is too slow for LLMs, a CPU implementation of Vulkan, a missing feature, no device at
    /// all), or the GPU they picked failed to open.
    enum VulkanOpenFailure: Equatable {
        case skipped(String)
        case failed(String)
    }

    /// nil when a Vulkan GPU opens.
    static func vulkanOpenFailure() -> VulkanOpenFailure? {
        do {
            _ = try LLMVulkanContext()
            return nil
        } catch LLMVulkanError.unsupported(let m) {
            return .skipped(m)
        } catch LLMVulkanError.gpu(let m) {
            return .failed(m)
        } catch {
            return .failed("\(error)")
        }
    }

    /// The refusal an explicit `.vulkan` reports when no Vulkan GPU opens, or nil when one does.
    static func vulkanRequestRefusal(available: String) -> String? {
        vulkanOpenFailure().map { vulkanRequestRefusal($0, available: available) }
    }

    /// A GPU the kernels haven't validated for LLMs gets its own sentence. Core has no way to pick a device by index,
    /// so the kernels' hint to do that is left out.
    static func vulkanRequestRefusal(_ failure: VulkanOpenFailure, available: String) -> String {
        switch failure {
        case .skipped(let message):
            if let unvalidated = unvalidatedGPU(fromOpenError: message) { return unvalidated }
            let reason = kernelsReason(message)
            return "Vulkan backend requested, but no Vulkan GPU opened on this device ("
                + (reason.isEmpty ? "" : "\(reason); ") + "available: \(available))"
        case .failed(let message):
            let reason = kernelsReason(message)
            return "Vulkan backend requested, but opening the Vulkan GPU failed"
                + (reason.isEmpty ? "" : ": \(reason)") + " (available: \(available))"
        }
    }

    /// Why Vulkan isn't among the GPUs `.gpu` tried, for its refusal.
    static func vulkanSkipNote(_ failure: VulkanOpenFailure) -> String {
        switch failure {
        case .skipped(let message):
            let reason = kernelsReason(message)
            return reason.isEmpty ? "Vulkan: no GPU opened" : "Vulkan: \(reason)"
        case .failed(let message):
            let reason = kernelsReason(message)
            return "Vulkan: opening the GPU failed" + (reason.isEmpty ? "" : ": \(reason)")
        }
    }

    private static func kernelsReason(_ message: String) -> String {
        message.replacingOccurrences(of: "; choose it by index to run anyway", with: "").trimmingCharacters(in: .whitespaces)
    }

    /// The kernels name a GPU they pass over as "<name>: not yet validated for LLMs; choose it by index to run anyway".
    static func unvalidatedGPU(fromOpenError message: String) -> String? {
        guard let range = message.range(of: ": not yet validated for LLMs") else { return nil }
        let name = message[..<range.lowerBound].trimmingCharacters(in: .whitespaces)
        return name.isEmpty
            ? "This device's GPU isn't validated for LLMs yet; use the CPU"
            : "This device's GPU (\(name)) isn't validated for LLMs yet; use the CPU"
    }

    /// Probes and caches a live default Vulkan GPU once per process so `LLM.load(path:)` and `.auto` session opens
    /// don't recreate Vulkan instances on every check. Runs Vulkan loader calls outside `lock` and leaves `nil`
    /// uncached so `LLMDeviceCapabilities.current().hasVulkan` agrees with `LLMVulkanContext.isAvailable`.
    static func deviceProbe() -> DeviceProbe? {
        if let override = probeForTesting { return override }
        if let cached = lock.withLock({ cachedProbe }) { return cached }
        guard let vk = try? LLMVulkanContext() else { return nil }
        let shared = sharesSystemMemory(deviceName: vk.deviceName)
        let budget = LLMVulkanMemory.budgetBytes(deviceName: vk.deviceName)
        let probed = DeviceProbe(
            deviceName: vk.deviceName,
            sharesSystemMemory: shared,
            budgetBytes: budget,
            systemMemoryBytes: ProcessInfo.processInfo.physicalMemory,
            osAllowsSharedSpill: LLMVulkanMemory.osAllowsSummedIntegratedHeaps
        )
        return lock.withLock {
            if let existing = cachedProbe { return existing }
            cachedProbe = probed
            return probed
        }
    }

    /// The published model the file at `path` is, by its size, when its Vulkan engine can keep experts in host
    /// memory, and this machine's capabilities as `sharedGPUFit` reads them: nil unless the Vulkan GPU is a measured
    /// shared-memory Linux RADV device and its memory can be read.
    static func sharedGPUModel(path: String, probe: DeviceProbe? = deviceProbe(), osAllows: Bool? = nil)
        -> (LLMDescriptor, LLMDeviceCapabilities, UInt64)? {
        guard let probe, probe.sharesSystemMemory,
              LLMVulkanMemory.countsEveryHeap(integrated: true, deviceName: probe.deviceName,
                                              osAllows: osAllows ?? probe.osAllowsSharedSpill),
              let budget = probe.budgetBytes,
              let bytes = LLM.fileBytes(atPath: path),
              let model = (LLMDescriptor.standard + LLMDescriptor.silver).first(where: {
                  $0.vulkanSpillsToHost && $0.vulkanSharedFootprint != nil && $0.approximateBytes == bytes
              }) else { return nil }
        let caps = LLMDeviceCapabilities(totalMemoryBytes: probe.systemMemoryBytes, hasVulkan: true,
                                         vulkanSharesSystemMemory: true, gpuMemoryBytes: budget,
                                         gpuDeviceName: probe.deviceName, isConstrainedMobileOS: false)
        return (model, caps, bytes)
    }

    private static func sharedGPURefusal(model: LLMDescriptor, caps: LLMDeviceCapabilities, bytes: UInt64,
                                         context: Int?) -> String? {
        let c = context ?? LLMDescriptor.minimumGPUContext
        return model.sharedGPUFit(on: caps, context: c, fileBytes: bytes)?.refusal
    }

    /// Why `.auto` runs the model file at `path` on the CPU rather than this machine's Vulkan GPU at a context of
    /// `context` tokens (the smallest a load with none set falls to, when nil), or nil when the GPU runs it. A published
    /// model whose experts can stay in host memory on a measured Linux RADV shared GPU is weighed by `sharedGPUFit`; any
    /// other file on a GPU that shares system memory runs on the CPU when it is larger than half of it.
    static func autoCPUReason(path: String, context: Int?, probe: DeviceProbe? = deviceProbe(),
                              osAllows: Bool? = nil) -> String? {
        if let (model, caps, bytes) = sharedGPUModel(path: path, probe: probe, osAllows: osAllows) {
            return sharedGPURefusal(model: model, caps: caps, bytes: bytes, context: context)
        }
        guard let probe, let bytes = LLM.fileBytes(atPath: path),
              autoPrefersCPU(fileBytes: bytes, systemMemoryBytes: probe.systemMemoryBytes,
                             sharesSystemMemory: probe.sharesSystemMemory) else { return nil }
        return "the model file is larger than half the system memory, which this Vulkan GPU shares"
    }

    /// Why an explicit Vulkan open (or `.gpu` resolving to Vulkan) refuses the file at `path` at `context` tokens
    /// before opening the engine, when the Vulkan GPU is a measured Linux RADV shared-memory device and `sharedGPUFit`
    /// refuses it (including `LLMDescriptor.sharedSystemHeadroom`). Nil on discrete GPUs, unmeasured drivers,
    /// non-spill models, or when the file fits.
    static func vulkanMemoryRefusal(path: String, context: Int?, probe: DeviceProbe? = deviceProbe(),
                                    osAllows: Bool? = nil) -> String? {
        guard let (model, caps, bytes) = sharedGPUModel(path: path, probe: probe, osAllows: osAllows) else { return nil }
        return sharedGPURefusal(model: model, caps: caps, bytes: bytes, context: context)
    }

    /// The context a load with none set runs the file at `path` at on this machine's Vulkan GPU, and the note that says
    /// why it is smaller than `defaultContext`, when that GPU shares system memory and the published model's experts
    /// can stay in host memory: `LLMDescriptor.loadContextAndNote`'s pick. Nil when the default runs, or the rule
    /// doesn't apply.
    static func sharedGPUContext(path: String, defaultContext: Int, probe: DeviceProbe? = deviceProbe(),
                                 osAllows: Bool? = nil)
        -> (Int, String)? {
        guard let (model, caps, _) = sharedGPUModel(path: path, probe: probe, osAllows: osAllows),
              case (let fitted?, let note?) = model.loadContextAndNote(on: caps, backend: .vulkan),
              fitted < defaultContext else { return nil }
        return (fitted, note)
    }
    #endif

    /// The Vulkan status codes that mean the GPU stopped answering, from antgpu.h: AG_DEVICE_LOST, and AG_DROPPED,
    /// which reads as lost.
    static let deviceLostCodes: Set<Int> = [-6, -12]

    /// The failure text when `error` is a Vulkan runner's call that failed because the GPU stopped answering, or nil
    /// for any other error. The runners report a call's status as "... Vulkan <step> failed (<status>)".
    static func deviceFailure(in error: Error) -> String? {
        let text = "\(error)"
        guard text.contains("Vulkan") else { return nil }
        let lower = text.lowercased()
        if lower.contains("timed out") || lower.contains("timeout") || lower.contains("device lost") { return text }
        let status = #"failed \((?:[A-Za-z_]+\(rawValue: )?-?\d+"#
        #if os(Android)
        guard let range = (try? Pattern(status))?.firstMatch(in: text)?.range else { return nil }
        #else
        guard let range = text.range(of: status, options: .regularExpression) else { return nil }
        #endif
        let digits = text[range].drop { $0 != "-" && !$0.isNumber }
        guard let code = Int(digits) else { return nil }
        return deviceLostCodes.contains(code) ? text : nil
    }
}
