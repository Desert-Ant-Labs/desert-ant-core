#if canImport(AntKernels)
import AntKernels
#endif
#if canImport(AntKernelsLLM)
import AntKernelsLLM
#endif
import Foundation

/// Whether `.auto` still trusts this process's Vulkan GPU. A GPU that opens but stops answering on a session's first
/// call (device lost, or a submission past its deadline) is left for the rest of the process: `.auto` opens later
/// sessions on the CPU, and a compatibility check stops reporting that it fits on Vulkan. An explicit `.vulkan` still
/// opens it and throws when it fails.
enum LLMVulkanHealth {
    // NSLock rather than Mutex, which needs macOS 15 and iOS 18.
    private static let lock = NSLock()
    nonisolated(unsafe) private static var refusal: String?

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

    /// Clears the refusal, for tests.
    static func reset() { lock.withLock { refusal = nil } }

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

    /// What to tell the caller when the kernels pass over this device's only GPU because it isn't validated for LLMs
    /// yet, or nil when that isn't why no Vulkan GPU opens.
    static func unvalidatedGPU() -> String? {
        do {
            _ = try LLMVulkanContext()
            return nil
        } catch LLMVulkanError.unsupported(let message) {
            return unvalidatedGPU(fromOpenError: message)
        } catch {
            return nil
        }
    }

    /// The kernels name a GPU they pass over as "<name>: not yet validated for LLMs; choose it by index to run anyway".
    static func unvalidatedGPU(fromOpenError message: String) -> String? {
        guard let range = message.range(of: ": not yet validated for LLMs") else { return nil }
        let name = message[..<range.lowerBound].trimmingCharacters(in: .whitespaces)
        return name.isEmpty
            ? "This device's GPU isn't validated for LLMs yet; use the CPU"
            : "This device's GPU (\(name)) isn't validated for LLMs yet; use the CPU"
    }

    /// Whether `.auto` picks the CPU for the model file at `path` on this machine's Vulkan GPU.
    static func autoPrefersCPU(path: String) -> Bool {
        guard let bytes = LLM.fileBytes(atPath: path), let vk = try? LLMVulkanContext() else { return false }
        return autoPrefersCPU(fileBytes: bytes, systemMemoryBytes: ProcessInfo.processInfo.physicalMemory,
                              sharesSystemMemory: sharesSystemMemory(deviceName: vk.deviceName))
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
        guard let range = text.range(of: #"failed \((?:[A-Za-z_]+\(rawValue: )?-?\d+"#, options: .regularExpression)
        else { return nil }
        let digits = text[range].drop { $0 != "-" && !$0.isNumber }
        guard let code = Int(digits) else { return nil }
        return deviceLostCodes.contains(code) ? text : nil
    }
}
