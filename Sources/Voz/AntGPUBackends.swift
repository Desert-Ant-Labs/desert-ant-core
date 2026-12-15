#if canImport(AntKernels) && canImport(CAntGPU) && (os(Linux) || os(Android) || os(Windows)) && (arch(arm64) || arch(x86_64))
import DesertAnt

/// The GPU backends Voz's selection lists devices from, in order: a device the first backend lists comes before
/// another backend's. Each backend added here goes behind its own canImport guard.
enum AntGPUBackends {
    /// CUDA first: an NVIDIA card CUDA lists comes before Vulkan's listing of the same card.
    #if canImport(CAntCUDAShim)
    static let all: [any AntGPUBackend.Type] = [CUDARuntime.self, VulkanRuntime.self]
    #else
    static let all: [any AntGPUBackend.Type] = [VulkanRuntime.self]
    #endif

    static func named(_ id: String) -> (any AntGPUBackend.Type)? { all.first { $0.id == id } }
}
#endif
