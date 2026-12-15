#if canImport(AntKernels) && canImport(CAntGPU) && (os(Linux) || os(Android) || os(Windows)) && (arch(arm64) || arch(x86_64))
import AntKernels
import DesertAnt
#if os(Android) || os(WASI)
import FoundationEssentials
#else
import Foundation
#endif

/// The Ant Kernels' Vulkan encoder as a selection backend.
extension ConformerGPU: AntGPUEncoding {
    public var exact: Bool { !fast }

    public func encodeBatch(features: UnsafePointer<Float>, melFrames: Int, n: [Int], keys: [Int], out: UnsafeMutablePointer<Float>,
                            started: ((Int) -> Void)?) throws {
        try encodeBatch(features: features, melFrames: melFrames, n: n, keys: keys, out: out, checks: false, started: started)
    }

    /// The device's resources go with the last reference.
    public func close() {}
}

enum VulkanRuntime: AntGPUBackend {
    static let id = "vulkan"

    /// Vulkan devices the exact kernels run on: no CPU implementation of Vulkan (slower than the CPU kernels it would
    /// replace, and some crash under load), none missing a feature the kernels need.
    static func devices() -> Result<[AntGPUDeviceInfo], Error> {
        switch GPUDevice.list() {
        case .failure(let e): return .failure(e)
        case .success(let list): return .success(list.filter { !$0.cpu && $0.unsupported == nil }.map(info))
        }
    }

    /// `d` as selection matches it, with its UUID: CUDA reports the same one for the same GPU. A driver without one gives
    /// zeros, so the cache keys on vendor, device and driver too.
    static func info(_ d: GPUDevice) -> RuntimeDevice {
        RuntimeDevice(backend: id, vendor: d.vendor, device: d.device, name: d.name, driverName: d.driverName,
                      driverVersion: d.driverVersion, driverBuild: d.driverInfo, uuid: d.uuid)
    }

    static func open(device: AntGPUDeviceInfo, entry: RuntimePolicy.Entry, files: AntModelFiles) throws -> AntGPUOpened {
        guard let d = try GPUDevice.list().get().first(where: { info($0) == device }) else {
            throw VozError.invalidModel("the GPU \(device.name) is no longer listed")
        }
        let l = entry.layout
        let encoder = try ConformerEncoder(path: files.url(entry.backend.options["weights"] ?? VozModel.encoderCPU).path)
        let g = try ConformerGPU(encoder: encoder, device: d, maxWindows: max(1, l.batch ?? 8), product: l.product,
                                 streams: max(1, l.streams ?? 1), fuseSilu: l.fuse, spin: l.spin,
                                 fast: AntGPUFast.on(policy: entry.backend.options["numerics"]))
        return AntGPUOpened(encoding: g)
    }
}
#endif
