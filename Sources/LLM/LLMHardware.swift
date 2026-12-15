#if canImport(AntKernels)
import AntKernels
#if canImport(AntKernelsLLM)
import AntKernelsLLM
#endif
import Foundation
#if canImport(Metal)
import Metal
#endif
#if canImport(Darwin)
import Darwin
#elseif canImport(Glibc)
import Glibc
#elseif canImport(WinSDK)
import WinSDK
#endif

public enum LLMBackend: String, Sendable, Equatable, Hashable, CustomStringConvertible {
    case metal
    case cuda
    case vulkan
    case cpu

    public var displayName: String {
        switch self {
        case .metal: "Metal"
        case .cuda: "CUDA"
        case .vulkan: "Vulkan"
        case .cpu: "CPU"
        }
    }

    public var description: String { rawValue }
}

public enum LLMBackendPreference: String, Sendable, Equatable, Hashable, CaseIterable, CustomStringConvertible {
    case auto
    case gpu
    case metal
    case cuda
    case vulkan
    case cpu

    public var displayName: String {
        switch self {
        case .auto: "Auto"
        case .gpu: "GPU"
        case .metal: "Metal"
        case .cuda: "CUDA"
        case .vulkan: "Vulkan"
        case .cpu: "CPU"
        }
    }

    public var description: String { rawValue }
}

public struct LLMDeviceCapabilities: Sendable, Equatable {
    public let totalMemoryBytes: UInt64
    public let availableMemoryBytes: UInt64?
    public let freeDiskBytes: UInt64?
    public let hasMetal: Bool
    public let hasCUDA: Bool
    public let hasVulkan: Bool
    public let gpuMemoryBytes: UInt64?
    public let gpuDeviceName: String?
    public let isConstrainedMobileOS: Bool

    public static var defaultIsConstrainedMobileOS: Bool {
        #if os(iOS) || os(tvOS) || os(visionOS)
        true
        #else
        false
        #endif
    }

    public init(
        totalMemoryBytes: UInt64,
        availableMemoryBytes: UInt64? = nil,
        freeDiskBytes: UInt64? = nil,
        hasMetal: Bool = false,
        hasCUDA: Bool = false,
        hasVulkan: Bool = false,
        gpuMemoryBytes: UInt64? = nil,
        gpuDeviceName: String? = nil,
        isConstrainedMobileOS: Bool = LLMDeviceCapabilities.defaultIsConstrainedMobileOS
    ) {
        self.totalMemoryBytes = totalMemoryBytes
        self.availableMemoryBytes = availableMemoryBytes
        self.freeDiskBytes = freeDiskBytes
        self.hasMetal = hasMetal
        self.hasCUDA = hasCUDA
        self.hasVulkan = hasVulkan
        self.gpuMemoryBytes = gpuMemoryBytes
        self.gpuDeviceName = gpuDeviceName
        self.isConstrainedMobileOS = isConstrainedMobileOS
    }

    internal var availableBackendNames: [String] {
        var names: [String] = []
        if hasMetal { names.append(LLMBackend.metal.displayName) }
        if hasCUDA { names.append(LLMBackend.cuda.displayName) }
        if hasVulkan { names.append(LLMBackend.vulkan.displayName) }
        names.append(LLMBackend.cpu.displayName)
        return names
    }

    public static func current(cacheRoot: String? = nil) -> LLMDeviceCapabilities {
        let total = ProcessInfo.processInfo.physicalMemory
        let avail = Self.queryAvailableMemory()
        let disk = Self.queryFreeDiskBytes(cacheRoot: cacheRoot)

        var gpuMemory: UInt64? = nil
        var gpuName: String? = nil

        #if canImport(Metal)
        let metalDevice = MTLCreateSystemDefaultDevice()
        let metal = metalDevice != nil && (try? LLMMetalContext()) != nil
        if let metalDevice {
            if !metalDevice.name.isEmpty {
                gpuName = metalDevice.name
            }
            let workingSet = metalDevice.recommendedMaxWorkingSetSize
            if workingSet > 0 {
                gpuMemory = workingSet
            }
        }
        #else
        let metal = false
        #endif

        #if canImport(CAntCUDAShim) && (os(Linux) || os(Windows))
        let cuda = LLM.isCUDAAvailable
        if cuda, let cudaInfo = LLM.probeCUDADeviceInfo() {
            if gpuMemory == nil, cudaInfo.memoryBytes > 0 {
                gpuMemory = cudaInfo.memoryBytes
            }
            if gpuName == nil, !cudaInfo.name.isEmpty {
                gpuName = cudaInfo.name
            }
        }
        #else
        let cuda = false
        #endif

        #if canImport(CAntGPU)
        let vulkan: Bool
        if let vk = try? LLMVulkanContext() {
            vulkan = true
            if gpuName == nil, !vk.deviceName.isEmpty {
                gpuName = vk.deviceName
            }
        } else {
            vulkan = false
        }
        #else
        let vulkan = false
        #endif

        return LLMDeviceCapabilities(
            totalMemoryBytes: total,
            availableMemoryBytes: avail,
            freeDiskBytes: disk,
            hasMetal: metal,
            hasCUDA: cuda,
            hasVulkan: vulkan,
            gpuMemoryBytes: gpuMemory,
            gpuDeviceName: gpuName,
            isConstrainedMobileOS: Self.defaultIsConstrainedMobileOS
        )
    }

    private static func queryAvailableMemory() -> UInt64? {
        #if os(iOS) || os(tvOS) || os(visionOS)
        let bytes = os_proc_available_memory()
        return bytes > 0 ? UInt64(bytes) : nil
        #elseif os(Linux)
        guard let text = try? String(contentsOfFile: "/proc/meminfo", encoding: .utf8) else { return nil }
        for line in text.split(separator: "\n") where line.hasPrefix("MemAvailable:") {
            let parts = line.split(whereSeparator: { $0 == " " || $0 == "\t" })
            if parts.count >= 2, let kb = UInt64(parts[1]) { return kb * 1024 }
        }
        return nil
        #elseif os(Windows)
        var st = MEMORYSTATUSEX()
        st.dwLength = DWORD(MemoryLayout<MEMORYSTATUSEX>.size)
        if GlobalMemoryStatusEx(&st) {
            return UInt64(st.ullAvailPhys)
        }
        return nil
        #else
        return nil
        #endif
    }

    private static func queryFreeDiskBytes(cacheRoot: String?) -> UInt64? {
        let dir: String
        if let cacheRoot {
            dir = cacheRoot
        } else {
            #if os(macOS) || os(iOS) || os(tvOS) || os(visionOS)
            dir = FileManager.default.urls(for: .cachesDirectory, in: .userDomainMask).first?.path ?? NSHomeDirectory()
            #else
            dir = NSHomeDirectory()
            #endif
        }
        var probe = URL(fileURLWithPath: dir)
        while !FileManager.default.fileExists(atPath: probe.path) && probe.path != "/" {
            let parent = probe.deletingLastPathComponent()
            if parent.path == probe.path { break }
            probe = parent
        }
        #if os(macOS) || os(iOS) || os(tvOS) || os(visionOS)
        if let vals = try? probe.resourceValues(forKeys: [.volumeAvailableCapacityForImportantUsageKey]),
           let cap = vals.volumeAvailableCapacityForImportantUsage, cap >= 0 {
            return UInt64(cap)
        }
        #endif
        if let attrs = try? FileManager.default.attributesOfFileSystem(forPath: probe.path),
           let free = attrs[.systemFreeSize] as? NSNumber {
            return free.uint64Value
        }
        return nil
    }
}

public enum LLMCompatibility: Sendable, Equatable {
    case supported(backend: LLMBackend)
    case unsupported(reason: String)

    public var isSupported: Bool {
        if case .supported = self { return true }
        return false
    }

    public var backend: LLMBackend? {
        if case .supported(let b) = self { return b }
        return nil
    }

    public var reason: String? {
        if case .unsupported(let r) = self { return r }
        return nil
    }
}

extension LLMDescriptor {
    public func checkCompatibility(
        on capabilities: LLMDeviceCapabilities = .current(),
        preferredBackend: LLMBackendPreference = .auto,
        alreadyDownloaded: Bool = false
    ) -> LLMCompatibility {
        let availList = capabilities.availableBackendNames.joined(separator: ", ")

        func discreteVRAMShortfall(for candidate: LLMBackend) -> UInt64? {
            guard candidate == .cuda || candidate == .vulkan,
                  let vram = capabilities.gpuMemoryBytes,
                  estimatedMemoryBytes > 0,
                  vram < estimatedMemoryBytes else {
                return nil
            }
            return vram
        }

        let backend: LLMBackend
        switch preferredBackend {
        case .metal:
            guard capabilities.hasMetal else {
                return .unsupported(reason: "\(displayName) requested Metal, which is not available on this device (available: \(availList))")
            }
            backend = .metal

        case .cuda:
            guard capabilities.hasCUDA else {
                return .unsupported(reason: "\(displayName) requested CUDA, which is not available on this device (available: \(availList))")
            }
            if let vram = discreteVRAMShortfall(for: .cuda) {
                return .unsupported(reason: "\(displayName) needs \(Self.formatMemory(estimatedMemoryBytes)) GPU memory for CUDA (device has \(Self.formatMemory(vram)))")
            }
            backend = .cuda

        case .vulkan:
            guard capabilities.hasVulkan else {
                return .unsupported(reason: "\(displayName) requested Vulkan, which is not available on this device (available: \(availList))")
            }
            if let vram = discreteVRAMShortfall(for: .vulkan) {
                return .unsupported(reason: "\(displayName) needs \(Self.formatMemory(estimatedMemoryBytes)) GPU memory for Vulkan (device has \(Self.formatMemory(vram)))")
            }
            backend = .vulkan

        case .cpu:
            backend = .cpu

        case .gpu:
            if capabilities.hasMetal {
                backend = .metal
            } else if capabilities.hasCUDA {
                if let vram = discreteVRAMShortfall(for: .cuda) {
                    return .unsupported(reason: "\(displayName) needs \(Self.formatMemory(estimatedMemoryBytes)) GPU memory for CUDA (device has \(Self.formatMemory(vram)))")
                }
                backend = .cuda
            } else if capabilities.hasVulkan {
                if let vram = discreteVRAMShortfall(for: .vulkan) {
                    return .unsupported(reason: "\(displayName) needs \(Self.formatMemory(estimatedMemoryBytes)) GPU memory for Vulkan (device has \(Self.formatMemory(vram)))")
                }
                backend = .vulkan
            } else {
                return .unsupported(reason: "\(displayName) requested a GPU backend, but no Metal, CUDA, or Vulkan GPU is available on this device")
            }

        case .auto:
            if capabilities.hasMetal {
                backend = .metal
            } else if capabilities.hasCUDA {
                if discreteVRAMShortfall(for: .cuda) != nil {
                    // Discrete GPU VRAM cannot hold the full weights; use CPU when host memory fits.
                    backend = .cpu
                } else {
                    backend = .cuda
                }
            } else if capabilities.hasVulkan {
                if discreteVRAMShortfall(for: .vulkan) != nil {
                    backend = .cpu
                } else {
                    backend = .vulkan
                }
            } else {
                backend = .cpu
            }
        }

        if minimumMemoryBytes > 0 && capabilities.totalMemoryBytes < minimumMemoryBytes {
            return .unsupported(reason: "\(displayName) needs at least \(Self.formatMemory(minimumMemoryBytes)) memory (device has \(Self.formatMemory(capabilities.totalMemoryBytes)))")
        }

        if capabilities.isConstrainedMobileOS, let avail = capabilities.availableMemoryBytes {
            let dirtyBudget = estimatedDirtyMemoryBytes > 0 ? estimatedDirtyMemoryBytes : estimatedMemoryBytes
            if dirtyBudget > 0 {
                let needed = dirtyBudget + (384 * 1024 * 1024)
                if avail < needed {
                    return .unsupported(reason: "\(displayName) needs \(Self.formatMemory(needed)) app memory (only \(Self.formatMemory(avail)) available)")
                }
            }
        }

        if !alreadyDownloaded, let freeDisk = capabilities.freeDiskBytes, approximateBytes > 0 {
            let needed = approximateBytes + (256 * 1024 * 1024)
            if freeDisk < needed {
                return .unsupported(reason: "\(displayName) needs \(Self.formatMemory(needed)) free disk space (only \(Self.formatMemory(freeDisk)) available)")
            }
        }

        return .supported(backend: backend)
    }

    public static func recommended(
        for capabilities: LLMDeviceCapabilities = .current(),
        preferredBackend: LLMBackendPreference = .auto
    ) -> [LLMDescriptor] {
        curated.filter {
            $0.checkCompatibility(on: capabilities, preferredBackend: preferredBackend, alreadyDownloaded: true).isSupported
        }
    }

    package static func formatMemory(_ bytes: UInt64) -> String {
        let gb = Double(bytes) / 1_073_741_824.0
        if gb >= 10.0 { return String(format: "%.0fGB", gb) }
        if gb >= 1.0 { return String(format: "%.1fGB", gb) }
        let mb = Double(bytes) / 1_048_576.0
        return String(format: "%.0fMB", mb)
    }
}
#endif
