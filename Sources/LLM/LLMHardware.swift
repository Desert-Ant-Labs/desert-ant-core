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
    /// Whether `.auto` passes over the Vulkan GPU: it stopped responding earlier in this process. An explicit
    /// `.vulkan` still uses it.
    public let autoSkipsVulkan: Bool
    /// Whether the Vulkan GPU shares system memory (an integrated or UMA GPU). `.auto` then runs a model whose file is
    /// larger than half the system memory on the CPU.
    public let vulkanSharesSystemMemory: Bool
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
        autoSkipsVulkan: Bool = false,
        vulkanSharesSystemMemory: Bool = false,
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
        self.autoSkipsVulkan = autoSkipsVulkan
        self.vulkanSharesSystemMemory = vulkanSharesSystemMemory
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
        var vulkanShared = false
        if let vk = try? LLMVulkanContext() {
            vulkan = true
            vulkanShared = LLMVulkanHealth.sharesSystemMemory(deviceName: vk.deviceName)
            if gpuName == nil, !vk.deviceName.isEmpty {
                gpuName = vk.deviceName
            }
            // The memory of the device the kernels open, when CUDA didn't name one.
            if gpuMemory == nil {
                gpuMemory = LLMVulkanMemory.deviceLocalBytes(deviceName: vk.deviceName)
            }
        } else {
            vulkan = false
        }
        #else
        let vulkan = false
        let vulkanShared = false
        #endif

        return LLMDeviceCapabilities(
            totalMemoryBytes: total,
            availableMemoryBytes: avail,
            freeDiskBytes: disk,
            hasMetal: metal,
            hasCUDA: cuda,
            hasVulkan: vulkan,
            autoSkipsVulkan: vulkan && LLMVulkanHealth.refusedReason != nil,
            vulkanSharesSystemMemory: vulkanShared,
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
    /// Bytes each K or V value takes in `backend`'s KV caches for this model. CUDA keeps FP16 caches, except for
    /// Qwen4 (`.hybrid`), which keeps FP32 so its replies match the CPU's; Vulkan keeps FP32, except for Inkling and
    /// DiffusionGemma; the CPU keeps FP32 and Metal FP16.
    package func kvBytesPerValue(on backend: LLMBackend) -> UInt64 {
        switch backend {
        case .cuda: return family == .hybrid ? 4 : 2
        case .vulkan: return family == .inkling || isDiffusion ? 2 : 4
        case .cpu: return 4
        case .metal: return 2
        }
    }

    /// The context a load with none set runs at on `capabilities`.
    package func defaultContext(on capabilities: LLMDeviceCapabilities) -> Int {
        LLM.recommendedDefaultContext(forFamilyID: family.rawValue, maxPositions: maxPositions > 0 ? maxPositions : Int.max,
                                      capabilities: capabilities)
    }

    /// The GPU memory the model takes on `backend` at a context of `context` tokens: its weights and buffers, and the
    /// KV caches the backend allocates for the whole context when it opens.
    /// A context past the file's maximum counts as the maximum, and a figure past UInt64 saturates.
    public func estimatedMemoryBytes(on backend: LLMBackend, context: Int) -> UInt64 {
        let positions = UInt64(max(0, maxPositions > 0 ? min(context, maxPositions) : context))
        let (perToken, o1) = kvValuesPerToken.multipliedReportingOverflow(by: kvBytesPerValue(on: backend))
        let (caches, o2) = perToken.multipliedReportingOverflow(by: positions)
        let (total, o3) = baseMemoryBytes(on: backend).addingReportingOverflow(caches)
        return o1 || o2 || o3 ? .max : total
    }

    /// What the model takes on `backend` besides its KV caches.
    package func baseMemoryBytes(on backend: LLMBackend) -> UInt64 {
        backend == .cuda && cudaMemoryBytes > 0 ? cudaMemoryBytes : estimatedMemoryBytes
    }

    /// The smallest context a load with none set falls to on a GPU that can't hold the default.
    package static let minimumGPUContext = 4096

    /// The context `backend` runs the model at on a discrete GPU with `vram` bytes: `context` when it is set and fits;
    /// with none set, `defaultContext`, halved until the caches fit, down to `minimumGPUContext` (or the default when
    /// smaller). Nil when that doesn't fit.
    package func gpuContext(on backend: LLMBackend, vram: UInt64, context: Int?, defaultContext: Int) -> Int? {
        let cap = maxPositions > 0 ? maxPositions : Int.max
        func fits(_ c: Int) -> Bool { estimatedMemoryBytes(on: backend, context: c) <= vram }
        if let context {
            let c = min(max(1, context), cap)
            return fits(c) ? c : nil
        }
        var c = min(max(1, defaultContext), cap)
        let floor = min(Self.minimumGPUContext, c)
        while !fits(c) {
            guard c > floor else { return nil }
            c = max(floor, c / 2)
        }
        return c
    }

    /// The largest context, in steps of 256 tokens, whose caches fit a discrete GPU with `vram` bytes beside the model
    /// on `backend`; nil when not even 256 do.
    package func largestGPUContext(on backend: LLMBackend, vram: UInt64) -> Int? {
        let perToken = kvValuesPerToken * kvBytesPerValue(on: backend), base = baseMemoryBytes(on: backend)
        guard vram > base else { return nil }
        let cap = maxPositions > 0 ? maxPositions : Int.max
        guard perToken > 0 else { return cap }
        let c = min(UInt64(cap), (vram - base) / perToken) / 256 * 256
        return c > 0 ? Int(c) : nil
    }

    /// The context a load with none set runs this model at on `capabilities`: the default, or less when the caches at
    /// the default don't fit the discrete GPU `backend` runs on.
    public func loadContext(on capabilities: LLMDeviceCapabilities, backend: LLMBackend) -> Int {
        let def = min(defaultContext(on: capabilities), maxPositions > 0 ? maxPositions : Int.max)
        guard backend == .cuda || backend == .vulkan, let vram = capabilities.gpuMemoryBytes, estimatedMemoryBytes > 0
        else { return def }
        return gpuContext(on: backend, vram: vram, context: nil, defaultContext: def) ?? def
    }

    /// Why `.auto` runs the model on the CPU of a device whose CUDA or Vulkan GPU it would otherwise use: the caches at
    /// `context` don't fit beside the model, or, with none set, not even at the smallest context the load falls to.
    /// Nil when the GPU runs it, or on a Mac.
    package func autoCPUReason(on capabilities: LLMDeviceCapabilities, context: Int?) -> String? {
        guard !capabilities.hasMetal, capabilities.hasCUDA || capabilities.hasVulkan,
              let vram = capabilities.gpuMemoryBytes, estimatedMemoryBytes > 0 else { return nil }
        let gpu: LLMBackend = capabilities.hasCUDA ? .cuda : .vulkan
        let cap = maxPositions > 0 ? maxPositions : Int.max
        let defaultCtx = min(defaultContext(on: capabilities), cap)
        guard gpuContext(on: gpu, vram: vram, context: context, defaultContext: defaultCtx) == nil else { return nil }
        let has = "device has \(Self.formatMemory(vram))"
        if let context {
            let largest = largestGPUContext(on: gpu, vram: vram).map { "largest that fits is \($0)" } ?? "no context fits"
            return "a context of \(min(max(1, context), cap)) tokens doesn't fit the GPU (\(has); \(largest)), so it runs on the CPU"
        }
        let floor = min(Self.minimumGPUContext, defaultCtx)
        let need = Self.formatMemory(estimatedMemoryBytes(on: gpu, context: floor))
        return "the model with its smallest context of \(floor) tokens needs \(need), more than the GPU holds (\(has)), so it runs on the CPU"
    }

    /// The context to load the model at on `backend` when the caller set none (nil for the default), and a note for
    /// apps: why it is smaller than the default, or that the GPU's memory isn't known, so the default went unchecked.
    /// With several backends (CUDA, and the Vulkan GPU a sampled call opens when the CUDA library can't sample), the
    /// context and note of the one that holds the least.
    package func loadContextAndNote(on capabilities: LLMDeviceCapabilities, backends: [LLMBackend]) -> (Int?, String?) {
        var pick: (Int?, String?) = (nil, nil)
        for b in backends {
            let r = loadContextAndNote(on: capabilities, backend: b)
            if let c = r.0, c < (pick.0 ?? Int.max) { pick = r } else if pick.0 == nil && pick.1 == nil { pick = r }
        }
        return pick
    }

    package func loadContextAndNote(on capabilities: LLMDeviceCapabilities, backend: LLMBackend) -> (Int?, String?) {
        guard backend == .cuda || backend == .vulkan, estimatedMemoryBytes > 0 else { return (nil, nil) }
        let def = min(defaultContext(on: capabilities), maxPositions > 0 ? maxPositions : Int.max)
        guard let vram = capabilities.gpuMemoryBytes else {
            return (nil, "Context is the default \(def) tokens, unchecked: this \(backend.displayName) GPU's memory isn't known")
        }
        let fitted = loadContext(on: capabilities, backend: backend)
        guard fitted < def else { return (nil, nil) }
        let need = Self.formatMemory(estimatedMemoryBytes(on: backend, context: def))
        return (fitted, "Context is \(fitted) tokens, not the default \(def): the model and its KV caches at \(def) tokens need \(need), more than this GPU's \(Self.formatMemory(vram))")
    }

    public func checkCompatibility(
        on capabilities: LLMDeviceCapabilities = .current(),
        preferredBackend: LLMBackendPreference = .auto,
        alreadyDownloaded: Bool = false,
        context: Int? = nil
    ) -> LLMCompatibility {
        let availList = capabilities.availableBackendNames.joined(separator: ", ")
        let defaultCtx = min(defaultContext(on: capabilities), maxPositions > 0 ? maxPositions : Int.max)

        /// Why a discrete GPU can't run the model: with `context` set, its caches at that context don't fit; with none
        /// set, not even the smallest context the load falls to does. Nil when it runs.
        func discreteVRAMShortfall(for candidate: LLMBackend) -> String? {
            guard candidate == .cuda || candidate == .vulkan,
                  let vram = capabilities.gpuMemoryBytes,
                  estimatedMemoryBytes > 0,
                  gpuContext(on: candidate, vram: vram, context: context, defaultContext: defaultCtx) == nil else {
                return nil
            }
            let has = "device has \(Self.formatDeviceMemory(vram))"
            if let context {
                let c = min(max(1, context), maxPositions > 0 ? maxPositions : Int.max)
                let need = Self.formatMemory(estimatedMemoryBytes(on: candidate, context: c))
                let largest = largestGPUContext(on: candidate, vram: vram)
                    .map { "the largest context that fits is \($0) tokens" } ?? "no context fits"
                return "\(displayName) needs \(need) GPU memory for \(candidate.displayName) at a context of \(c) tokens (\(has)); \(largest)"
            }
            let floor = min(Self.minimumGPUContext, defaultCtx)
            let need = Self.formatMemory(estimatedMemoryBytes(on: candidate, context: floor))
            return "\(displayName) needs \(need) GPU memory for \(candidate.displayName) with its smallest context of \(floor) tokens (\(has))"
        }

        // On a Mac, a model whose Metal buffers outgrow the working set opens and then fails on its first command
        // buffer. The buffers are the file and the KV caches at the smallest context load(path:) runs on the GPU when
        // the caller sets none, as load(path:) counts them. Phones have their own app memory checks. Gemma 4 keeps its per-layer embedding tables on the CPU side
        // when they don't fit, and the rest of every Gemma 4 file here is 1.2-2.6GiB, inside any Mac's working set.
        let metalRefusal: String? = {
            guard capabilities.hasMetal, !capabilities.isConstrainedMobileOS, let ws = capabilities.gpuMemoryBytes,
                  !(family == .gemma4 && !isDiffusion),
                  let why = Self.metalWorkingSetRefusal(fileBytes: approximateBytes, contextBytes: metalMinimumContextBytes,
                                                        workingSet: ws) else { return nil }
            return "\(displayName): \(why)"
        }()

        let backend: LLMBackend
        switch preferredBackend {
        case .metal:
            guard capabilities.hasMetal else {
                return .unsupported(reason: "\(displayName) requested Metal, which is not available on this device (available: \(availList))")
            }
            if let metalRefusal { return .unsupported(reason: metalRefusal) }
            backend = .metal

        case .cuda:
            guard capabilities.hasCUDA else {
                return .unsupported(reason: "\(displayName) requested CUDA, which is not available on this device (available: \(availList))")
            }
            if let why = discreteVRAMShortfall(for: .cuda) { return .unsupported(reason: why) }
            backend = .cuda

        case .vulkan:
            guard capabilities.hasVulkan else {
                return .unsupported(reason: "\(displayName) requested Vulkan, which is not available on this device (available: \(availList))")
            }
            if let why = discreteVRAMShortfall(for: .vulkan) { return .unsupported(reason: why) }
            backend = .vulkan

        case .cpu:
            backend = .cpu

        case .gpu:
            if capabilities.hasMetal {
                if let metalRefusal { return .unsupported(reason: metalRefusal) }
                backend = .metal
            } else if capabilities.hasCUDA {
                if let why = discreteVRAMShortfall(for: .cuda) { return .unsupported(reason: why) }
                backend = .cuda
            } else if capabilities.hasVulkan {
                if let why = discreteVRAMShortfall(for: .vulkan) { return .unsupported(reason: why) }
                backend = .vulkan
            } else {
                return .unsupported(reason: "\(displayName) requested a GPU backend, but no Metal, CUDA, or Vulkan GPU is available on this device")
            }

        case .auto:
            if capabilities.hasMetal {
                backend = metalRefusal == nil ? .metal : .cpu
            } else if capabilities.hasCUDA {
                if discreteVRAMShortfall(for: .cuda) != nil {
                    // Discrete GPU VRAM cannot hold the full weights; use CPU when host memory fits.
                    backend = .cpu
                } else {
                    backend = .cuda
                }
            } else if capabilities.hasVulkan && !capabilities.autoSkipsVulkan {
                if discreteVRAMShortfall(for: .vulkan) != nil
                    || LLMVulkanHealth.autoPrefersCPU(fileBytes: approximateBytes,
                                                      systemMemoryBytes: capabilities.totalMemoryBytes,
                                                      sharesSystemMemory: capabilities.vulkanSharesSystemMemory) {
                    backend = .cpu
                } else {
                    backend = .vulkan
                }
            } else {
                backend = .cpu
            }
        }

        if minimumMemoryBytes > 0 && capabilities.totalMemoryBytes < minimumMemoryBytes {
            return .unsupported(reason: "\(displayName) needs at least \(Self.formatDeviceMemory(minimumMemoryBytes)) memory (device has \(Self.formatDeviceMemory(capabilities.totalMemoryBytes)))")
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

    /// Whether a model file of `fileBytes`, with `contextBytes` of KV caches and 512MiB of headroom, is larger than a
    /// Metal GPU's working set (`recommendedMaxWorkingSetSize`). Metal opens such a model, then its first command buffer
    /// runs out of memory.
    package static func exceedsMetalWorkingSet(fileBytes: UInt64, contextBytes: UInt64 = 0, workingSet: UInt64) -> Bool {
        guard fileBytes > 0, workingSet > 0 else { return false }
        let (withContext, o1) = fileBytes.addingReportingOverflow(contextBytes)
        let (needed, o2) = withContext.addingReportingOverflow(512 * 1_048_576)
        return o1 || o2 || needed > workingSet
    }

    /// Why Metal can't run a model file of `fileBytes`, with `contextBytes` of KV caches at the smallest context, within
    /// a working set of `workingSet`, or nil when it can.
    package static func metalWorkingSetRefusal(fileBytes: UInt64, contextBytes: UInt64 = 0, workingSet: UInt64) -> String? {
        guard exceedsMetalWorkingSet(fileBytes: fileBytes, contextBytes: contextBytes, workingSet: workingSet) else {
            return nil
        }
        guard contextBytes > 0 else {
            let need = formatMemory(fileBytes + 512 * 1_048_576)
            return "Model file is \(formatMemory(fileBytes)) and with headroom needs \(need), more than this GPU's \(formatMemory(workingSet)) Metal working set"
        }
        let need = formatMemory(fileBytes + contextBytes + 512 * 1_048_576)
        return "Model file is \(formatMemory(fileBytes)) and with its smallest context of 4096 tokens needs \(need), more than this GPU's \(formatMemory(workingSet)) Metal working set"
    }

    /// The KV cache and RoPE table bytes this model's Metal model holds at 4096 tokens, the smallest context
    /// load(path:) runs on the GPU when the caller sets none: LLMMetalBudget's count for the published file. Zero for a
    /// model this catalog doesn't publish, which load(path:) checks from its file.
    package var metalMinimumContextBytes: UInt64 {
        switch id {
        case "diffusion-gemma-26b-nl4", "diffusion-gemma-26b-silver": return 358_612_992
        case "inkling-2-mini", "inkling-2-mini-silver": return 822_083_584
        case "ministral3-3b-nl4", "ministral3-3b-silver": return 438_304_768
        case "qwen35-4b-nl4", "qwen35-4b-silver", "qwen35-9b-nl4", "qwen35-9b-silver": return 152_043_520
        case "qwen4-35b-a3b-nl4", "qwen4-35b-a3b-silver": return 93_323_264
        // Gemma 4 keeps its per-layer embedding tables on the CPU side, so the file size doesn't count against Metal.
        default: return 0
        }
    }

    /// A size or a need in decimal GB (10^9 bytes), as the docs, the model pages and Finder show file sizes, or MB
    /// (10^6) below 1GB. Up to two decimals, so two figures a message compares never print as the same number: "12.70GB,
    /// more than this GPU's 12.71GB" reads as 12.7GB against 12.71GB, not 13GB against 13GB. Trailing zeros go:
    /// 10.67GB, 1.5GB, 400MB.
    package static func formatMemory(_ bytes: UInt64) -> String {
        let gb = Double(bytes) / 1e9
        guard gb >= 1.0 else { return String(format: "%.0fMB", Double(bytes) / 1e6) }
        var text = String(format: "%.2f", gb)
        while text.hasSuffix("0") { text.removeLast() }
        if text.hasSuffix(".") { text.removeLast() }
        return text + "GB"
    }

    /// A device's RAM or GPU memory as it is sold: whole GB of 2^30 bytes, so a 16GB Mac reads 16GB and an 8GB card
    /// that reports a little less still reads 8GB.
    package static func formatDeviceMemory(_ bytes: UInt64) -> String {
        let gib = (Double(bytes) / 1_073_741_824.0).rounded()
        guard gib >= 1 else { return formatMemory(bytes) }
        return "\(Int(gib))GB"
    }
}
#endif
