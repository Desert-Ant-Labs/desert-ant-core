#if canImport(AntKernels)
import AntKernels
#if canImport(AntKernelsLLM)
import AntKernelsLLM
#endif
#if os(Android)
// Not Foundation on Android: it links ICU into the library. The tokenizer and chat templates use the host's regex
// and JSON there instead.
import FoundationEssentials
#else
import Foundation
#endif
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
    /// Whether the Vulkan GPU shares system memory (an integrated or UMA GPU). `gpuMemoryBytes` is then the part of it
    /// the GPU can address. On Linux RADV without CUDA, a published model whose Vulkan engine can keep experts in host
    /// memory runs there when the rest fits it, and the whole file fits the system memory; `.auto` runs any other
    /// model whose file is larger than half the system memory on the CPU.
    public let vulkanSharesSystemMemory: Bool
    public let gpuMemoryBytes: UInt64?
    public let gpuDeviceName: String?
    public let isConstrainedMobileOS: Bool
    private var osAllowsSharedVulkanSpill = true

    #if os(Linux)
    package static let hostOSAllowsSharedVulkanSpill = true
    #else
    package static let hostOSAllowsSharedVulkanSpill = false
    #endif

    /// Whether `deviceName` names a Linux Mesa RADV integrated GPU whose shared-memory expert spill and summed heap
    /// budget are measured. Intel ANV and Windows integrated Vulkan drivers stay on the conservative whole-fit rule.
    package static func isMeasuredSharedVulkanGPU(deviceName: String?, osAllows: Bool = true) -> Bool {
        guard osAllows, let deviceName else { return false }
        return deviceName.lowercased().contains("radv")
    }

    /// Whether this device's Vulkan GPU shares system memory on a driver where host expert spill is measured, with no
    /// discrete CUDA GPU taking precedence.
    package var supportsSharedGPUSpill: Bool {
        !hasCUDA && !isConstrainedMobileOS && vulkanSharesSystemMemory
            && Self.isMeasuredSharedVulkanGPU(deviceName: gpuDeviceName, osAllows: osAllowsSharedVulkanSpill)
    }

    public static var defaultIsConstrainedMobileOS: Bool {
        #if os(iOS) || os(tvOS) || os(visionOS) || os(Android)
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
        var vulkanOSAllowsSpill = true
        if let probe = LLMVulkanHealth.deviceProbe() {
            vulkan = true
            vulkanShared = probe.sharesSystemMemory
            vulkanOSAllowsSpill = probe.osAllowsSharedSpill
            if gpuName == nil, !probe.deviceName.isEmpty {
                gpuName = probe.deviceName
            }
            // The memory of the device the kernels open, when CUDA didn't name one.
            if gpuMemory == nil {
                gpuMemory = probe.budgetBytes
            }
        } else {
            vulkan = false
        }
        #else
        let vulkan = false
        let vulkanShared = false
        let vulkanOSAllowsSpill = true
        #endif

        var capabilities = LLMDeviceCapabilities(
            totalMemoryBytes: total,
            availableMemoryBytes: avail,
            freeDiskBytes: disk,
            hasMetal: metal,
            hasCUDA: cuda,
            hasVulkan: vulkan,
            autoSkipsVulkan: vulkan && (!LLMVulkanHealth.autoConsidersVulkan || LLMVulkanHealth.refusedReason != nil),
            vulkanSharesSystemMemory: vulkanShared,
            gpuMemoryBytes: gpuMemory,
            gpuDeviceName: gpuName,
            isConstrainedMobileOS: Self.defaultIsConstrainedMobileOS
        )
        capabilities.osAllowsSharedVulkanSpill = vulkanOSAllowsSpill
        return capabilities
    }

    private static func queryAvailableMemory() -> UInt64? {
        #if os(iOS) || os(tvOS) || os(visionOS)
        let bytes = os_proc_available_memory()
        return bytes > 0 ? UInt64(bytes) : nil
        #elseif os(Linux) || os(Android)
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
            dir = LLMPlatform.homeDirectory
            #endif
        }
        var probe = URL(fileURLWithPath: dir)
        while !FileManager.default.fileExists(atPath: probe.path) && probe.path != "/" {
            let parent = probe.deletingLastPathComponent()
            if parent.path == probe.path { break }
            probe = parent
        }
        // Not on macOS: this key waits forever in a process with no login session, such as a LaunchDaemon.
        #if os(iOS) || os(tvOS) || os(visionOS)
        if let vals = try? probe.resourceValues(forKeys: [.volumeAvailableCapacityForImportantUsageKey]),
           let cap = vals.volumeAvailableCapacityForImportantUsage, cap >= 0 {
            return UInt64(cap)
        }
        #endif
        if let attrs = try? FileManager.default.attributesOfFileSystem(forPath: probe.path),
           let free = LLMPlatform.number(attrs[.systemFreeSize]) {
            return free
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
    /// Whether this descriptor is a Muse Glimmer model, across both default builds (before `AntLLMFamily.museGlimmer`
    /// is pinned in `AntKernels`) and flag-enabled builds.
    package var isMuseGlimmer: Bool {
        #if ANTKERNELS_HAS_MUSE_GLIMMER
        if family == .museGlimmer { return true }
        #endif
        return chatFormat == .museGlimmer
    }

    /// Canonical container family name, accurate even before `AntLLMFamily` exposes a dedicated enum case.
    package var familyName: String {
        if isMuseGlimmer { return "muse_glimmer" }
        if isDiffusion { return "diffusion_gemma" }
        return family.description
    }

    /// Container family ID for this descriptor, accurate even before `AntLLMFamily` exposes a dedicated enum case.
    package var familyID: UInt32 {
        if isMuseGlimmer { return museGlimmerFamilyID }
        if isDiffusion { return diffusionGemmaFamilyID }
        return family.rawValue
    }

    /// Computes `ceil(n * num / den)` without intermediate overflow, saturating at `UInt64.max`.
    private static func scaledCeil(_ n: UInt64, num: UInt64, den: UInt64) -> UInt64 {
        let q = n / den
        let r = n % den
        let (hi, o1) = q.multipliedReportingOverflow(by: num)
        if o1 { return .max }
        let lo = (r * num + (den - 1)) / den
        let (total, o2) = hi.addingReportingOverflow(lo)
        return o2 ? .max : total
    }

    /// Bytes each K or V value takes in `backend`'s KV caches for this model. CUDA and Metal keep FP16 caches for
    /// most models; Muse Glimmer uses Q8_0 for its growing global NoPE layers (144 B/head = 9/8 B/val on Metal, CUDA,
    /// and CPU; 136 B/head = 17/16 B/val on Vulkan, computed in `kvBytesPerToken`); Vulkan keeps FP16 for Qwen4
    /// (`.hybrid`), Inkling and DiffusionGemma and FP32 for the rest; the CPU keeps FP32.
    package func kvBytesPerValue(on backend: LLMBackend) -> UInt64 {
        if isMuseGlimmer {
            return 1
        }
        switch backend {
        case .cuda: return 2
        case .vulkan: return family == .hybrid || family == .inkling || isDiffusion ? 2 : 4
        case .cpu: return 4
        case .metal: return 2
        }
    }

    /// Bytes of growing KV cache per context position on `backend`. Sliding-window FP16 rings are fixed-size and not
    /// counted in `kvValuesPerToken`; Muse Glimmer global NoPE layers use Q8_0: 144 B/head (9/8 B/val) on Metal,
    /// CUDA, and CPU (headDim == 128), and 136 B/head (17/16 B/val) on Vulkan.
    package func kvBytesPerToken(on backend: LLMBackend) -> UInt64 {
        if isMuseGlimmer {
            switch backend {
            case .metal, .cuda, .cpu:
                return Self.scaledCeil(kvValuesPerToken, num: 9, den: 8)
            case .vulkan:
                return Self.scaledCeil(kvValuesPerToken, num: 17, den: 16)
            }
        }
        if family == .hybrid, backend == .metal {
            return Self.scaledCeil(kvValuesPerToken, num: 17, den: 16)
        }
        let (perToken, o1) = kvValuesPerToken.multipliedReportingOverflow(by: kvBytesPerValue(on: backend))
        return o1 ? .max : perToken
    }

    /// The context a load with none set runs at on `capabilities`.
    package func defaultContext(on capabilities: LLMDeviceCapabilities) -> Int {
        LLM.recommendedDefaultContext(forFamilyID: familyID, maxPositions: maxPositions > 0 ? maxPositions : Int.max,
                                      capabilities: capabilities)
    }

    /// The GPU memory the model takes on `backend` at a context of `context` tokens: its weights and buffers, and the
    /// KV caches the backend allocates for the whole context when it opens.
    /// A figure past UInt64 saturates. The context is weighed as given, also past the file's maximum, which no load runs.
    public func estimatedMemoryBytes(on backend: LLMBackend, context: Int) -> UInt64 {
        let positions = UInt64(max(0, context))
        let perToken = kvBytesPerToken(on: backend)
        let (caches, o2) = perToken.multipliedReportingOverflow(by: positions)
        let (total, o3) = baseMemoryBytes(on: backend).addingReportingOverflow(caches)
        return (perToken == .max && positions > 0) || o2 || o3 ? .max : total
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
            let c = max(1, context)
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

    /// The context `backend` runs the model at on `capabilities`' GPU, as `gpuContext(on:vram:context:defaultContext:)`
    /// picks it, except on a Vulkan GPU that shares system memory with a model whose experts can stay in host memory.
    /// There a set context runs when `sharedGPUFit` doesn't refuse it. With none set, the context halves from the
    /// default until the GPU holds the whole model, as on a discrete GPU; when not even the smallest does, the model
    /// keeps the default with experts in host memory, halved only until `sharedGPUFit` takes it.
    package func gpuContext(on backend: LLMBackend, capabilities: LLMDeviceCapabilities, vram: UInt64, context: Int?,
                            defaultContext: Int) -> Int? {
        guard backend == .vulkan, sharedGPUFit(on: capabilities, context: Self.minimumGPUContext) != nil else {
            return gpuContext(on: backend, vram: vram, context: context, defaultContext: defaultContext)
        }
        let cap = maxPositions > 0 ? maxPositions : Int.max
        func runs(_ c: Int) -> Bool {
            sharedGPUFit(on: capabilities, context: c)?.refusal == nil
        }
        if let context {
            let c = min(max(1, context), cap)
            return runs(c) ? c : nil
        }
        let start = min(max(1, defaultContext), cap)
        let floor = min(Self.minimumGPUContext, start)
        var c = start
        while true {
            if sharedGPUFit(on: capabilities, context: c) == .whole { return c }
            guard c > floor else { break }
            c = max(floor, c / 2)
        }
        c = start
        while !runs(c) {
            guard c > floor else { return nil }
            c = max(floor, c / 2)
        }
        return c
    }

    /// Whether this model's Vulkan engine can leave expert layers and its output head in host memory, and run them on
    /// the CPU, when the GPU can't hold them: Qwen4 (`.hybrid`), Inkling and DiffusionGemma, the kernels' Vulkan engines
    /// with a CPU expert path. Every other family has to fit the GPU whole.
    package var vulkanSpillsToHost: Bool {
        family == .hybrid || family == .inkling || isDiffusion
    }

    /// What this model's Vulkan engine allocates at a 4096-token context on a GPU that shares system memory: `whole`
    /// with everything on the GPU, `floor` with every expert layer and the head in host memory. Measured on a Radeon
    /// 780M with the kernels' own count (AG_VERBOSE's gpu_alloc; for DiffusionGemma, the GTT and VRAM the process took),
    /// `floor` under ANT_VK_GPU_BUDGET_MB=1024. A nil `whole` wasn't measured for the current weights (either because
    /// the 780M can't hold the file whole or the weights grew since the last 780M pass) and is weighed as
    /// `estimatedMemoryBytes`; DiffusionGemma Silver, which wasn't measured, takes its Standard file's `floor`. Nil
    /// for a file this catalog doesn't publish, which has to fit whole.
    package var vulkanSharedFootprint: (whole: UInt64?, floor: UInt64)? {
        let mib: UInt64 = 1_048_576
        switch id {
        case "qwen4-35b-a3b-silver": return (nil, 1_355 * mib)
        case "qwen4-35b-a3b-nl4": return (nil, 1_393 * mib)
        case "inkling-2-mini-silver": return (nil, 726 * mib)
        case "inkling-2-mini": return (nil, 726 * mib)
        case "diffusion-gemma-26b-nl4": return (14_118 * mib, 1_362 * mib)
        case "diffusion-gemma-26b-silver": return (nil, 1_362 * mib)
        default: return nil
        }
    }

    /// The GPU bytes the Vulkan engine needs at a context of `context` tokens with everything on the GPU (`whole`) or
    /// with experts and head in host memory (`floor`), from `vulkanSharedFootprint`'s 4096-token figures.
    package func vulkanSharedBytes(context: Int) -> (whole: UInt64, floor: UInt64)? {
        guard let footprint = vulkanSharedFootprint else { return nil }
        let cap = maxPositions > 0 ? maxPositions : Int.max
        let perToken = kvBytesPerToken(on: .vulkan)
        let base = perToken * UInt64(min(Self.minimumGPUContext, cap))
        let (kv, o1) = perToken.multipliedReportingOverflow(by: UInt64(max(1, min(context, cap))))
        func at(_ measured: UInt64) -> UInt64 {
            let (v, o2) = (measured > base ? measured - base : 0).addingReportingOverflow(kv)
            return o1 || o2 ? .max : v
        }
        let whole = footprint.whole.map(at) ?? estimatedMemoryBytes(on: .vulkan, context: context)
        return (whole, at(footprint.floor))
    }

    /// The GPU memory the kernels leave free on a GPU that shares system memory: 2GiB, or a quarter of a smaller
    /// budget, as hybrid_vk.c and inkling_vk.c plan it on Linux.
    package static func sharedGPUHeadroom(budget: UInt64) -> UInt64 { min(2 * 1_073_741_824, budget / 4) }

    /// The system memory left free beside a model on a GPU that shares it: the system, the process, and the scratch of
    /// the experts the CPU runs. 6GiB keeps a 16GB machine on the CPU for Inkling 2 Mini Silver, which on a 16GB
    /// Radeon 780M machine opened on the GPU and then failed its first prefill.
    package static let sharedSystemHeadroom: UInt64 = 6 * 1_073_741_824

    /// How a model fits a Vulkan GPU that shares system memory.
    package enum SharedGPUFit: Equatable {
        /// The GPU holds all of it.
        case whole
        /// The GPU holds the rest; about `hostBytes` of experts and head stay in host memory and run on the CPU.
        case partly(hostBytes: UInt64)
        /// The GPU can't hold even the part it must, and why.
        case refused(String)
        /// The system memory the GPU shares can't hold the model beside its caches and `sharedSystemHeadroom`, and why;
        /// Vulkan refuses it and `.auto` runs on the CPU.
        case tooLargeForMemory(String)

        /// Why the model can't run on the GPU, or nil when it can.
        var refusal: String? {
            switch self {
            case .refused(let why), .tooLargeForMemory(let why): return why
            case .whole, .partly: return nil
            }
        }
    }

    /// How the model fits `capabilities`' Vulkan GPU at a context of `context` tokens when that GPU shares system
    /// memory and the model's engine can keep experts in host memory: the whole file, its KV caches and
    /// `sharedSystemHeadroom` have to fit the system memory, and the part the GPU must hold has to fit what it can
    /// address, less `sharedGPUHeadroom`. Nil on any other GPU or model, or when the GPU's memory isn't known.
    /// `fileBytes` is the file's size, the catalog's when nil.
    package func sharedGPUFit(on capabilities: LLMDeviceCapabilities, context: Int, fileBytes: UInt64? = nil)
        -> SharedGPUFit? {
        guard capabilities.supportsSharedGPUSpill, vulkanSpillsToHost,
              let budget = capabilities.gpuMemoryBytes, budget > 0 else { return nil }
        let c = max(1, maxPositions > 0 ? min(context, maxPositions) : context)
        guard let (whole, floor) = vulkanSharedBytes(context: c) else { return nil }
        let (kv, o1) = kvBytesPerToken(on: .vulkan).multipliedReportingOverflow(by: UInt64(c))
        let (system, o2) = (fileBytes ?? approximateBytes).addingReportingOverflow(kv)
        let (systemNeed, o3) = system.addingReportingOverflow(Self.sharedSystemHeadroom)
        let total = capabilities.totalMemoryBytes
        if o1 || o2 || o3 || (total > 0 && systemNeed > total) {
            return .tooLargeForMemory("\(displayName) needs \(Self.formatMemory(o1 || o2 || o3 ? .max : systemNeed)) of system memory, which this Vulkan GPU shares, at a context of \(c) tokens (device has \(Self.formatDeviceMemory(total)))")
        }
        let addressable = budget - Self.sharedGPUHeadroom(budget: budget)
        if floor > addressable {
            return .refused("Even with its experts in host memory, \(displayName) needs \(Self.formatMemory(floor)) GPU memory for Vulkan at a context of \(c) tokens, more than the \(Self.formatMemory(addressable)) this GPU can address")
        }
        return whole <= addressable ? .whole : .partly(hostBytes: whole - addressable)
    }

    /// An estimate of the bytes of the model that stay in host memory, run on the CPU, when it runs on `backend` on
    /// `capabilities` with a context of `context` tokens (with none set, the context a load picks): above zero only on
    /// a Vulkan GPU that shares system memory and can't hold the whole model. The estimate is how far the model's size
    /// on the GPU, measured or estimated, passes what the GPU can address; the engine moves whole expert layers and
    /// the head, so it can leave more than that in host memory. On Qwen4 and Inkling sessions, `LLMSession.placement`
    /// reports what the engine moved; DiffusionGemma's Vulkan engine does not report placement yet. Zero when the GPU
    /// holds all of it, and nil when the GPU can't run it.
    public func hostMemoryBytes(on capabilities: LLMDeviceCapabilities, backend: LLMBackend, context: Int? = nil)
        -> UInt64? {
        guard backend == .vulkan else { return 0 }
        let c = context ?? loadContext(on: capabilities, backend: .vulkan)
        switch sharedGPUFit(on: capabilities, context: c) {
        case .none, .whole?: return 0
        case .partly(let bytes)?: return bytes
        case .refused?, .tooLargeForMemory?: return nil
        }
    }

    /// The largest context, in steps of 256 tokens, whose caches fit a discrete GPU with `vram` bytes beside the model
    /// on `backend`; nil when not even 256 do.
    package func largestGPUContext(on backend: LLMBackend, vram: UInt64) -> Int? {
        let perToken = kvBytesPerToken(on: backend), base = baseMemoryBytes(on: backend)
        guard vram > base else { return nil }
        let cap = maxPositions > 0 ? maxPositions : Int.max
        guard perToken > 0 else { return cap }
        let c = min(UInt64(cap), (vram - base) / perToken) / 256 * 256
        return c > 0 ? Int(c) : nil
    }

    /// The context a load with none set runs this model at on `capabilities` for CUDA and Vulkan: the static default,
    /// or less when the caches at the default don't fit the discrete or shared-memory GPU `backend` runs on.
    /// On `.metal`, `LLM.load` sizes against the file's Metal working-set budget (inspect `llm.defaultContext` after
    /// loading); this method returns the static `defaultContext(on:)`.
    public func loadContext(on capabilities: LLMDeviceCapabilities, backend: LLMBackend) -> Int {
        let def = min(defaultContext(on: capabilities), maxPositions > 0 ? maxPositions : Int.max)
        guard backend == .cuda || backend == .vulkan, let vram = capabilities.gpuMemoryBytes, estimatedMemoryBytes > 0
        else { return def }
        return gpuContext(on: backend, capabilities: capabilities, vram: vram, context: nil, defaultContext: def) ?? def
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
        guard gpuContext(on: gpu, capabilities: capabilities, vram: vram, context: context,
                         defaultContext: defaultCtx) == nil else { return nil }
        if gpu == .vulkan, sharedGPUFit(on: capabilities, context: Self.minimumGPUContext) != nil {
            let c = context.map { min(max(1, $0), cap) } ?? min(Self.minimumGPUContext, defaultCtx)
            if let why = sharedGPUFit(on: capabilities, context: c)?.refusal { return "\(why), so it runs on the CPU" }
        }
        let has = "device has \(Self.formatMemory(vram))"
        if let context {
            let largest = largestGPUContext(on: gpu, vram: vram).map { "largest that fits is \($0)" } ?? "no context fits"
            return "a context of \(max(1, context)) tokens doesn't fit the GPU (\(has); \(largest)), so it runs on the CPU"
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
        if backend == .vulkan, let fit = sharedGPUFit(on: capabilities, context: def) {
            if let why = fit.refusal { return (fitted, "Context is \(fitted) tokens, not the default \(def): \(why)") }
            let addressable = vram - Self.sharedGPUHeadroom(budget: vram)
            let need = Self.formatMemory(vulkanSharedBytes(context: def)?.whole ?? 0)
            return (fitted, "Context is \(fitted) tokens, not the default \(def): the model and its KV caches at \(def) tokens need \(need), more than the \(Self.formatMemory(addressable)) this GPU can address")
        }
        let need = Self.formatMemory(estimatedMemoryBytes(on: backend, context: def))
        return (fitted, "Context is \(fitted) tokens, not the default \(def): the model and its KV caches at \(def) tokens need \(need), more than this GPU's \(Self.formatMemory(vram))")
    }

    /// Headroom left free on a discrete CUDA or Vulkan GPU when `.inMemoryMax` or `.upTo` sizes up to VRAM,
    /// matching `LLMMetalBudget.headroom` on Metal so desktop sessions or runtime scratch do not OOM.
    package static let discreteGPUHeadroom: UInt64 = 512 * 1_048_576

    /// Context and user-facing note for a non-`.exact` `LLMContextPolicy` across `backends` (CUDA and/or Vulkan).
    /// Under `.auto`, targets `defaultContext(on:)` (stepping down if needed). Under `.inMemoryMax` and `.upTo(cap)`,
    /// sizes directly against GPU memory up to `maxPositions` or `cap` (keeping `discreteGPUHeadroom` free on
    /// discrete GPUs, and staying `.whole` in GPU memory on shared-memory Vulkan when possible).
    package func policyContextAndNote(
        policy: LLMContextPolicy,
        on capabilities: LLMDeviceCapabilities,
        backends: [LLMBackend]
    ) -> (Int?, String?) {
        switch policy {
        case .auto:
            return loadContextAndNote(on: capabilities, backends: backends)
        case .exact(let n):
            return (n, nil)
        case .inMemoryMax, .upTo:
            var pick: (Int?, String?) = (nil, nil)
            for b in backends {
                let r = policyContextAndNote(policy: policy, on: capabilities, backend: b)
                if let c = r.0, c < (pick.0 ?? Int.max) {
                    pick = r
                } else if pick.0 == nil && pick.1 == nil {
                    pick = r
                }
            }
            return pick
        }
    }

    package func policyContextAndNote(
        policy: LLMContextPolicy,
        on capabilities: LLMDeviceCapabilities,
        backend: LLMBackend
    ) -> (Int?, String?) {
        guard backend == .cuda || backend == .vulkan, estimatedMemoryBytes > 0 else { return (nil, nil) }
        let def = min(defaultContext(on: capabilities), maxPositions > 0 ? maxPositions : Int.max)
        let target: Int
        let isRequestedLimit: Bool
        switch policy {
        case .auto:
            return loadContextAndNote(on: capabilities, backend: backend)
        case .exact(let n):
            return (n, nil)
        case .inMemoryMax:
            target = maxPositions > 0 && !capabilities.isConstrainedMobileOS ? maxPositions : def
            isRequestedLimit = false
        case .upTo(let cap):
            let clamped = max(1, cap)
            let ceiling = capabilities.isConstrainedMobileOS ? def : (maxPositions > 0 ? maxPositions : Int.max)
            target = min(clamped, ceiling)
            isRequestedLimit = clamped < ceiling
        }
        guard let vram = capabilities.gpuMemoryBytes else {
            if isRequestedLimit, target <= def {
                return (target, "Context is the requested limit of \(target) tokens, unchecked: this \(backend.displayName) GPU's memory isn't known")
            }
            return (def, "Context is the default \(def) tokens, unchecked: this \(backend.displayName) GPU's memory isn't known")
        }

        let targetLabel = isRequestedLimit
            ? "the requested limit of \(target)"
            : (maxPositions > 0 && target == maxPositions ? "the model's \(target)-token maximum" : "the default \(target)")

        if backend == .vulkan, sharedGPUFit(on: capabilities, context: Self.minimumGPUContext) != nil {
            let fitted: Int
            if sharedGPUFit(on: capabilities, context: target) == .whole {
                fitted = target
            } else {
                // Binary search for the largest context <= target that stays wholly in GPU memory (no host spill).
                var lo = 0
                var hi = target / 256
                while lo < hi {
                    let mid = lo + (hi - lo + 1) / 2
                    if sharedGPUFit(on: capabilities, context: mid * 256) == .whole {
                        lo = mid
                    } else {
                        hi = mid - 1
                    }
                }
                if lo * 256 >= min(Self.minimumGPUContext, target) {
                    let largestWhole = lo * 256
                    fitted = largestWhole >= 4096 ? (largestWhole / 4096) * 4096 : largestWhole
                } else {
                    // Even the smallest useful context spills experts to host memory on this shared-memory GPU;
                    // stay bounded by the static default (capped at target) rather than dropping below .auto.
                    let spillCap = min(target, def)
                    fitted = gpuContext(on: backend, capabilities: capabilities, vram: vram, context: nil, defaultContext: spillCap)
                        ?? min(Self.minimumGPUContext, spillCap)
                }
            }
            guard fitted < target else { return (fitted, nil) }
            if let fit = sharedGPUFit(on: capabilities, context: target), let why = fit.refusal {
                return (fitted, "Context is \(fitted) tokens, not \(targetLabel): \(why)")
            }
            let addressable = vram - Self.sharedGPUHeadroom(budget: vram)
            let need = Self.formatMemory(vulkanSharedBytes(context: target)?.whole ?? 0)
            return (fitted, "Context is \(fitted) tokens, not \(targetLabel): the model and its KV caches at \(target) tokens need \(need), more than the \(Self.formatMemory(addressable)) this GPU can address")
        }

        let headroom: UInt64
        var usableVRAM: UInt64
        var cappedBySystemMemory = false
        if backend == .vulkan && capabilities.vulkanSharesSystemMemory {
            headroom = Self.sharedGPUHeadroom(budget: vram)
            usableVRAM = vram > headroom ? vram - headroom : 0
            if capabilities.totalMemoryBytes > 0 {
                let sysUsable = capabilities.totalMemoryBytes > Self.sharedSystemHeadroom
                    ? capabilities.totalMemoryBytes - Self.sharedSystemHeadroom : 0
                if sysUsable < usableVRAM {
                    usableVRAM = sysUsable
                    cappedBySystemMemory = true
                }
            }
        } else {
            headroom = Self.discreteGPUHeadroom
            usableVRAM = vram > headroom ? vram - headroom : 0
        }

        let autoFloor = min(loadContext(on: capabilities, backend: backend), target)
        let headroomFitted: Int
        if estimatedMemoryBytes(on: backend, context: target) <= usableVRAM {
            headroomFitted = target
        } else if let largest = largestGPUContext(on: backend, vram: usableVRAM) {
            let belowTarget = min(largest, target)
            headroomFitted = belowTarget >= 4096 ? (belowTarget / 4096) * 4096 : belowTarget
        } else {
            headroomFitted = 0
        }
        let fitted = max(headroomFitted, autoFloor)

        guard fitted < target else { return (fitted, nil) }
        if cappedBySystemMemory {
            let (sysNeed, overflow) = estimatedMemoryBytes(on: backend, context: target)
                .addingReportingOverflow(Self.sharedSystemHeadroom)
            let need = Self.formatMemory(overflow ? .max : sysNeed)
            return (fitted, "Context is \(fitted) tokens, not \(targetLabel): the model, its KV caches at \(target) tokens, and system headroom need \(need), more than this device's \(Self.formatDeviceMemory(capabilities.totalMemoryBytes)) memory")
        }
        let (needWithHeadroom, overflow) = estimatedMemoryBytes(on: backend, context: target)
            .addingReportingOverflow(headroom)
        let need = Self.formatMemory(overflow ? .max : needWithHeadroom)
        return (fitted, "Context is \(fitted) tokens, not \(targetLabel): the model, its KV caches at \(target) tokens, and headroom need \(need), more than this GPU's \(Self.formatMemory(vram))")
    }

    public func checkCompatibility(
        on capabilities: LLMDeviceCapabilities = .current(),
        preferredBackend: LLMBackendPreference = .auto,
        alreadyDownloaded: Bool = false,
        context: Int? = nil
    ) -> LLMCompatibility {
        // LLM.load refuses such a context, so a yes here would be followed by an invalidInput.
        if let context, maxPositions > 0, context > maxPositions {
            return .unsupported(reason: "\(displayName): a context of \(context) tokens is more than this model's maximum of \(maxPositions) tokens")
        }
        let availList = capabilities.availableBackendNames.joined(separator: ", ")
        let defaultCtx = min(defaultContext(on: capabilities), maxPositions > 0 ? maxPositions : Int.max)

        /// Why a CUDA or Vulkan GPU can't run the model: with `context` set, its caches at that context don't fit; with
        /// none set, not even the smallest context the load falls to does. Nil when it runs. On a Vulkan GPU that
        /// shares system memory, a model whose experts can stay in host memory needs only the rest on the GPU.
        func gpuShortfall(for candidate: LLMBackend) -> String? {
            guard candidate == .cuda || candidate == .vulkan,
                  let vram = capabilities.gpuMemoryBytes,
                  estimatedMemoryBytes > 0,
                  gpuContext(on: candidate, capabilities: capabilities, vram: vram, context: context,
                             defaultContext: defaultCtx) == nil else {
                return nil
            }
            if candidate == .vulkan, sharedGPUFit(on: capabilities, context: Self.minimumGPUContext) != nil {
                let c = context.map { min(max(1, $0), maxPositions > 0 ? maxPositions : Int.max) }
                    ?? min(Self.minimumGPUContext, defaultCtx)
                if let why = sharedGPUFit(on: capabilities, context: c)?.refusal { return why }
            }
            let has = "device has \(Self.formatDeviceMemory(vram))"
            if let context {
                let c = max(1, context)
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
            if let why = gpuShortfall(for: .cuda) { return .unsupported(reason: why) }
            backend = .cuda

        case .vulkan:
            guard capabilities.hasVulkan else {
                return .unsupported(reason: "\(displayName) requested Vulkan, which is not available on this device (available: \(availList))")
            }
            if let why = gpuShortfall(for: .vulkan) { return .unsupported(reason: why) }
            backend = .vulkan

        case .cpu:
            backend = .cpu

        case .gpu:
            if capabilities.hasMetal {
                if let metalRefusal { return .unsupported(reason: metalRefusal) }
                backend = .metal
            } else if capabilities.hasCUDA {
                if let why = gpuShortfall(for: .cuda) { return .unsupported(reason: why) }
                backend = .cuda
            } else if capabilities.hasVulkan {
                if let why = gpuShortfall(for: .vulkan) { return .unsupported(reason: why) }
                backend = .vulkan
            } else {
                return .unsupported(reason: "\(displayName) requested a GPU backend, but no Metal, CUDA, or Vulkan GPU is available on this device")
            }

        case .auto:
            if capabilities.hasMetal {
                backend = metalRefusal == nil ? .metal : .cpu
            } else if capabilities.hasCUDA {
                if gpuShortfall(for: .cuda) != nil {
                    // Discrete GPU VRAM cannot hold the full weights; use CPU when host memory fits.
                    backend = .cpu
                } else {
                    backend = .cuda
                }
            } else if capabilities.hasVulkan && !capabilities.autoSkipsVulkan {
                // A model whose experts can stay in host memory is weighed by `sharedGPUFit` instead of the file size.
                let spills = sharedGPUFit(on: capabilities, context: Self.minimumGPUContext) != nil
                if gpuShortfall(for: .vulkan) != nil
                    || (!spills && LLMVulkanHealth.autoPrefersCPU(fileBytes: approximateBytes,
                                                                  systemMemoryBytes: capabilities.totalMemoryBytes,
                                                                  sharesSystemMemory: capabilities.vulkanSharesSystemMemory)) {
                    backend = .cpu
                } else {
                    backend = .vulkan
                }
            } else {
                backend = .cpu
            }
        }

        if !Self.meetsMinimumMemory(minimumMemoryBytes, capabilities: capabilities) {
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

    /// Whether `capabilities` meets a model's minimum memory, which is what a machine is sold with. Linux and Windows
    /// report less: the integrated GPU's carve-out and the firmware's reservations come off, so a 32GB machine with a
    /// Radeon 780M reads 29.7GiB. A computer within an eighth of the minimum meets it; phones keep the exact figure.
    package static func meetsMinimumMemory(_ minimum: UInt64, capabilities: LLMDeviceCapabilities) -> Bool {
        guard minimum > 0 else { return true }
        let floor = capabilities.isConstrainedMobileOS ? minimum : minimum - minimum / 8
        return capabilities.totalMemoryBytes >= floor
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

    /// The KV cache, RoPE table, and fixed drafter scratch bytes this model's Metal model holds at 4096 tokens, the
    /// smallest context load(path:) runs on the GPU when the caller sets none: LLMMetalBudget's count for the
    /// published file. Zero for a model this catalog doesn't publish, which load(path:) checks from its file.
    package var metalMinimumContextBytes: UInt64 {
        switch id {
        case "diffusion-gemma-26b-nl4", "diffusion-gemma-26b-silver": return 358_612_992
        case "inkling-2-mini", "inkling-2-mini-silver": return 822_083_584
        case "ministral3-3b-nl4", "ministral3-3b-silver": return 438_304_768
        case "muse-glimmer-15": return 138_018_816
        case "muse-glimmer-15-silver": return 264_120_704
        case "qwen35-4b-nl4", "qwen35-4b-silver", "qwen35-9b-nl4", "qwen35-9b-silver": return 152_043_520
        case "qwen4-35b-a3b-nl4", "qwen4-35b-a3b-silver": return 318_062_592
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
