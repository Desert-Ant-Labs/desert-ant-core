#if canImport(CAntGPU)
#if os(Android)
// Not Foundation on Android: it links ICU into the library. The tokenizer and chat templates use the host's regex
// and JSON there instead.
import FoundationEssentials
#else
import Foundation
#endif
#if os(Windows)
import WinSDK
#elseif os(Android)
import Android
#endif

/// The memory a Vulkan GPU can hold, read through the system's Vulkan loader, which the kernels don't report.
enum LLMVulkanMemory {
    static var osAllowsSummedIntegratedHeaps: Bool { LLMDeviceCapabilities.hostOSAllowsSharedVulkanSpill }

    /// Whether `deviceName` is a Linux RADV integrated GPU whose shared-memory spill and summed heaps are measured.
    /// Mesa RADV names every device `"<model> (RADV <chip>)"`; Intel ANV and Windows drivers keep the largest
    /// device-local heap until measured.
    package static func countsEveryHeap(integrated: Bool, deviceName: String,
                                        osAllows: Bool = osAllowsSummedIntegratedHeaps) -> Bool {
        integrated && LLMDeviceCapabilities.isMeasuredSharedVulkanGPU(deviceName: deviceName, osAllows: osAllows)
    }

    /// Picks the heap budget from `(size, flags)` entries (`flags & 1 != 0` marks `VK_MEMORY_HEAP_DEVICE_LOCAL_BIT`):
    /// every heap when `sumAllHeaps` is true, else the largest device-local heap. Nil when the result is zero.
    package static func selectHeapBudget(heaps: [(size: UInt64, flags: UInt32)], sumAllHeaps: Bool) -> UInt64? {
        var largest: UInt64 = 0, all: UInt64 = 0
        for h in heaps {
            if h.flags & 1 != 0 { largest = max(largest, h.size) }
            all &+= h.size
        }
        let bytes = sumAllHeaps ? all : largest
        return bytes > 0 ? bytes : nil
    }

    private typealias CreateInstance = @convention(c) (UnsafeRawPointer, UnsafeRawPointer?, UnsafeMutablePointer<OpaquePointer?>) -> Int32
    private typealias DestroyInstance = @convention(c) (OpaquePointer?, UnsafeRawPointer?) -> Void
    private typealias EnumerateDevices = @convention(c) (OpaquePointer?, UnsafeMutablePointer<UInt32>, UnsafeMutablePointer<OpaquePointer?>?) -> Int32
    private typealias DeviceQuery = @convention(c) (OpaquePointer?, UnsafeMutableRawPointer) -> Void

    /// The GPU memory a model can take on the GPU named `deviceName`, the device the kernels open: its largest
    /// device-local heap, or on Linux for an integrated GPU, every heap, as the kernels' own budget counts them (vkl.c).
    /// RADV on a Radeon 780M with a 1GiB carve-out and a 14.8GiB GTT reports 10.6GiB of it as device local and the
    /// rest as a host heap, and a model there takes 13.3GiB. Windows drivers split an integrated GPU's memory into heaps
    /// the same way, but whether a model can outgrow the device-local one there isn't measured, so Windows keeps it.
    /// Nil when the loader, the device or its memory can't be read.
    static func budgetBytes(deviceName: String) -> UInt64? {
        #if os(Windows)
        guard let lib = LoadLibraryA("vulkan-1.dll") else { return nil }
        defer { FreeLibrary(lib) }
        func sym(_ name: String) -> UnsafeMutableRawPointer? {
            GetProcAddress(lib, name).map { unsafeBitCast($0, to: UnsafeMutableRawPointer.self) }
        }
        #else
        guard let lib = dlopen("libvulkan.so.1", RTLD_NOW | RTLD_LOCAL) ?? dlopen("libvulkan.so", RTLD_NOW | RTLD_LOCAL)
        else { return nil }
        defer { dlclose(lib) }
        func sym(_ name: String) -> UnsafeMutableRawPointer? { dlsym(lib, name) }
        #endif
        guard let create = sym("vkCreateInstance"), let destroy = sym("vkDestroyInstance"),
              let enumerate = sym("vkEnumeratePhysicalDevices"), let properties = sym("vkGetPhysicalDeviceProperties"),
              let memory = sym("vkGetPhysicalDeviceMemoryProperties") else { return nil }
        let createInstance = unsafeBitCast(create, to: CreateInstance.self)
        let destroyInstance = unsafeBitCast(destroy, to: DestroyInstance.self)
        let enumerateDevices = unsafeBitCast(enumerate, to: EnumerateDevices.self)
        let getProperties = unsafeBitCast(properties, to: DeviceQuery.self)
        let getMemory = unsafeBitCast(memory, to: DeviceQuery.self)

        // VkInstanceCreateInfo: sType 1 (VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO), everything else zero.
        var info = [UInt8](repeating: 0, count: 64)
        info[0] = 1
        var instance: OpaquePointer?
        guard info.withUnsafeBytes({ createInstance($0.baseAddress!, nil, &instance) }) == 0, let instance else { return nil }
        defer { destroyInstance(instance, nil) }
        var count: UInt32 = 0
        guard enumerateDevices(instance, &count, nil) == 0, count > 0 else { return nil }
        var devices = [OpaquePointer?](repeating: nil, count: Int(count))
        guard enumerateDevices(instance, &count, &devices) == 0 else { return nil }

        for device in devices.prefix(Int(count)) {
            // VkPhysicalDeviceProperties: five UInt32s, the fifth the device type (1 is integrated), then
            // char deviceName[256].
            var props = [UInt8](repeating: 0, count: 1024)
            props.withUnsafeMutableBytes { getProperties(device, $0.baseAddress!) }
            let nameBytes = props[20..<276].prefix { $0 != 0 }
            guard String(decoding: nameBytes, as: UTF8.self) == deviceName else { continue }
            let integrated = props.withUnsafeBytes { $0.loadUnaligned(fromByteOffset: 16, as: UInt32.self) } == 1
            // VkPhysicalDeviceMemoryProperties: memoryTypeCount, 32 types of 8 bytes, memoryHeapCount at 260, then
            // 16 heaps of 16 bytes from 264 (a UInt64 size and UInt32 flags; bit 0 is device local).
            var mem = [UInt8](repeating: 0, count: 520)
            mem.withUnsafeMutableBytes { getMemory(device, $0.baseAddress!) }
            return mem.withUnsafeBytes { raw -> UInt64? in
                let count = min(16, Int(raw.loadUnaligned(fromByteOffset: 260, as: UInt32.self)))
                var heaps: [(size: UInt64, flags: UInt32)] = []
                heaps.reserveCapacity(count)
                for i in 0..<count {
                    let size = raw.loadUnaligned(fromByteOffset: 264 + 16 * i, as: UInt64.self)
                    let flags = raw.loadUnaligned(fromByteOffset: 272 + 16 * i, as: UInt32.self)
                    heaps.append((size, flags))
                }
                let sumAll = Self.countsEveryHeap(integrated: integrated, deviceName: deviceName)
                return Self.selectHeapBudget(heaps: heaps, sumAllHeaps: sumAll)
            }
        }
        return nil
    }
}
#endif
