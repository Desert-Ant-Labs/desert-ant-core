#if canImport(CAntGPU)
import Foundation
#if os(Windows)
import WinSDK
#endif

/// The device-local memory of a Vulkan GPU, read through the system's Vulkan loader, which the kernels don't report.
enum LLMVulkanMemory {
    private typealias CreateInstance = @convention(c) (UnsafeRawPointer, UnsafeRawPointer?, UnsafeMutablePointer<OpaquePointer?>) -> Int32
    private typealias DestroyInstance = @convention(c) (OpaquePointer?, UnsafeRawPointer?) -> Void
    private typealias EnumerateDevices = @convention(c) (OpaquePointer?, UnsafeMutablePointer<UInt32>, UnsafeMutablePointer<OpaquePointer?>?) -> Int32
    private typealias DeviceQuery = @convention(c) (OpaquePointer?, UnsafeMutableRawPointer) -> Void

    /// The largest device-local heap of the GPU named `deviceName`, the device the kernels open; nil when the loader,
    /// the device or its memory can't be read.
    static func deviceLocalBytes(deviceName: String) -> UInt64? {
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
            // VkPhysicalDeviceProperties: five UInt32s, then char deviceName[256].
            var props = [UInt8](repeating: 0, count: 1024)
            props.withUnsafeMutableBytes { getProperties(device, $0.baseAddress!) }
            let nameBytes = props[20..<276].prefix { $0 != 0 }
            guard String(decoding: nameBytes, as: UTF8.self) == deviceName else { continue }
            // VkPhysicalDeviceMemoryProperties: memoryTypeCount, 32 types of 8 bytes, memoryHeapCount at 260, then
            // 16 heaps of 16 bytes from 264 (a UInt64 size and UInt32 flags; bit 0 is device local).
            var mem = [UInt8](repeating: 0, count: 520)
            mem.withUnsafeMutableBytes { getMemory(device, $0.baseAddress!) }
            return mem.withUnsafeBytes { raw -> UInt64? in
                let heaps = min(16, Int(raw.loadUnaligned(fromByteOffset: 260, as: UInt32.self)))
                var largest: UInt64 = 0
                for i in 0..<heaps {
                    let size = raw.loadUnaligned(fromByteOffset: 264 + 16 * i, as: UInt64.self)
                    let flags = raw.loadUnaligned(fromByteOffset: 272 + 16 * i, as: UInt32.self)
                    if flags & 1 != 0 { largest = max(largest, size) }
                }
                return largest > 0 ? largest : nil
            }
        }
        return nil
    }
}
#endif
