#if !os(WASI)
import Foundation
import Testing
@testable import Inference

/// Each vendor's driver check over a file system laid out under a temporary root, the way the hosts it runs on lay
/// theirs out: a Radeon 780M on Ubuntu, an Arc 140V on Windows, an Adreno on Android.
struct RuntimeDriversTests {
    let root = FileManager.default.temporaryDirectory.appendingPathComponent("drivers-\(UInt32.random(in: 0...UInt32.max))")

    func write(_ path: String, _ text: String = "") throws {
        let url = root.appendingPathComponent(path)
        try FileManager.default.createDirectory(at: url.deletingLastPathComponent(), withIntermediateDirectories: true)
        try Data(text.utf8).write(to: url)
    }

    @Test func linuxNeedsTheVendorsRenderNodeAndItsVulkanManifest() throws {
        defer { try? FileManager.default.removeItem(at: root) }
        let r = root.path + "/"
        try write("sys/class/drm/card1/device/vendor", "0x8086\n")
        try write("sys/class/drm/renderD128/device/vendor", "0x1002\n")
        #expect(!RuntimeDrivers.linux(vendor: 0x1002, root: r))
        try write("usr/share/vulkan/icd.d/radeon_icd.x86_64.json")
        try write("usr/share/vulkan/icd.d/intel_icd.x86_64.json")
        #expect(RuntimeDrivers.linux(vendor: 0x1002, root: r))
        // Intel's manifest is there, but its only device node is a card, not a render node.
        #expect(!RuntimeDrivers.linux(vendor: 0x8086, root: r))
        try write("sys/class/drm/renderD129/device/vendor", "0x8086\n")
        #expect(RuntimeDrivers.linux(vendor: 0x8086, root: r))
        #expect(!RuntimeDrivers.linux(vendor: 0x10de, root: r))
    }

    @Test func windowsLooksForTheVendorsVulkanDriverInTheDriverStore() throws {
        defer { try? FileManager.default.removeItem(at: root) }
        #expect(!RuntimeDrivers.windows(vendor: 0x8086, systemRoot: root.path))
        try write("System32/DriverStore/FileRepository/iigd_dch.inf_amd64_75cfbb8100b466fa/igvk64.dll")
        #expect(RuntimeDrivers.windows(vendor: 0x8086, systemRoot: root.path))
        #expect(!RuntimeDrivers.windows(vendor: 0x1002, systemRoot: root.path))
        try write("System32/amdvlk64.dll")
        #expect(RuntimeDrivers.windows(vendor: 0x1002, systemRoot: root.path))
    }

    @Test func androidLooksForAVendorVulkanHAL() throws {
        defer { try? FileManager.default.removeItem(at: root) }
        try write("vendor/lib64/hw/gralloc.default.so")
        #expect(!RuntimeDrivers.android(root: root.path + "/"))
        try write("vendor/lib64/hw/vulkan.adreno.so")
        #expect(RuntimeDrivers.android(root: root.path + "/"))
    }

    /// The five vendors the policy names have a check; any other vendor still has none.
    @Test func everyPolicyVendorHasACheck() {
        for vendor: UInt32 in [0x10de, 0x1002, 0x8086, 0x5143, 0x144d] { #expect(RuntimeDrivers.present(vendor: vendor) != nil) }
        #expect(RuntimeDrivers.present(vendor: 0x13b5) == nil)
        #if !os(Android)
        #expect(RuntimeDrivers.present(vendor: 0x5143) == false && RuntimeDrivers.present(vendor: 0x144d) == false)
        #endif
        #if !os(Linux) && !os(Windows)
        #expect(RuntimeDrivers.present(vendor: 0x1002) == false && RuntimeDrivers.present(vendor: 0x8086) == false)
        #endif
    }
}
#endif
