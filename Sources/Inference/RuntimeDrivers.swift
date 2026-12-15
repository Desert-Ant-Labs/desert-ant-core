// Whether a GPU vendor's driver is installed, found from its files without loading Vulkan, CUDA or the driver.
#if os(Android) || os(WASI)
import FoundationEssentials
#else
import Foundation
#endif

public enum RuntimeDrivers {
    /// Whether `vendor`'s driver is installed here: nil for a vendor with no check (see `listsUnchecked`).
    public static func present(vendor: UInt32) -> Bool? {
        switch vendor {
        case 0x10de: nvidia
        case 0x1002: amd
        case 0x8086: intel
        case 0x5143: qualcomm
        case 0x144d: samsung
        default: nil
        }
    }

    /// Whether a vendor with no check gets its devices listed. Never in a release build: a new vendor's entry lands
    /// with its check. Debug and bench builds, where VOZ_GPU_POLICY replaces the compiled policy, list it, so a test can
    /// turn any GPU on.
    public static let listsUnchecked: Bool = {
        #if DEBUG || DESERTANT_BENCH
        return true
        #else
        return false
        #endif
    }()

    /// NVIDIA's device nodes or driver files on Linux (WSL's included), its driver DLLs on Windows; nowhere else.
    static let nvidia: Bool = {
        #if os(Linux)
        return ["/dev/nvidiactl", "/dev/nvidia0", "/proc/driver/nvidia/version", "/usr/lib/wsl/lib/libnvidia-ml.so.1"]
            .contains { FileManager.default.fileExists(atPath: $0) }
        #elseif os(Windows)
        let system = (ProcessInfo.processInfo.environment["SystemRoot"] ?? "C:\\Windows") + "\\System32\\"
        return ["nvapi64.dll", "nvcuda.dll"].contains { FileManager.default.fileExists(atPath: system + $0) }
        #else
        return false
        #endif
    }()

    static let amd = desktop(vendor: 0x1002)
    static let intel = desktop(vendor: 0x8086)
    static let qualcomm = soc()
    static let samsung = soc()

    /// AMD's and Intel's Vulkan drivers: on Linux, a render node of the vendor's PCI device and the vendor's Vulkan
    /// driver manifest; on Windows, the vendor's Vulkan driver in the driver store; nowhere else.
    static func desktop(vendor: UInt32) -> Bool {
        #if os(Linux)
        return linux(vendor: vendor, root: "/")
        #elseif os(Windows)
        return windows(vendor: vendor, systemRoot: ProcessInfo.processInfo.environment["SystemRoot"] ?? "C:\\Windows")
        #else
        return false
        #endif
    }

    /// Qualcomm's and Samsung's Vulkan drivers, on Android only. The system's Vulkan driver there is the SoC vendor's
    /// own, so an installed Vulkan HAL is the check for both, and the listing finds only the SoC's GPU.
    static func soc() -> Bool {
        #if os(Android)
        return android(root: "/")
        #else
        return false
        #endif
    }

    /// The Vulkan driver manifests (ICDs) Mesa and the vendors install, by vendor, as file name prefixes.
    static let manifests: [UInt32: [String]] = [0x1002: ["radeon_icd", "amd_icd", "amd_pro_icd"], 0x8086: ["intel_icd", "intel_hasvk_icd"]]

    /// Linux under `root`: a /sys/class/drm render node whose PCI vendor is `vendor`, and its driver's manifest in one
    /// of the Vulkan loader's system directories.
    static func linux(vendor: UInt32, root: String) -> Bool {
        guard let prefixes = manifests[vendor] else { return false }
        let fm = FileManager.default, drm = root + "sys/class/drm/"
        let hex = String(vendor, radix: 16), id = "0x" + String(repeating: "0", count: max(0, 4 - hex.count)) + hex
        let device = ((try? fm.contentsOfDirectory(atPath: drm)) ?? []).contains { node in
            guard node.hasPrefix("renderD"), let data = fm.contents(atPath: drm + node + "/device/vendor") else { return false }
            return String(decoding: data, as: UTF8.self).split(whereSeparator: \.isWhitespace).first?.lowercased() == id
        }
        return device && ["etc/vulkan/icd.d/", "usr/share/vulkan/icd.d/", "usr/local/share/vulkan/icd.d/"].contains { dir in
            ((try? fm.contentsOfDirectory(atPath: root + dir)) ?? []).contains { f in
                f.hasSuffix(".json") && prefixes.contains { f.hasPrefix($0) }
            }
        }
    }

    /// The Vulkan driver DLLs on Windows, by vendor.
    static let windowsDrivers: [UInt32: String] = [0x1002: "amdvlk64.dll", 0x8086: "igvk64.dll"]

    /// Windows under `systemRoot`: the vendor's Vulkan driver in System32 or in a package of the driver store.
    static func windows(vendor: UInt32, systemRoot: String) -> Bool {
        guard let dll = windowsDrivers[vendor] else { return false }
        let fm = FileManager.default, system = systemRoot + "/System32/", store = system + "DriverStore/FileRepository/"
        if fm.fileExists(atPath: system + dll) { return true }
        return ((try? fm.contentsOfDirectory(atPath: store)) ?? []).contains { fm.fileExists(atPath: store + $0 + "/" + dll) }
    }

    /// Android under `root`: a Vulkan HAL the vendor ships (vulkan.adreno.so on an Adreno).
    static func android(root: String) -> Bool {
        let fm = FileManager.default
        return ["vendor/lib64/hw/", "vendor/lib/hw/"].contains { dir in
            ((try? fm.contentsOfDirectory(atPath: root + dir)) ?? []).contains { $0.hasPrefix("vulkan.") && $0.hasSuffix(".so") }
        }
    }
}
