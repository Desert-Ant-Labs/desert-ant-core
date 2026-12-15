#if canImport(CAntGPU) && canImport(AntKernels) && (os(Linux) || os(Android) || os(Windows)) && (arch(arm64) || arch(x86_64))
import Dispatch
import Foundation
import Testing
@testable import Inference
@testable import Voz

/// While the GPU opens, a recording's first windows go to the CPU kernels at once when every entry the walk can land
/// on gives the CPU kernels' bits (exact numerics), so a short file never waits for a slow open; only a walk that can
/// land on an approximate entry holds the first window, so the same audio gives one transcript however long the open
/// takes (F5).
@Suite(.serialized) struct GPUOpenWaitTests {
    static let device = RuntimeDevice(backend: "vulkan", vendor: 0x1002, device: 0x1114, name: "AMD Radeon(TM) 820M Graphics",
                                      driverName: "AMD proprietary driver", driverVersion: 7, uuid: Array(repeating: 5, count: 16))

    static func vulkan(_ numerics: RuntimePolicy.Numerics) -> RuntimePolicy.Entry {
        .init(id: "vulkan.exact", backend: .init("vulkan"), numerics: numerics, tolerance: 0.99, state: .on, evidence: "test")
    }

    /// How long a window waits at the slot while the open is still running, the open held until the check is done.
    func waited(_ numerics: RuntimePolicy.Numerics) -> Double {
        let slot = GPUSlot(device: Self.device, slots: 4, cpuSlots: 3, cpuEvery: 2, decodeBeside: true)
        let release = DispatchSemaphore(value: 0)
        slot.start(order: [Self.vulkan(numerics)]) { _ in _ = release.wait(timeout: .now() + 10); return nil }
        defer { release.signal() }
        let t0 = Date()
        slot.awaitSelection()
        #expect(!slot.isSettled, "the open was still running")
        return Date().timeIntervalSince(t0)
    }

    @Test func aShortRecordingDuringASlowExactOpenGoesToTheCPUKernelsWithoutWaiting() {
        let saved = GPUOpen.waitSeconds
        GPUOpen.waitSeconds = 0.5
        defer { GPUOpen.waitSeconds = saved }
        #expect(waited(.exact) < 0.05)
        // An approximate entry still holds the first window, up to the bound.
        #expect(waited(.approximate) >= 0.45)
    }

    #if os(Windows)
    /// The Arc 140V's and the Radeon 820M's walks hold only exact entries, so neither waits for its GPU to open.
    @Test func theArc140VAndThe820MNeverHoldAWindowForTheOpen() {
        for (vendor, device, name) in [(UInt32(0x8086), UInt32(0x64a0), "Intel(R) Arc(TM) 140V GPU (16GB)"),
                                       (UInt32(0x1002), UInt32(0x1114), "AMD Radeon(TM) 820M Graphics")] {
            let d = RuntimeDevice(backend: "vulkan", vendor: vendor, device: device, name: name, driverName: "driver",
                                  driverVersion: 7, uuid: Array(repeating: 4, count: 16))
            let order = VozModel.runtimePolicy.plan(for: d).entries.filter { !$0.backend.isCPU }
            #expect(order.map(\.id) == ["vulkan.exact"], "\(name)")
            #expect(!GPUSlot.approximate(after: nil, in: order), "\(name)")
        }
    }
    #endif
}
#endif
