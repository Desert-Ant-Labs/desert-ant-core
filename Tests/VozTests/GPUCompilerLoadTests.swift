#if canImport(AntKernels) && canImport(CAntGPU) && (os(Linux) || os(Android) || os(Windows)) && (arch(arm64) || arch(x86_64))
import Foundation
import Testing
@testable import Inference
@testable import Voz

/// The Vulkan compiler's load before the first open: on its own thread under the crash guard's marker, tracked so the
/// exit waits for it, and never run on a device the guard has blocked. A load that hangs holds the caller only as long
/// as it waits.
@Suite(.serialized) struct GPUCompilerLoadTests {
    let dir = FileManager.default.temporaryDirectory.appendingPathComponent("compiler-\(UUID().uuidString)")
    let gpu = RuntimeDevice(backend: "vulkan", vendor: 0x10de, device: 0x2b85, name: "RTX 5090", driverName: "NVIDIA",
                            driverVersion: 7, uuid: Array(0..<16))

    var markers: [String] {
        ((try? FileManager.default.contentsOfDirectory(atPath: dir.path)) ?? []).filter { $0.hasPrefix("opening-") }
    }

    @Test func aHungLoadRunsUnderAMarkerAndHoldsTheCallerOnlyUntilItsDeadline() throws {
        defer { try? FileManager.default.removeItem(at: dir) }
        let guardian = RuntimeCrashGuard(directory: dir, sdk: "6.0.1")
        let release = DispatchSemaphore(value: 0)
        let started = Date()
        let load = try #require(GPUOpen.loadCompiler(device: gpu, guardian: guardian) { _ = release.wait(timeout: .now() + 10) })
        #expect(!load.wait(seconds: 0.2))
        #expect(-started.timeIntervalSinceNow < 2)
        // Inside the call: its marker names the device, and the exit would wait for it.
        let names = markers
        #expect(names.count == 1)
        let marker = try JSONDecoder().decode(RuntimeCrashGuard.Marker.self,
                                              from: Data(contentsOf: dir.appendingPathComponent(try #require(names.first))))
        #expect(marker.scope == .init(gpu))
        #expect(!GPUOpen.waitForAll(seconds: 0.05))
        release.signal()
        #expect(load.wait(seconds: 5))
        #expect(markers.isEmpty)
        #expect(GPUOpen.waitForAll(seconds: 5))
    }

    /// A launch that died in the self-test, then a compiler load that returns: the count stands for the self-test.
    @Test func aLoadThatReturnsLeavesTheCountForTheSelfTest() throws {
        defer { try? FileManager.default.removeItem(at: dir) }
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        let m = RuntimeCrashGuard.Marker(format: RuntimeCrashGuard.format, sdk: "6.0.1", process: UUID().uuidString, scope: .init(gpu))
        try JSONEncoder().encode(m).write(to: dir.appendingPathComponent("opening-1-1.json"))
        let guardian = RuntimeCrashGuard(directory: dir, sdk: "6.0.1")
        let load = try #require(GPUOpen.loadCompiler(device: gpu, guardian: guardian) {})
        #expect(load.wait(seconds: 5))
        #expect(guardian.uncleanCounts == [RuntimeCrashGuard.key(.init(gpu)): 1])
    }

    /// The GPU decoder's open builds its pipelines, so it runs under the device's marker like the encoder's open.
    @Test func theGPUDecodersOpenRunsUnderTheDevicesMarker() throws {
        defer { try? FileManager.default.removeItem(at: dir) }
        let guardian = RuntimeCrashGuard(directory: dir, sdk: "6.0.1")
        let inside = GPUOpen.openDecoder(device: gpu, guardian: guardian) { () -> [RuntimeCrashGuard.Scope] in
            markers.compactMap { try? JSONDecoder().decode(RuntimeCrashGuard.Marker.self, from: Data(contentsOf: dir.appendingPathComponent($0))).scope }
        }
        #expect(inside == [.init(gpu)])
        #expect(markers.isEmpty)
    }

    @Test func aDeviceTheGuardBlockedNeverLoadsItsCompiler() throws {
        defer { try? FileManager.default.removeItem(at: dir) }
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        // Two launches that died inside the load, by processes that are gone.
        for n in 1...2 {
            let m = RuntimeCrashGuard.Marker(format: RuntimeCrashGuard.format, sdk: "6.0.1", process: UUID().uuidString, scope: .init(gpu))
            try JSONEncoder().encode(m).write(to: dir.appendingPathComponent("opening-\(n)-1.json"))
        }
        var ran = false
        #expect(GPUOpen.loadCompiler(device: gpu, guardian: RuntimeCrashGuard(directory: dir, sdk: "6.0.1")) { ran = true } == nil)
        #expect(!ran)
        #expect(!GuardedDriverCall.blocked.wait(seconds: 5))
    }
}
#endif
