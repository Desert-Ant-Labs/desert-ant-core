import Foundation
import Testing
@testable import Inference
@testable import Voz
#if canImport(CoreML)
import TestSupport
import DesertAnt
#endif

#if canImport(CAntGPU) && canImport(AntKernels) && (os(Linux) || os(Android) || os(Windows)) && (arch(arm64) || arch(x86_64))
import AntKernels

/// F14, as ruled: on a memory warning Voz drops the GPU's encoder and decoder, so their device memory goes, and the CPU
/// kernels encode; the first transcription 10 minutes later walks the GPU entries again, open and self-test.
@Suite(.serialized) struct GPUMemoryWarningTests {
    static let device = RuntimeDevice(backend: "vulkan", vendor: 0x1002, device: 0x15bf, name: "AMD Radeon 780M Graphics",
                                      driverName: "radv", driverVersion: 7, uuid: Array(repeating: 6, count: 16))
    static let entry = RuntimePolicy.Entry(id: "vulkan.exact", backend: .init("vulkan"), numerics: .exact, state: .on, evidence: "test")

    /// An encoding that holds no device and only counts itself alive.
    final class Encoding: AntGPUEncoding, @unchecked Sendable {
        static let lock = NSLock()
        nonisolated(unsafe) static var alive = 0
        let exact = true, maxWindows = 4, streamCount = 1, outWidth = 8
        init() { Self.lock.withLock { Self.alive += 1 } }
        deinit { Self.lock.withLock { Self.alive -= 1 } }
        func encodeBatch(features: UnsafePointer<Float>, melFrames: Int, n: [Int], keys: [Int], out: UnsafeMutablePointer<Float>,
                         started: ((Int) -> Void)?) throws {}
        func progress(stream: Int) -> (count: UInt64, stage: String) { (0, "") }
        func close() {}
        static var count: Int { lock.withLock { alive } }
    }

    final class Opens: @unchecked Sendable {
        let lock = NSLock()
        var count = 0
        var fail = false
    }

    func slot(_ opens: Opens) -> GPUSlot {
        let slot = GPUSlot(device: Self.device, slots: 1, cpuSlots: 0, cpuEvery: nil, decodeBeside: nil)
        slot.start(order: [Self.entry]) { _ in
            let fail = opens.lock.withLock { opens.count += 1; return opens.fail }
            if fail { return nil }
            guard let g = try? GPUEncoder(gpu: Encoding(), device: Self.device, path: "/models/voz/ant/encoder.antk", numerics: .exact,
                                          batch: 1, cpuSlots: 0, melFrames: 1500, mels: 128, width: 8) else { return nil }
            return (g, nil)
        }
        #expect(slot.wait(seconds: 10))
        return slot
    }

    /// Waits up to 5s for `condition`: an encoder goes with its last reference, which a worker thread may hold a moment.
    func eventually(_ condition: () -> Bool) -> Bool {
        let until = Date(timeIntervalSinceNow: 5)
        while !condition(), Date() < until { Thread.sleep(forTimeInterval: 0.01) }
        return condition()
    }

    @Test func aMemoryWarningReleasesTheGPUAndItOpensAgainTenMinutesLater() {
        let opens = Opens()
        let before = Encoding.count
        let slot = slot(opens)
        #expect(slot.encoder != nil && Encoding.count == before + 1)
        let t0 = Date()
        #expect(slot.memoryWarning(now: t0))
        #expect(slot.encoder == nil && slot.isSettled && slot.closedOnMemoryWarning)
        #expect(eventually { Encoding.count == before }, "the GPU encoding is released")
        // A second warning finds nothing to release.
        #expect(!slot.memoryWarning(now: t0))
        slot.reopenIfDue(now: t0.addingTimeInterval(VozMemory.reopenInterval - 1))
        #expect(opens.count == 1 && slot.encoder == nil)
        slot.reopenIfDue(now: t0.addingTimeInterval(VozMemory.reopenInterval))
        #expect(slot.wait(seconds: 10))
        #expect(opens.count == 2 && slot.encoder != nil && !slot.closedOnMemoryWarning)
    }

    /// A walk after a memory warning that opens nothing keeps the CPU kernels and is tried again an interval later.
    @Test func aFailedReopenIsTriedAgainAnIntervalLater() {
        let opens = Opens()
        let slot = slot(opens)
        let t0 = Date()
        #expect(slot.memoryWarning(now: t0))
        opens.lock.withLock { opens.fail = true }
        let t1 = t0.addingTimeInterval(VozMemory.reopenInterval)
        slot.reopenIfDue(now: t1)
        #expect(slot.wait(seconds: 10))
        #expect(opens.count == 2 && slot.encoder == nil && slot.closedOnMemoryWarning)
        slot.reopenIfDue(now: t1.addingTimeInterval(VozMemory.reopenInterval - 1))
        #expect(opens.count == 2)
        opens.lock.withLock { opens.fail = false }
        slot.reopenIfDue(now: t1.addingTimeInterval(VozMemory.reopenInterval))
        #expect(slot.wait(seconds: 10))
        #expect(opens.count == 3 && slot.encoder != nil)
    }

    /// A GPU that failed at run time isn't reopened by the memory warning's timer.
    @Test func onlyAMemoryWarningReopens() {
        let opens = Opens()
        let slot = slot(opens)
        slot.reopenIfDue(now: Date().addingTimeInterval(10 * VozMemory.reopenInterval))
        #expect(opens.count == 1)
    }
}
#endif

#if canImport(CoreML)
/// F14 on Apple platforms: a memory warning drops the narrow decode steps, and the full step decodes every group, until
/// the first transcription 10 minutes later loads them again. Reads Voz's Core ML files from VOZ_COREML_DIR, as
/// CoreMLGoldenTests does for a revision not yet on Hugging Face.
@Suite(.serialized, .enabled(if: environmentVariable("VOZ_COREML_DIR") != nil, "VOZ_COREML_DIR names no model directory"))
struct CoreMLMemoryWarningTests {
    @Test func aMemoryWarningDropsTheNarrowStepsUntilTenMinutesLater() async throws {
        let voz = try Voz(modelDirectory: URL(fileURLWithPath: environmentVariable("VOZ_COREML_DIR")!))
        let steps = await voz.narrowDecodeSteps
        let t0 = Date()
        final class Clock: @unchecked Sendable { let lock = NSLock(); var now = Date() }
        let clock = Clock()
        clock.now = t0
        await voz.setMemoryClock { clock.lock.withLock { clock.now } }
        let samples = [Float](repeating: 0, count: 16_000 * 3)
        let reference = try await voz.transcribe(samples: samples).text
        #expect(await voz.memoryWarning() == (steps > 0))
        #expect(await voz.narrowDecodeSteps == 0)
        clock.lock.withLock { clock.now = t0.addingTimeInterval(VozMemory.reopenInterval - 1) }
        #expect(try await voz.transcribe(samples: samples).text == reference)
        #expect(await voz.narrowDecodeSteps == 0)
        clock.lock.withLock { clock.now = t0.addingTimeInterval(VozMemory.reopenInterval) }
        #expect(try await voz.transcribe(samples: samples).text == reference)
        #expect(await voz.narrowDecodeSteps == steps)
    }
}
#endif
