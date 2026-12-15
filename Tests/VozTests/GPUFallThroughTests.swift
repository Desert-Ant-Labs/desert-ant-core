#if os(Windows) && canImport(AntKernels) && (arch(arm64) || arch(x86_64))
import AudioIO
import Foundation
import Testing
@testable import Voz

/// Voz.transcribe's move off a GPU the policy planned that then failed: while the GPU may still open, calls run on the
/// pipeline Voz loaded; the first call after the GPU settled without an entry runs on the CPU kernels rebuilt in their
/// own layout, releases the pipeline it held, and gives the transcript a `.cpuOnly` load gives. Needs the Ant set in
/// VOZ_MODEL_DIR and a speech clip in VOZ_CLIP.
struct GPUFallThroughTests {
    static let env = ProcessInfo.processInfo.environment

    final class GPU: @unchecked Sendable {
        let lock = NSLock()
        var failed = false, rebuilds = 0
    }

    final class Trims: @unchecked Sendable {
        let lock = NSLock()
        private var log: [Bool] = []
        func add(engineGone: Bool) { lock.withLock { log.append(engineGone) } }
        var seen: [Bool] { lock.withLock { log } }
    }

    /// Whether the engine Voz loaded is still alive; only watched, never used.
    final class Watched: @unchecked Sendable {
        weak var engine: AntEngine?
    }

    @Test(.enabled(if: env["VOZ_MODEL_DIR"] != nil && env["VOZ_CLIP"] != nil))
    func aTranscriptionAfterTheGPUFailedRunsOnTheCPUKernelsAndReleasesTheOldPipeline() async throws {
        let directory = URL(fileURLWithPath: Self.env["VOZ_MODEL_DIR"]!)
        let samples = Array(try await AudioIO.decode(path: Self.env["VOZ_CLIP"]!, sampleRate: 16_000).prefix(16_000 * 30))
        let cpu = try await Voz(modelDirectory: directory, computeUnits: .cpuOnly).transcribe(samples: samples)

        let gpu = GPU()
        let first = Watched()
        let voz: Voz
        do {
            let (assets, engine, buffers) = try Voz.antKernels(directory, computeUnits: .cpuOnly)
            first.engine = engine
            voz = Voz(assets: assets, engine: engine, buffers: buffers, gpuFallThrough: .after(
                // Holds the engine, as the policy's own check does (`engine.gpuDidNotOpen`).
                gpuFailed: { _ = engine; return gpu.lock.withLock { gpu.failed } },
                cpuKernels: {
                    gpu.lock.withLock { gpu.rebuilds += 1 }
                    return try Voz.cpuKernelsPipeline(directory)
                },
                say: { _ in }))
        }

        // The GPU may still open: the loaded pipeline runs the call and stays.
        _ = try await voz.transcribe(samples: samples)
        #expect(first.engine != nil)
        #expect(gpu.lock.withLock { gpu.rebuilds } == 0)

        // The GPU settled without an entry: this call moves, completes on the CPU kernels, and lets the old pipeline go,
        // engine and all, before the heap is trimmed, so the trim hands its memory back.
        gpu.lock.withLock { gpu.failed = true }
        let trims = Trims()
        let moved = try await GPUTestHooks.$beforeTrim.withValue({ trims.add(engineGone: first.engine == nil) }) {
            try await voz.transcribe(samples: samples)
        }
        #expect(gpu.lock.withLock { gpu.rebuilds } == 1)
        #expect(trims.seen == [true], "the failed engine was still alive at the trim: \(trims.seen)")
        #expect(first.engine == nil, "the pipeline Voz held before the move is still alive")
        #expect(moved.text == cpu.text)
        #expect(moved.words.map(\.text) == cpu.words.map(\.text))

        // The move happens once.
        _ = try await voz.transcribe(samples: samples)
        #expect(gpu.lock.withLock { gpu.rebuilds } == 1)
    }
}
#endif
