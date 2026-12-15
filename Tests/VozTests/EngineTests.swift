import Foundation
import Inference
import Testing
@testable import Voz

// The seam the browser and the Neural Engine share, tested with an engine that
// is neither: the pipeline's ownership of its buffers does not depend on which
// runtime is underneath, and that is the part a wasm host cannot check for us.

// Real window length, toy tensors: the boundary search looks three seconds
// back from a window's end, so a window has to be longer than that even when
// the model behind it is a stub.
private let smallGeometry = """
{"sample_rate":16000,"hop_length":160,"n_samples":240000,"n_rows":12,"n_mels":2,
 "n_fft":160,"preemph":0.97,"n_padded_samples":240480,"valid_frames":11,
 "enc_frames":2,"joint_hidden":2,"pred_hidden":2,"pred_layers":1,
 "vocab_size":1,"blank_idx":1,"durations":[1],"decode_width":2}
"""

private final class TestEngine: Engine, @unchecked Sendable {
    let decodeLanes = 1
    let encodeBatch = 3
    let encodeDepth: Int
    let reducesInGraph = true
    let decodeRunsBesideEncoder = false
    var active = 0
    var peak = 0
    var failNext = false

    init(encodeDepth: Int = 1) { self.encodeDepth = encodeDepth }

    func encode(slot: Int, lanes: Int, buffers: PipelineBuffers,
                isolation: isolated (any Actor)?) async throws {
        active += 1
        peak = max(peak, active)
        defer { active -= 1 }
        // Suspends where a real dispatch does, which is where two
        // transcriptions would interleave into one set of buffers.
        try await Task.sleep(nanoseconds: 1_000_000)
        if failNext {
            failNext = false
            throw VozError.invalidModel("test failure")
        }
    }
    func runDecodeStep(embed: Buffer, hIn: Buffer, cIn: Buffer, encStep: Buffer,
                       logits: Buffer, tok: inout [Int32], dur: inout [Int32],
                       hOut: Buffer, cOut: Buffer, activeLanes: [Int],
                       isolation: isolated (any Actor)?) async throws {
        tok = [1, 1]
        dur = [0, 0]
    }
}

@Test func aTranscriptionOwnsThePipelineUntilItsLastAwait() async throws {
    let assets = try Assets(meta: Data(smallGeometry.utf8), vocab: Data("[\"word\"]".utf8),
                            embeddingBytes: Data(repeating: 0, count: 8))
    let engine = TestEngine()
    let buffers = try PipelineBuffers(configuration: assets.configuration, lanes: 1,
                                      batch: engine.encodeBatch, depth: engine.encodeDepth)
    let voz = Voz(assets: assets, engine: engine, buffers: buffers)

    // A failed run must release the pipeline rather than wedge it.
    engine.failNext = true
    await #expect(throws: VozError.self) {
        try await voz.transcribe(samples: [Float](repeating: 0, count: 240_000))
    }

    try await withThrowingTaskGroup(of: Void.self) { group in
        for _ in 0..<4 {
            group.addTask {
                _ = try await voz.transcribe(samples: [Float](repeating: 0, count: 240_000))
            }
        }
        try await group.waitForAll()
    }
    #expect(engine.peak == 1, "two transcriptions must never share the buffers")
}

/// An engine that finishes its batches in the wrong order on purpose.
private final class ShuffledEngine: Engine, @unchecked Sendable {
    let decodeLanes = 1
    let encodeBatch = 1
    let encodeDepth = 4
    let reducesInGraph = true
    let decodeRunsBesideEncoder = false
    private let lock = NSLock()
    private var _order: [Int] = []
    var order: [Int] { lock.lock(); defer { lock.unlock() }; return _order }

    private func note(_ slot: Int) { lock.lock(); _order.append(slot); lock.unlock() }

    func encode(slot: Int, lanes: Int, buffers: PipelineBuffers,
                isolation: isolated (any Actor)?) async throws {
        // Later slots return first, which is what a runtime placing requests
        // over two engines does to a pipeline that assumes arrival order.
        try await Task.sleep(nanoseconds: UInt64(4 - slot) * 2_000_000)
        note(slot)
    }

    func runDecodeStep(embed: Buffer, hIn: Buffer, cIn: Buffer, encStep: Buffer,
                       logits: Buffer, tok: inout [Int32], dur: inout [Int32],
                       hOut: Buffer, cOut: Buffer, activeLanes: [Int],
                       isolation: isolated (any Actor)?) async throws {
        // Blank everywhere, so the decode ends the window rather than emitting.
        tok = [1, 1]
        dur = [0, 0]
    }
}

@Test func windowsReachTheDecodeInOrderHoweverTheyLand() async throws {
    let assets = try Assets(meta: Data(smallGeometry.utf8), vocab: Data("[\"word\"]".utf8),
                            embeddingBytes: Data(repeating: 0, count: 8))
    let engine = ShuffledEngine()
    let buffers = try PipelineBuffers(configuration: assets.configuration, lanes: 1,
                                      batch: engine.encodeBatch, depth: engine.encodeDepth)
    let voz = Voz(assets: assets, engine: engine, buffers: buffers)
    // Four windows of audio, so the encodes genuinely overlap at depth four.
    _ = try await voz.transcribe(samples: [Float](repeating: 0, count: 960_000))
    #expect(engine.order.count > 1, "the encodes should have overlapped")
    #expect(engine.order != engine.order.sorted(), "and finished out of order")
}

/// An engine that encodes the way the Ant Kernels and Core ML do: synchronously, never suspending, so it
/// never sees a cancellation itself. Its first encode cancels the transcription it is handed.
private final class CancellingEngine: Engine, @unchecked Sendable {
    let decodeLanes = 1
    let encodeBatch = 1
    let encodeDepth: Int
    let reducesInGraph = true
    let decodeRunsBesideEncoder = false
    private let lock = NSLock()
    private var _calls = 0
    private var _cancelling: Task<Voz.Result, Error>?
    var calls: Int { lock.lock(); defer { lock.unlock() }; return _calls }

    init(encodeDepth: Int) { self.encodeDepth = encodeDepth }

    /// The transcription the first encode cancels, so cancellation lands between one window's encode and the next on
    /// every platform, whatever the scheduler: WASI's single thread never reaches a cancel issued from another task
    /// while an engine like this holds it.
    func cancelOnFirstEncode(_ task: Task<Voz.Result, Error>) { lock.withLock { _cancelling = task } }

    func encode(slot: Int, lanes: Int, buffers: PipelineBuffers,
                isolation: isolated (any Actor)?) async throws {
        let first = lock.withLock { _calls += 1; return _calls == 1 }
        guard first else { return }
        // The task is handed over right after it is made; a thread that gets here sooner waits that long.
        while true {
            if let task = lock.withLock({ _cancelling }) { task.cancel(); return }
        }
    }

    func runDecodeStep(embed: Buffer, hIn: Buffer, cIn: Buffer, encStep: Buffer,
                       logits: Buffer, tok: inout [Int32], dur: inout [Int32],
                       hOut: Buffer, cOut: Buffer, activeLanes: [Int],
                       isolation: isolated (any Actor)?) async throws {
        tok = [1, 1]
        dur = [0, 0]
    }
}

/// A transcription cancelled during an encode throws CancellationError at the next batch on an engine that never
/// suspends, as Core ML's does on its own, and the instance transcribes again afterwards.
@Test(arguments: [1, 2])
func cancellingStopsAnEngineThatNeverSuspends(depth: Int) async throws {
    let assets = try Assets(meta: Data(smallGeometry.utf8), vocab: Data("[\"word\"]".utf8),
                            embeddingBytes: Data(repeating: 0, count: 8))
    let engine = CancellingEngine(encodeDepth: depth)
    let buffers = try PipelineBuffers(configuration: assets.configuration, lanes: 1,
                                      batch: engine.encodeBatch, depth: engine.encodeDepth)
    let voz = Voz(assets: assets, engine: engine, buffers: buffers)
    // Ten minutes: about 40 windows.
    let samples = [Float](repeating: 0, count: 16_000 * 600)
    let task = Task { try await voz.transcribe(samples: samples) }
    engine.cancelOnFirstEncode(task)
    await #expect(throws: CancellationError.self) { try await task.value }
    let encoded = engine.calls
    #expect(encoded <= depth, "stopped after \(encoded) windows")
    _ = try await voz.transcribe(samples: [Float](repeating: 0, count: 240_000))
    #expect(engine.calls > encoded)
}

#if canImport(CoreML) || (canImport(AntKernels) && (os(Linux) || os(Android) || os(Windows)) && (arch(arm64) || arch(x86_64)))
/// An empty audio file throws VozError.invalidAudio saying so, on every platform's decoder.
@Test func anEmptyAudioFileIsInvalidAudio() async throws {
    let assets = try Assets(meta: Data(smallGeometry.utf8), vocab: Data("[\"word\"]".utf8),
                            embeddingBytes: Data(repeating: 0, count: 8))
    let engine = CancellingEngine(encodeDepth: 1)
    let buffers = try PipelineBuffers(configuration: assets.configuration, lanes: 1,
                                      batch: engine.encodeBatch, depth: engine.encodeDepth)
    let voz = Voz(assets: assets, engine: engine, buffers: buffers)
    let empty = FileManager.default.temporaryDirectory.appendingPathComponent("voz-empty-\(UInt32.random(in: 0...UInt32.max)).wav")
    try Data().write(to: empty)
    defer { try? FileManager.default.removeItem(at: empty) }
    await #expect { _ = try await voz.transcribe(empty) } throws: { error in
        guard case VozError.invalidAudio(let m) = error else { return false }
        return m == "\(empty.path) is empty"
    }
    #expect(engine.calls == 0)
}
#endif

/// An engine whose calls return at once and never suspend, as a synchronous host's do.
private final class SynchronousEngine: Engine, @unchecked Sendable {
    let decodeLanes = 1
    let encodeBatch = 1
    let encodeDepth = 1
    let reducesInGraph = true
    let decodeRunsBesideEncoder = false

    func encode(slot: Int, lanes: Int, buffers: PipelineBuffers,
                isolation: isolated (any Actor)?) async throws {}

    func runDecodeStep(embed: Buffer, hIn: Buffer, cIn: Buffer, encStep: Buffer,
                       logits: Buffer, tok: inout [Int32], dur: inout [Int32],
                       hOut: Buffer, cOut: Buffer, activeLanes: [Int],
                       isolation: isolated (any Actor)?) async throws {
        tok = [1, 1]
        dur = [0, 0]
    }
}

/// Long files on an engine that never suspends, two at once, run to the end. On wasm, where an await that doesn't
/// suspend nests the stack, a 10-minute file used to overflow it and overwrite the heap.
@Test func longFilesOnAnEngineThatNeverSuspendsRunToTheEnd() async throws {
    try await withThrowingTaskGroup(of: Void.self) { group in
        for _ in 0..<2 {
            group.addTask {
                let assets = try Assets(meta: Data(smallGeometry.utf8), vocab: Data("[\"word\"]".utf8),
                                        embeddingBytes: Data(repeating: 0, count: 8))
                let engine = SynchronousEngine()
                let buffers = try PipelineBuffers(configuration: assets.configuration, lanes: 1,
                                                  batch: engine.encodeBatch, depth: engine.encodeDepth)
                let voz = Voz(assets: assets, engine: engine, buffers: buffers)
                let result = try await voz.transcribe(samples: [Float](repeating: 0, count: 16_000 * 1200))
                #expect(result.duration == 1200)
            }
        }
        try await group.waitForAll()
    }
}

/// A device decode that fails every time, as a lost GPU does.
private final class FailingDeviceDecoder: DeviceDecoder {
    private let lock = NSLock()
    private var _calls = 0
    var calls: Int { lock.lock(); defer { lock.unlock() }; return _calls }

    func decode(projections: UnsafePointer<Element>, frames: Int, valid: [Int], blank: Int, durations: [Int]) throws
        -> (tokens: [[Int]], frames: [[Int]], ends: [[Int]]) {
        lock.withLock { _calls += 1 }
        throw VozError.invalidModel("device lost")
    }
}

/// An engine whose policy picks the device decode, which then fails.
private final class DeviceDecodeEngine: Engine, @unchecked Sendable {
    let decodeLanes = 1
    let encodeBatch = 1
    let encodeDepth = 1
    let reducesInGraph = true
    let decodeRunsBesideEncoder = false
    let device = FailingDeviceDecoder()
    var deviceDecoder: DeviceDecoder? { device }
    private let lock = NSLock()
    private var _steps = 0
    var steps: Int { lock.lock(); defer { lock.unlock() }; return _steps }

    func encode(slot: Int, lanes: Int, buffers: PipelineBuffers,
                isolation: isolated (any Actor)?) async throws {}

    func runDecodeStep(embed: Buffer, hIn: Buffer, cIn: Buffer, encStep: Buffer,
                       logits: Buffer, tok: inout [Int32], dur: inout [Int32],
                       hOut: Buffer, cOut: Buffer, activeLanes: [Int],
                       isolation: isolated (any Actor)?) async throws {
        lock.withLock { _steps += 1 }
        tok = [1, 1]
        dur = [0, 0]
    }
}

@Test func aFailedDeviceDecodeLeavesTheCPUDecoding() async throws {
    let assets = try Assets(meta: Data(smallGeometry.utf8), vocab: Data("[\"word\"]".utf8),
                            embeddingBytes: Data(repeating: 0, count: 8))
    let engine = DeviceDecodeEngine()
    let buffers = try PipelineBuffers(configuration: assets.configuration, lanes: 1,
                                      batch: engine.encodeBatch, depth: engine.encodeDepth)
    let voz = Voz(assets: assets, engine: engine, buffers: buffers)
    _ = try await voz.transcribe(samples: [Float](repeating: 0, count: 240_000))
    #expect(engine.steps > 0, "the CPU decodes the group the device failed")
    _ = try await voz.transcribe(samples: [Float](repeating: 0, count: 240_000))
    #expect(engine.device.calls == 1, "and the device decode is not tried again")
}

/// A GPU that takes two windows to open: its slots' first windows go to the CPU kernels meanwhile, as AntEncoders does.
private final class SlowGPUEngine: Engine, @unchecked Sendable {
    let decodeLanes = 1
    let encodeBatch = 1
    let encodeDepth: Int
    let reducesInGraph = true
    let decodeRunsBesideEncoder = false
    private let lock = NSLock()
    private var calls = 0
    private var placed: [Int: String] = [:]

    init(encodeDepth: Int) { self.encodeDepth = encodeDepth }

    func encode(slot: Int, lanes: Int, buffers: PipelineBuffers,
                isolation: isolated (any Actor)?) async throws {
        lock.withLock {
            calls += 1
            placed[slot] = calls <= 2 ? "cpu-opening" : "gpu-fake-exact"
        }
    }

    func encodedOn(slot: Int) -> String? { lock.withLock { placed[slot] } }

    func runDecodeStep(embed: Buffer, hIn: Buffer, cIn: Buffer, encStep: Buffer,
                       logits: Buffer, tok: inout [Int32], dur: inout [Int32],
                       hOut: Buffer, cOut: Buffer, activeLanes: [Int],
                       isolation: isolated (any Actor)?) async throws {
        tok = [1, 1]
        dur = [0, 0]
    }
}

/// The transcription's record says where each window was encoded: the CPU kernels' windows while the GPU opened,
/// then the GPU's. At one encode at a time those are windows 0 and 1. At two, the slots' encodes start in either order
/// once a slot comes free (window 2's can begin before window 1's), so the two windows encoded while the GPU opened
/// may be any two: the record still names each window's place.
@Test(arguments: [1, 2])
func theRecordShowsTheWindowsEncodedWhileTheGPUOpenedThenTheGPUs(depth: Int) async throws {
    let assets = try Assets(meta: Data(smallGeometry.utf8), vocab: Data("[\"word\"]".utf8),
                            embeddingBytes: Data(repeating: 0, count: 8))
    let engine = SlowGPUEngine(encodeDepth: depth)
    let buffers = try PipelineBuffers(configuration: assets.configuration, lanes: 1,
                                      batch: engine.encodeBatch, depth: engine.encodeDepth)
    let voz = Voz(assets: assets, engine: engine, buffers: buffers)
    _ = try await voz.transcribe(samples: [Float](repeating: 0, count: 960_000))
    let record = try #require(await voz.windowPlacements)
    let runs = record.components(separatedBy: ", ")
    if depth == 1 {
        #expect(runs.count == 2 && runs[0] == "0-1 cpu-opening" && runs[1].hasPrefix("2-") && runs[1].hasSuffix(" gpu-fake-exact"),
                "record: \(record)")
    }
    // Each window once, in order: "0 cpu-opening, 1 gpu-fake-exact, 2 cpu-opening, 3-4 gpu-fake-exact".
    var places: [String] = []
    for run in runs {
        let parts = run.split(separator: " ", maxSplits: 1).map(String.init)
        let bounds = parts[0].split(separator: "-").compactMap { Int($0) }
        let low = try #require(bounds.first, "record: \(record)"), high = bounds.last ?? low
        #expect(low == places.count, "record: \(record)")
        places += Array(repeating: parts.count > 1 ? parts[1] : "", count: high - low + 1)
    }
    #expect(places.count > 2, "record: \(record)")
    #expect(places.filter { $0 == "cpu-opening" }.count == 2, "record: \(record)")
    #expect(places.allSatisfy { $0 == "cpu-opening" || $0 == "gpu-fake-exact" }, "record: \(record)")
}

/// A device that runs every window's mel, encoder and decode, or fails every call when `fails`.
private final class FakeDeviceTranscriber: DeviceTranscriber, @unchecked Sendable {
    let fails: Bool
    init(fails: Bool) { self.fails = fails }
    let batchWindows = 8
    let depth = 1
    let melOnly = false
    let hostExecutor: AnyObject? = nil
    private let lock = NSLock()
    private var _calls = 0
    var calls: Int { lock.withLock { _calls } }
    func transcribe(span: ArraySlice<Float>, starts: [Int], samples: [Int]) async throws -> [AntGPUTokens] {
        lock.withLock { _calls += 1 }
        if fails { throw VozError.invalidModel("device lost") }
        return samples.map { _ in AntGPUTokens(tokens: [0], frames: [0], durations: [1]) }
    }
    func project(span: ArraySlice<Float>, starts: [Int], samples: [Int]) throws -> [[Float]] { [] }
}

/// An engine whose device transcribes whole windows; the windows it falls back on encode on "cpu-fallback".
private final class DeviceTranscribeEngine: Engine, @unchecked Sendable {
    let decodeLanes = 1
    let encodeBatch = 1
    let encodeDepth = 1
    let reducesInGraph = true
    let decodeRunsBesideEncoder = false
    let device: FakeDeviceTranscriber
    init(deviceFails: Bool) { device = FakeDeviceTranscriber(fails: deviceFails) }
    var deviceTranscriber: DeviceTranscriber? { device }
    var loadEntry: String { "cuda.lut" }
    func encodedOn(slot: Int) -> String? { "cpu-fallback" }

    func encode(slot: Int, lanes: Int, buffers: PipelineBuffers,
                isolation: isolated (any Actor)?) async throws {}

    func runDecodeStep(embed: Buffer, hIn: Buffer, cIn: Buffer, encStep: Buffer,
                       logits: Buffer, tok: inout [Int32], dur: inout [Int32],
                       hOut: Buffer, cOut: Buffer, activeLanes: [Int],
                       isolation: isolated (any Actor)?) async throws {
        tok = [1, 1]
        dur = [0, 0]
    }
}

/// Windows the device transcribed are recorded as the device's entry, so the "windows encoded on" line names it; when
/// the device fails, the windows are recorded where the fallback encoded them instead.
@Test(arguments: [false, true]) func theDevicePathRecordsItsWindows(deviceFails: Bool) async throws {
    let assets = try Assets(meta: Data(smallGeometry.utf8), vocab: Data("[\"word\"]".utf8),
                            embeddingBytes: Data(repeating: 0, count: 8))
    let engine = DeviceTranscribeEngine(deviceFails: deviceFails)
    let buffers = try PipelineBuffers(configuration: assets.configuration, lanes: 1,
                                      batch: engine.encodeBatch, depth: engine.encodeDepth)
    let voz = Voz(assets: assets, engine: engine, buffers: buffers)
    _ = try await voz.transcribe(samples: [Float](repeating: 0, count: 480_000))
    #expect(engine.device.calls >= 1)
    let placed = try #require(await voz.windowPlacements)
    let want = deviceFails ? "cpu-fallback" : "gpu-cuda-lut"
    #expect(placed.hasSuffix(" " + want) && !placed.contains(","), "\(placed)")
}
