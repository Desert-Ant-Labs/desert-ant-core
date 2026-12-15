// The window queue isn't built for wasm (Sources/Voz/WindowQueue.swift).
#if !os(WASI)
import Foundation
import Inference
import Testing
@testable import Voz

// The shared window queue, with an engine whose tokens follow its audio: transcriptions beside each other share its
// slots and lanes, and each still gets exactly the transcript it gets alone.

private let geometry = """
{"sample_rate":16000,"hop_length":160,"n_samples":240000,"n_rows":12,"n_mels":2,
 "n_fft":160,"preemph":0.97,"n_padded_samples":240480,"valid_frames":11,
 "enc_frames":2,"joint_hidden":2,"pred_hidden":2,"pred_layers":1,
 "vocab_size":1,"blank_idx":1,"durations":[1],"decode_width":2}
"""

/// Projections from the staged audio of each lane (frame t: the level of the rows of parity t), a decode step that
/// emits where channel 0 is high. Encodes that see 0.777 in their audio fail, and decode steps that carry a window of
/// audio at 0.6 or louder, as the Ant Kernels' step does on a value that isn't finite.
private final class AudioEngine: Engine, @unchecked Sendable {
    let decodeLanes = 4
    let encodeBatch = 1
    let encodeDepth = 2
    let reducesInGraph = false
    let decodeRunsBesideEncoder: Bool
    let sharesWindows: Bool
    let encodeDelay: UInt64
    private let lock = NSLock()
    private var active = 0
    private var _peakEncodes = 0, _peakLanes = 0, _encodes = 0
    var peakEncodes: Int { lock.withLock { _peakEncodes } }
    var peakLanes: Int { lock.withLock { _peakLanes } }
    var encodes: Int { lock.withLock { _encodes } }
    var activeEncodes: Int { lock.withLock { active } }
    // While the gate is shut, each encode waits in its slot, whatever its task's cancellation, until the gate opens.
    private var gated = false
    private var held: [CheckedContinuation<Void, Never>] = []
    var heldEncodes: Int { lock.withLock { held.count } }
    func shutGate() { lock.withLock { gated = true } }
    func openGate() {
        let waiting = lock.withLock { () -> [CheckedContinuation<Void, Never>] in gated = false; defer { held = [] }; return held }
        for c in waiting { c.resume() }
    }

    init(shares: Bool, beside: Bool = true, encodeDelay: UInt64 = 200_000) {
        sharesWindows = shares
        decodeRunsBesideEncoder = beside
        self.encodeDelay = encodeDelay
    }

    func encode(slot: Int, lanes: Int, buffers: PipelineBuffers, isolation: isolated (any Actor)?) async throws {
        lock.withLock { active += 1; _encodes += 1; _peakEncodes = max(_peakEncodes, active) }
        defer { lock.withLock { active -= 1 } }
        let s = buffers.slots[slot]
        let per = s.rows.count / s.rows.shape[0]
        // Refused at once, so the windows encoding beside it are still in their slots when it fails.
        for i in 0..<(lanes * per) where abs(Float(s.rows.ptr[i]) - 0.777) < 0.002 {
            throw VozError.invalidModel("a window this engine refuses")
        }
        await withCheckedContinuation { (c: CheckedContinuation<Void, Never>) in
            let wait = lock.withLock { () -> Bool in if gated { held.append(c) }; return gated }
            if !wait { c.resume() }
        }
        // An encoder finishes the window it has whatever its caller's cancellation, as the real ones do.
        try? await Task.sleep(nanoseconds: encodeDelay)
        for lane in 0..<lanes {
            var level: [Float] = [0, 0]
            for i in 0..<per { level[i % 2] += abs(Float(s.rows.ptr[lane * per + i])) }
            for ch in 0..<2 {
                for t in 0..<2 {
                    let l = level[t] / Float(per)
                    s.encOut.ptr[lane * 4 + ch * 2 + t] = Element(l > 0.05 ? (ch == 0 ? 1 : l > 0.25 ? 0.9 : 0.25) : 0)
                }
            }
        }
    }

    func runDecodeStep(embed: Buffer, hIn: Buffer, cIn: Buffer, encStep: Buffer,
                       logits: Buffer, tok: inout [Int32], dur: inout [Int32],
                       hOut: Buffer, cOut: Buffer, activeLanes: [Int],
                       isolation: isolated (any Actor)?) async throws {
        lock.withLock { _peakLanes = max(_peakLanes, activeLanes.count) }
        if activeLanes.contains(where: { Float(encStep.ptr[($0 * 2 + 1) * 2]) > 0.8 }) {
            throw VozError.invalidModel("a decode step this engine refuses")
        }
        for lane in activeLanes {
            for offset in 0..<2 {
                logits.ptr[lane * 6 + 0 * 2 + offset] = encStep.ptr[(lane * 2 + 0) * 2 + offset]
                logits.ptr[lane * 6 + 1 * 2 + offset] = 0.5
                logits.ptr[lane * 6 + 2 * 2 + offset] = 0
            }
            for k in 0..<2 { hOut.ptr[lane * 2 + k] = hIn.ptr[lane * 2 + k] + 1; cOut.ptr[lane * 2 + k] = cIn.ptr[lane * 2 + k] }
        }
    }
}

private func assets() throws -> Assets {
    try Assets(meta: Data(geometry.utf8), vocab: Data("[\"word\"]".utf8), embeddingBytes: Data(repeating: 0, count: 8))
}

private func voz(_ engine: AudioEngine) throws -> Voz {
    let a = try assets()
    let buffers = try PipelineBuffers(configuration: a.configuration, lanes: engine.decodeLanes, depth: engine.encodeDepth)
    return Voz(assets: a, engine: engine, buffers: buffers)
}

/// A recording of `seconds`, in 0.1s blocks of speech or silence drawn from `seed`.
private func recording(seed: UInt64, seconds: Double) -> [Float] {
    var g = seed &* 6364136223846793005 &+ 1442695040888963407
    let n = Int(seconds * 16_000)
    var out = [Float](repeating: 0, count: n)
    var i = 0
    while i < n {
        g = g &* 6364136223846793005 &+ 1442695040888963407
        let level: Float = (g >> 33) % 3 == 0 ? 0 : 0.3
        for k in i..<min(n, i + 1600) { out[k] = level * (k % 2 == 0 ? 1 : -1) }
        i += 1600
    }
    return out
}

private struct Transcript: Equatable {
    let text: String
    let words: [String]
    init(_ r: Voz.Result) {
        text = r.text
        words = r.words.map { "\($0.text)@\($0.start)-\($0.end)" }
    }
}

private let clips: [[Float]] = (0..<12).map { recording(seed: UInt64($0), seconds: [2, 9, 15, 31, 47][$0 % 5]) }

private func serial() async throws -> [Transcript] {
    let v = try voz(AudioEngine(shares: false))
    var out: [Transcript] = []
    for c in clips { out.append(Transcript(try await v.transcribe(samples: c))) }
    return out
}

private func concurrently(_ v: Voz, _ inputs: [[Float]]) async throws -> [Transcript] {
    try await withThrowingTaskGroup(of: (Int, Transcript).self) { group in
        for (i, c) in inputs.enumerated() { group.addTask { (i, Transcript(try await v.transcribe(samples: c))) } }
        var out = [Transcript?](repeating: nil, count: inputs.count)
        for try await (i, t) in group { out[i] = t }
        return out.map { $0! }
    }
}

@Test(arguments: [true, false])
func transcriptionsBesideEachOtherShareTheSlotsAndLanesAndGetTheirOwnTranscripts(beside: Bool) async throws {
    let expected = try await serial()
    #expect(expected.contains { !$0.words.isEmpty })
    let engine = AudioEngine(shares: true, beside: beside)
    let v = try voz(engine)
    // One at a time on the queue, then all at once.
    var one: [Transcript] = []
    for c in clips { one.append(Transcript(try await v.transcribe(samples: c))) }
    #expect(one == expected)
    let all = try await concurrently(v, clips)
    #expect(all == expected)
    #expect(engine.peakEncodes == engine.encodeDepth, "every slot should have been busy")
    #expect(engine.peakLanes > 1, "the lanes should have carried windows of several recordings")
}

/// A recording alone runs every group the serial way, exactly as without the queue; recordings beside each other share it.
@Test func aRecordingAloneRunsTheSerialWayAndCompanySharesTheQueue() async throws {
    let a = try assets()
    let engine = AudioEngine(shares: true)
    let buffers = try PipelineBuffers(configuration: a.configuration, lanes: engine.decodeLanes, depth: engine.encodeDepth)
    let main = Pipeline(assets: a, engine: engine, buffers: buffers)
    let queue = try #require(main.windowQueue)
    let expected = try await serial()
    var one: [String] = []
    for c in clips { one.append(try await main.sharedSibling()!.runShared(samples: c) { _ in }.0) }
    #expect(one == expected.map(\.text))
    let aloneOneByOne = queue.groupsRunAlone
    #expect(aloneOneByOne >= clips.count, "one at a time, every group runs alone")
    let together = try await withThrowingTaskGroup(of: (Int, String).self) { group in
        for (i, c) in clips.enumerated() { group.addTask { (i, try await main.sharedSibling()!.runShared(samples: c) { _ in }.0) } }
        var out = [String](repeating: "", count: clips.count)
        for try await (i, t) in group { out[i] = t }
        return out
    }
    #expect(together == expected.map(\.text))
    #expect(queue.groupsRunAlone - aloneOneByOne < clips.count, "together, recordings share the queue")
    #expect(queue.windowsHeld == 0)
}

@Test func aVocabularyRunSharesTheQueueAndKeepsItsTranscript() async throws {
    let alone = try voz(AudioEngine(shares: false))
    let want = Transcript(try await alone.transcribe(samples: clips[3], vocabulary: ["word"]))
    let v = try voz(AudioEngine(shares: true))
    async let others = concurrently(v, Array(clips.prefix(6)))
    let got = Transcript(try await v.transcribe(samples: clips[3], vocabulary: ["word"]))
    _ = try await others
    #expect(got == want)
}

@Test func oneFailingRecordingFailsAloneAmongMany() async throws {
    let expected = try await serial()
    let v = try voz(AudioEngine(shares: true))
    var bad = clips[4]
    for k in 0..<bad.count { bad[k] = 0.777 }
    let refused = bad
    try await withThrowingTaskGroup(of: (Int, Transcript?).self) { group in
        for (i, c) in clips.enumerated() { group.addTask { (i, Transcript(try await v.transcribe(samples: c))) } }
        group.addTask {
            await #expect(throws: VozError.self) { try await v.transcribe(samples: refused) }
            return (-1, nil)
        }
        for try await (i, t) in group where i >= 0 { #expect(t == expected[i], "recording \(i)") }
    }
}

/// A failed call returns only once its other windows have left the encoder, so nothing it started still runs when Voz
/// hands the next call to another runtime (on Windows, the CPU kernels once a planned GPU failed).
@Test func aFailedTranscriptionReturnsOnceItsEncodesHaveLanded() async throws {
    let engine = AudioEngine(shares: true, encodeDelay: 50_000_000)
    let v = try voz(engine)
    var refused = recording(seed: 5, seconds: 40)
    for k in 0..<16_000 { refused[k] = 0.777 }
    let samples = refused
    await #expect(throws: VozError.self) { try await v.transcribe(samples: samples) }
    #expect(engine.activeEncodes == 0)
    #expect(engine.encodes > 1, "the recording's other windows were encoding beside the refused one")
}

@Test func aCancelledTranscriptionLeavesTheQueueAndFreesItsWindows() async throws {
    let a = try assets()
    // The clips' own window count, from an engine that encodes nothing else.
    let alone = AudioEngine(shares: true, encodeDelay: 0)
    let v = try voz(alone)
    for c in clips { _ = try await v.transcribe(samples: c) }
    let clipWindows = alone.encodes
    let engine = AudioEngine(shares: true, encodeDelay: 5_000_000)
    let buffers = try PipelineBuffers(configuration: a.configuration, lanes: engine.decodeLanes, depth: engine.encodeDepth)
    let main = Pipeline(assets: a, engine: engine, buffers: buffers)
    let queue = try #require(main.windowQueue)
    let expected = try await serial()
    // A long recording handed in first, held in the encoder slots so its other windows are still queued when it is
    // cancelled, and the clips queued behind it.
    engine.shutGate()
    let long = recording(seed: 99, seconds: 600)
    let cancelled = Task { try await main.sharedSibling()!.runShared(samples: long) { _ in } }
    while engine.heldEncodes == 0 { try await Task.sleep(nanoseconds: 1_000_000) }
    let others = Task {
        try await withThrowingTaskGroup(of: (Int, String).self) { group in
            for (i, c) in clips.enumerated() {
                group.addTask { (i, try await main.sharedSibling()!.runShared(samples: c) { _ in }.0) }
            }
            var out = [String](repeating: "", count: clips.count)
            for try await (i, t) in group { out[i] = t }
            return out
        }
    }
    cancelled.cancel()
    engine.openGate()
    await #expect(throws: CancellationError.self) { try await cancelled.value }
    let texts = try await others.value
    #expect(texts == expected.map(\.text))
    // Of the long recording's 40 windows, only those already in an encoder slot were encoded: the rest left the queue
    // with the cancellation, and the clips didn't wait behind them.
    let longEncoded = engine.encodes - clipWindows
    #expect(longEncoded >= 1 && longEncoded <= engine.encodeDepth * engine.encodeBatch)
    #expect(queue.windowsHeld == 0)
    #expect(!queue.holdsRegion, "the projections' region is freed once the queue is empty")
}

@Test func aLongRecordingAndManyShortOnesAllFinish() async throws {
    let long = recording(seed: 7, seconds: 1200)
    let shorts = (0..<32).map { recording(seed: UInt64(100 + $0), seconds: 3) }
    let alone = try voz(AudioEngine(shares: false))
    var expected: [Transcript] = [Transcript(try await alone.transcribe(samples: long))]
    for s in shorts { expected.append(Transcript(try await alone.transcribe(samples: s))) }
    let v = try voz(AudioEngine(shares: true))
    let got = try await concurrently(v, [long] + shorts)
    #expect(got == expected)
}

@Test func aDecodeStepFailingOnOneWindowFailsOnlyItsRecording() async throws {
    let expected = try await serial()
    let v = try voz(AudioEngine(shares: true))
    let loud = (0..<(16_000 * 20)).map { Float($0 % 2 == 0 ? 0.6 : -0.6) }
    try await withThrowingTaskGroup(of: (Int, Transcript?).self) { group in
        group.addTask {
            await #expect(throws: VozError.self) { try await v.transcribe(samples: loud) }
            return (-1, nil)
        }
        for (i, c) in clips.enumerated() { group.addTask { (i, Transcript(try await v.transcribe(samples: c))) } }
        for try await (i, t) in group where i >= 0 { #expect(t == expected[i], "recording \(i)") }
    }
}

/// A Voz dropped after transcriptions beside each other frees its engine: the queue's tasks hold it only while they run.
@Test(arguments: [true, false])
func aDroppedVozFreesItsEngine(shares: Bool) async throws {
    weak var weakEngine: AudioEngine?
    do {
        let e = AudioEngine(shares: shares)
        weakEngine = e
        let v = try voz(e)
        _ = try await concurrently(v, Array(clips.prefix(4)))
    }
    for _ in 0..<200 where weakEngine != nil { try await Task.sleep(nanoseconds: 10_000_000) }
    #expect(weakEngine == nil, "shares \(shares)")
}

/// Finished transcriptions leave nothing in the queue: their windows are slices of the caller's recording, so a job the
/// queue kept would keep the whole recording alive in a long-lived Voz.
@Test func finishedTranscriptionsReleaseTheirAudio() async throws {
    let a = try assets()
    let engine = AudioEngine(shares: true)
    let buffers = try PipelineBuffers(configuration: a.configuration, lanes: engine.decodeLanes, depth: engine.encodeDepth)
    let main = Pipeline(assets: a, engine: engine, buffers: buffers)
    let queue = try #require(main.windowQueue)
    // Well under the 256 windows after which the queue drops what it has taken anyway.
    var inputs = (0..<4).map { recording(seed: UInt64(200 + $0), seconds: 9) }
    let addresses = inputs.map { $0.withUnsafeBufferPointer { UInt(bitPattern: $0.baseAddress) } }
    let handed = inputs
    _ = try await withThrowingTaskGroup(of: String.self) { group in
        for c in handed { group.addTask { try await main.sharedSibling()!.runShared(samples: c) { _ in }.0 } }
        return try await group.reduce(into: [String]()) { $0.append($1) }
    }
    #expect(queue.groupsRunAlone < inputs.count, "the recordings went through the queue together")
    #expect(queue.jobsKept == 0)
    _ = consume handed
    // A recording nobody else holds is written in place; one the queue still holds is copied first.
    for i in inputs.indices {
        inputs[i][0] += 0
        let after = inputs[i].withUnsafeBufferPointer { UInt(bitPattern: $0.baseAddress) }
        #expect(after == addresses[i], "recording \(i) is still held after its transcription finished")
    }
}

/// A full group's worth of windows from 12GB up, a share scaled to the memory below, never fewer than the slots take.
@Test func theBacklogScalesWithTheDevicesMemory() {
    let gb: UInt64 = 1 << 30
    #expect(WindowQueue.backlog(slots: 4, memory: 32 * gb) == Pipeline.batchWindows)
    #expect(WindowQueue.backlog(slots: 4, memory: 12 * gb) == Pipeline.batchWindows)
    #expect(WindowQueue.backlog(slots: 4, memory: 8 * gb) == Pipeline.batchWindows / 2)
    #expect(WindowQueue.backlog(slots: 4, memory: 4 * gb) == Pipeline.batchWindows / 4)
    #expect(WindowQueue.backlog(slots: 12, memory: 1 * gb) == 12)
    #expect(WindowQueue.backlog(slots: 0, memory: 0) == 1)
}
#endif
