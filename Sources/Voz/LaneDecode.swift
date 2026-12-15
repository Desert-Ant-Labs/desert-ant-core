#if os(Android) || os(WASI)
// Do not import Foundation on Android: it pulls in the full ICU payload.
// Use FoundationEssentials to keep ICU out of the SDK.
import FoundationEssentials
#else
import Foundation
#endif
import DesertAnt

/// The greedy TDT decode of several windows in the lanes of one decode step, over an engine's decode buffers: which
/// window each lane holds, where it is in it, and what it has emitted.
///
/// Pipeline.decode drives it over one group's windows; WindowQueue over the windows of every transcription in flight.
/// A window's tokens depend only on its projections and its vocabulary bias, never on its lane or on what shares a step:
/// a step runs each lane's rows on their own (see CPUProfile.decodeBesideEncoder), which is what lets one decode carry
/// windows of several recordings.
final class LaneDecode {
    /// A window that left its lane, with what it emitted.
    struct Finished {
        let id: Int
        let tokens: [Int], frames: [Int], ends: [Int]
    }

    /// A lane whose window the engine refused on its own (an Ant Kernels value that isn't finite): the window leaves its
    /// lane, and the windows beside it go on.
    struct Failed {
        let id: Int
        let error: Error
    }

    // Lane state from before a biased choice, kept until its word ends. If the word is abandoned the lane restores it
    // and redecides that point without the bias (`veto`).
    private struct Trial {
        var position: Int, label: Int, emitted: Int, count: Int
        var h: [Element], c: [Element], boost: Booster.State, frame: Int
        var atWordEnd: Bool
    }

    /// nil for a decode stepped by its caller (``stepSync(_:)``).
    private let engine: Engine?
    private let reducesInGraph: Bool
    private let buffers: PipelineBuffers
    private let assets: Assets
    let count: Int

    private var id: [Int]
    private var base: [UnsafePointer<Element>?]
    private var booster: [Booster?]
    private var position: [Int], label: [Int], emitted: [Int], limit: [Int]
    private var boost: [Booster.State]
    private var trial: [Trial?]
    private var veto: [(frame: Int, count: Int)]
    private var tokens: [[Int]], frames: [[Int]], ends: [[Int]]
    /// Filled by an engine that reduces in the graph; empty otherwise.
    private var tok: [Int32] = []
    private var dur: [Int32] = []

    convenience init(engine: Engine, buffers: PipelineBuffers, assets: Assets) {
        self.init(engine: engine, lanes: engine.decodeLanes, reducesInGraph: engine.reducesInGraph, buffers: buffers, assets: assets)
    }

    /// `lanes` lanes whose steps the caller runs on the logits (``stepSync(_:)``), as the GPU self-test's CPU decode does.
    convenience init(lanes: Int, buffers: PipelineBuffers, assets: Assets) {
        self.init(engine: nil, lanes: lanes, reducesInGraph: false, buffers: buffers, assets: assets)
    }

    private init(engine: Engine?, lanes: Int, reducesInGraph: Bool, buffers: PipelineBuffers, assets: Assets) {
        self.engine = engine
        self.reducesInGraph = reducesInGraph
        self.buffers = buffers
        self.assets = assets
        count = lanes
        let blank = assets.configuration.blankIdx
        id = Array(repeating: -1, count: lanes)
        base = Array(repeating: nil, count: lanes)
        booster = Array(repeating: nil, count: lanes)
        position = Array(repeating: 0, count: lanes)
        label = Array(repeating: blank, count: lanes)
        emitted = Array(repeating: 0, count: lanes)
        limit = Array(repeating: 0, count: lanes)
        boost = Array(repeating: [], count: lanes)
        trial = Array(repeating: nil, count: lanes)
        veto = Array(repeating: (-1, -1), count: lanes)
        tokens = Array(repeating: [], count: lanes)
        frames = tokens
        ends = tokens
        if reducesInGraph {
            tok = [Int32](repeating: 0, count: lanes * assets.configuration.decodeWidth)
            dur = tok
        }
        buffers.hIn.zero(); buffers.cIn.zero(); buffers.embed.zero(); buffers.encStep.zero()
    }

    var anyActive: Bool { id.contains { $0 >= 0 } }
    var activeCount: Int { id.reduce(0) { $0 + ($1 >= 0 ? 1 : 0) } }
    func isFree(_ lane: Int) -> Bool { id[lane] < 0 }
    var firstFree: Int? { id.firstIndex(of: -1) }
    /// The window in each active lane.
    var activeIDs: [Int] { id.filter { $0 >= 0 } }

    /// Window `window` into free lane `lane`: its projections [joint][encFrames], its valid encoder frames, its bias
    /// (ignored when the engine reduces in the graph, which hands over no logits to bias).
    func admit(_ lane: Int, id window: Int, projections: UnsafePointer<Element>, valid: Int, booster b: Booster?) {
        let c = assets.configuration
        let hidden = c.predLayers * c.predHidden
        id[lane] = window
        base[lane] = projections
        booster[lane] = reducesInGraph ? nil : b
        position[lane] = 0
        label[lane] = c.blankIdx
        emitted[lane] = 0
        boost[lane] = []
        trial[lane] = nil
        veto[lane] = (-1, -1)
        limit[lane] = max(1, min(c.encFrames, valid))
        tokens[lane] = []; frames[lane] = []; ends[lane] = []
        (buffers.hIn.ptr + lane * hidden).update(repeating: 0, count: hidden)
        (buffers.cIn.ptr + lane * hidden).update(repeating: 0, count: hidden)
    }

    /// Takes every lane whose window `drop` names out of the decode, emitting nothing for it.
    func evict(where drop: (Int) -> Bool) {
        for lane in 0..<count where id[lane] >= 0 && drop(id[lane]) {
            id[lane] = -1
            base[lane] = nil
            booster[lane] = nil
            trial[lane] = nil
        }
    }

    private func rollBack(_ lane: Int) {
        guard let saved = trial[lane] else { return }
        let hidden = assets.configuration.predLayers * assets.configuration.predHidden
        position[lane] = saved.position
        label[lane] = saved.label
        emitted[lane] = saved.emitted
        boost[lane] = saved.boost
        tokens[lane].removeLast(tokens[lane].count - saved.count)
        frames[lane].removeLast(frames[lane].count - saved.count)
        ends[lane].removeLast(ends[lane].count - saved.count)
        assert(frames[lane].count == tokens[lane].count && ends[lane].count == tokens[lane].count)
        (buffers.hIn.ptr + lane * hidden).update(from: saved.h, count: hidden)
        (buffers.cIn.ptr + lane * hidden).update(from: saved.c, count: hidden)
        veto[lane] = (saved.frame, saved.count)
        trial[lane] = nil
    }

    private func runStep(_ active: [Int], isolation: isolated (any Actor)?) async throws {
        let b = buffers
        guard let engine else { preconditionFailure("a LaneDecode without an engine is stepped with stepSync") }
        try await engine.runDecodeStep(
            embed: b.embed, hIn: b.hIn, cIn: b.cIn, encStep: b.encStep,
            logits: b.logitsOut, tok: &tok, dur: &dur, hOut: b.hOut, cOut: b.cOut,
            activeLanes: active, isolation: isolation)
    }

    /// One decode step over the active lanes, and the windows that finished in it. With `isolate`, a step the engine
    /// refuses is run again lane by lane: a lane that fails alone leaves with its error in `failed`, and the others
    /// step together again. A failure no lane shows alone is the engine's, and is thrown.
    func step(isolate: Bool = false, failed: inout [Failed],
              isolation: isolated (any Actor)? = #isolation) async throws -> [Finished] {
        let lanes = count
        let active = stage()
        do {
            try await runStep(active, isolation: isolation)
        } catch {
            // A failed step leaves every lane's state as it was: the recurrent state moves only once a token is read.
            guard isolate, active.count > 1 else { throw error }
            var bad: [Int] = []
            for lane in active {
                do { try await runStep([lane], isolation: isolation) } catch {
                    bad.append(lane)
                    failed.append(Failed(id: id[lane], error: error))
                }
            }
            guard !bad.isEmpty else { throw error }
            for lane in bad { id[lane] = -1; base[lane] = nil; booster[lane] = nil; trial[lane] = nil }
            if !anyActive { return [] }
            try await runStep((0..<lanes).filter { id[$0] >= 0 }, isolation: isolation)
        }
        return try read()
    }

    /// One decode step whose logits `run` writes for the active lanes it is given, into the decode buffers' logits, hOut
    /// and cOut, as Engine.runDecodeStep does: the same greedy choices as ``step(isolate:failed:isolation:)``.
    func stepSync(_ run: (_ active: [Int]) throws -> Void) throws -> [Finished] {
        try run(stage())
        return try read()
    }

    /// Each active lane's embedding row and encoder frames into the step's inputs; the active lanes.
    private func stage() -> [Int] {
        let c = assets.configuration
        let width = c.decodeWidth
        let lanes = count
        let joint = c.jointHidden
        let total = c.encFrames
        let embed = buffers.embed, encStep = buffers.encStep

        assets.withEmbedding { table in
            for lane in 0..<lanes where id[lane] >= 0 {
                (embed.ptr + lane * c.predHidden)
                    .update(from: table.baseAddress! + label[lane] * c.predHidden,
                            count: c.predHidden)
                let span = min(width, limit[lane] - position[lane])
                let base = self.base[lane]!
                for channel in 0..<joint {
                    let destination = encStep.ptr + (lane * joint + channel) * width
                    destination.update(from: base + channel * total + position[lane],
                                       count: span)
                    if span < width {
                        (destination + span).update(repeating: 0, count: width - span)
                    }
                }
            }
        }
        return (0..<lanes).filter { id[$0] >= 0 }
    }

    /// The step's tokens for each active lane: emits, moves the lanes on and hands out the windows that ended.
    private func read() throws -> [Finished] {
        let c = assets.configuration
        let width = c.decodeWidth
        let lanes = count
        let vocab = c.vocabSize
        let blank = c.blankIdx
        let hidden = c.predLayers * c.predHidden
        let logitCount = vocab + 1 + c.durations.count
        let logitsOut = buffers.logitsOut
        let hIn = buffers.hIn, cIn = buffers.cIn, hOut = buffers.hOut, cOut = buffers.cOut

        var finished: [Finished] = []
        for lane in 0..<lanes where id[lane] >= 0 {
            let booster = self.booster[lane]
            let span = min(width, limit[lane] - position[lane])
            let laneLogits = logitsOut.ptr + lane * logitCount * width
            var offset = 0
            var didEmit = false
            while offset < span {
                // Either the engine reduced the logits or it handed them
                // over whole; see `Engine.reducesInGraph`.
                var best = 0
                var bestDuration = 0
                var argmax = 0
                if reducesInGraph {
                    best = Int(tok[lane * width + offset])
                    bestDuration = Int(dur[lane * width + offset])
                } else {
                    var bestValue = Float(laneLogits[offset])
                    for k in 1...vocab {
                        let value = Float(laneLogits[k * width + offset])
                        if value > bestValue { bestValue = value; best = k }
                    }
                    argmax = best
                    if let booster, best != blank,
                       veto[lane] != (position[lane] + offset, tokens[lane].count) {
                        // Biases which token is written, never whether one is.
                        let floor = bestValue - booster.margin
                        var bestScore = bestValue
                        let maxBonus = booster.maxBonus
                        for k in 0..<vocab where k != blank {
                            let value = Float(laneLogits[k * width + offset])
                            guard value >= floor, value + maxBonus > bestScore else { continue }
                            let bonus = booster.step(boost[lane], token: k, chosen: argmax).bonus
                            if value + bonus > bestScore { bestScore = value + bonus; best = k }
                        }
                    }
                    var bestDurationValue = Float(laneLogits[(vocab + 1) * width + offset])
                    for k in 1..<c.durations.count {
                        let value = Float(laneLogits[(vocab + 1 + k) * width + offset])
                        if value > bestDurationValue {
                            bestDurationValue = value
                            bestDuration = k
                        }
                    }
                }
                guard bestDuration < c.durations.count else {
                    throw VozError.invalidModel("decode step returned duration index \(bestDuration)")
                }
                let duration = c.durations[bestDuration]
                if best != blank, let booster {
                    let step = booster.step(boost[lane], token: best, chosen: argmax)
                    if let open = trial[lane] {
                        switch booster.verdict(after: best, step, atWordEnd: open.atWordEnd) {
                        case .abandoned:
                            rollBack(lane)
                            didEmit = true
                        case .confirmed:
                            trial[lane] = nil
                        case .pending:
                            trial[lane]?.atWordEnd = step.finishedWord
                        }
                        if didEmit { break }
                    }
                    if best != argmax && trial[lane] == nil {
                        trial[lane] = Trial(
                            position: position[lane], label: label[lane], emitted: emitted[lane],
                            count: tokens[lane].count,
                            h: Array(UnsafeBufferPointer(start: hIn.ptr + lane * hidden, count: hidden)),
                            c: Array(UnsafeBufferPointer(start: cIn.ptr + lane * hidden, count: hidden)),
                            boost: boost[lane], frame: position[lane] + offset,
                            atWordEnd: step.finishedWord)
                    }
                    boost[lane] = step.next
                }
                if best != blank {
                    tokens[lane].append(best)
                    frames[lane].append(position[lane] + offset)
                    // How many frames the recogniser says this token spans.
                    // It predicts one per token and the decode loop uses it
                    // to advance; kept here because it is also the only
                    // acoustic evidence available for where a word ends.
                    ends[lane].append(position[lane] + offset + duration)
                    (hIn.ptr + lane * hidden).update(from: hOut.ptr + lane * hidden, count: hidden)
                    (cIn.ptr + lane * hidden).update(from: cOut.ptr + lane * hidden, count: hidden)
                    label[lane] = best
                    emitted[lane] = duration == 0 ? emitted[lane] + 1 : 0
                    var step = duration
                    // TDT may predict a zero duration; force progress so a
                    // lane cannot emit forever on one frame.
                    if step == 0 && emitted[lane] >= 10 { step = 1; emitted[lane] = 0 }
                    position[lane] += offset + step
                    didEmit = true
                    break
                }
                emitted[lane] = 0
                offset += duration > 0 ? duration : 1
            }
            if !didEmit { position[lane] += max(offset, 1) }
            if position[lane] >= limit[lane] {
                // Window ended mid-trial: keep the word only if complete.
                if let open = trial[lane], let booster,
                   booster.verdictAtEnd(atWordEnd: open.atWordEnd) == .abandoned {
                    rollBack(lane)
                } else {
                    finished.append(Finished(id: id[lane], tokens: tokens[lane], frames: frames[lane], ends: ends[lane]))
                    trial[lane] = nil
                    id[lane] = -1
                    base[lane] = nil
                    self.booster[lane] = nil
                    tokens[lane] = []; frames[lane] = []; ends[lane] = []
                }
            }
        }
        return finished
    }
}
