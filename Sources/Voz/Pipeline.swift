#if os(Android) || os(WASI)
// Do not import Foundation on Android: it pulls in the full ICU payload.
// Use FoundationEssentials to keep ICU out of the SDK.
import FoundationEssentials
#if os(Android)
import Android
#else
import WASILibc
#endif
#else
import Foundation
#endif
#if canImport(Dispatch) && !os(Android)
import Dispatch
#endif
import DesertAnt

/// Hands finished windows from the encoding thread to the decoding one.
///
/// A counter rather than a queue: windows are encoded in order and consumed in
/// order, so "how many exist" is all either side needs to know.
private actor WindowGate {
    private var ready = 0
    private var waiters: [(index: Int, resume: CheckedContinuation<Void, Never>)] = []

    /// One more window is encoded.
    func produced() {
        ready += 1
        let woken = waiters.filter { $0.index < ready }
        waiters.removeAll { $0.index < ready }
        for waiter in woken { waiter.resume.resume() }
    }

    /// Suspends until the window at `index` has been encoded.
    ///
    /// Suspends rather than blocks, which is the whole difference on a
    /// cooperative pool. A decode that blocked its thread held one of the few
    /// the runtime has and measured 193 RTFx where this gets 207.
    func wait(for index: Int) async {
        if ready > index { return }
        await withCheckedContinuation { continuation in
            waiters.append((index, continuation))
        }
    }

    func isReady(_ index: Int) -> Bool { ready > index }

    /// Releases every waiter, for when encoding has failed and the windows it
    /// promised are never coming. The decode then reads zeroed projections,
    /// which is harmless because the caller throws the encoding error and
    /// discards the group.
    func abandon(_ count: Int) {
        ready = count
        let woken = waiters
        waiters.removeAll()
        for waiter in woken { waiter.resume.resume() }
    }
}

/// A group's encoder output, shared between the encoder writing it and a decode
/// reading it. Unchecked because the gate orders the two, not the type system.
private struct Projections: @unchecked Sendable {
    let base: UnsafeMutablePointer<Element>
}

/// What a group's decode produced, in a reference the decoding thread can write
/// and the encoding one can read once it has joined.
private final class DecodeResult: @unchecked Sendable {
    var tokens: [[Int]] = []
    var frames: [[Int]] = []
    var ends: [[Int]] = []
    var error: Error?
}

/// The recognition pipeline: mel, encoder, and a lane-batched transducer decode.
///
/// Not reentrant: it owns preallocated buffers that every call mutates, and
/// `Voz` serialises access through an actor.
///
/// `@unchecked Sendable` because one transcription does cross threads: the
/// decode overlap runs on a queue of its own while the encoder keeps the
/// calling thread. What makes it
/// safe is that the two halves touch disjoint buffers, the encoder writing
/// rows, melOut and encOut while the decode reads `projections` and writes
/// embed, encStep, logits and the recurrent state, ordered by a gate. The
/// compiler cannot see that, and the actor above still means there is only ever
/// one transcription in flight.
final class Pipeline: @unchecked Sendable {
    private let assets: Assets
    private var configuration: Configuration { assets.configuration }

    // Aligning boundaries to silence costs about 13% of throughput - 292 to 255
    // RTFx on ten minutes of speech, 239 to 208 over half an hour - which is
    // the 1.12x extra windows it creates and nothing else. The scan itself does
    // not show up. Measured back to back in one binary via VOZ_FIXED_WINDOWS.

    /// Windows end at the quietest point in this much audio before the nominal
    /// boundary, so a window rarely stops in the middle of a word.
    /// Swept on half an hour of narration: 1 s puts boundaries inside speech and
    /// costs 405 deletions, 3 s costs 34, and going wider buys little for the
    /// windows it adds. Overridable so the sweep can be repeated.
    private static let boundarySearch =
        Double(ProcessInfo.processInfo.environment["VOZ_SEARCH"] ?? "") ?? 3.0
    /// Energy is measured over frames this long when looking for that point.
    private static let boundaryFrame = 0.02
    /// A frame this far below the passage's median energy is a real pause.
    private static let silenceFactor: Float = 0.05
    /// Failing that, the best dip between words.
    private static let valleyFactor: Float = 0.35
    /// How much louder than the quietest candidate a boundary may still be.
    private static let nearFloor: Float = 2.0
    /// How much of a refused window to keep when giving it a second length.
    /// Shortening by a second recovered every refused window that was tested.
    private static let retryFraction = 0.93
    /// How many retries may recover nothing before retrying is abandoned.
    private static let futileRetryLimit = 8
    /// Audio a window may leave after its last word before it counts as having
    /// stopped early. Healthy windows finish within a frame or two of their end;
    /// the ones worth rerunning leave seconds.
    /// Swept: 2.5 s beats 4 s and 6 s, which lose the Czech and Dutch gains
    /// without recovering anything in exchange.
    private static let truncationTail = 2.5
    /// A window this quiet relative to full scale is silence, and a recogniser
    /// returning nothing for it is correct rather than refusing.
    private static let speechFloor: Float = 1e-5
    /// How loud a silent stretch must be, against the window holding it, to be
    /// speech the recogniser skipped rather than a pause it was right about.
    private static let gapFloor: Float = 0.25

    /// How many windows are encoded before their decode runs. Bounds peak memory
    /// (each window's encoder output is ~240 KB) and gives progress somewhere to
    /// be reported from, while staying long enough that the decoder's lanes stay
    /// full for all but the last group.
    static let batchWindows =
        Int(ProcessInfo.processInfo.environment["VOZ_BATCH_WINDOWS"] ?? "") ?? 64

    #if canImport(Darwin)
    /// The decode's own thread. See ``DecodeWorker``.
    private let decodeWorker = DecodeWorker()
    #endif

    let engine: Engine
    private let buffers: PipelineBuffers
    /// Where the last run encoded each window (Engine.encodedOn), in window order; empty when the engine has one place.
    private(set) var placements: [String] = []
    /// The current transcription's vocabulary bias, set by `Voz`.
    var booster: Booster?
    var vocabulary: [String] { assets.vocabulary }
    /// The engine's device decode and device transcriber that have thrown: that one stays off for this pipeline, and the
    /// CPU decodes or windows run the usual way while the engine has no other. Kept by identity, so a GPU the engine's
    /// selection opens after the failed one (the plan's next entry) is used again.
    private var failedDecoder: ObjectIdentifier?, failedTranscriber: ObjectIdentifier?
    /// The engine's device transcriber, unless it is the one that failed.
    private var liveTranscriber: DeviceTranscriber? {
        guard let d = engine.deviceTranscriber, ObjectIdentifier(d) != failedTranscriber else { return nil }
        return d
    }
    /// A pipeline that only transcribes on the device (``sibling()``): where a window would run any other way, run throws
    /// DeviceRequired instead, so it never touches the engine's CPU slots or the shared buffers.
    private(set) var deviceOnly = false
    /// The vocabulary's pieces as timedWords reads them, worked out once a pipeline.
    private lazy var pieces = VocabularyPieces(assets.vocabulary)
    /// What a device-only pipeline throws when a window can't run on the device.
    struct DeviceRequired: Error {}

    /// Another pipeline on the same engine for a transcription beside this one's, on the device only: its buffers are this
    /// one's, and a device-only run never reads or writes them.
    func sibling() -> Pipeline {
        let p = Pipeline(sharing: self)
        p.deviceOnly = true
        // This one's pieces, worked out once: a thousand siblings made in a pool's first pass would each build them again.
        p.pieces = pieces
        return p
    }
    /// The device's executor for side-by-side host work (DeviceTranscriber.hostExecutor).
    var hostExecutor: AnyObject? { engine.deviceTranscriber?.hostExecutor }
    /// Whether a run without a vocabulary bias would put every window on the device's mel, encoder and decode: then runs
    /// on siblings can go side by side, and the device gathers their windows into shared calls.
    var transcribesOnDevice: Bool {
        guard let device = liveTranscriber else { return false }
        return !device.melOnly
    }

    #if !os(WASI)
    /// The engine's shared window queue, when it takes the windows of several transcriptions at once
    /// (Engine.sharesWindows): this pipeline and every sibling encode and decode through it, and nothing else touches the
    /// buffers. Off under GPUTestHooks.split mel, whose device fills the projections itself.
    let windowQueue: WindowQueue?
    #endif

    init(assets: Assets, engine: Engine, buffers: PipelineBuffers) {
        self.assets = assets
        self.engine = engine
        self.buffers = buffers
        #if !os(WASI)
        windowQueue = engine.sharesWindows && !engine.reducesInGraph && GPUTestHooks.split != .mel
            ? WindowQueue(engine: engine, buffers: buffers, assets: assets) : nil
        #endif
    }

    private init(sharing p: Pipeline) {
        assets = p.assets
        engine = p.engine
        buffers = p.buffers
        #if !os(WASI)
        windowQueue = p.windowQueue
        #endif
        // The pieces worked out once, as sibling() shares them: a sibling is made for every transcription.
        pieces = p.pieces
    }

    #if !os(WASI)
    /// Another pipeline on the same engine and window queue, for a transcription beside this one's: its windows share
    /// the queue's slots and lanes with every other transcription's.
    func sharedSibling() -> Pipeline? {
        windowQueue == nil ? nil : Pipeline(sharing: self)
    }

    /// `samples` transcribed off the caller's actor, so transcriptions beside each other do their host work (boundaries,
    /// retries, the splice) in parallel rather than in turn on it.
    @concurrent func runShared(samples: [Float], progress: @Sendable (Double) -> Void) async throws -> (String, [Word]) {
        windowQueue?.enter()
        defer { windowQueue?.leave() }
        return try await run(stream: ArrayAudioStream(samples), progress: progress)
    }
    #endif

    // MARK: - Frontend

    /// Mel frames that hold audio. NeMo's centered STFT gives `samples / hop + 1`.
    private static func validMelFrames(sampleCount: Int, configuration: Configuration) -> Int {
        max(1, min(configuration.validFrames, sampleCount / configuration.hopLength + 1))
    }

    /// The mel frames a window's normalization covers, and whether it is staged as silence.
    ///
    /// Normalization statistics must be taken over the frames that actually hold audio. A window is a fixed 15 s, so
    /// a five-second clip is two thirds padding, and including it drags the mean down and squashes the speech: the
    /// frontend then agrees with the reference implementation to 2.7 dB rather than 140 dB, and short clips lose
    /// accuracy badly.
    ///
    /// Under one hop of audio (a clip under 10ms, or the tail of a recording just past a window) makes one frame, and
    /// a standard deviation over one frame is 0/0: a mel graph gives NaN, and every encoder after it gives NaN or
    /// nothing. NeMo takes that deviation as 0, which makes the frame's features 0. Silence over two frames normalizes
    /// to exactly those zeros in every engine's mel, and keeps the one encoder frame.
    static func stagedMelFrames(sampleCount: Int, configuration: Configuration) -> (frames: Int, silent: Bool) {
        let frames = validMelFrames(sampleCount: sampleCount, configuration: configuration)
        return frames < 2 ? (min(2, configuration.validFrames), true) : (frames, false)
    }

    /// Encoder frames that hold audio. Subsampling rounds up, so an exact
    /// multiple of `hop * 8` samples still has a final encoder frame.
    static func validEncoderFrames(sampleCount: Int, configuration: Configuration) -> Int {
        let melValid = validMelFrames(sampleCount: sampleCount, configuration: configuration)
        return min(configuration.encFrames, (melValid + 7) / 8)
    }

    /// Encoder frames the window attends to. At an exact multiple of `hop * 8`
    /// samples the final valid frame holds one mel frame of audio and seven of
    /// padding, which the exported subsampling reads without a mask. Letting
    /// attention reach that frame changes words anywhere in the window, so it
    /// stays masked here. The decoder still reads it, so a word running into
    /// the end of the window can finish there.
    static func attendedEncoderFrames(sampleCount: Int, configuration: Configuration) -> Int {
        let samplesPerFrame = configuration.hopLength * 8
        return max(1, min(configuration.encFrames,
                          (sampleCount + samplesPerFrame - 1) / samplesPerFrame))
    }

    /// Lay PCM out the way the mel model expects.
    ///
    /// NeMo's featurizer runs `stft(center=True)`, so the signal is zero-padded
    /// by `nFFT / 2` on the left; without that every frame shifts by 256 samples
    /// and the transcript changes while still reading naturally. The right pad is
    /// the geometric tail `preemph^(j+1) * x[-1]` rather than zeros, which is
    /// what makes in-graph preemphasis agree with NeMo's preemphasise-then-pad
    /// order across the boundary.
    private static func frame(_ window: ArraySlice<Float>, lane: Int,
                              into slot: PipelineBuffers.Frontend, configuration: Configuration) {
        let stride = configuration.hopLength * configuration.nRows
        let out = slot.rows.ptr + lane * stride
        out.update(repeating: 0, count: stride)
        let hop = configuration.hopLength
        let pad = configuration.nFFT / 2
        let total = min(configuration.nPaddedSamples, configuration.nRows * hop)
        let n = configuration.nSamples
        let base = window.startIndex
        let last: Float = window.count == n ? (window.last ?? 0) : 0
        for i in pad..<total {
            let k = i - pad
            var value: Float
            if k < n {
                value = k < window.count ? window[base + k] : 0
            } else {
                value = last == 0 ? 0 : powf(configuration.preemph, Float(k - n + 1)) * last
            }
            if value != 0 { out[(i % hop) * configuration.nRows + i / hop] = Element(value) }
        }
    }

    /// Lay one window into lane `lane` of a slot's frontend buffers, with its
    /// masks.
    static func stage(window: ArraySlice<Float>, lane: Int,
                      into slot: PipelineBuffers.Frontend, configuration c: Configuration) {
        let staged = Self.stagedMelFrames(sampleCount: window.count, configuration: c)
        frame(staged.silent ? window.prefix(0) : window, lane: lane, into: slot, configuration: c)
        let melValid = staged.frames
        let melBase = slot.melMask.ptr + lane * c.validFrames
        melBase.update(repeating: 1, count: melValid)
        for i in melValid..<c.validFrames { melBase[i] = 0 }
        // A short window is mostly silence. Without this the encoder attends
        // over it; -40000 is a float16-representable stand-in for -infinity.
        let attended = Self.attendedEncoderFrames(sampleCount: window.count, configuration: c)
        let keyBase = slot.keyBias.ptr + lane * c.encFrames
        keyBase.update(repeating: 0, count: attended)
        for i in attended..<c.encFrames { keyBase[i] = Element(-40000) }
    }

    /// Windows `first..<first + count` were encoded `on` (nil: the engine doesn't say).
    private func place(_ first: Int, _ count: Int, _ on: String?) {
        guard let on else { return }
        if placements.count < first + count { placements += Array(repeating: "", count: first + count - placements.count) }
        for w in first..<(first + count) { placements[w] = on }
    }

    /// What a window the device ran end to end (or its mel and encoder, under GPUTestHooks.split mel) is recorded as:
    /// the entry that loaded, named as the encoder names a GPU window ("gpu-cuda-lut").
    private var devicePlacement: String { "gpu-" + engine.loadEntry.replacing(".", with: "-") }

    /// `placements` as runs of windows: "0-3 cpu-opening, 4-63 gpu-vulkan-exact". nil when there are none.
    static func summary(_ placements: [String]) -> String? {
        var runs: [String] = [], start = 0
        for w in placements.indices where w == placements.count - 1 || placements[w + 1] != placements[w] {
            runs.append((start == w ? "\(w)" : "\(start)-\(w)") + " " + (placements[w].isEmpty ? "unknown" : placements[w]))
            start = w + 1
        }
        return runs.isEmpty ? nil : runs.joined(separator: ", ")
    }

    /// One batch of windows through the frontend and the encoder, laid out
    /// consecutively from `destination`, using slot `slot` of the buffers.
    ///
    /// Slots share nothing that is written, so calls with different slots
    /// overlap, which is the point on a machine with more engine than one
    /// window can fill. Windows never interact either, attention being
    /// within a window, so carrying several in one call is exact, and on a
    /// browser GPU it amortises both the dispatch and the readback after it.
    private func encode(windows: [ArraySlice<Float>], slot: Int,
                        into destination: UnsafeMutablePointer<Element>,
                        isolation: isolated (any Actor)? = #isolation) async throws {
        // A cancelled transcription stops here, between batches, whatever the engine: Core ML's async calls would
        // throw on their own, but the Ant Kernels run synchronously and never look.
        try Task.checkCancellation()
        let frontend = buffers.slots[slot]
        for (lane, window) in windows.enumerated() {
            Self.stage(window: window, lane: lane, into: frontend, configuration: configuration)
        }
        try await engine.encode(slot: slot, lanes: windows.count, buffers: buffers,
                                isolation: isolation)
        let stride = configuration.jointHidden * configuration.encFrames
        for lane in 0..<windows.count {
            (destination + lane * stride)
                .update(from: frontend.encOut.ptr + lane * stride, count: stride)
        }
    }

    /// Decode one group into `result`, suspending on `awaitWindow` for windows
    /// the encoder has not produced yet.
    private func decodeGroup(projections: Projections, valids: [Int],
                             count: Int, into result: DecodeResult,
                             awaitWindow: @escaping @Sendable (Int) async -> Void,
                             isReady: @escaping @Sendable (Int) async -> Bool = { _ in true },
                             isolation: isolated (any Actor)? = #isolation) async {
        var tokens = [[Int]](repeating: [], count: count)
        var emitFrames = [[Int]](repeating: [], count: count)
        var emitEnds = [[Int]](repeating: [], count: count)
        do {
            try await decode(projections: projections.base, valids: valids,
                             ends: &emitEnds, tokens: &tokens, frames: &emitFrames,
                             awaitWindow: awaitWindow, isReady: isReady)
        } catch {
            result.error = error
        }
        result.tokens = tokens
        result.frames = emitFrames
        result.ends = emitEnds
    }

    /// The audio a device call carries for `chunk`, windows of one buffer, and each window's offset in it: one slice of
    /// the buffer from the first window to the furthest end when that is no longer than the windows together (they
    /// overlap or abut), else the windows packed one after another, so a call never carries a gap.
    static func deviceSpan(_ chunk: ArraySlice<ArraySlice<Float>>, cover: (Range<Int>) -> ArraySlice<Float>)
        -> (span: ArraySlice<Float>, starts: [Int]) {
        let first = chunk.map(\.startIndex).min()!, last = chunk.map(\.endIndex).max()!
        let total = chunk.reduce(0) { $0 + $1.count }
        if last - first <= total { return (cover(first..<last), chunk.map { $0.startIndex - first }) }
        var packed = [Float](); packed.reserveCapacity(total)
        var starts: [Int] = []
        for w in chunk { starts.append(packed.count); packed += w }
        return (packed[...], starts)
    }

    /// Windows through the engine's device transcriber, `batchWindows` a call with `depth` calls in flight. The windows
    /// are slices of one buffer, and `cover` gives the buffer's slice over any range of its indices; `landed(i)` for
    /// each window in order as they arrive. `alone` runs here once the calls are on their way, while the device works,
    /// when nothing else was on the device: host work a lone transcription can hide behind its call, where side by side
    /// it would take time the others' feeding needs. nil when the device failed: it stays off for this pipeline, and
    /// the caller runs the windows the usual way.

    private func transcribeOnDevice(_ device: DeviceTranscriber, windows: [ArraySlice<Float>],
                                    cover: (Range<Int>) -> ArraySlice<Float>, landed: (Int) -> Void,
                                    alone: () -> Void = {},
                                    isolation: isolated (any Actor)? = #isolation) async
        -> (tokens: [[Int]], frames: [[Int]], ends: [[Int]])? {
        if windows.isEmpty { return ([], [], []) }
        let batch = Swift.max(1, GPUTestHooks.callWindows ?? device.batchWindows)
        let chunks = (windows.count + batch - 1) / batch
        var out = [AntGPUTokens?](repeating: nil, count: windows.count)
        let isAlone = device.isIdle
        do {
            if chunks == 1 {
                // One call: awaited here, with no child task to make, schedule and join for it, unless this task has
                // `alone` to do while the call runs.
                let (span, starts) = Self.deviceSpan(windows[...], cover: cover)
                let r: [AntGPUTokens]
                if isAlone {
                    async let call = device.transcribe(span: span, starts: starts, samples: windows.map(\.count))
                    alone()
                    r = try await call
                } else {
                    r = try await device.transcribe(span: span, starts: starts, samples: windows.map(\.count))
                }
                guard r.count == windows.count else {
                    throw VozError.invalidModel("the device returned \(r.count) windows for \(windows.count)")
                }
                for (k, t) in r.enumerated() { out[k] = t; landed(k) }
            } else {
            try await withThrowingTaskGroup(of: (Int, [AntGPUTokens]).self) { calls in
                var issued = 0, running = 0, announced = 0, waited = false
                while issued < chunks || running > 0 {
                    while running < Swift.max(1, device.depth), issued < chunks {
                        // One span of the streaming buffer from the chunk's first window to its
                        // furthest end: consecutive windows overlap, so it crosses once and no window
                        // is copied. Windows far apart (a long file's retries) would make that span
                        // longer than the windows themselves, so those go packed one after another.
                        let b = issued, low = b * batch, high = Swift.min(windows.count, low + batch)
                        let chunk = windows[low..<high]
                        let (span, starts) = Self.deviceSpan(chunk, cover: cover)
                        let samples = chunk.map(\.count)
                        calls.addTask { (b, try await device.transcribe(span: span, starts: starts, samples: samples)) }
                        issued += 1
                        running += 1
                    }
                    if isAlone, !waited { alone() }
                    waited = true
                    guard let (b, r) = try await calls.next() else { break }
                    running -= 1
                    let low = b * batch, n = Swift.min(batch, windows.count - low)
                    guard r.count == n else {
                        throw VozError.invalidModel("the device returned \(r.count) windows for \(n)")
                    }
                    for (k, t) in r.enumerated() { out[low + k] = t }
                    while announced < windows.count, out[announced] != nil { landed(announced); announced += 1 }
                }
            }
            }
        } catch {
            failedTranscriber = ObjectIdentifier(device)
            Log.warning("The GPU's mel, encoder and decode failed (\(error)), so the usual path runs from here.", source: VozModel.id)
            return nil
        }
        let done = out.map { $0! }
        let ends = done.map { window in zip(window.frames, window.durations).map { frame, duration in frame + duration } }
        return (done.map(\.tokens), done.map(\.frames), ends)
    }

    /// The fewest new windows a staging takes at once while the boundaries are found: enough for the device's mel to
    /// fill the GPU, few enough that it starts while the rest are found.
    private static let stageGroup = 4

    /// The device's staging of the whole recording (DeviceTranscriber.stage) when the pipeline holds all of it from the
    /// first read and every window will go to one device call in the first group: then the audio and the windows' mel
    /// go up while the boundaries are found. nil otherwise.
    private func stage(total: Int?, origin: Int, buffer: [Float]) -> DeviceStaging? {
        let c = configuration
        guard booster == nil, let device = liveTranscriber, !device.melOnly, let total, origin == 0, buffer.count == total,
              total > c.nSamples else { return nil }
        // Each boundary falls at least window - search after the one before, which bounds the windows from above.
        let step = c.nSamples - Int(Self.boundarySearch * Double(c.sampleRate))
        let most = step > 0 ? 1 + (total - c.nSamples + step - 1) / step : Int.max
        guard most <= Swift.min(Self.batchWindows, Swift.max(1, GPUTestHooks.callWindows ?? device.batchWindows)) else { return nil }
        return device.stage(span: buffer[...])
    }

    /// The windows of a staged recording (stage), its windows all given to the staging: transcribeOnDevice's result, with
    /// `alone` run while the device works. nil when the device failed: it stays off for this pipeline, and the caller
    /// runs the windows the usual way.
    private func transcribeStaged(_ staged: DeviceStaging, _ device: DeviceTranscriber, starts: [Int], windows: [ArraySlice<Float>],
                                  landed: (Int) -> Void, alone: () -> Void, isolation: isolated (any Actor)? = #isolation) async
        -> (tokens: [[Int]], frames: [[Int]], ends: [[Int]])? {
        do {
            async let call = staged.transcribe(starts: starts, samples: windows.map(\.count))
            alone()
            let r = try await call
            guard r.count == windows.count else { throw VozError.invalidModel("the device returned \(r.count) windows for \(windows.count)") }
            for k in r.indices { landed(k) }
            let ends = r.map { window in zip(window.frames, window.durations).map { frame, duration in frame + duration } }
            return (r.map(\.tokens), r.map(\.frames), ends)
        } catch {
            failedTranscriber = ObjectIdentifier(device)
            Log.warning("The GPU's mel, encoder and decode failed (\(error)), so the usual path runs from here.", source: VozModel.id)
            return nil
        }
    }

    /// Windows' projections through the device's mel and encoder (GPUTestHooks.split mel), into `out` laid out as the
    /// encoder slots lay them ([window][joint][frames]); false when the device failed, which turns it off.
    private func projectOnDevice(_ device: DeviceTranscriber, windows: [ArraySlice<Float>], cover: (Range<Int>) -> ArraySlice<Float>,
                                 into out: UnsafeMutablePointer<Element>, isolation: isolated (any Actor)? = #isolation) async -> Bool {
        let c = configuration, width = c.jointHidden, frames = c.encFrames
        let batch = Swift.max(1, device.batchWindows)
        do {
            for low in Swift.stride(from: 0, to: windows.count, by: batch) {
                let chunk = windows[low..<Swift.min(windows.count, low + batch)]
                let (span, starts) = Self.deviceSpan(chunk, cover: cover)
                let r = try device.project(span: span, starts: starts, samples: chunk.map(\.count))
                for (i, p) in r.enumerated() {
                    let dst = out + (low + i) * width * frames, k = p.count / width
                    for t in 0..<Swift.min(k, frames) { for d in 0..<width { dst[d * frames + t] = Element(p[t * width + d]) } }
                }
            }
            return true
        } catch {
            failedTranscriber = ObjectIdentifier(device)
            Log.warning("The GPU's mel and encoder failed (\(error)), so the usual path runs from here.", source: VozModel.id)
            return false
        }
    }

    // MARK: - Decode

    /// Greedy TDT decode of several independent windows in the lanes of one call.
    ///
    /// Decoding is dispatch-bound: a call costs about the same whatever work it
    /// carries (eight times the window is 1% slower), and every emitted token
    /// forces its own dispatch because it changes the prediction state. Windows
    /// do not interact, so running several in lockstep amortises that fixed cost,
    /// and a lane that finishes takes the next pending window immediately rather
    /// than idling until the whole group is done.
    /// `awaitWindow` is called before a window is admitted to a lane, so a
    /// decode running alongside the encoder blocks on windows that do not exist
    /// yet. It is a no-op when the two run in sequence.
    ///
    /// `async` because an engine's model calls may be promises: the browser's
    /// are. Core ML's complete synchronously, so on Apple this suspends nowhere.
    private func decode(projections: UnsafePointer<Element>, valids: [Int],
                        ends: inout [[Int]], tokens: inout [[Int]],
                        frames: inout [[Int]],
                        awaitWindow: (Int) async -> Void = { _ in },
                        isReady: (Int) async -> Bool = { _ in true },
                        isolation: isolated (any Actor)? = #isolation) async throws {
        let c = configuration
        let total = c.encFrames
        let stride = c.jointHidden * total
        // An engine that reduces in the graph hands over no logits to bias.
        let booster = engine.reducesInGraph ? nil : self.booster
        if booster == nil, let device = engine.deviceDecoder, ObjectIdentifier(device) != failedDecoder {
            // The whole group on the device once its windows are encoded: not bit-exact to the CPU step.
            for w in 0..<valids.count { await awaitWindow(w) }
            do {
                let r = try device.decode(projections: projections, frames: total, valid: valids, blank: c.blankIdx, durations: c.durations)
                tokens = r.tokens; frames = r.frames; ends = r.ends
                return
            } catch {
                // The projections are intact: this group and every later one decode on the CPU.
                failedDecoder = ObjectIdentifier(device)
                Log.warning("The GPU decode failed (\(error)), so the CPU decodes.", source: VozModel.id)
            }
        }
        let lanes = LaneDecode(engine: engine, buffers: buffers, assets: assets)
        var pending = 0
        func admit(_ lane: Int) async {
            guard pending < valids.count else { return }
            await awaitWindow(pending)
            lanes.admit(lane, id: pending, projections: projections + pending * stride, valid: valids[pending], booster: booster)
            pending += 1
        }
        func fill() async {
            for lane in 0..<lanes.count where lanes.isFree(lane) && pending < valids.count {
                let eager = Self.eagerThroughout || valids.count - pending <= Self.eagerTail
                guard eager else { await admit(lane); continue }
                guard await isReady(pending) else { break }
                await admit(lane)
            }
            if !lanes.anyActive, pending < valids.count, let lane = lanes.firstFree {
                await admit(lane)
            }
        }
        WebWhere.mark("fill")
        await fill()
        WebWhere.mark("filled")

        var turn = 0
        var failed: [LaneDecode.Failed] = []
        while lanes.anyActive {
            await Self.unwind(&turn)
            WebWhere.mark("decode step")
            for f in try await lanes.step(failed: &failed) {
                tokens[f.id] = f.tokens
                frames[f.id] = f.frames
                ends[f.id] = f.ends
            }
            await fill()
        }
    }

    /// For the last this many windows, an empty lane takes only windows that
    /// are already encoded rather than waiting, so the decode catches up while
    /// the encoder is still busy and finishes on the narrow steps.
    static let eagerTail = 8

    /// Swift on wasm has no tail calls yet, so an await that completes without suspending nests the stack instead of
    /// replacing its frame (swiftwasm/swift#5568), and a loop of them grows it for as long as the loop runs. With an
    /// engine whose calls never suspend (a synchronous host, the tests' engines) a long file overflowed wasm's stack
    /// and overwrote the heap. Each loop here calls this once a turn; every `unwindEvery` turns the task yields to its
    /// executor, which unwinds the stack. Elsewhere it does nothing.
    static let unwindEvery = 16
    @inline(__always)
    static func unwind(_ turn: inout Int) async {
        #if os(WASI)
        turn &+= 1
        if turn % unwindEvery == 0 { WebWhere.mark("yield"); await Task.yield(); WebWhere.mark("yielded") }
        #endif
    }

    /// Whether that holds for the whole group. Measured over a 10-minute clip:
    /// +3.5% on an M1, level on an M3 Ultra and M5, 15-20% slower on an
    /// iPhone 16 Pro, where the decode has no time to spare.
    #if canImport(CoreML)
    static let eagerThroughout = Silicon.isMSeries
    #else
    static let eagerThroughout = false
    #endif

    /// The longest stretch of a window that produced no words, as frames.
    ///
    /// Counts the run before the first word and the run after the last as well
    /// as the runs between, so a window that starts late, stops early, or falls
    /// silent in the middle are all the same question.
    private func widestSilence(_ frames: [Int], upTo valid: Int) -> (Int, Int) {
        var best = (0, 0)
        var previous = 0
        for frame in frames {
            if frame - previous > best.1 - best.0 { best = (previous, frame) }
            previous = Swift.max(previous, frame)
        }
        if valid - previous > best.1 - best.0 { best = (previous, valid) }
        return best
    }

    /// The quietest 20 ms in the second before `at` and the half second after.
    ///
    /// Used to place a recovery window, so that it begins between words like
    /// every other window rather than wherever the previous one happened to
    /// stop.
    private func quietestPoint(near at: Int, from lowest: Int, limit: Int,
                               audio: (Int) -> Float) -> Int {
        let c = configuration
        let frame = Swift.max(1, Int(Self.boundaryFrame * Double(c.sampleRate)))
        let first = Swift.max(lowest, at - c.sampleRate)
        let last = Swift.min(limit - frame, at + c.sampleRate / 2)
        guard last > first else { return Swift.max(lowest, Swift.min(at, limit - 1)) }
        var bestAt = at
        var best = Float.greatestFiniteMagnitude
        var index = first
        while index + frame <= last {
            var sum: Float = 0
            for i in index..<(index + frame) {
                let value = audio(i)
                sum += value * value
            }
            if sum < best { best = sum; bestAt = index + frame / 2 }
            index += frame
        }
        return bestAt
    }

    /// Mean square level of a span, for comparing one stretch against another.
    private func loudness(_ window: ArraySlice<Float>) -> Float {
        var sum: Float = 0
        var count = 0
        var i = window.startIndex
        while i < window.endIndex {
            sum += window[i] * window[i]
            count += 1
            i += 16
        }
        return count > 0 ? sum / Float(count) : 0
    }

    /// Does this window hold anything worth transcribing?
    ///
    /// Only used to tell a window the recogniser refused from one that is
    /// genuinely silent, so that silence is not re-run pointlessly.
    private func holdsSpeech(_ window: ArraySlice<Float>) -> Bool {
        var sum: Float = 0
        var count = 0
        var i = window.startIndex
        while i < window.endIndex {
            sum += window[i] * window[i]
            count += 1
            i += 16   // every sixteenth sample is plenty for a level check
        }
        return count > 0 && sum / Float(count) > Self.speechFloor
    }

    /// Where the window after `start` should begin, given a way to read audio.
    ///
    /// A fixed 15 s grid cuts wherever it lands, and the model is measurably
    /// sensitive to that: a crop beginning mid-word can decode to nothing at all
    /// or stop emitting well before its end, while the same audio at any other
    /// offset transcribes normally. That is the model's behaviour, not this
    /// export's (float32 PyTorch reproduces it, and the encoder matches NeMo's
    /// reference to 116 dB), so the fix is to stop handing it crops it handles
    /// badly.
    ///
    /// The model was trained on utterances, which begin and end in silence, so
    /// each boundary is placed at the quietest point in the last few seconds of
    /// the window. Windows are therefore up to `nSamples` long and usually a
    /// little shorter, and each one starts where the speaker paused.
    ///
    /// Only ever looks inside `[start, start + nSamples]`, which is what lets a
    /// long file be walked with a sliding buffer instead of being held whole.
    private func nextBoundary(after start: Int, audio: (Int) -> Float) -> Int {
        nextBoundary(after: start) { low, high, sum in for i in low..<high { sum += audio(i) * audio(i) } }
    }
    /// The same search with each frame's sum of squares from `squares(low, high, &sum)`, which adds samples low..<high in
    /// order.
    private func nextBoundary(after start: Int, squares: (Int, Int, inout Float) -> Void) -> Int {
        let (from, frame, count) = boundaryFrames(after: start)
        var sums = [Float](repeating: 0, count: count)
        for k in 0..<count { squares(from + k * frame, from + (k + 1) * frame, &sums[k]) }
        return boundary(after: start, sums: sums)
    }
    /// The same search on the pipeline's buffer in place (`samples`, whose first float is sample `origin`): each frame's
    /// sum of squares still adds its samples in order, the same bits, but eight frames' sums run side by side instead of
    /// one after another.
    private func nextBoundary(after start: Int, samples p: UnsafeBufferPointer<Float>, origin: Int) -> Int {
        let (from, frame, count) = boundaryFrames(after: start)
        var sums = [Float](repeating: 0, count: count)
        let base = p.baseAddress! + (from - origin)
        var k = 0
        while k + 8 <= count {
            let x = base + k * frame
            var s0: Float = 0, s1: Float = 0, s2: Float = 0, s3: Float = 0, s4: Float = 0, s5: Float = 0, s6: Float = 0, s7: Float = 0
            for i in 0..<frame {
                let v0 = x[i], v1 = x[frame + i], v2 = x[2 * frame + i], v3 = x[3 * frame + i]
                let v4 = x[4 * frame + i], v5 = x[5 * frame + i], v6 = x[6 * frame + i], v7 = x[7 * frame + i]
                s0 += v0 * v0; s1 += v1 * v1; s2 += v2 * v2; s3 += v3 * v3
                s4 += v4 * v4; s5 += v5 * v5; s6 += v6 * v6; s7 += v7 * v7
            }
            sums[k] = s0; sums[k + 1] = s1; sums[k + 2] = s2; sums[k + 3] = s3
            sums[k + 4] = s4; sums[k + 5] = s5; sums[k + 6] = s6; sums[k + 7] = s7
            k += 8
        }
        for f in k..<count {
            var sum: Float = 0
            for i in 0..<frame { let v = base[f * frame + i]; sum += v * v }
            sums[f] = sum
        }
        return boundary(after: start, sums: sums)
    }
    /// Where the search after `start` looks: its first sample, the frame's length and how many whole frames fit.
    private func boundaryFrames(after start: Int) -> (from: Int, frame: Int, count: Int) {
        let c = configuration
        let search = Int(Self.boundarySearch * Double(c.sampleRate))
        let frame = max(1, Int(Self.boundaryFrame * Double(c.sampleRate)))
        let from = start + c.nSamples - search
        return (from, frame, search >= frame ? (start + c.nSamples - from) / frame : 0)
    }
    /// The boundary from each frame's sum of squares, frames from boundaryFrames.
    private func boundary(after start: Int, sums: [Float]) -> Int {
        let c = configuration
        let window = c.nSamples
        let search = Int(Self.boundarySearch * Double(c.sampleRate))
        let (from, frame, _) = boundaryFrames(after: start)
        guard !sums.isEmpty else { return start + window }
        let scores = sums.indices.map { k in (at: from + k * frame + frame / 2, energy: sums[k] / Float(frame)) }
        var bestAt = start + window
        let floorEnergy = Swift.max(scores.map(\.energy).min() ?? 0, 1e-9)
        let admissible = scores.filter { $0.energy <= Self.nearFloor * floorEnergy }
        let pool = admissible.isEmpty ? scores : admissible
        var bestScore = Float.greatestFiniteMagnitude
        for candidate in pool {
            let earliness = Float(start + window - candidate.at) / Float(search)
            let score = candidate.energy * (1 + earliness)
            if score <= bestScore { bestScore = score; bestAt = candidate.at }
        }
        return bestAt
    }


    // MARK: - Entry point

    /// Transcribe a stream of mono 16 kHz samples.
    ///
    /// The audio is walked with a sliding buffer rather than held whole. Only
    /// the batch being worked on has to be resident, so peak memory is set by
    /// the batch size and not by the length of the recording: an hour of audio
    /// is 230 MB of `Float`, and a video editor has a timeline and its own
    /// buffers to fit alongside it.
    func run(stream: some AudioStream, progress: (Double) -> Void,
             isolation: isolated (any Actor)? = #isolation) async throws -> (String, [Word]) {
        let c = configuration
        let frames = c.encFrames
        let stride = c.jointHidden * frames
        let window = c.nSamples

        placements = []
        var buffer: [Float] = []
        var origin = 0                    // absolute index of buffer[0]
        var exhausted = false
        var available: Int { origin + buffer.count }

        /// Read until the buffer covers up to `absolute`, or the source ends.
        nonisolated(nonsending) func ensure(through absolute: Int) async throws {
            while !exhausted && available < absolute {
                let wanted = Swift.max(absolute - available, c.sampleRate * 4)
                let had = buffer.count
                if try await stream.read(wanted, into: &buffer) == 0 { exhausted = true }
                try Voz.requireFinite(buffer[had...], from: origin + had)
            }
        }
        /// Release audio behind `absolute`; it is never looked at again.
        ///
        /// Rebuilt rather than trimmed in place: `removeFirst` keeps the array's
        /// capacity, so the storage would stay as large as the largest span ever
        /// held and none of this would give memory back.
        func release(before absolute: Int) {
            // A stream that handed over the caller's whole recording (ArrayAudioStream) holds no copy to give back, and
            // rebuilding the rest would copy it.
            if origin == 0, let total = stream.totalSamples, buffer.count == total { return }
            let drop = Swift.min(Swift.max(absolute - origin, 0), buffer.count)
            guard drop > 0 else { return }
            buffer = Array(buffer[drop...])
            origin += drop
        }
        func slice(_ low: Int, _ high: Int) -> ArraySlice<Float> {
            buffer[(low - origin)..<(high - origin)]
        }
        let total = stream.totalSamples
        // Progress is how much audio has been read and encoded, which advances
        // in order through the file. Reporting from the splice pass too would
        // send it back to the start of the batch, since both walk the same windows.
        func reported(_ at: Int) -> Double {
            guard let total, total > 0 else { return 0 }
            return Swift.min(1, Double(at + window) / Double(total))
        }

        StageClock.mark(nil)
        var lapT = StageClock.now()
        StageClock.ranOnce()
        var words: [Word] = []
        var futileRetries = 0
        var starts: [Int] = [0]
        var processed = 0
        var turn = 0
        // A recording the device stages (stage): its audio goes up, and the windows' mel runs as the boundaries below
        // find them, so the device call after them starts at the encoder. `sent` windows went to it so far.
        var staging: DeviceStaging?, sent = 0, stageTried = false
        defer { staging?.cancel() }
        func stageWindows(through end: Int) {
            guard let staging, end > sent, let total else { return }
            let first = sent, run = Array(starts[first..<end])
            staging.mel(first: first, starts: run, samples: run.map { Swift.min($0 + window, total) - $0 })
            sent = end
        }

        while true {
            await Self.unwind(&turn)
            // Extend the boundary list to fill a batch, reading only as far as
            // each decision needs. This has to happen before the loop decides
            // it is finished: checking `processed < starts.count` first would stop
            // after a single batch, silently truncating any longer file while the
            // transcript still reads perfectly well.
            while starts.count - processed < Self.batchWindows {
                let last = starts[starts.count - 1]
                try await ensure(through: last + window + 1)
                if !stageTried {
                    stageTried = true
                    staging = stage(total: total, origin: origin, buffer: buffer)
                }
                guard available > last + window else { break }
                let o = origin
                starts.append(buffer.withUnsafeBufferPointer { p in nextBoundary(after: last, samples: p, origin: o) })
                if staging != nil, starts.count - sent >= Self.stageGroup { stageWindows(through: starts.count) }
            }
            stageWindows(through: starts.count)
            guard processed < starts.count else { break }
            StageClock.mark("boundaries and reads")
            StageClock.lap(&lapT, "run: boundaries and reads")
            let group = processed..<Swift.min(processed + Self.batchWindows, starts.count)
            // Everything before this batch is finished with. Releasing here
            // rather than after the batch matters: by then the boundary list
            // covers exactly the processed batch, so the release would never fire
            // and the buffer would grow with the file (5.8 MB per minute of audio).
            release(before: starts[group.lowerBound])
            try await ensure(through: starts[group.upperBound - 1] + window)
            // Window lengths are arithmetic on the boundary list, not model
            // work, so they are settled before either thread starts and neither
            // has to write to them.
            let valids = group.map { w -> Int in
                let low = starts[w]
                let high = Swift.min(low + c.nSamples, available)
                return Self.validEncoderFrames(sampleCount: high - low, configuration: c)
            }

            // Mel, encoder and decode on the device when the engine has them
            // and no vocabulary bias needs the decode's logits: only the audio
            // goes over and only the tokens come back. A failure leaves the
            // device off for this pipeline and the group runs the usual way.
            let decoded = DecodeResult()
            var onDevice = false
            // Each window's frame energies for its word ends, worked out while the device runs: they depend only on the
            // audio.
            var energies: [FrameEnergies] = []
            var onQueue = false
            // The staging holds the whole recording's windows, so it serves only a first group of all of them.
            let staged = staging
            staging = nil
            let stagedHere = staged != nil && group == 0..<starts.count && sent == starts.count
            // Whatever runs below, the stream goes back (cancel after transcribe does nothing).
            defer { staged?.cancel() }
            if booster == nil, let device = liveTranscriber, !device.melOnly {
                StageClock.mark("group setup")
                let windows = group.map { w in slice(starts[w], Swift.min(starts[w] + c.nSamples, available)) }
                let early = GPUTestHooks.energiesEarly
                func landed(_ k: Int) { progress(reported(starts[group.lowerBound + k])) }
                func alone() {
                    guard early else { return }
                    let t = StageClock.now()
                    energies = windows.map { FrameEnergies($0, sampleRate: Double(c.sampleRate)) }
                    StageClock.add("word energies beside the device", seconds: StageClock.now() - t)
                }
                let result = if stagedHere, let staged {
                    await transcribeStaged(staged, device, starts: Array(starts[group]), windows: windows, landed: landed, alone: alone)
                } else {
                    await transcribeOnDevice(device, windows: windows, cover: { buffer[$0] }, landed: landed, alone: alone)
                }
                if let r = result {
                    decoded.tokens = r.tokens; decoded.frames = r.frames; decoded.ends = r.ends
                    onDevice = true
                    place(group.lowerBound, group.count, devicePlacement)
                    StageClock.mark("mel, encoder and decode on the device")
                    StageClock.lap(&lapT, "run: waiting for the device")
                }
            }
            if !onDevice, deviceOnly { throw DeviceRequired() }
            #if !os(WASI)
            // Alone on the engine (WindowQueue.beginAlone), the group and any retry of it run the serial way below.
            var ownsEngine = false
            if !onDevice, let queue = windowQueue { ownsEngine = await queue.beginAlone() }
            defer { if ownsEngine { windowQueue?.endAlone() } }
            // Through the engine's shared window queue, beside every other transcription's windows.
            if !onDevice, !ownsEngine, let queue = windowQueue {
                StageClock.mark("group setup")
                let windows = group.map { w in slice(starts[w], Swift.min(starts[w] + c.nSamples, available)) }
                let out = try await queue.transcribe(windows: windows, valids: valids, booster: booster) {
                    progress(reported(starts[group.lowerBound + $0 - 1]))
                }
                decoded.tokens = out.tokens; decoded.frames = out.frames; decoded.ends = out.ends
                for (i, on) in out.placements.enumerated() { place(group.lowerBound + i, 1, on) }
                onQueue = true
                StageClock.mark("mel, encoder and decode on the window queue")
            }
            #endif
            if !onDevice && !onQueue {
            // Shared between the two threads for the length of the group, so it
            // is allocated rather than held in an array whose buffer only one
            // of them may borrow at a time.
            let projections = UnsafeMutablePointer<Element>.allocate(
                capacity: group.count * stride)
            projections.initialize(repeating: 0, count: group.count * stride)
            defer { projections.deallocate() }

            // The decode consumes windows as the encoder produces them. Where
            // the two are on different processors this halves the group's cost;
            // where they are not, `decodeRunsBesideEncoder` is false and the
            // work item runs here once encoding is done.
            StageClock.mark("group setup")
            let gate = WindowGate()
            // Detached, so it does not inherit the actor `Voz` calls from and
            // can genuinely run while the encoder holds the calling thread. What
            // makes that safe is disjoint buffers: the encoder writes rows,
            // melOut and encOut, this reads `projections` and writes embed,
            // encStep, logits and the recurrent state, ordered by the gate.
            let shared = Projections(base: projections)
            let count = group.count
            #if os(WASI)
            // One thread: the decode runs while the encoder awaits the GPU (AntWebEngine's port of the layers),
            // taking turns at each await, and not at all otherwise.
            let decodeTask: Task<Void, Never>? = !engine.decodeRunsBesideEncoder ? nil : Task.detached {
                await self.decodeGroup(projections: shared, valids: valids,
                                       count: count, into: decoded,
                                       awaitWindow: { await gate.wait(for: $0) },
                                       isReady: { await gate.isReady($0) })
            }
            #else
            // Detaching drops the task-locals, so the run recorder is carried
            // over by hand, or the decoder's graph would be missing from the
            // call's record.
            let recorder = InferenceContext.runRecorder
            let decodeTask: Task<Void, Never>? = !engine.decodeRunsBesideEncoder ? nil : Task.detached {
                await InferenceContext.$runRecorder.withValue(recorder) {
                    #if canImport(Darwin)
                    await self.decodeWorker.run { worker in
                        await self.decodeGroup(projections: shared, valids: valids,
                                               count: count, into: decoded,
                                               awaitWindow: { await gate.wait(for: $0) },
                                               isReady: { await gate.isReady($0) },
                                               isolation: worker)
                    }
                    #else
                    await self.decodeGroup(projections: shared, valids: valids,
                                           count: count, into: decoded,
                                           awaitWindow: { await gate.wait(for: $0) },
                                           isReady: { await gate.isReady($0) })
                    #endif
                }
            }
            #endif

            do {
                // Windows do not depend on each other, so several go over at
                // once, in whichever of the two shapes the runtime pays for: a
                // batch is one call carrying several windows, depth is several
                // calls outstanding. Core ML's graph is a fixed shape, so its
                // engine takes one window a call and four calls at a time; the
                // browser's takes six windows in one call, which is where most
                // of its encoder speed comes from.
                //
                // The decode still sees windows in order: a batch that lands
                // early waits for its predecessors before the gate is told its
                // windows exist.
                let batch = Swift.max(1, engine.encodeBatch)
                // GPUTestHooks.split mel: the device's mel and encoder fill the projections, and the CPU decodes them.
                var projected = false
                if let device = liveTranscriber, device.melOnly {
                    let windows = group.map { w in slice(starts[w], Swift.min(starts[w] + c.nSamples, available)) }
                    projected = await projectOnDevice(device, windows: windows, cover: { buffer[$0] }, into: shared.base)
                    if projected {
                        place(group.lowerBound, group.count, devicePlacement)
                        for i in 0..<group.count { await gate.produced(); progress(reported(starts[group.lowerBound + i])) }
                    }
                }
                let batches = projected ? 0 : (group.count + batch - 1) / batch
                let depth = Swift.min(engine.encodeDepth, batches)
                func lanes(of b: Int) -> Int { Swift.min(batch, group.count - b * batch) }
                // A batch's audio, read out of the streaming buffer before the
                // encode rather than inside it: `ensure` and `release` move
                // that buffer between groups, and a slice is only a view.
                func audio(of b: Int) -> [ArraySlice<Float>] {
                    (0..<lanes(of: b)).map { lane in
                        let low = starts[group.lowerBound + b * batch + lane]
                        return slice(low, Swift.min(low + c.nSamples, available))
                    }
                }
                // Only after a batch is encoded do its windows exist for the
                // decode reading alongside this loop; each call site below
                // announces them in place, on the caller's isolation.
                func progressAt(_ b: Int, _ lane: Int) -> Double {
                    reported(starts[group.lowerBound + b * batch + lane])
                }

                if depth == 1 {
                    // One call at a time, made here rather than through a task
                    // group: that is the browser, where there is one thread to
                    // dispatch from and a child task per batch would buy
                    // nothing but its own bookkeeping.
                    for b in 0..<batches {
                        await Self.unwind(&turn)
                        WebWhere.mark("encode \(b)/\(batches)")
                        try await encode(windows: audio(of: b), slot: 0,
                                         into: shared.base + b * batch * stride)
                        WebWhere.mark("encoded \(b)/\(batches)")
                        place(group.lowerBound + b * batch, lanes(of: b), engine.encodedOn(slot: 0))
                        for lane in 0..<lanes(of: b) {
                            await gate.produced()
                            progress(progressAt(b, lane))
                        }
                    }
                } else {
                    // Windows are handed out from a cursor, `batch` to a GPU slot and the engine's cpuBatch to a CPU
                    // slot beside the GPU (cpuSlotsFrom): one window when the CPU has threads of its own, so it never
                    // holds work the GPU would have finished first. Calls finish in any order; the decode is told of
                    // their windows in order.
                    var landed = [Bool](repeating: false, count: group.count)
                    var announced = 0
                    // Slots are lent out and handed back, not computed from the
                    // call index: calls finish in any order, so `issued % depth`
                    // would hand a slot to a second call while the first was
                    // still writing it.
                    // GPU slots are lent first (popLast): a child task runs to its first await in the order it was
                    // added, and a CPU slot's window can hold the thread until it is done.
                    let cpuFrom = engine.cpuSlotsFrom.map { Swift.min($0, depth) } ?? depth
                    var free = Array(cpuFrom..<depth) + Array(0..<cpuFrom).reversed()
                    let split = engine.fixedSplit
                    try await withThrowingTaskGroup(of: (low: Int, count: Int, slot: Int, on: String?).self) { encodes in
                        var next = 0
                        var issued = 0
                        var running = 0
                        while next < group.count || running > 0 {
                            await Self.unwind(&turn)
                            while running < depth, next < group.count {
                                // A fixed split (the policy's cpuEvery) waits for a slot of the call's own kind.
                                let slot: Int
                                var take = batch
                                if let s = split, depth > s.gpuSlots {
                                    let cpu = issued % s.every == s.every - 1
                                    guard let i = free.lastIndex(where: { cpu ? $0 >= s.gpuSlots : $0 < s.gpuSlots }) else { break }
                                    slot = free.remove(at: i)
                                } else if cpuFrom < depth {
                                    if let i = free.lastIndex(where: { $0 < cpuFrom }) {
                                        slot = free.remove(at: i)
                                    } else if group.count - next > engine.cpuTail, let i = free.lastIndex(where: { $0 >= cpuFrom }) {
                                        slot = free.remove(at: i)
                                        take = Swift.max(1, engine.cpuBatch)
                                    } else { break }
                                } else {
                                    guard let f = free.popLast() else { break }
                                    slot = f
                                }
                                let low = next, count = Swift.min(take, group.count - next)
                                let windows = (0..<count).map { lane in
                                    let first = starts[group.lowerBound + low + lane]
                                    return slice(first, Swift.min(first + c.nSamples, available))
                                }
                                let out = shared
                                encodes.addTask { [self] in
                                    try await encode(windows: windows, slot: slot,
                                                     into: out.base + low * stride)
                                    return (low, count, slot, engine.encodedOn(slot: slot))
                                }
                                next += count
                                issued += 1
                                running += 1
                            }
                            guard let finished = try await encodes.next() else { break }
                            running -= 1
                            free.append(finished.slot)
                            place(group.lowerBound + finished.low, finished.count, finished.on)
                            for w in finished.low..<(finished.low + finished.count) { landed[w] = true }
                            while announced < group.count, landed[announced] {
                                await gate.produced()
                                progress(reported(starts[group.lowerBound + announced]))
                                announced += 1
                            }
                        }
                    }
                }
            } catch {
                // The windows the decode is waiting for are never coming.
                await gate.abandon(group.count)
                await decodeTask?.value
                throw error
            }
            StageClock.mark("mel and encoder (wall)")
            if let decodeTask {
                await decodeTask.value
            } else {
                // Not overlapping, so it runs here, once the encoder is done.
                // `gate.wait` would be a deadlock rather than a wait.
                WebWhere.mark("decode group")
                await decodeGroup(projections: shared, valids: valids,
                                  count: count, into: decoded, awaitWindow: { _ in })
                WebWhere.mark("decoded group")
            }
            if let error = decoded.error { throw error }
            StageClock.mark("decode after the encoder")
            }

            var tokens = decoded.tokens
            var emitFrames = decoded.frames
            var emitEnds = decoded.ends
            var extra = [Int: ([Int], [Int], [Int], Int)]()

            // Some windows come back empty even though they are full of speech.
            // This is the recogniser's own behaviour and not this runtime's: the
            // reference implementation refuses exactly the same crops, and on
            // one ten-minute file about a quarter of all fifteen-second crops at
            // half-second spacing produce nothing at all. It is not the audio
            // level, and it is not where the crop starts relative to a word; the
            // same seconds transcribe normally at a different crop length, and
            // the boundary between working and refusing moves with the content.
            //
            // Nothing in the boundary search can steer around that, so a refused
            // window is given the one thing that reliably changes the outcome: a
            // different length. Every refused window tested recovered when its
            // audio was shortened, and this costs a second pass only over the
            // windows that produced nothing, which is normally none of them.
            //
            // Audio that is not speech at all (music, room tone, a held
            // note) legitimately produces nothing from every window, and
            // retrying all of them doubles the work to learn that. So a run of
            // retries that recovers nothing switches retrying off, and any
            // recovery switches it back on: the cost is bounded on material
            // that has nothing to say, without giving up on a file that is
            // quiet for a while and then starts talking.
            //
            // A window can fail in two ways, and they look different. It can
            // produce nothing at all, or it can produce a plausible transcript
            // and stop partway through: one French window emitted 37% of its
            // audio and read perfectly, so nothing downstream could tell. Both
            // are the same behaviour and both are fixed by the same thing,
            // running the window at a different length: that one goes from 37%
            // to 99% at fourteen seconds instead of fifteen.
            //
            // A window counts as having stopped early by how much audio it left
            // after its last word, and only if that audio holds speech, so one
            // whose tail is genuinely silent is left alone.
            let refused = futileRetries >= Self.futileRetryLimit ? [] :
                group.enumerated().filter { i, w in
                    let low = starts[w]
                    let high = Swift.min(low + c.nSamples, available)
                    if tokens[i].isEmpty { return holdsSpeech(slice(low, high)) }
                    // The hole is not always at the end. A Czech window reached
                    // its final frame and still emitted a third of the words its
                    // neighbours did, because it said nothing at all across ten
                    // seconds in the middle. Looking only at what follows the
                    // last word misses that entirely, so this takes the largest
                    // silence between consecutive words, wherever it falls.
                    let (from, to) = widestSilence(emitFrames[i], upTo: valids[i])
                    guard Double(to - from) * c.secondsPerFrame > Self.truncationTail
                    else { return false }
                    let a = Swift.min(high, low + Int(Double(from) * c.secondsPerFrame
                        * Double(c.sampleRate)))
                    let b = Swift.min(high, low + Int(Double(to) * c.secondsPerFrame
                        * Double(c.sampleRate)))
                    // Judged against this window's own loudness rather than an
                    // absolute floor: a pause with room tone in it clears a
                    // fixed threshold, and rerunning genuine pauses costs more
                    // than it recovers.
                    return a < b && loudness(slice(a, b)) > Self.gapFloor * loudness(slice(low, high))
                }
            if !refused.isEmpty {
                // Retried together rather than one at a time, for the same
                // reason the first pass batches: a decode call costs about the
                // same whatever it carries. Run singly, a file of pure
                // non-speech (where every window is retried) runs at a third of
                // its usual speed instead of half.
                let retryProjections = UnsafeMutablePointer<Element>.allocate(
                    capacity: refused.count * stride)
                retryProjections.initialize(repeating: 0, count: refused.count * stride)
                defer { retryProjections.deallocate() }
                var retryValids = [Int](repeating: frames, count: refused.count)
                var retryStarts = [Int](repeating: 0, count: refused.count)
                var retryWindows: [ArraySlice<Float>] = []
                do {
                    for (slot, entry) in refused.enumerated() {
                        let windowStart = starts[entry.element]
                        // Where to run the window again. A window that produced
                        // nothing gets the same audio at a different length,
                        // which is the only thing that reliably changes the
                        // outcome. A window that stopped early gets something
                        // better than luck: the audio it missed, as a window of
                        // its own, starting a second before it gave up so the
                        // splice has an overlap to align on. Rerunning a
                        // truncated window at a different length is a coin flip
                        // (it rescued one of French's three worst and left the
                        // other two exactly where they were) because the model
                        // is sensitive to the crop in a way that does not
                        // reward guessing.
                        let stopped = widestSilence(emitFrames[entry.offset],
                                                    upTo: valids[entry.offset]).0
                        // Start the recovery window at the quietest point near
                        // where the last one gave up, rather than exactly there.
                        // Every other window start is chosen this way for the
                        // same reason: the recogniser is sensitive to where a
                        // crop begins, so handing it an arbitrary one wastes the
                        // rerun.
                        let gaveUp = windowStart
                            + Int(Double(stopped) * c.secondsPerFrame * Double(c.sampleRate))
                        let low = tokens[entry.offset].isEmpty ? windowStart
                            // `buffer` is the audio, not `out`: this searches the
                            // waveform for a quiet point. Reading the projections
                            // with sample indices lands in unmapped memory.
                            : quietestPoint(near: gaveUp, from: windowStart,
                                            limit: available, audio: { buffer[$0 - origin] })
                        let high = Swift.min(low + c.nSamples, available)
                        let shortened = tokens[entry.offset].isEmpty
                            ? low + Int(Self.retryFraction * Double(high - low)) : high
                        retryStarts[slot] = low
                        retryValids[slot] = Self.validEncoderFrames(
                            sampleCount: shortened - low, configuration: c)
                        // Retries fill a batch the same way the first pass
                        // does: with a batched engine a single-window call still
                        // pays a whole call's dispatch (six single retries were
                        // six of one file's twenty-one encoder calls). They keep
                        // to one call at a time on slot zero: there are rarely
                        // more than a handful, off the path a healthy file takes.
                        retryWindows.append(slice(low, shortened))
                    }
                }
                var retryTokens = [[Int]](repeating: [], count: refused.count)
                var retryFrames = [[Int]](repeating: [], count: refused.count)
                var retryEnds = [[Int]](repeating: [], count: refused.count)
                // On the device when the first pass ran there, else (or once it
                // fails) encoded a batch at a time on slot zero and decoded.
                var retried = false
                if onDevice, let device = liveTranscriber,
                   let r = await transcribeOnDevice(device, windows: retryWindows, cover: { buffer[$0] }, landed: { _ in }) {
                    retryTokens = r.tokens; retryFrames = r.frames; retryEnds = r.ends
                    retried = true
                }
                if !retried, deviceOnly { throw DeviceRequired() }
                #if !os(WASI)
                if !retried, !ownsEngine, let queue = windowQueue {
                    let out = try await queue.transcribe(windows: retryWindows, valids: retryValids, booster: booster)
                    retryTokens = out.tokens; retryFrames = out.frames; retryEnds = out.ends
                    retried = true
                }
                #endif
                if !retried {
                    let retryBatch = Swift.max(1, engine.encodeBatch)
                    for first in Swift.stride(from: 0, to: retryWindows.count, by: retryBatch) {
                        let batch = Array(retryWindows[first..<Swift.min(retryWindows.count, first + retryBatch)])
                        await Self.unwind(&turn)
                        try await encode(windows: batch, slot: 0, into: retryProjections + first * stride)
                    }
                    try await decode(projections: retryProjections, valids: retryValids,
                                     ends: &retryEnds,
                                     tokens: &retryTokens, frames: &retryFrames)
                }
                for (slot, entry) in refused.enumerated() {
                    if tokens[entry.offset].isEmpty {
                        // Nothing to keep, so the rerun replaces it.
                        tokens[entry.offset] = retryTokens[slot]
                        emitFrames[entry.offset] = retryFrames[slot]
                        emitEnds[entry.offset] = retryEnds[slot]
                    } else {
                        // The window said something before it stopped, and that
                        // part is good. The rerun covers what came after it, on
                        // its own timeline, and is spliced in behind it.
                        extra[entry.offset] = (retryTokens[slot], retryFrames[slot],
                                               retryEnds[slot], retryStarts[slot])
                    }
                    let recovered = !retryTokens[slot].isEmpty
                        && Double(retryValids[slot] - (retryFrames[slot].last ?? 0))
                            * c.secondsPerFrame <= Self.truncationTail
                    if recovered { futileRetries = 0 } else { futileRetries += 1 }
                }
            }

            StageClock.mark("retries")
            // Each window's timed words, then joined in order. One at a time: run side by side they took no less CPU,
            // and on a GPU host with a CPU quota the extra threads cost the next run its share.
            let buf = buffer, org = origin, avail = available, vocab = pieces
            func timed(_ t: [Int], _ f: [Int], _ e: [Int], at low: Int, energies: FrameEnergies?) -> [Word] {
                refineEnds(timedWords(tokens: t, frames: f, ends: e, pieces: vocab, secondsPerFrame: c.secondsPerFrame,
                                      timeOffset: Double(low) / Double(c.sampleRate)),
                           samples: buf[(low - org)..<(Swift.min(low + c.nSamples, avail) - org)],
                           windowStart: Double(low) / Double(c.sampleRate), sampleRate: Double(c.sampleRate), energies: energies)
            }
            let producedAll = group.enumerated().map { i, w in
                timed(tokens[i], emitFrames[i], emitEnds[i], at: starts[w], energies: i < energies.count ? energies[i] : nil)
            }
            StageClock.mark("timed words")
            for (i, w) in group.enumerated() {
                // The window's position in the file is how much audio precedes
                // it, not how many encoder frames do. Subsampling rounds up --
                // 1500 mel frames become ceil(1500/8) = 188 - so a frame-based
                // offset runs 40 ms long per window and accumulates: 9.6 s of
                // drift across an hour of audio.
                //
                // Every word the window produced is kept, including the part
                // past the next boundary: consecutive windows overlap, and that
                // tail is what lets the splice align them (see `spliceOverlap`).
                let produced = producedAll[i]
                func join(_ produced: [Word], at sample: Int) {
                    if words.isEmpty {
                        words = produced
                    } else {
                        words = spliceOverlap(words, produced,
                                              boundary: Double(sample) / Double(c.sampleRate),
                                              overlap: Self.boundarySearch)
                    }
                }
                join(produced, at: starts[w])
                if let (t, f, e, at) = extra[i] {
                    join(refineEnds(timedWords(tokens: t, frames: f, ends: e,
                                               vocabulary: assets.vocabulary,
                                               secondsPerFrame: c.secondsPerFrame,
                                               timeOffset: Double(at) / Double(c.sampleRate)),
                                    samples: slice(at, Swift.min(at + c.nSamples, available)),
                                    windowStart: Double(at) / Double(c.sampleRate),
                                    sampleRate: Double(c.sampleRate)),
                         at: at)
                }
            }
            processed = group.upperBound
            StageClock.mark("words and splice")
            StageClock.lap(&lapT, "run: retries, words and splice")
        }
        words = clampMonotonic(words)
        StageClock.dump()
        return (words.map(\.text).joined(separator: " "), words)
    }
}

#if canImport(Dispatch) && !os(Android)
/// VOZ_STAGES=1: wall time between the run's marks, and times added from other threads, logged at the end of a run.
enum StageClock {
    /// VOZ_STAGES=1: each run's stages, printed at its end (one transcription at a time). VOZ_STAGES=2: every run's
    /// stages summed over the whole process, each run timing itself (laps), printed once at exit: for transcriptions
    /// side by side.
    static let mode = ProcessInfo.processInfo.environment["VOZ_STAGES"] ?? ""
    static let on = mode == "1" || mode == "2" || mode == "3"
    /// VOZ_STAGES=3: as 2, with the process's CPU time in place of the wall clock (one transcription at a time).
    static let summed = mode == "2" || mode == "3"
    static let cpu = mode == "3"
    nonisolated(unsafe) private static var last = 0.0
    nonisolated(unsafe) private static var sums: [(String, Double)] = []
    nonisolated(unsafe) private static var runs = 0
    private static let lock = NSLock()
    static func now() -> Double {
        // The process's CPU time where the C library has clock_gettime; Windows' hasn't, so VOZ_STAGES=3 times the wall
        // clock there, as 2 does.
        #if canImport(Glibc) || canImport(Musl) || canImport(Darwin)
        if cpu { var t = timespec(); clock_gettime(CLOCK_PROCESS_CPUTIME_ID, &t); return Double(t.tv_sec) + Double(t.tv_nsec) * 1e-9 }
        #endif
        return Double(DispatchTime.now().uptimeNanoseconds) * 1e-9
    }
    /// VOZ_STAGES=2: the time since `t` under `name`, and `t` moves to now.
    static func lap(_ t: inout Double, _ name: String) {
        guard summed else { return }
        let n = now()
        add(name, seconds: n - t)
        t = n
    }
    /// VOZ_STAGES=2: one more run; the first registers the report at exit.
    static func ranOnce() {
        guard summed else { return }
        lock.lock(); defer { lock.unlock() }
        if runs == 0 { atexit { StageClock.report() } }
        runs += 1
    }
    static func report() {
        lock.lock(); defer { lock.unlock() }
        let line = sums.map { String(format: "%@ %.1fms (%.3fms a run)", $0.0, $0.1 * 1000, $0.1 * 1000 / Double(max(1, runs))) }
            .joined(separator: "\n  ")
        FileHandle.standardError.write("stages summed over \(runs) runs:\n  \(line)\n".data(using: .utf8)!)
    }
    /// The time since the previous mark under `name`; nil starts the run.
    static func mark(_ name: String?) {
        guard on, !summed else { return }
        let t = now()
        lock.lock(); defer { lock.unlock() }
        if let name { add(name, t - last) } else { sums = [] }
        last = t
    }
    static func add(_ name: String, _ s: Double, locked: Bool = true) {
        if let i = sums.firstIndex(where: { $0.0 == name }) { sums[i].1 += s } else { sums.append((name, s)) }
    }
    static func add(_ name: String, seconds s: Double) {
        guard on else { return }
        lock.lock(); defer { lock.unlock() }
        add(name, s)
    }
    static func dump() {
        guard on, !summed else { return }
        lock.lock(); defer { lock.unlock() }
        let line = sums.map { String(format: "%@ %.1fms", $0.0, $0.1 * 1000) }.joined(separator: " | ")
        FileHandle.standardError.write(("stages: " + line + "\nwindows by backend: " + WindowProof.take() + "\n").data(using: .utf8)!)
    }
}

/// Which backend ran each window: counts per backend for the run, printed with the stages (VOZ_STAGES=1), and one line a
/// batch on stderr with VOZ_WINDOW_LOG=1, so every GPU result carries its proof.
enum WindowProof {
    static let log = ProcessInfo.processInfo.environment["VOZ_WINDOW_LOG"] == "1"
    nonisolated(unsafe) private static var counts: [(String, Int)] = []
    private static let lock = NSLock()
    static func note(_ windows: Int, _ backend: String) {
        guard log || StageClock.on else { return }
        lock.lock(); defer { lock.unlock() }
        if let i = counts.firstIndex(where: { $0.0 == backend }) { counts[i].1 += windows } else { counts.append((backend, windows)) }
        if log { FileHandle.standardError.write("windows: \(windows) on \(backend)\n".data(using: .utf8)!) }
    }
    /// The run's counts, cleared.
    static func take() -> String {
        lock.lock(); defer { lock.unlock() }
        let line = counts.map { "\($0.0) \($0.1)" }.joined(separator: ", ")
        counts = []
        return line
    }
}
#else
/// No stage timer where Foundation's locks and Dispatch's clock are missing (Android's FoundationEssentials, WASI).
enum StageClock {
    static let on = false
    static let summed = false
    static func now() -> Double { 0 }
    static func lap(_ t: inout Double, _ name: String) {}
    static func ranOnce() {}
    static func mark(_ name: String?) {}
    static func add(_ name: String, seconds s: Double) {}
    static func dump() {}
}
enum WindowProof {
    static func note(_ windows: Int, _ backend: String) {}
}
#endif


/// WEB PROTOTYPE: the pipeline's last step and how many, for a page finding where a transcription stalls (antWhere).
@_spi(VozWeb) public enum WebWhere {
    nonisolated(unsafe) public static var last = ""
    nonisolated(unsafe) public static var count = 0
    @inline(__always) public static func mark(_ s: @autoclosure () -> String) {
        #if os(WASI)
        last = s(); count &+= 1
        #endif
    }
}
