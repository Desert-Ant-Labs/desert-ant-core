#if !os(WASI)
#if os(Android)
// Do not import Foundation on Android: it pulls in the full ICU payload.
// Use FoundationEssentials to keep ICU out of the SDK.
import Android
import FoundationEssentials
#else
import Foundation
#endif
import DesertAnt
import Inference

#if os(Android)
/// NSLock without Foundation, which FoundationEssentials does not have. The mutex is on the heap: pthread needs a
/// stable address, which a stored property does not promise.
final class WindowQueueLock: @unchecked Sendable {
    private let m = UnsafeMutablePointer<pthread_mutex_t>.allocate(capacity: 1)
    init() { pthread_mutex_init(m, nil) }
    deinit { pthread_mutex_destroy(m); m.deallocate() }
    func lock() { pthread_mutex_lock(m) }
    func unlock() { pthread_mutex_unlock(m) }
}
#else
typealias WindowQueueLock = NSLock
#endif

/// The windows of every transcription in flight on one engine, through its encoder slots and its decode lanes together.
///
/// Without it a transcription owns the engine for its whole run, so a 10s recording fills one of four encoder slots and
/// one of 16-24 decode lanes while every other recording waits its turn. Here each transcription hands its windows in and
/// waits for their tokens: the slots take the oldest windows of any recording as they come free, and the decode fills
/// its lanes with encoded windows of any recording. Only scheduling changes: a window is staged, encoded and decoded
/// exactly as on its own (its encode is one window a call on these engines, and a decode step runs each lane's rows on
/// their own), so every transcript is the one the recording gives alone.
///
/// Where the engine decodes beside its encoder (Core ML, the CPU kernels' AVX2 and Arm big.LITTLE profiles) the decode
/// runs whenever a window is ready. Where it doesn't (the CPU kernels' AVX-512 and Arm big profiles, whose decode and
/// encoders share the cores), encoding and decoding take turns as a recording's groups do: the slots encode up to a
/// group's worth of windows, then the decode takes them all.
///
/// Memory is the windows in flight: a window's projections exist from its encode to the end of its decode, at most
/// `Pipeline.batchWindows` of them encoded and waiting at once, which is what one recording's group holds anyway.
final class WindowQueue: @unchecked Sendable {
    /// What a transcription's windows produced, in the order it handed them in.
    struct Output {
        var tokens: [[Int]], frames: [[Int]], ends: [[Int]]
        /// Where each window was encoded (Engine.encodedOn), nil when the engine doesn't say.
        var placements: [String?]
    }

    /// One call's windows, and the transcription waiting for them.
    private final class Group: @unchecked Sendable {
        var out: Output
        var remaining: Int
        var encoded = 0
        var error: Error?
        /// Cancelled or failed: its windows leave the queue, and what it still had in flight is dropped as it lands.
        var closed = false
        /// Its windows in an encoder slot now. A closed call returns once this is 0, so none of its encodes outlive it:
        /// Voz may hand the next call to another runtime (the CPU kernels after a GPU that didn't open) as soon as it
        /// returns.
        var encoding = 0
        var waiter: CheckedContinuation<Void, Never>?
        /// Done: every window decoded, or closed with none still encoding.
        var settled: Bool { remaining == 0 || (closed && encoding == 0) }
        init(count: Int) {
            out = Output(tokens: Array(repeating: [], count: count), frames: Array(repeating: [], count: count),
                         ends: Array(repeating: [], count: count), placements: Array(repeating: nil, count: count))
            remaining = count
        }
    }

    private final class Job: @unchecked Sendable {
        let group: Group, index: Int, id: Int
        let audio: ArraySlice<Float>, valid: Int, booster: Booster?
        /// The run recorder of the call that handed the window in: the encode and decode run on the queue's tasks, which
        /// task-locals don't reach.
        let recorder: RunRecorder?
        var projections: UnsafeMutablePointer<Element>?
        let region: ProjectionRegion
        init(group: Group, index: Int, id: Int, audio: ArraySlice<Float>, valid: Int, booster: Booster?, recorder: RunRecorder?,
             region: ProjectionRegion) {
            self.group = group; self.index = index; self.id = id
            self.audio = audio; self.valid = valid; self.booster = booster; self.recorder = recorder; self.region = region
        }
        /// Under the queue's lock.
        func release() { if let p = projections { region.give(p) }; projections = nil }
    }

    /// The projections of the windows in flight, `stride` elements each, as slabs of one region: taken when the queue gets
    /// busy and freed once every slab is back. One allocation a window, freed on whichever thread its decode ran, made
    /// glibc keep them in its per-thread arenas: a process that loaded and dropped Voz many times grew by gigabytes. The
    /// region is over glibc's largest mmap threshold (32MB), so it is a mapping of its own that goes back to the system
    /// when freed, and its pages are committed only as slabs are used. Used only under the queue's lock.
    private final class ProjectionRegion {
        private let stride: Int, count: Int
        private var base: UnsafeMutablePointer<Element>?
        /// Slabs given back, to hand out again; slabs from `next` on were never handed out. Neither holds more than the
        /// slabs in use, which matters where `count` is large (a small stride, as in the tests).
        private var spare: [Int] = []
        private var next = 0, inUse = 0

        init(stride: Int, slabs: Int) {
            self.stride = stride
            count = max(slabs, (32 << 20) / max(1, stride * MemoryLayout<Element>.stride) + 1)
        }

        /// A window's projections: a slab of the region, or an allocation of its own once every slab is in use.
        func take() -> UnsafeMutablePointer<Element> {
            if base == nil { base = .allocate(capacity: count * stride) }
            let i: Int
            if let s = spare.popLast() {
                i = s
            } else if next < count {
                i = next
                next += 1
            } else {
                return .allocate(capacity: stride)
            }
            inUse += 1
            return base! + i * stride
        }

        func give(_ p: UnsafeMutablePointer<Element>) {
            guard let b = base, p >= b, p < b + count * stride else { p.deallocate(); return }
            spare.append((p - b) / stride)
            inUse -= 1
            if inUse == 0 {
                b.deallocate()
                base = nil
                spare = []
                next = 0
            }
        }

        /// Whether the region is allocated now, for tests.
        var isAllocated: Bool { base != nil }

        deinit { base?.deallocate() }
    }

    /// What to do once the lock is released.
    private struct Actions {
        var encodes: [(slot: Int, jobs: [Job])] = []
        var startDecode = false
        var resume: [CheckedContinuation<Void, Never>] = []
        func merged(_ more: Actions) -> Actions {
            var a = self
            a.encodes += more.encodes
            a.startDecode = a.startDecode || more.startDecode
            a.resume += more.resume
            return a
        }
    }

    private let engine: Engine
    private let buffers: PipelineBuffers
    private let assets: Assets
    private let stride: Int
    private let batch: Int
    /// Whether the decode runs beside the encoder, or the two take turns.
    private let beside: Bool
    /// Windows encoded or encoding but not yet decoding, at most.
    let backlog: Int
    #if canImport(Darwin)
    /// The decode's own thread. See ``DecodeWorker``.
    private let decodeWorker = DecodeWorker()
    #endif

    private let lock = WindowQueueLock()
    private var queued: [Job] = []
    private var head = 0
    private var ready: [Job] = []
    private var encoding = 0
    private var free: [Int]
    private var nextID = 0
    private var decodeRunning = false
    /// Encoding pauses while the decode has its turn (when it doesn't run beside the encoder).
    private var decodeTurn = false
    private var decodeWaiter: CheckedContinuation<Void, Never>?
    /// The jobs in the decode's lanes, by id.
    private var inLanes: [Int: Job] = [:]
    /// The engine's device decode that has thrown: the CPU decodes while the engine has no other. Kept by identity, as
    /// Pipeline keeps it, so a GPU the engine's selection opens after the failed one (the plan's next entry) is used again.
    private var failedDecoder: ObjectIdentifier?
    /// Where the windows' projections live. Enough slabs for the backlog twice (the device decode holds one batch while
    /// the slots refill it) and the lanes.
    private let region: ProjectionRegion

    init(engine: Engine, buffers: PipelineBuffers, assets: Assets) {
        self.engine = engine
        self.buffers = buffers
        self.assets = assets
        stride = assets.configuration.jointHidden * assets.configuration.encFrames
        batch = max(1, engine.encodeBatch)
        beside = engine.decodeRunsBesideEncoder
        free = Array((0..<max(1, min(engine.encodeDepth, buffers.slots.count))).reversed())
        backlog = Self.backlog(slots: free.count * batch, memory: ProcessInfo.processInfo.physicalMemory)
        region = ProjectionRegion(stride: stride, slabs: 2 * backlog + engine.decodeLanes)
    }

    /// Whether the projections' region is allocated now, for tests.
    var holdsRegion: Bool { locked { region.isAllocated } }

    /// The windows encoded or encoding at once: a group's worth (Pipeline.batchWindows, which one recording holds anyway)
    /// on a device with 12GB or more, a share of it scaled to the memory below that, and never fewer than the slots
    /// take at once. On a Raspberry Pi 5 (8GB) the full 64 held 17MB more than one recording at a time at 64
    /// recordings; a phone with less memory holds fewer windows still.
    static func backlog(slots: Int, memory: UInt64) -> Int {
        let full = Pipeline.batchWindows
        let gb = Double(memory) / Double(1 << 30)
        let scaled = gb >= 12 ? full : Int(Double(full) * gb / 16)
        return max(slots, 1, scaled)
    }

    // MARK: - One recording alone

    /// Transcriptions running on the queue's pipelines (Pipeline.runShared), for ``beginAlone()``.
    private var recordings = 0
    /// Set while one recording runs a group on the engine itself, the serial way: no window is encoded or decoded here
    /// meanwhile, and the windows handed in wait for it.
    private var alone = false
    /// The recording waiting for the decode to leave the engine's buffers before it runs alone.
    private var aloneWaiter: CheckedContinuation<Void, Never>?
    private var aloneGroups = 0
    /// Groups run alone so far, for tests.
    var groupsRunAlone: Int { locked { aloneGroups } }

    func enter() { locked { recordings += 1 } }
    func leave() { locked { recordings -= 1 } }

    /// With one recording in flight and nothing else here, lets it run its group the serial way, exactly as it would
    /// without the queue, and returns true; ``endAlone()`` hands the engine back. Sharing pays only with company: alone,
    /// the queue's scheduling cost a 9s clip about 1ms on the Radeon 780M. Waits, if it must, only for a decode that
    /// has nothing left and is leaving (it zeroes the decode buffers when it starts, so the two never overlap).
    func beginAlone() async -> Bool {
        let (granted, wait) = locked { () -> (Bool, Bool) in
            guard !alone, recordings <= 1, queuedCount == 0, encoding == 0, ready.isEmpty, inLanes.isEmpty else { return (false, false) }
            alone = true
            aloneGroups += 1
            return (true, decodeRunning)
        }
        guard granted else { return false }
        // A decode parked waiting for windows wakes, sees that none are coming and leaves.
        perform(locked { pump() })
        if wait {
            await park({ !self.decodeRunning }, { self.aloneWaiter = $0 })
        }
        return true
    }

    /// Ends ``beginAlone()``: the windows handed in meanwhile go to the slots.
    func endAlone() {
        perform(locked { () -> Actions in
            alone = false
            return pump()
        })
    }

    private var queuedCount: Int { queued.count - head }

    /// Jobs the queue still references, taken or not, for tests.
    var jobsKept: Int { locked { queued.count } }

    /// Windows holding projections now (encoded, waiting or in a lane), for tests.
    var windowsHeld: Int { locked { ready.count + inLanes.count } }

    /// `body` under the lock: synchronous, so it never holds the lock across a suspension.
    private func locked<T>(_ body: () throws -> T) rethrows -> T {
        lock.lock()
        defer { lock.unlock() }
        return try body()
    }

    /// Parks on `slot` (set under the lock) unless `ready` already holds.
    private func park(_ ready: @escaping () -> Bool, _ slot: @escaping (CheckedContinuation<Void, Never>) -> Void) async {
        await withCheckedContinuation { (c: CheckedContinuation<Void, Never>) in
            let now = locked { () -> Bool in
                if ready() { return true }
                slot(c)
                return false
            }
            if now { c.resume() }
        }
    }

    // MARK: - A transcription's side

    /// Encodes and decodes `windows` (slices of the caller's audio, read in place) beside every other call's, and
    /// returns what they produced. `progress(n)` after each further window is encoded, n windows so far. A cancelled
    /// call's windows leave the queue at once and it throws CancellationError; a window that fails fails its call alone.
    /// Either way the call returns once the windows it had in an encoder slot have landed.
    func transcribe(windows: [ArraySlice<Float>], valids: [Int], booster: Booster?,
                    progress: (Int) -> Void = { _ in },
                    isolation: isolated (any Actor)? = #isolation) async throws -> Output {
        try Task.checkCancellation()
        if windows.isEmpty { return Output(tokens: [], frames: [], ends: [], placements: []) }
        let group = Group(count: windows.count)
        let recorder = InferenceContext.runRecorder
        let actions = locked { () -> Actions in
            for (i, w) in windows.enumerated() {
                queued.append(Job(group: group, index: i, id: nextID, audio: w, valid: valids[i], booster: booster, recorder: recorder,
                                  region: region))
                nextID &+= 1
            }
            return pump()
        }
        perform(actions)

        var reported = 0
        await withTaskCancellationHandler {
            while true {
                let (encoded, done) = locked { (group.encoded, group.settled) }
                if encoded > reported { progress(encoded); reported = encoded }
                if done { break }
                let seen = reported
                await park({ group.settled || (!group.closed && group.encoded > seen) }, { group.waiter = $0 })
            }
        } onCancel: {
            close(group, CancellationError())
        }
        let (error, out) = locked { () -> (Error?, Output) in
            // The call is done: nothing in the queue may keep its audio, whatever other calls still have queued.
            forget(group)
            return (group.error, group.out)
        }
        if let error { throw error }
        return out
    }

    /// Ends `group` with `error`: its queued and encoded windows leave the queue now, freeing their projections; the
    /// ones encoding or in a lane are dropped when they land, and the call waits for the encoding ones.
    private func close(_ group: Group, _ error: Error) {
        perform(locked { () -> Actions in
            var actions = Actions()
            closeLocked(group, error, &actions)
            return actions.merged(pump())
        })
    }

    /// Drops the jobs taken and `group`'s jobs still queued. Under the lock.
    private func forget(_ group: Group) {
        queued = queued[head...].filter { $0.group !== group }
        head = 0
    }

    private func closeLocked(_ group: Group, _ error: Error, _ actions: inout Actions) {
        guard !group.closed else { return }
        group.closed = true
        group.error = error
        forget(group)
        ready.removeAll { j in
            guard j.group === group else { return false }
            j.release()
            return true
        }
        if let w = group.waiter { group.waiter = nil; actions.resume.append(w) }
    }

    // MARK: - Scheduling

    /// Hands free slots their next windows and starts or wakes the decode. Under the lock.
    private func pump() -> Actions {
        var a = Actions()
        while !alone, !free.isEmpty, !(decodeTurn && !beside), encoding + ready.count < backlog {
            var take: [Job] = []
            while take.count < batch, head < queued.count {
                let j = queued[head]
                head += 1
                if !j.group.closed { take.append(j) }
            }
            if take.isEmpty { break }
            for j in take { j.group.encoding += 1 }
            encoding += take.count
            a.encodes.append((free.removeLast(), take))
        }
        if head == queued.count {
            // Drained: drop the jobs taken, which hold slices of their callers' recordings.
            queued.removeAll(keepingCapacity: true)
            head = 0
        } else if head > 256, head * 2 > queued.count {
            queued.removeFirst(head)
            head = 0
        }
        if !alone, !decodeRunning, !ready.isEmpty {
            if beside {
                decodeRunning = true
                a.startDecode = true
            } else if encoding == 0, queuedCount == 0 || ready.count >= backlog || queued[head...].allSatisfy({ $0.group.closed }) {
                decodeRunning = true
                decodeTurn = true
                a.startDecode = true
            }
        }
        if let w = decodeWaiter { decodeWaiter = nil; a.resume.append(w) }
        return a
    }

    private func perform(_ a: Actions) {
        for c in a.resume { c.resume() }
        for (slot, jobs) in a.encodes {
            Task.detached { [self] in await encode(slot: slot, jobs: jobs) }
        }
        if a.startDecode {
            #if canImport(Darwin)
            Task.detached { [self] in await decodeWorker.run { worker in await self.decodeLoop(isolation: worker) } }
            #else
            Task.detached { [self] in await decodeLoop(isolation: nil) }
            #endif
        }
    }

    // MARK: - Encoder

    private func encode(slot: Int, jobs: [Job]) async {
        let c = assets.configuration
        let frontend = buffers.slots[slot]
        for (lane, j) in jobs.enumerated() {
            Pipeline.stage(window: j.audio, lane: lane, into: frontend, configuration: c)
        }
        var failure: Error?
        do {
            try await InferenceContext.$runRecorder.withValue(jobs[0].recorder) {
                try await engine.encode(slot: slot, lanes: jobs.count, buffers: buffers, isolation: nil)
            }
        } catch {
            failure = error
        }
        let on = engine.encodedOn(slot: slot)
        if failure == nil {
            let slabs = locked { jobs.map { _ in region.take() } }
            for (lane, j) in jobs.enumerated() {
                slabs[lane].update(from: frontend.encOut.ptr + lane * stride, count: stride)
                j.projections = slabs[lane]
            }
        }
        perform(locked { () -> Actions in
            var actions = Actions()
            encoding -= jobs.count
            free.append(slot)
            for j in jobs { j.group.encoding -= 1 }
            for j in jobs {
                if j.group.closed {
                    j.release()
                    // The last of a closed call's encodes: it may return now.
                    if j.group.settled, let w = j.group.waiter { j.group.waiter = nil; actions.resume.append(w) }
                    continue
                }
                if let failure {
                    j.release()
                    closeLocked(j.group, failure, &actions)
                    continue
                }
                j.group.out.placements[j.index] = on
                j.group.encoded += 1
                ready.append(j)
                if let w = j.group.waiter { j.group.waiter = nil; actions.resume.append(w) }
            }
            return actions.merged(pump())
        })
    }

    // MARK: - Decode

    private enum Next { case step, wait, exit(Actions), device([Job]) }

    /// What the decode does next, its lanes filled from the encoded windows. Under the lock.
    private func plan(_ lanes: LaneDecode) -> Next {
        // Windows whose call was cancelled or failed leave their lanes.
        lanes.evict { id in inLanes[id]?.group.closed ?? true }
        for (id, j) in inLanes where j.group.closed { j.release(); inLanes[id] = nil }
        if let d = engine.deviceDecoder, ObjectIdentifier(d) != failedDecoder, !lanes.anyActive, !ready.isEmpty,
           ready.allSatisfy({ $0.booster == nil }) {
            defer { ready = [] }
            return .device(ready)
        }
        while !ready.isEmpty, let lane = lanes.firstFree {
            let j = ready.removeFirst()
            inLanes[j.id] = j
            lanes.admit(lane, id: j.id, projections: j.projections!, valid: j.valid, booster: j.booster)
        }
        // While a recording runs alone nothing more is encoded, so nothing is coming: the decode leaves.
        let coming = alone ? 0 : queuedCount + encoding
        if !lanes.anyActive {
            if beside, coming > 0 { return .wait }
            decodeRunning = false
            decodeTurn = false
            var actions = pump()
            if let w = aloneWaiter { aloneWaiter = nil; actions.resume.append(w) }
            return .exit(actions)
        }
        if beside, !Pipeline.eagerThroughout, lanes.firstFree != nil, coming > 0, coming + ready.count > Pipeline.eagerTail {
            return .wait
        }
        return .step
    }

    /// Hands out what a step finished and failed. Under the lock.
    private func settle(_ finished: [LaneDecode.Finished], _ failed: [LaneDecode.Failed], engineFailure: Error?, ids: [Int]) -> Actions {
        var actions = Actions()
        for f in finished {
            guard let j = inLanes.removeValue(forKey: f.id) else { continue }
            j.release()
            let g = j.group
            guard !g.closed else { continue }
            g.out.tokens[j.index] = f.tokens
            g.out.frames[j.index] = f.frames
            g.out.ends[j.index] = f.ends
            g.remaining -= 1
            if g.remaining == 0, let w = g.waiter { g.waiter = nil; actions.resume.append(w) }
        }
        for f in failed {
            guard let j = inLanes.removeValue(forKey: f.id) else { continue }
            j.release()
            closeLocked(j.group, f.error, &actions)
        }
        if let engineFailure {
            // A failure no lane shows alone: every window in a lane fails its call, and the lanes start over.
            for id in ids {
                guard let j = inLanes.removeValue(forKey: id) else { continue }
                j.release()
                closeLocked(j.group, engineFailure, &actions)
            }
        }
        var more = pump()
        more.startDecode = false
        return actions.merged(more)
    }

    /// The decode's turn: fills free lanes with encoded windows, oldest first, and steps until none are left. Beside
    /// the encoder, a lane on an engine that isn't eager waits for the windows still encoding, as Pipeline.decode does,
    /// so steps go full until the last `Pipeline.eagerTail` windows.
    private func decodeLoop(isolation: isolated (any Actor)?) async {
        var lanes = LaneDecode(engine: engine, buffers: buffers, assets: assets)
        while true {
            switch locked({ plan(lanes) }) {
            case .exit(let actions):
                perform(actions)
                return
            case .device(let jobs):
                decodeOnDevice(jobs)
                continue
            case .wait:
                await park({ !self.ready.isEmpty || self.queuedCount + self.encoding == 0 }, { self.decodeWaiter = $0 })
                continue
            case .step:
                break
            }
            let ids = lanes.activeIDs
            let recorder = locked { ids.first.flatMap { inLanes[$0]?.recorder } }
            var finished: [LaneDecode.Finished] = []
            var failed: [LaneDecode.Failed] = []
            var engineFailure: Error?
            do {
                finished = try await InferenceContext.$runRecorder.withValue(recorder) {
                    try await lanes.step(isolate: true, failed: &failed, isolation: isolation)
                }
            } catch {
                engineFailure = error
            }
            let actions = locked { settle(finished, failed, engineFailure: engineFailure, ids: ids) }
            if engineFailure != nil { lanes = LaneDecode(engine: engine, buffers: buffers, assets: assets) }
            perform(actions)
        }
    }

    /// Encoded windows without a vocabulary bias through the engine's device decode, together; a failure leaves the
    /// device off and the windows go back to the CPU's lanes.
    private func decodeOnDevice(_ jobs: [Job]) {
        guard let device = engine.deviceDecoder else { requeue(jobs); return }
        let c = assets.configuration
        let all = UnsafeMutablePointer<Element>.allocate(capacity: jobs.count * stride)
        defer { all.deallocate() }
        for (i, j) in jobs.enumerated() { (all + i * stride).update(from: j.projections!, count: stride) }
        do {
            let r = try InferenceContext.$runRecorder.withValue(jobs[0].recorder) {
                try device.decode(projections: all, frames: c.encFrames, valid: jobs.map(\.valid), blank: c.blankIdx, durations: c.durations)
            }
            perform(locked { () -> Actions in
                var actions = Actions()
                for (i, j) in jobs.enumerated() {
                    j.release()
                    let g = j.group
                    guard !g.closed else { continue }
                    g.out.tokens[j.index] = r.tokens[i]
                    g.out.frames[j.index] = r.frames[i]
                    g.out.ends[j.index] = r.ends[i]
                    g.remaining -= 1
                    if g.remaining == 0, let w = g.waiter { g.waiter = nil; actions.resume.append(w) }
                }
                var more = pump()
                more.startDecode = false
                return actions.merged(more)
            })
        } catch {
            Log.warning("The GPU decode failed (\(error)), so the CPU decodes.", source: VozModel.id)
            locked { failedDecoder = ObjectIdentifier(device) }
            requeue(jobs)
        }
    }

    private func requeue(_ jobs: [Job]) {
        locked { ready.insert(contentsOf: jobs, at: 0) }
    }
}
#endif
