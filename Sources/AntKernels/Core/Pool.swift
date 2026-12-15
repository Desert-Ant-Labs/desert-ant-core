// Pinned worker threads. A worker spins on the generation counter for `spin` seconds after its last job (a decode
// call's jobs come microseconds apart), then sleeps on a futex so idle cores are free for other work.
//
// Two kinds of job. `run` calls a job once on each thread and waits for every one of them. `items` hands out chunks
// of [0, count) from a shared counter and waits for the items, not the threads: a worker the system has descheduled
// (another process on the core, a little core) leaves its share to the others instead of holding up the caller, and
// one that wakes after the job is over finds nothing left to take. Without that, one busy core cost Voz's encoder a
// third of its speed on a Raspberry Pi 5 (another app at 10-20% of one core: 30.0s against 19.8s for 5 min of audio).
import CAntKernels

/// Called once per thread: (thread index, thread count, context).
public typealias Job = @convention(c) (Int, Int, UnsafeMutableRawPointer?) -> Void
/// Called for a chunk [a, b) of an items job: (context, a, b).
public typealias ItemsBody = @convention(c) (UnsafeMutableRawPointer?, Int, Int) -> Void

/// The threads, owned by whoever runs jobs on them: when the pool goes away they park for the next pool (see
/// ant_thread_start) and exit after idling ANT_IDLE_SECONDS. One caller at a time: a job submitted while another runs
/// overwrites it. Each ConformerModel slot and decode runner has its own pool, and the moderator runs its VisionNet
/// under a lock.
public final class Pool: @unchecked Sendable {
    let crew: Crew

    /// `threads` includes the caller, which runs share 0 and stays unpinned outside `withCaller`: threads it creates
    /// later inherit its affinity. Workers are pinned to the 2nd, 3rd... fastest CPUs from `pinBase`
    /// (ant_pin). Jobs that are not `wide` run on the first `narrow` threads (all of them by default): the caller and
    /// the fastest workers. A worker the system can't start leaves the pool smaller.
    public init(threads: Int, narrow: Int? = nil, pinBase: Int = 0) {
        crew = Crew(threads: threads, narrow: narrow, pinBase: pinBase)
    }

    deinit { crew.shutdown() }

    public var threads: Int { crew.threads }
    public var narrow: Int { crew.narrow }

    /// Run `body` with the calling thread on the `pinBase`-th fastest CPU when `pinned` (where workers are pinned, or
    /// with `always` on Linux and Android every time), else off its workers' cores where they share one (SMT, or
    /// Windows' P and E cores: on a worker's sibling, share 0 runs at half speed and every job waits for it). The
    /// thread's affinity comes back after.
    @inline(__always)
    public func withCaller<T>(pinned: Bool = false, always: Bool = false, _ body: () throws -> T) rethrows -> T {
        ant_caller_enter(pinned ? Int32(crew.pinBase) : -1, always ? 1 : 0, Int32(crew.pinBase + 1), Int32(crew.threads - 1))
        defer { ant_caller_leave() }
        return try body()
    }

    @inline(__always)
    public func parallelFor(_ count: Int, wide: Bool = false, _ body: (Int, Int) -> Void) { crew.parallelFor(count, wide: wide, body) }

    /// Run body(arg, a, b) over chunks of [0, count) and wait for all of them. `chunk` items at a time (default: four
    /// chunks per thread); `wide` uses every thread, where those past `narrow` take one item at a time and stop
    /// while `reserve` items are left.
    @inline(__always)
    public func items(_ count: Int, _ body: ItemsBody, _ arg: UnsafeMutableRawPointer?, chunk: Int = 0, wide: Bool = false,
                      reserve: Int = 0) {
        crew.items(count, body, arg, chunk: chunk, wide: wide, reserve: reserve)
    }

    /// Run `job` once on each of the first `narrow` threads, or every thread when `wide`, and wait for all of them.
    @inline(__always)
    public func run(_ job: Job, _ context: UnsafeMutableRawPointer?, wide: Bool = false) { crew.run(job, context, wide: wide) }
}

/// What the caller and the workers share. Each worker holds it until it stops, so it outlives the pool.
final class Crew: @unchecked Sendable {
    private(set) var threads = 1, narrow = 1
    let pinBase: Int
    /// Seconds a worker spins after a job before it sleeps.
    let spin: Double
    /// Even while a job is published, odd while the caller writes the next one (a seqlock: a worker reads the job's
    /// fields between two reads of the same even generation).
    let generation: UnsafeMutablePointer<Int32>
    let sleepers: UnsafeMutablePointer<Int32>, finished: UnsafeMutablePointer<Int32>
    /// Items jobs: the generation that published the job (high 32 bits) and the next item to hand out (low 32),
    /// moved on by compare-and-swap so a stale worker can never take an item; and the items done.
    let claim: UnsafeMutablePointer<UInt64>, done: UnsafeMutablePointer<Int32>
    var job: Job? = nil
    var context: UnsafeMutableRawPointer? = nil
    struct Items { var body: ItemsBody; var arg: UnsafeMutableRawPointer?; var count: Int; var chunk: Int; var reserve: Int }
    var items = Items(body: { _, _, _ in }, arg: nil, count: 0, chunk: 1, reserve: 0)
    var isItems = false
    var width = 1
    var stop = false

    /// No spinning under a cgroup CPU quota: a spinning worker spends the quota the working threads need, and once it
    /// runs out every thread in the container waits for the next period (100ms by default).

    static func idleSpin(micros: Int, quota: Double) -> Double { quota > 0 ? 0 : Double(micros) / 1e6 }

    init(threads wanted: Int, narrow: Int?, pinBase: Int) {
        self.pinBase = pinBase
        spin = Crew.idleSpin(micros: CPUProfile.current.spinMicros, quota: ant_cpu_quota())
        generation = .allocate(capacity: 1); generation.initialize(to: 0)
        sleepers = .allocate(capacity: 1); sleepers.initialize(to: 0)
        finished = .allocate(capacity: 1); finished.initialize(to: 0)
        claim = .allocate(capacity: 1); claim.initialize(to: 0)
        done = .allocate(capacity: 1); done.initialize(to: 0)
        var started = 1
        while started < wanted {
            let box = Unmanaged.passRetained(WorkerArg(crew: self, index: started)).toOpaque()
            guard ant_thread_start({ Crew.worker($0!) }, box) == 0 else {
                Unmanaged<WorkerArg>.fromOpaque(box).release()
                break
            }
            started += 1
        }
        threads = started
        self.narrow = min(max(narrow ?? started, 1), started)
    }

    deinit {
        generation.deallocate(); sleepers.deallocate(); finished.deallocate(); claim.deallocate(); done.deallocate()
    }

    @inline(__always) func gen() -> Int32 { ant_atomic_load(generation) }

    static func worker(_ raw: UnsafeMutableRawPointer) {
        let arg = Unmanaged<WorkerArg>.fromOpaque(raw).takeRetainedValue()
        let crew = arg.crew, me = arg.index
        // A pin that fails (an Android app's big cores while it is in the background) is tried again each time the
        // worker wakes from sleep, outside any job.
        var pinned = ant_pin(Int32(crew.pinBase + me)) == 0
        var seen: Int32 = 0
        while true {
            var g = crew.gen()
            if g == seen || g & 1 != 0 {
                let until = ant_now() + crew.spin
                var n = 0
                while g == seen || g & 1 != 0 {
                    n += 1
                    if n & 255 == 0 && ant_now() > until {
                        ant_atomic_add(crew.sleepers, 1)
                        g = crew.gen()
                        if g == seen { ant_wait(crew.generation, seen) }
                        ant_atomic_add(crew.sleepers, -1)
                        if !pinned { pinned = ant_pin(Int32(crew.pinBase + me)) == 0 }
                    }
                    g = crew.gen()
                }
            }
            let stop = crew.stop, isItems = crew.isItems, width = crew.width, job = crew.job, context = crew.context
            let it = crew.items
            ant_fence_acquire()
            if crew.gen() != g { continue }
            seen = g
            if stop { return }
            if me >= width { continue }
            if isItems {
                crew.drain(it, me: me, tag: g)
            } else {
                job!(me, width, context)
                ant_atomic_add(crew.finished, 1)
            }
        }
    }

    /// Take chunks of an items job until none is left (or, on a thread past `narrow`, until only `reserve` are).
    @inline(__always)
    func drain(_ it: Items, me: Int, tag: Int32) {
        let little = me >= narrow
        let chunk = UInt64(little ? 1 : it.chunk), limit = UInt64(little ? max(it.count - it.reserve, 0) : it.count)
        let t = UInt64(UInt32(bitPattern: tag)) << 32
        while true {
            let w = ant_atomic_load64(claim)
            if w & 0xFFFF_FFFF_0000_0000 != t { return }
            let a = w & 0xFFFF_FFFF
            if a >= limit { return }
            let b = min(a + chunk, UInt64(it.count))
            if ant_atomic_cas64(claim, w, t | b) != 0 {
                it.body(it.arg, Int(a), Int(b))
                ant_atomic_add(done, Int32(b - a))
            }
        }
    }

    /// Start writing the next job: the generation goes odd before any of the job's fields change.
    @inline(__always) func begin() -> Int32 {
        let g = ant_atomic_load(generation) &+ 1
        ant_atomic_store(generation, g)
        ant_fence_release()
        return g &+ 1
    }

    /// Publish the job written since `begin` and wake the sleepers.
    @inline(__always) func publish(_ g: Int32) {
        ant_atomic_store(generation, g)
        if ant_atomic_load(sleepers) > 0 { ant_wake_all(generation) }
    }

    func shutdown() {
        let g = begin()
        stop = true
        width = threads
        ant_atomic_store(generation, g)
        ant_wake_all(generation)
    }

    struct ForCtx { var body: (Int, Int) -> Void }
    static let forBody: ItemsBody = { raw, a, b in raw!.assumingMemoryBound(to: ForCtx.self).pointee.body(a, b) }

    @inline(__always)
    func parallelFor(_ count: Int, wide: Bool = false, _ body: (Int, Int) -> Void) {
        withoutActuallyEscaping(body) { b in
            var ctx = ForCtx(body: b)
            withUnsafeMutablePointer(to: &ctx) { items(count, Crew.forBody, UnsafeMutableRawPointer($0), wide: wide) }
        }
    }

    func items(_ count: Int, _ body: ItemsBody, _ arg: UnsafeMutableRawPointer?, chunk: Int = 0, wide: Bool = false,
               reserve: Int = 0) {
        if count <= 0 { return }
        let w = wide ? threads : narrow
        let c = chunk > 0 ? chunk : max(1, count / (w * 4))
        if w == 1 || count <= c { body(arg, 0, count); return }
        let g = begin()
        isItems = true
        width = w
        items = Items(body: body, arg: arg, count: count, chunk: c, reserve: reserve)
        ant_atomic_store(done, 0)
        ant_atomic_store64(claim, UInt64(UInt32(bitPattern: g)) << 32)
        publish(g)
        drain(items, me: 0, tag: g)
        while ant_atomic_load(done) != Int32(count) {}
    }

    @inline(__always)
    func run(_ job: Job, _ context: UnsafeMutableRawPointer?, wide: Bool = false) {
        if threads == 1 { job(0, 1, context); return }
        let g = begin()
        isItems = false
        width = wide ? threads : narrow
        self.job = job
        self.context = context
        ant_atomic_store(finished, 0)
        publish(g)
        job(0, width, context)
        let others = Int32(width - 1)
        while ant_atomic_load(finished) != others {}
    }
}

final class WorkerArg {
    let crew: Crew, index: Int
    init(crew: Crew, index: Int) { self.crew = crew; self.index = index }
}

/// A job's context and the counter its threads take work from, kept apart: each thread copies the context while the
/// others add to the counter.
struct Counted<Context> {
    var context: Context
    var next: Int32 = 0

    static func context(_ raw: UnsafeMutableRawPointer) -> Context {
        (raw + MemoryLayout<Counted>.offset(of: \Counted.context)!).assumingMemoryBound(to: Context.self).pointee
    }
    static func next(_ raw: UnsafeMutableRawPointer) -> UnsafeMutablePointer<Int32> {
        (raw + MemoryLayout<Counted>.offset(of: \Counted.next)!).assumingMemoryBound(to: Int32.self)
    }
}
