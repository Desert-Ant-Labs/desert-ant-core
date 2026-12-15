// Selection end to end, for one model load: the policy merged with its overlay, the crash guard's learned blocks, the
// plan for the device, the walk with kept self-test results, a deadline on each self-test, the outcome log, and one log
// line. Nothing here throws to the model: any failure lands on the default entry.
//
// The test matrix injects faults through DAL_SELECTION_FAULT, read once a process in debug builds and bench builds
// (compiled with -D DESERTANT_BENCH) and never in a release build, comma-separated:
//   devices=<path to JSON [RuntimeDevice]>  the device list, in place of what the backends report
//   selftest=throw|hang|mismatch            what every entry but the default's self-test does
//   policy=<path>, overlay=<path>           files read and logged; neither replaces the compiled policy, and an overlay
//                                           read here carries no signature, so it is ignored
// Each fault can only move selection toward the default entry.

// Not on wasm: it never selects a runtime, and has no Dispatch, threads or atomic file writes.
#if !os(WASI)
#if os(Android)
import Android
import FoundationEssentials
#else
import Foundation
#endif
import Dispatch
import PlatformSupport

public struct RuntimeFaults: Sendable, Equatable {
    public enum SelfTest: String, Sendable { case `throw`, hang, mismatch }
    public var devices: [RuntimeDevice]?
    public var selfTest: SelfTest?
    /// What reading the policy and overlay files found, for the log.
    public var notes: [String] = []

    public init(devices: [RuntimeDevice]? = nil, selfTest: SelfTest? = nil) { self.devices = devices; self.selfTest = selfTest }

    public static func parse(_ spec: String?) -> RuntimeFaults {
        var f = RuntimeFaults()
        for part in (spec ?? "").split(separator: ",") {
            let kv = part.split(separator: "=", maxSplits: 1).map(String.init)
            guard kv.count == 2 else { continue }
            let data = try? Data(contentsOf: URL(fileURLWithPath: kv[1]))
            switch kv[0] {
            case "devices": f.devices = data.flatMap { try? JSONDecoder().decode([RuntimeDevice].self, from: $0) } ?? []
            case "selftest": f.selfTest = SelfTest(rawValue: kv[1])
            case "policy":
                let ok = data.flatMap { try? JSONDecoder().decode(RuntimePolicy.self, from: $0) } != nil
                f.notes.append("policy file \(ok ? "read" : "unreadable"), the compiled policy runs")
            case "overlay":
                let o = data.flatMap { RuntimeOverlay.verified(payload: Array($0), signature: [], verify: { _, _ in false }) }
                f.notes.append("overlay file \(o == nil ? "unsigned or unreadable" : "read"), ignored")
            default: continue
            }
        }
        return f
    }
}

/// The error DAL_SELECTION_FAULT=selftest=throw raises in place of a self-test; it logs as "threw RuntimeInjectedFault".
public struct RuntimeInjectedFault: Error {}

/// One model load's selection settings.
public struct RuntimeSelectionSetup: Sendable {
    public var model: String
    public var revision: String
    public var sdk: String
    /// Where the cache, the crash marker and the outcome log live; nil keeps nothing between launches.
    public var directory: URL?
    /// How long a self-test may run before it counts as failed.
    public var checkSeconds: Double
    /// Whether the crash marker covers each GPU entry's open and self-test too, not only device listing. Off where an
    /// open can take minutes (the Adreno 810 compiling pipelines): the system ending a backgrounded app then reads as a
    /// crash, and two such launches in a row block a working GPU.
    public var guardEntries: Bool
    /// How long a backend's device listing may run before the load goes on without that backend.
    public var listSeconds: Double
    /// The graphs each self-test checks, which a kept result is keyed by: two variants of a model, or a model directory
    /// an app filled with other files, never share one.
    public var graphs: [RuntimeSelfTestCache.Graph]
    /// How long a GPU entry's open (the device, its programs, the weights) may run before selection leaves it, as it
    /// leaves a self-test past `checkSeconds`, and goes on to the next entry. nil waits for the open: only for a model
    /// whose open is bounded already, off the load's path or by its library's own deadline. The default entry is never
    /// left: nothing comes after it.
    public var openSeconds: Double?

    public init(model: String, revision: String, sdk: String, directory: URL?, checkSeconds: Double = 60, guardEntries: Bool = false,
                listSeconds: Double = 10, graphs: [RuntimeSelfTestCache.Graph] = [], openSeconds: Double? = RuntimeSelect.openSeconds) {
        self.model = model; self.revision = revision; self.sdk = sdk; self.directory = directory; self.checkSeconds = checkSeconds
        self.guardEntries = guardEntries; self.listSeconds = listSeconds; self.graphs = graphs; self.openSeconds = openSeconds
    }
}

public enum RuntimeSelect {
    /// A GPU open's default deadline (RuntimeSelectionSetup.openSeconds). The slowest open measured for a model that
    /// keeps it, Eye's on the Xclipse 960 recording every function's command buffers, took 1.6s; its pipelines build at
    /// first use, inside the self-test's own deadline.
    public static let openSeconds: Double = 60

    /// The process's faults: DAL_SELECTION_FAULT's, read once, in debug and bench builds; none in a release build, so
    /// the environment can't reach selection in a shipping app. Tests pass `faults:` to `run` directly.
    #if DEBUG || DESERTANT_BENCH
    public static let faults = RuntimeFaults.parse(ProcessInfo.processInfo.environment["DAL_SELECTION_FAULT"])
    #else
    public static let faults = RuntimeFaults()
    #endif

    /// Tests: DAL_SELECTION_DIR as the calling task sees it ("" for unset), in place of the environment's, so a test
    /// never changes what the tests beside it read.
    @TaskLocal public static var selectionDirectoryOverride: String?

    /// The selection directory under `cacheRoot`, or DAL_SELECTION_DIR.
    public static func directory(cacheRoot: URL?) -> URL? {
        if let d = selectionDirectoryOverride ?? ProcessInfo.processInfo.environment["DAL_SELECTION_DIR"], !d.isEmpty { return URL(fileURLWithPath: d) }
        return cacheRoot?.appendingPathComponent("desertant/selection")
    }

    // GPU device listing runs only where a GPU backend does (Voz's Ant Kernels path: Linux, Android, Windows). Apple
    // platforms select among Core ML's compute units instead and never list a device, so it isn't built there.
    #if !canImport(Darwin)
    /// The device of `backends` in the fastest class `policy` names (its preferences' order) that gives an entry beyond
    /// the default (else the fastest it names at all), listed under the crash guard. A backend is listed only when an
    /// entry could run on it for a vendor whose driver `drivers` finds (a vendor it has no check for counts as
    /// `unchecked` says), and not when a learned block covers it whole. With a devices fault, its list stands in for every backend's.
    public static func device(backends: [any AntGPUBackend.Type], policy: RuntimePolicy, setup: RuntimeSelectionSetup,
                              faults: RuntimeFaults = faults,
                              drivers: (UInt32) -> Bool? = RuntimeDrivers.present,
                              unchecked: Bool = RuntimeDrivers.listsUnchecked) -> RuntimeDevice? {
        devices(backends: backends, policy: policy, setup: setup, faults: faults, drivers: drivers, unchecked: unchecked).first
    }

    /// The device `device` picks, then the same GPU as each other backend lists it (the same 16-byte UUID, never an
    /// all-zero one) when that backend's class gives it an entry beyond the default: the walk tries those entries after
    /// the first device's, before the default. Empty when there is no device.
    public static func devices(backends: [any AntGPUBackend.Type], policy: RuntimePolicy, setup: RuntimeSelectionSetup,
                               faults: RuntimeFaults = faults,
                               drivers: (UInt32) -> Bool? = RuntimeDrivers.present,
                               unchecked: Bool = RuntimeDrivers.listsUnchecked) -> [RuntimeDevice] {
        BuildSwitches.noteOnce()
        // Nothing but the default can run: no device listing, so no driver call at all.
        if policy.runsOnlyDefault {
            once.say("no GPU entry may run; the CPU kernels encode")
            return []
        }
        // Nor on a machine without the driver of any vendor an entry names: the loader is never touched there. Logged,
        // since a GPU library mapped into the process proves nothing: another library can map libvulkan by itself.
        let runnable = backends.filter { b in policy.runnableVendors(backend: b.id).contains { drivers($0) ?? unchecked } }
        if runnable.isEmpty && faults.devices == nil {
            // Named, so a GPU whose entries are all off isn't read as a missing driver.
            let vendors = Set(backends.flatMap { policy.runnableVendors(backend: $0.id) }).sorted()
                .map { String($0, radix: 16) }.joined(separator: ", ")
            once.say("no driver here for a GPU the policy runs an entry on (vendors \(vendors)); the CPU kernels encode")
            return []
        }
        let backends = runnable
        let guardian = setup.directory.map { RuntimeCrashGuard(directory: $0, sdk: setup.sdk) }
        let learned = guardian?.recover() ?? []
        var listed: [RuntimeDevice] = []
        if let fake = faults.devices { listed = fake } else {
            // A block with no library build (a crash loading the library itself) holds whatever library is there.
            for b in backends where !learned.contains(where: { $0.backend == b.id && $0.wholeBackend && $0.library == nil }) {
                // The listing runs on the load's thread, so a driver that doesn't return (one still tearing down a killed
                // process's work, say) must not hold the load: past the deadline the backend is skipped, its thread left
                // running and its marker in place, so a launch killed meanwhile counts as unclean.
                let list = { () -> Result<[AntGPUDeviceInfo], Error> in
                    // Guard library loading without clearing the backend's listing crash count when library() is nil
                    // (Vulkan shares the same scope for library and listing; CUDA clears the backend-only scope once
                    // its library build is known).
                    let library = guardian.map { g in g.guarding(.init(backend: b.id), clears: .compile) { b.library() } } ?? b.library()
                    if library != nil { guardian?.cleared(.init(backend: b.id)) }
                    if learned.contains(where: { $0.blocks(backend: b.id, library: library) }) { return .success([]) }
                    let scope = RuntimeCrashGuard.Scope(backend: b.id, library: library)
                    return guardian.map { g in g.guarding(scope) { b.devices() } } ?? b.devices()
                }
                guard let r = try? deadline(setup.listSeconds, entry: b.id, abandoned: Abandoned(), list) else {
                    Log.info("listing \(b.id) devices ran past \(setup.listSeconds)s; the CPU kernels encode", source: "selection")
                    continue
                }
                if case .success(let d) = r { listed += d }
            }
        }
        // A device with an entry that may run beats one whose class has every entry off or is blocked, and among those
        // the faster class (the policy's order) wins, whatever order the backend lists them in; a tie keeps that order.
        let named = listed.enumerated().compactMap { i, d in policy.rank(of: d).map { (rank: $0, i: i, d: d) } }
            .sorted { ($0.rank, $0.i) < ($1.rank, $1.i) }.map(\.d)
        guard let first = named.first(where: { policy.plan(for: $0).entries.count > 1 }) ?? named.first else { return [] }
        var out = [first]
        for d in named where d.uuid == first.uuid && d.uuid.contains(where: { $0 != 0 }) && !out.contains(where: { $0.backend == d.backend })
            && policy.plan(for: d).entries.count > 1 {
            out.append(d)
        }
        return out
    }
    #endif

    /// Selects an entry for `device` (nil: no device, so the default entry), trying `siblings`' entries (the same GPU on
    /// other backends, from `devices`) after `device`'s and before the default. Each device keeps its own class, blocks,
    /// crash markers and self-test results: a block on one backend leaves the other's entries in the walk. `open`,
    /// `check` and `close` are the model's; see RuntimeSelector.walk. `open` finds an entry's device by its backend.
    ///
    /// With `after`, the walk starts at the entry after that one: an entry that passed selection and then failed at run
    /// time (a lost device, a stall) hands its work to the next entry of the same order, as a failed open would have.
    public static func run<Opened>(_ setup: RuntimeSelectionSetup, policy compiled: RuntimePolicy, overlay: RuntimeOverlay? = nil,
                                   device: RuntimeDevice?, siblings: [RuntimeDevice] = [], after: String? = nil,
                                   faults: RuntimeFaults = faults,
                                   open: @escaping (RuntimePolicy.Entry) throws -> Opened,
                                   check: @escaping (RuntimePolicy.Entry, Opened) throws -> RuntimeCheck,
                                   close: @escaping (Opened) -> Void) -> RuntimeSelection<Opened> {
        BuildSwitches.noteOnce()
        let policy = compiled.merged(with: overlay, sdkVersion: setup.sdk, revision: setup.revision)
        let fallback = policy.defaultEntry
        // On every platform, Apple's too: a Metal entry's open and self-test call into the GPU driver like any other.
        let guardian = setup.directory.map { RuntimeCrashGuard(directory: $0, sdk: setup.sdk) }
        let learned = guardian?.recover() ?? []
        let crashed: (RuntimeDevice) -> Bool = { d in learned.contains { $0.covers(d) } }
        var plan = RuntimePolicy.Plan(deviceClass: nil, entries: [fallback], blocked: nil)
        var notes = faults.notes
        if let d = device {
            if crashed(d) { notes.append("crashes in two launches blocked \(d.backend) on \(d.name)") }
            else { plan = policy.plan(for: d) }
            if let b = plan.blocked { notes.append("blocked: \(b.reason)") }
            // The same GPU on the other backends: their GPU entries, each judged on its own device, after this device's
            // GPU entries and before its first CPU entry or the default. Without siblings the plan stays as it is.
            var more: [RuntimePolicy.Entry] = []
            for s in siblings where s.backend != d.backend && s.uuid == d.uuid {
                if crashed(s) { notes.append("crashes in two launches blocked \(s.backend) on \(s.name)"); continue }
                let p = policy.plan(for: s)
                if let b = p.blocked { notes.append("blocked: \(b.reason)"); continue }
                plan.deviceClass = plan.deviceClass ?? p.deviceClass
                more += p.entries.filter { e in
                    !e.backend.isCPU && e.id != fallback.id && !plan.entries.contains { $0.id == e.id } && !more.contains { $0.id == e.id }
                }
            }
            let at = plan.entries.firstIndex { $0.backend.isCPU || $0.id == fallback.id } ?? plan.entries.endIndex
            plan.entries.insert(contentsOf: more, at: at)
            // Every GPU entry in the class's order, the measured speed order, whichever backend listed the GPU first.
            if !more.isEmpty, let order = policy.preferences.first(where: { $0.deviceClass.matches(d) })?.entries.map(\.id) {
                let rank = { (e: RuntimePolicy.Entry) in order.firstIndex(of: e.id) ?? order.count }
                let gpu = plan.entries[..<(at + more.count)].enumerated().sorted { (rank($0.element), $0.offset) < (rank($1.element), $1.offset) }
                plan.entries.replaceSubrange(..<(at + more.count), with: gpu.map(\.element))
            }
        }
        if let after, let i = plan.entries.firstIndex(where: { $0.id == after }), plan.entries[i].id != fallback.id {
            plan.entries.removeFirst(i + 1)
            if !plan.entries.contains(where: { $0.id == fallback.id }) { plan.entries.append(fallback) }
            notes.append("\(after) failed at run time, so the walk goes on from the entry after it")
        }
        // Each entry's device: its backend's, else the first.
        let all = (device.map { [$0] } ?? []) + siblings
        func on(_ e: RuntimePolicy.Entry) -> RuntimeDevice? { all.first { $0.backend == e.backend.id } ?? device }
        var cache = setup.directory.map { RuntimeSelfTestCache(url: $0.appendingPathComponent("selftest.json"), sdk: setup.sdk) }
        let graphs = setup.directory == nil ? "" : RuntimeSelfTestCache.Graph.key(setup.graphs)
        func key(_ e: RuntimePolicy.Entry) -> String? {
            on(e).map { RuntimeSelfTestCache.key(device: $0, model: setup.model, revision: setup.revision, entry: e.id, graphs: graphs) }
        }
        // Entries whose self-test ran past its deadline: left open, since closing a hung device can block too.
        let abandoned = Abandoned()
        // The open and the self-test share the entry's device scope, so a returning open clears only the compile-stage
        // count: the rest clears once the self-test has returned too (or when none follows), so a self-test that crashes
        // every launch still blocks at two in a row.
        func scope(_ e: RuntimePolicy.Entry) -> (RuntimeCrashGuard, RuntimeCrashGuard.Scope)? {
            guard setup.guardEntries, let g = guardian, let d = on(e), e.backend.listsDevices else { return nil }
            return (g, .init(d))
        }
        func guarded<T>(_ e: RuntimePolicy.Entry, openOnly: Bool = false, _ body: () throws -> T) rethrows -> T {
            guard let gs = scope(e) else { return try body() }
            return try gs.0.guarding(gs.1, clears: openOnly ? .compile : .all, body)
        }
        func settled(_ e: RuntimePolicy.Entry) { if let gs = scope(e) { gs.0.cleared(gs.1) } }
        // Entries opened whose self-test hasn't returned: a kept pass selects one with no self-test.
        var unsettled: [RuntimePolicy.Entry] = []
        var current = ""
        let s = RuntimeSelector.walk(
            plan, defaultID: fallback.id,
            open: { e in
                current = e.id
                do {
                    // An open left past its deadline goes on on its own thread, its marker kept until it returns, and
                    // what it opens is never used.
                    let o: Opened
                    if let seconds = setup.openSeconds, e.backend.listsDevices, e.id != fallback.id {
                        do { o = try deadline(seconds, entry: e.id, abandoned: abandoned) { try guarded(e, openOnly: true) { try open(e) } } }
                        catch is RuntimeSelfTestTimeout { throw RuntimeOpenTimeout(seconds: seconds) }
                    } else {
                        o = try guarded(e, openOnly: true) { try open(e) }
                    }
                    unsettled.append(e)
                    return o
                } catch {
                    if !abandoned.contains(e.id) { settled(e) }
                    throw error
                }
            },
            check: { e, o in
                // A self-test left running past its deadline keeps its marker and its scope's unclean count until it
                // returns on its own thread: a driver that hangs there and then takes the process down still counts.
                defer { unsettled.removeAll { $0.id == e.id }; if !abandoned.contains(e.id) { settled(e) } }
                if e.id != fallback.id, let f = faults.selfTest {
                    switch f {
                    case .throw: throw RuntimeInjectedFault()
                    case .mismatch: return .mismatch("injected")
                    case .hang: abandoned.add(e.id); throw RuntimeSelfTestTimeout(seconds: setup.checkSeconds)
                    }
                }
                return try deadline(setup.checkSeconds, entry: e.id, abandoned: abandoned) { try guarded(e) { try check(e, o) } }
            },
            close: { o in if !abandoned.contains(current) { close(o) } },
            kept: { e in key(e).flatMap { cache?.kept($0) } },
            lastPassed: { e in key(e).map { cache?.lastPassed($0) ?? false } ?? false },
            keep: { e, k in if let key = key(e) { cache?.record(key, k) } })
        for e in unsettled { settled(e) }
        cache?.save()
        if let dir = setup.directory {
            RuntimeOutcomeLog.update(directory: dir) { $0.add(model: setup.model, deviceClass: plan.deviceClass, s) }
        }
        Log.info(line(setup.model, plan: plan, s, notes: notes), source: "selection")
        return s
    }

    /// `entry`, which `run` selected on `device` with `setup`, failed at run time: kept in the self-test results, so the
    /// next load tests it again, and one after a second failure passes it over (RuntimeSelfTestCache.failedAtRunTime).
    public static func failedAtRunTime(_ setup: RuntimeSelectionSetup, device: RuntimeDevice, entry: String) {
        guard let dir = setup.directory else { return }
        var cache = RuntimeSelfTestCache(url: dir.appendingPathComponent("selftest.json"), sdk: setup.sdk)
        cache.failedAtRunTime(RuntimeSelfTestCache.key(device: device, model: setup.model, revision: setup.revision, entry: entry,
                                                       graphs: RuntimeSelfTestCache.Graph.key(setup.graphs)))
        cache.save()
    }

    /// "selection <model>: <entry> (<class>)", then each entry passed over and why.
    static func line<O>(_ model: String, plan: RuntimePolicy.Plan, _ s: RuntimeSelection<O>, notes: [String]) -> String {
        let chosen: String
        switch s {
        case .selected(let e, _, let a): chosen = e.id + (a.last?.kept == true ? " (passed in an earlier launch, kept)" : "")
        case .keptDefault(let e, _, _): chosen = e.id + " (kept after its self-test failed to run)"
        case .noEntryPassed: chosen = "none passed"
        case .unavailable: chosen = "none opened, loading as before"
        }
        var parts = ["selection \(model): \(chosen) (\(plan.deviceClass ?? "none"))"]
        for a in s.attempts {
            switch a.result {
            case .passed: continue
            case .mismatch(let d): parts.append("\(a.entry) mismatch: \(d)")
            case .error(let d): parts.append("\(a.entry) error: \(d)" + (a.kept ? ", kept" : ""))
            }
        }
        return (parts + notes).joined(separator: "; ")
    }

    package final class Abandoned: @unchecked Sendable {
        private let lock = DispatchSemaphore(value: 1)
        private var ids: Set<String> = []
        package init() {}
        package func add(_ id: String) { lock.wait(); ids.insert(id); lock.signal() }
        package func contains(_ id: String) -> Bool { lock.wait(); defer { lock.signal() }; return ids.contains(id) }
    }

    final class Box<T>: @unchecked Sendable { var value: T?; init() {} }

    /// Lines logged once a process, however many models load.
    final class Once: @unchecked Sendable {
        private let lock = DispatchSemaphore(value: 1)
        private(set) var said: Set<String> = []
        func say(_ line: String) {
            lock.wait()
            let first = said.insert(line).inserted
            lock.signal()
            if first { Log.info(line, source: "selection") }
        }
    }
    static let once = Once()

    /// Runs `body` on a thread of its own and waits up to `seconds` from when it starts; past that, throws and leaves
    /// the thread running. Not on Dispatch's shared pool: with every pool thread busy (an app's own work, or opens and
    /// self-tests abandoned earlier, which never return their thread) the body would wait in the queue while the clock
    /// ran, and a GPU whose test takes microseconds would be passed over as hung.
    package static func deadline<T>(_ seconds: Double, entry: String, abandoned: Abandoned, _ body: @escaping () throws -> T) throws -> T {
        let started = DispatchSemaphore(value: 0), done = DispatchSemaphore(value: 0)
        let out = Box<Result<T, Error>>()
        let work = Box<() throws -> T>(); work.value = body
        guard detach({ started.signal(); out.value = Result { try work.value!() }; done.signal() }) else {
            throw RuntimeThreadCreationError()
        }
        started.wait()
        guard done.wait(timeout: .now() + seconds) == .success, let r = out.value else {
            abandoned.add(entry)
            throw RuntimeSelfTestTimeout(seconds: seconds)
        }
        return try r.get()
    }

    final class Detached: @unchecked Sendable { let body: () -> Void; init(_ body: @escaping () -> Void) { self.body = body } }

    /// Runs `body` on a new detached thread; returns false when the system cannot start a thread.
    static func detach(_ body: @escaping () -> Void) -> Bool {
        #if os(Android)
        // FoundationEssentials has no Thread.
        let arg = Unmanaged.passRetained(Detached(body)).toOpaque()
        var t = pthread_t()
        let rc = pthread_create(&t, nil, { p in
            Unmanaged<Detached>.fromOpaque(p!).takeRetainedValue().body()
            return nil
        }, arg)
        if rc == 0 {
            pthread_detach(t)
            return true
        }
        Unmanaged<Detached>.fromOpaque(arg).release()
        return false
        #else
        let b = Detached(body)
        Thread.detachNewThread { b.body() }
        return true
        #endif
    }
}
#endif
