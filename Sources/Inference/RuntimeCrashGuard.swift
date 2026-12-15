// A backend that crashes the process does so at most twice per device and driver.
//
// Before each call into a driver that could take the process down (listing devices, which runs vkCreateInstance or
// cuInit; an entry's open and self-test where the model asks, see RuntimeSelectionSetup.guardEntries), selection writes
// a marker naming the backend and, once known, the device and driver; it removes the marker when the call returns. A
// launch that finds a marker left by a process that is gone knows that process died inside the call: an unclean open.
// Two unclean opens in a row of the same backend, device and driver record a learned block, and the model takes its
// default path from then on; an open that returns in between starts the count again, and where a self-test follows the
// open, only once both have returned (an open that cleared it would hide a self-test that crashes every launch; its
// compile-stage count still clears with the open). A marker written before any device is known counts against the
// backend on every device. Learned blocks and counts belong to one SDK version: a
// new SDK, like a new driver, tries again. A process that exits normally removes its markers on the way out (an exit
// handler), so quitting while a GPU opens in the background counts for nothing. A process the system kills inside
// such a call reads the same as a crash, except while the call only compiles shaders (its marker's stage, stage(_:)):
// those ends count apart and block at four in a row, since a slow compiler is killed far more often than it crashes.
//
// Which process a marker belongs to: each process makes an id at start and writes it into its markers, and holds a
// lock file named by it for its whole life (flock; on Windows a file held open unshared, which the system deletes when
// the process ends). A marker counts as a crash only when its process id isn't this process's and nobody holds its
// lock. Pids say nothing: containers start every app as pid 1 and Android reuses them. A process that can't take its
// own lock (a file system without flock) writes no markers, since nothing could tell them from a crash.
//
// Files, in the selection directory: opening-<process id>-<n>.json (one marker per guarded call, so concurrent loads
// never share one, nor two containers that both run as pid 1), live-<process id>.lock, unclean.json
// ({"format":1,"sdk":"<sdkVersion>","counts":{"<scope>":n}}, the unclean opens in a row, saved like the self-test cache: re-read and only the changed keys written, under a process
// lock) and learned-blocks.json ({"format":1,"sdk":"<sdkVersion>","blocks":[...]}). Anything unreadable, in another
// format or from another SDK is discarded. Markers are read once a process, before its first risky call.

// Not on wasm: it never selects a runtime, and has no Dispatch, threads or atomic file writes. On Apple platforms it
// guards Title's Metal open and self-test (TitleMetal.select): Core ML's compute units call no driver of ours.
#if !os(WASI)
#if os(Android) || os(WASI)
#if os(Android)
import Android
#else
import WASILibc
#endif
import FoundationEssentials
#else
import Foundation
#endif
#if canImport(Glibc)
import Glibc
#elseif canImport(Musl)
import Musl
#endif
#if os(Windows) && canImport(AntKernels)
import AntKernels
#endif
#if os(Windows)
import WinSDK
#endif
import Dispatch

public struct RuntimeCrashGuard: Sendable {
    public static let format = 2
    static let learnedFormat = 1

    /// What a marker names, and what a learned block blocks: a backend, and the device and driver when known, and the
    /// build of a backend library loaded apart from the SDK (libantcuda.so), so a fixed library runs again.
    public struct Scope: Codable, Sendable, Equatable {
        public var backend: String
        public var vendor: UInt32?
        public var device: UInt32?
        public var uuid: String?
        public var driverVersion: UInt32?
        public var driverBuild: String?
        public var library: String?

        public init(backend: String, library: String? = nil) { self.backend = backend; self.library = library }

        public init(_ d: RuntimeDevice) {
            backend = d.backend; vendor = d.vendor; device = d.device; uuid = d.uuidHex
            driverVersion = d.driverVersion; driverBuild = d.driverBuild; library = d.library
        }

        /// Whether this block covers `d`: same backend and every field it names equal.
        public func covers(_ d: RuntimeDevice) -> Bool {
            backend == d.backend && (vendor.map { $0 == d.vendor } ?? true) && (device.map { $0 == d.device } ?? true)
                && (uuid.map { $0 == d.uuidHex } ?? true) && (driverVersion.map { $0 == d.driverVersion } ?? true)
                && (driverBuild.map { $0 == d.driverBuild } ?? true) && (library.map { $0 == d.library } ?? true)
        }

        /// Whether this block covers the whole of backend `id` with its library at build `library`.
        public func blocks(backend id: String, library current: String?) -> Bool {
            backend == id && wholeBackend && (library.map { $0 == current } ?? true)
        }

        /// Whether this block covers the whole backend.
        public var wholeBackend: Bool { vendor == nil && uuid == nil }
    }

    /// A marker; `stage` is "compile" while the call only compiles shaders (see stage(_:)), else nil.
    struct Marker: Codable { var format: Int; var sdk: String; var process: String; var scope: Scope; var stage: String? = nil }
    struct Learned: Codable { var format: Int; var sdk: String; var blocks: [Scope] }
    struct Unclean: Codable { var format: Int; var sdk: String; var counts: [String: Int] }

    /// Unclean opens in a row that block a backend, device and driver.
    public static let uncleanToBlock = 2
    /// The same while only compiling shaders: a slow compiler meets a user who quits by killing the app or a watchdog far
    /// more often than a crash does, yet shader compilers do crash, so these count too, to a higher bar.
    public static let uncleanCompilesToBlock = 4
    /// The marker stage of a call that is only compiling shaders.
    public static let compileStage = "compile"

    public let directory: URL
    public let sdk: String
    /// Whether the process with this id still runs; tests stand in for the lock check.
    let alive: @Sendable (_ process: String, _ directory: URL) -> Bool

    /// This process's id in its markers, made once at start.
    static let process = UUID().uuidString
    static let pid = ProcessInfo.processInfo.processIdentifier
    var learnedURL: URL { directory.appendingPathComponent("learned-blocks.json") }
    var uncleanURL: URL { directory.appendingPathComponent("unclean.json") }
    static func lockURL(_ process: String, in directory: URL) -> URL { directory.appendingPathComponent("live-\(process).lock") }

    public init(directory: URL, sdk: String) { self.init(directory: directory, sdk: sdk, alive: { Self.held($0, in: $1) }) }

    init(directory: URL, sdk: String, alive: @escaping @Sendable (String, URL) -> Bool) {
        self.directory = directory; self.sdk = sdk; self.alive = alive
    }

    /// Learned blocks read this process, by directory and SDK; the markers in place now; the directories whose lock
    /// this process holds; the last marker's n.
    final class State: @unchecked Sendable {
        let lock = DispatchSemaphore(value: 1)
        var recovered: [String: [Scope]] = [:]
        var open: Set<String> = []
        var held: Set<String> = []
        var last = 0
        var exitHandler = false
        /// Each thread's innermost guarded call: its marker's file and contents, so stage(_:) can rewrite it.
        var byThread: [UInt64: [(url: URL, marker: Marker)]] = [:]
    }
    static let state = State()

    /// Before any risky call: turns each marker left by a process that is gone into a learned block, removes it, and
    /// returns every learned block for this SDK. Reads the files once a process; later calls return the same blocks.
    public func recover() -> [Scope] {
        let s = Self.state
        s.lock.wait(); defer { s.lock.signal() }
        let key = directory.path + "|" + sdk
        if let done = s.recovered[key] { return done }
        var blocks: [Scope] = []
        if let data = try? Data(contentsOf: learnedURL), let l = try? JSONDecoder().decode(Learned.self, from: data),
           l.format == Self.learnedFormat, l.sdk == sdk {
            blocks = l.blocks
        }
        var learned = false
        // Unclean opens found this launch: one per scope per process that is gone.
        var found: [String: (scope: Scope, processes: Set<String>)] = [:]
        let names = (try? FileManager.default.contentsOfDirectory(atPath: directory.path)) ?? []
        for name in names where name.hasPrefix("opening-") && name.hasSuffix(".json") {
            let url = directory.appendingPathComponent(name)
            guard let data = try? Data(contentsOf: url), let m = try? JSONDecoder().decode(Marker.self, from: data),
                  m.format == Self.format, m.sdk == sdk else {
                try? FileManager.default.removeItem(at: url)
                continue
            }
            if m.process == Self.process || alive(m.process, directory) { continue }
            found[Self.key(m.scope, stage: m.stage), default: (m.scope, [])].processes.insert(m.process)
            try? FileManager.default.removeItem(at: url)
        }
        if !found.isEmpty {
            updateUnclean { counts in
                for (k, f) in found {
                    let n = (counts[k] ?? 0) + f.processes.count
                    if n >= (k.hasSuffix("|" + Self.compileStage) ? Self.uncleanCompilesToBlock : Self.uncleanToBlock) {
                        counts[k] = nil
                        if !blocks.contains(f.scope) { blocks.append(f.scope); learned = true }
                    } else {
                        counts[k] = n
                    }
                }
            }
        }
        // The locks of processes that ended without a crash.
        for name in names where name.hasPrefix("live-") && name.hasSuffix(".lock") {
            let p = String(name.dropFirst("live-".count).dropLast(".lock".count))
            if p != Self.process, !alive(p, directory) { try? FileManager.default.removeItem(at: directory.appendingPathComponent(name)) }
        }
        if learned, let out = try? JSONEncoder().encode(Learned(format: Self.learnedFormat, sdk: sdk, blocks: blocks)) {
            try? out.write(to: learnedURL, options: .atomic)
        }
        s.recovered[key] = blocks
        return blocks
    }

    /// What a guarded call that returns clears of its scope's unclean count.
    public enum Clears: Sendable {
        /// Both counts: the call was all there is to the step.
        case all
        /// Only the compile-stage count: a step that goes on after the call (an open whose self-test follows), so a crash
        /// later in the step still counts toward two in a row. The caller clears the rest once the step is done.
        case compile
    }

    /// Runs `body`, a call that could crash the process, with a marker naming `scope` in place; once it returns, clears
    /// what `clears` says of the scope's unclean count.
    public func guarding<T>(_ scope: Scope, clears: Clears = .all, _ body: () throws -> T) rethrows -> T {
        let url = Self.begin(directory: directory)
        let marker = Marker(format: Self.format, sdk: sdk, process: Self.process, scope: scope)
        if Self.holdsLock(in: directory), let data = try? JSONEncoder().encode(marker) { try? data.write(to: url, options: .atomic) }
        Self.push(url, marker)
        defer { Self.pop(url); Self.end(url); cleared(scope, compileOnly: clears == .compile) }
        return try body()
    }

    /// Records what the innermost guarded call on this thread is doing: compileStage while it only compiles shaders, nil
    /// otherwise. A process that dies with a marker at compileStage counts toward uncleanCompilesToBlock, not
    /// uncleanToBlock. Rewrites the marker only when the stage changes; nothing when no call is guarded on this thread.
    public static func stage(_ stage: String?) {
        let s = state, t = threadID()
        s.lock.wait(); defer { s.lock.signal() }
        guard var top = s.byThread[t]?.last, top.marker.stage != stage, s.open.contains(top.url.path) else { return }
        top.marker.stage = stage
        s.byThread[t]![s.byThread[t]!.count - 1] = top
        if let data = try? JSONEncoder().encode(top.marker) { try? data.write(to: top.url, options: .atomic) }
    }

    static func push(_ url: URL, _ marker: Marker) {
        let s = state, t = threadID()
        s.lock.wait(); s.byThread[t, default: []].append((url, marker)); s.lock.signal()
    }

    static func pop(_ url: URL) {
        let s = state, t = threadID()
        s.lock.wait()
        s.byThread[t]?.removeAll { $0.url == url }
        if s.byThread[t]?.isEmpty == true { s.byThread[t] = nil }
        s.lock.signal()
    }

    /// The calling thread's id, for stage(_:).
    static func threadID() -> UInt64 {
        #if os(Windows)
        return UInt64(GetCurrentThreadId())
        #elseif canImport(Darwin)
        var id: UInt64 = 0
        pthread_threadid_np(nil, &id)
        return id
        #else
        return UInt64(truncatingIfNeeded: pthread_self())
        #endif
    }

    /// The scope's key in unclean.json: every field, so a new driver counts from zero.
    static func key(_ s: Scope) -> String {
        [s.backend, s.vendor.map { String($0, radix: 16) } ?? "", s.device.map { String($0, radix: 16) } ?? "", s.uuid ?? "",
         s.driverVersion.map(String.init) ?? "", s.driverBuild ?? ""].joined(separator: "|") + (s.library.map { "|" + $0 } ?? "")
    }

    /// The key a marker counts under: compile-stage ends apart from the rest, since they block at another bar.
    static func key(_ s: Scope, stage: String?) -> String { stage == compileStage ? key(s) + "|" + compileStage : key(s) }

    /// The unclean opens in a row of each scope so far.
    public var uncleanCounts: [String: Int] { Self.readUnclean(uncleanURL, sdk: sdk) }

    /// An open of `scope` that returned: its count starts again, or with `compileOnly` its compile-stage count alone.
    /// Writes only when it had one.
    public func cleared(_ scope: Scope, compileOnly: Bool = false) {
        let keys = (compileOnly ? [] : [Self.key(scope)]) + [Self.key(scope, stage: Self.compileStage)]
        let counts = Self.readUnclean(uncleanURL, sdk: sdk)
        guard keys.contains(where: { counts[$0] != nil }) else { return }
        updateUnclean { c in for k in keys { c[k] = nil } }
    }

    static func readUnclean(_ url: URL, sdk: String) -> [String: Int] {
        guard let data = try? Data(contentsOf: url), let u = try? JSONDecoder().decode(Unclean.self, from: data),
              u.format == learnedFormat, u.sdk == sdk else { return [:] }
        return u.counts
    }

    /// Re-reads unclean.json and writes it back with `body`'s changes, which touch only their own keys, under a process
    /// lock: the self-test cache's rule.
    func updateUnclean(_ body: (inout [String: Int]) -> Void) {
        Self.uncleanLock.wait(); defer { Self.uncleanLock.signal() }
        var counts = Self.readUnclean(uncleanURL, sdk: sdk)
        body(&counts)
        guard let out = try? JSONEncoder().encode(Unclean(format: Self.learnedFormat, sdk: sdk, counts: counts)) else { return }
        try? FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        try? out.write(to: uncleanURL, options: .atomic)
    }

    static let uncleanLock = DispatchSemaphore(value: 1)

    /// The next marker's file, once this process holds its lock in `directory` and its exit handler is in place.
    static func begin(directory: URL) -> URL {
        let s = state
        s.lock.wait(); defer { s.lock.signal() }
        try? FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        if !s.held.contains(directory.path), hold(lockURL(process, in: directory)) { s.held.insert(directory.path) }
        if !s.exitHandler { atexit { RuntimeCrashGuard.removeOpenMarkers() }; s.exitHandler = true }
        s.last += 1
        // Named by the process id, never the pid: containers sharing a directory all run as pid 1.
        let url = directory.appendingPathComponent("opening-\(process)-\(s.last).json")
        // Without this process's lock in place, another launch would read a live marker as a crash: none is written.
        if s.held.contains(directory.path) { s.open.insert(url.path) }
        return url
    }

    /// Whether this process holds its lock in `directory`, so its markers can be told from a crashed process's.
    static func holdsLock(in directory: URL) -> Bool {
        let s = state
        s.lock.wait(); defer { s.lock.signal() }
        return s.held.contains(directory.path)
    }

    static func end(_ url: URL) {
        let s = state
        s.lock.wait(); s.open.remove(url.path); s.lock.signal()
        try? FileManager.default.removeItem(at: url)
    }

    /// Removes every marker this process has in place: a process that exits normally while a guarded call runs on
    /// another thread (a GPU still opening in the background) did not crash in it. Runs at exit; an app's own
    /// shutdown may call it too.
    public static func removeOpenMarkers() {
        let s = state
        // A thread in begin or end holds the lock for a moment; a hang at exit would be worse than a marker left.
        guard s.lock.wait(timeout: .now() + 0.2) == .success else { return }
        let open = s.open
        s.open = []
        s.lock.signal()
        for p in open { try? FileManager.default.removeItem(atPath: p) }
    }

    /// Holds `url` for the life of the process. POSIX: an exclusive flock on a descriptor never closed, on the file
    /// still at that path (another process's recover may remove it between the open and the lock).
    static func hold(_ url: URL) -> Bool {
        #if os(Windows)
        #if canImport(AntKernels)
        return LiveLock.hold(url.path)
        #else
        return false
        #endif
        #else
        for _ in 0..<3 {
            let fd = open(url.path, O_RDWR | O_CREAT | O_CLOEXEC, 0o644)
            guard fd >= 0 else { return false }
            var a = stat(), b = stat()
            if flock(fd, LOCK_EX | LOCK_NB) == 0, fstat(fd, &a) == 0, stat(url.path, &b) == 0, a.st_ino == b.st_ino, a.st_dev == b.st_dev {
                return true
            }
            close(fd)
        }
        return false
        #endif
    }

    /// Whether another process holds `process`'s lock in `directory`. A lock nobody holds is removed. Where no lock
    /// can be checked (Windows without the Ant Kernels), every process counts as running, so nothing is learned.
    static func held(_ process: String, in directory: URL) -> Bool {
        let url = lockURL(process, in: directory)
        #if os(Windows)
        #if canImport(AntKernels)
        return LiveLock.held(url.path)
        #else
        return true
        #endif
        #else
        let fd = open(url.path, O_RDWR | O_CLOEXEC)
        guard fd >= 0 else { return errno != ENOENT }
        defer { close(fd) }
        if flock(fd, LOCK_EX | LOCK_NB) == 0 { unlink(url.path); return false }
        // Held, or a file system without flock (some network mounts): either way nothing proves the process gone, so
        // its markers don't count.
        return true
        #endif
    }
}
#endif
