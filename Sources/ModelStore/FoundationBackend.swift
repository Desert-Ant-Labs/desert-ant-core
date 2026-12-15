// Apple/Linux backend for the ModelStore seams, using Foundation
// (URLSession + FileManager). This is the only file in the module that imports
// Foundation; it is gated off Android and wasm, which supply host-backed
// transport/filesystem instead. So `import Foundation` never reaches those
// builds (no ICU on Android, no bloat on wasm).
import PlatformSupport

#if canImport(Foundation) && !os(Android) && !os(WASI)
#if os(Android) || os(WASI)
// Do not import Foundation on Android: it pulls in the full ICU payload.
// Use FoundationEssentials to keep ICU out of the SDK.
import FoundationEssentials
#else
import Foundation
#endif
#if canImport(FoundationNetworking)
import FoundationNetworking
#endif

/// `body`, with a failure to reach the server (`URLError`: no network, a timeout, a TLS failure) thrown as
/// `ModelStoreError.unreachable`, so a caller tells it apart from a version that isn't there.
private func reaching<T>(_ url: String, _ body: () async throws -> T) async throws -> T {
    do { return try await body() } catch let error as URLError {
        throw ModelStoreError.unreachable("\(url): \(error.localizedDescription)")
    }
}

/// `URLSession`-backed HTTP transport.
public struct FoundationTransport: ModelTransport {
    public init() {}

    public func tree(_ url: String) async throws -> [RemoteEntry] {
        try await tree(url, within: DownloadBudget())
    }

    /// The listing's request is idle-timed by the stall window, as `hubRequest` sets it, and the watchdog that
    /// holds a download to the deadline holds the listing to it too.
    public func tree(_ url: String, within budget: DownloadBudget) async throws -> [RemoteEntry] {
        guard let u = URL(string: url) else { throw ModelStoreError.io("bad url: \(url)") }
        guard budget.remainingSeconds > 0 else { throw ModelStoreError.unreachable(budget.tooLong(url, at: 0, of: nil)) }
        let watch = DownloadWatch(url: url, size: nil, budget: budget, watchesStall: false)
        let dog = Task.detached { await watch.guardDownload() }
        defer { dog.cancel() }
        let (data, resp) = try await withTaskCancellationHandler {
            try await reaching(url) { try await withCheckedThrowingContinuation { (c: CheckedContinuation<(Data, URLResponse?), Error>) in
                var request = hubRequest(u)
                if budget.stallSeconds.isFinite { request.timeoutInterval = budget.stallSeconds }
                let task = URLSession.shared.dataTask(with: request) { data, response, error in
                    if let why = watch.reason { c.resume(throwing: ModelStoreError.unreachable(why)) }
                    else if let error { c.resume(throwing: error) }
                    else { c.resume(returning: (data ?? Data(), response)) }
                }
                watch.follow(task)
                task.resume()
            } }
        } onCancel: {
            watch.stop("GET \(url): cancelled")
        }
        let status = (resp as? HTTPURLResponse)?.statusCode ?? -1
        // 404: the repo has nothing at this revision. Anything else is a server we couldn't use.
        if status == 404 { throw ModelStoreError.notInRepo(url) }
        guard (200..<300).contains(status) else { throw ModelStoreError.unreachable("tree \(url): HTTP \(status)") }
        let items = try JSONDecoder().decode([TreeItem].self, from: data)
        return items.compactMap { $0.type == "file" ? RemoteEntry(path: $0.path, size: $0.size, sha256: $0.lfs?.oid) : nil }
    }

    /// One delegate and one session for the whole process, shared by every
    /// download.
    ///
    /// Not a session per download closed with `finishTasksAndInvalidate()`:
    /// on corelibs-foundation (Linux and Windows) URLSession is libcurl-backed,
    /// and invalidating a session as its last task completes races the shared
    /// multi handle into "deallocated with non-zero retain count", which the
    /// runtime turns into an abort at the end of an otherwise successful
    /// download. A session that lives as long as the process is never torn
    /// down, so the race has no window, and one connection pool serves every
    /// file. The cost is that the delegate is shared too, so a download's
    /// state hangs off its task rather than off the delegate.
    private static let downloadDelegate = DownloadDelegate()
    private static let downloadSession = URLSession(
        configuration: .default,
        delegate: FoundationTransport.downloadDelegate,
        delegateQueue: nil
    )

    public func download(_ url: String, to destinationPath: String, onBytes: @escaping @Sendable (Int64) -> Void) async throws {
        try await download(url, to: destinationPath, expecting: nil, within: DownloadBudget(), onBytes: onBytes)
    }

    /// A watchdog holds the limits rather than URLSession's own timeouts: the session is shared, so its resource
    /// timeout can't be one model's deadline, and a request's `timeoutInterval` is an idle timeout only where
    /// Foundation implements it as one. The watchdog cancels the task, and the store removes its `.part`.
    public func download(_ url: String, to destinationPath: String, expecting size: Int64?, within budget: DownloadBudget,
                         onBytes: @escaping @Sendable (Int64) -> Void) async throws {
        guard let u = URL(string: url) else { throw ModelStoreError.io("bad url: \(url)") }
        guard budget.remainingSeconds > 0 else { throw ModelStoreError.unreachable(budget.tooLong(url, at: 0, of: size)) }
        let watch = DownloadWatch(url: url, size: size, budget: budget)
        let dog = Task.detached { await watch.guardDownload() }
        defer { dog.cancel() }
        let http = try await withTaskCancellationHandler {
            try await reaching(url) { try await withCheckedThrowingContinuation { (c: CheckedContinuation<HTTPURLResponse?, Error>) in
                var request = hubRequest(u)
                if budget.stallSeconds.isFinite { request.timeoutInterval = budget.stallSeconds + 5 }
                let task = FoundationTransport.downloadSession.dataTask(with: request)
                // Registered before `resume()`: the first callback can land as
                // soon as the task starts running.
                FoundationTransport.downloadDelegate.begin(
                    task,
                    url: url,
                    destination: destinationPath,
                    watch: watch,
                    onBytes: onBytes,
                    continuation: c
                )
                task.resume()
            } }
        } onCancel: {
            watch.stop("GET \(url): cancelled")
        }
        if let http, !(200..<300).contains(http.statusCode) {
            if http.statusCode == 404 { throw ModelStoreError.notInRepo(url) }
            throw ModelStoreError.unreachable("GET \(url): HTTP \(http.statusCode)")
        }
    }

    public func tags(_ url: String) async throws -> [String] {
        guard let u = URL(string: url) else { throw ModelStoreError.io("bad url: \(url)") }
        let (data, resp) = try await URLSession.shared.data(for: hubRequest(u))
        guard let http = resp as? HTTPURLResponse, (200..<300).contains(http.statusCode) else {
            throw ModelStoreError.io("refs \(url): HTTP \((resp as? HTTPURLResponse)?.statusCode ?? -1)")
        }
        struct Refs: Decodable {
            struct Ref: Decodable { let name: String }
            let tags: [Ref]?
        }
        return try JSONDecoder().decode(Refs.self, from: data).tags?.map(\.name) ?? []
    }

    private func hubRequest(_ url: URL) -> URLRequest {
        var request = URLRequest(url: url)
        let stall = DownloadLimits.stallSeconds
        if stall.isFinite { request.timeoutInterval = stall }
        if let authorization = hubAuthorization(for: url.absoluteString) {
            request.setValue(authorization, forHTTPHeaderField: "Authorization")
        }
        return request
    }

    private struct TreeItem: Decodable {
        let type: String
        let path: String
        let size: Int64
        let lfs: LFS?
        struct LFS: Decodable { let oid: String }
    }

    /// Streams downloads to their destinations, reporting cumulative bytes via
    /// each one's `onBytes`. Resumes every continuation exactly once, in
    /// `didCompleteWithError` -- or, for a download that never gets that far,
    /// where it is abandoned (`willPerformHTTPRedirection`).
    ///
    /// Data tasks, not download tasks: on corelibs-foundation (Linux and
    /// Windows) a download task writes its temporary file with
    /// `FileHandle.write(_:)`, which is `try!` inside Foundation, so a full disk
    /// aborts the process. Writing each chunk here with
    /// `write(contentsOf:)` turns a full disk into a download error. The file
    /// is also written straight to its destination instead of the system temp
    /// directory and then copied.
    ///
    /// One instance serves the shared session (see `downloadSession`), so the
    /// per-download state lives in a table keyed by `taskIdentifier` rather
    /// than in stored properties, and each callback looks its download up.
    private final class DownloadDelegate: NSObject, URLSessionDataDelegate, @unchecked Sendable {
        /// What one in-flight download needs to finish and report itself.
        ///
        /// It outlives the task it started on: a redirect carries the same
        /// `Pending` over to the task that follows it (see
        /// `willPerformHTTPRedirection`).
        private struct Pending {
            let url: String
            let destination: String
            let watch: DownloadWatch
            let onBytes: @Sendable (Int64) -> Void
            let continuation: CheckedContinuation<HTTPURLResponse?, Error>
            /// Open from a 2xx response to the end of the task. An error
            /// response's body is never written.
            var file: FileHandle?
            var writeError: Error?
            var bytesWritten: Int64 = 0
            var expectedBytes: Int64 = -1
            var lastReportedBytes: Int64 = 0
            var redirects: Int = 0
        }

        /// Hops one download may follow. The Hub answers a resolve URL with a
        /// 302 to its CDN, so a real download spends one; the limit is only
        /// here to end a loop.
        private static let redirectLimit = 10

        // URLSession calls the delegate on one serial queue, but `begin` runs
        // on whichever thread started the download, so the table needs a lock.
        private let lock = NSLock()
        private var pending: [Int: Pending] = [:]

        /// Registers a download. Call before `resume()`.
        func begin(_ task: URLSessionTask, url: String, destination: String, watch: DownloadWatch,
                   onBytes: @escaping @Sendable (Int64) -> Void,
                   continuation: CheckedContinuation<HTTPURLResponse?, Error>) {
            lock.lock()
            pending[task.taskIdentifier] = Pending(
                url: url, destination: destination, watch: watch, onBytes: onBytes, continuation: continuation
            )
            lock.unlock()
            watch.follow(task)
        }

        /// Follows a redirect on a new task instead of letting URLSession
        /// re-run the old one.
        ///
        /// corelibs-foundation follows a redirect by reconfiguring the easy
        /// handle the finished transfer used, and one of the options it re-sets
        /// is CURLOPT_BUFFERSIZE -- which libcurl before 8.x refuses with
        /// CURLE_BAD_FUNCTION_ARGUMENT while that handle still owns its receive
        /// buffer. The buffer is freed at the end of curl's `multi_done()`,
        /// which returns early, before the free, when another transfer is still
        /// attached to the same connection. The shared session is what makes
        /// that reachable: one multi handle for the process, and multiplexing
        /// always on (corelibs sets CURLMOPT_PIPELINING to CURLPIPE_MULTIPLEX
        /// whatever `httpShouldUsePipelining` says), so two concurrent
        /// downloads from one host share an HTTP/2 connection and whichever of
        /// them redirects walks into a `try!` inside Foundation, which aborts
        /// the process. Ubuntu 22.04 carries libcurl 7.81, which CI runs on.
        ///
        /// Answering `nil` makes the 3xx this task's own response, so no easy
        /// handle is ever reconfigured; the download carries on as a fresh task
        /// that inherits the destination, the progress closure and the
        /// continuation.
        func urlSession(_ session: URLSession, task: URLSessionTask,
                        willPerformHTTPRedirection response: HTTPURLResponse,
                        newRequest request: URLRequest,
                        completionHandler: @escaping @Sendable (URLRequest?) -> Void) {
            lock.lock()
            guard var entry = pending.removeValue(forKey: task.taskIdentifier) else {
                lock.unlock()
                completionHandler(nil)
                return
            }
            guard entry.redirects < Self.redirectLimit else {
                lock.unlock()
                // Resumed here: the old task is out of the table, so its
                // completion resumes nothing, and without this the download
                // would hang instead of failing.
                entry.continuation.resume(throwing: ModelStoreError.io(
                    "GET \(entry.url): more than \(Self.redirectLimit) redirects"))
                completionHandler(nil)
                return
            }
            entry.redirects += 1
            var request = request
            if request.url?.host != task.currentRequest?.url?.host {
                request.setValue(nil, forHTTPHeaderField: "Authorization")
            }
            // Registered before `resume()`, for the reason `begin` gives.
            let next = session.dataTask(with: request)
            pending[next.taskIdentifier] = entry
            lock.unlock()
            completionHandler(nil)
            entry.watch.follow(next)
            next.resume()
        }

        func urlSession(_ session: URLSession, dataTask: URLSessionDataTask, didReceive response: URLResponse,
                        completionHandler: @escaping @Sendable (URLSession.ResponseDisposition) -> Void) {
            lock.lock()
            defer { lock.unlock() }
            guard var entry = pending[dataTask.taskIdentifier],
                  let http = response as? HTTPURLResponse, (200..<300).contains(http.statusCode)
            else {
                // The caller reads the status from the finished task and throws.
                completionHandler(.allow)
                return
            }
            do {
                entry.file = try Self.open(entry.destination)
                entry.expectedBytes = response.expectedContentLength
            } catch {
                entry.writeError = error
            }
            pending[dataTask.taskIdentifier] = entry
            completionHandler(entry.writeError == nil ? .allow : .cancel)
        }

        func urlSession(_ session: URLSession, dataTask: URLSessionDataTask, didReceive data: Data) {
            lock.lock()
            guard let entry = pending[dataTask.taskIdentifier], entry.writeError == nil, let file = entry.file else {
                lock.unlock()
                return
            }
            lock.unlock()
            // Outside the lock: a write can block, and `begin` takes the lock
            // from whichever thread starts a download.
            var failure: Error?
            do { try file.write(contentsOf: data) } catch { failure = error }

            lock.lock()
            guard var current = pending[dataTask.taskIdentifier] else { lock.unlock(); return }
            if let failure {
                current.writeError = ModelStoreError.io("writing \(current.destination): \(failure.localizedDescription)")
                pending[dataTask.taskIdentifier] = current
                lock.unlock()
                dataTask.cancel()
                return
            }
            current.bytesWritten += Int64(data.count)
            current.watch.arrived(current.bytesWritten)
            // URLSession reports every received chunk (tens of thousands for a
            // large weight file), and each report fans out through an actor hop
            // downstream (`LazyLoader` spawns a Task per callback), which floods
            // the actor badly enough that observers see only 0% and 100%.
            // 512 KB steps keep progress sub-percent-smooth for anything over
            // ~50 MB at a few hundred callbacks per file. The last bytes report
            // in `didCompleteWithError`, so nothing is lost for small files.
            let total = current.bytesWritten
            let report = total - current.lastReportedBytes >= 512 * 1024 || total == current.expectedBytes
            if report { current.lastReportedBytes = total }
            pending[dataTask.taskIdentifier] = current
            let onBytes = current.onBytes
            lock.unlock()
            // Outside the lock: this fans out through an actor hop downstream,
            // and no delegate callback should wait on that.
            if report { onBytes(total) }
        }

        /// The destination, created empty or emptied. Opened for writing
        /// rather than replaced, so a path that is not a regular file is
        /// written as it is.
        private static func open(_ path: String) throws -> FileHandle {
            if !FileManager.default.fileExists(atPath: path),
               !FileManager.default.createFile(atPath: path, contents: nil) {
                throw ModelStoreError.io("cannot create \(path)")
            }
            guard let file = FileHandle(forWritingAtPath: path) else {
                throw ModelStoreError.io("cannot open \(path) for writing")
            }
            try? file.truncate(atOffset: 0)
            return file
        }

        /// What a failed download wrote, so it leaves nothing behind. Only a
        /// regular file: a device such as /dev/full is not ours to remove.
        private static func removePartial(_ path: String) {
            guard (try? FileManager.default.attributesOfItem(atPath: path))?[.type] as? FileAttributeType == .typeRegular
            else { return }
            try? FileManager.default.removeItem(atPath: path)
        }

        func urlSession(_ session: URLSession, task: URLSessionTask, didCompleteWithError error: Error?) {
            lock.lock()
            let entry = pending.removeValue(forKey: task.taskIdentifier)
            lock.unlock()
            // Removed, so the continuation is resumed exactly once even if the
            // session reports a task twice.
            guard let entry else { return }
            var closeError: Error?
            do { try entry.file?.close() } catch { closeError = error }
            let failed = entry.writeError != nil || entry.watch.reason != nil || error != nil || closeError != nil
            if failed, entry.file != nil { Self.removePartial(entry.destination) }
            // The write error first: it is what cancelled the task. Then the watchdog's reason, not URLSession's
            // "cancelled"; URLSession's own idle timeout reads as a stall.
            if let writeError = entry.writeError { entry.continuation.resume(throwing: writeError) }
            else if let why = entry.watch.reason { entry.continuation.resume(throwing: ModelStoreError.unreachable(why)) }
            else if let error = error as? URLError, error.code == .timedOut {
                entry.continuation.resume(throwing: ModelStoreError.unreachable(entry.watch.stalled()))
            }
            else if let error { entry.continuation.resume(throwing: error) }
            else if let closeError {
                entry.continuation.resume(throwing: ModelStoreError.io(
                    "writing \(entry.destination): \(closeError.localizedDescription)"))
            } else {
                if entry.bytesWritten > entry.lastReportedBytes { entry.onBytes(entry.bytesWritten) }
                entry.continuation.resume(returning: task.response as? HTTPURLResponse)
            }
        }
    }
}

/// One download's limits, watched: the bytes as they arrive, and the task to cancel when a limit passes. A redirect
/// hands the download to a new task, which `follow` points the watch at.
final class DownloadWatch: @unchecked Sendable {
    private let url: String
    private let size: Int64?
    private let budget: DownloadBudget
    private let lock = NSLock()
    private var task: URLSessionTask?
    private var bytes: Int64 = 0
    private var last = ContinuousClock.now
    private var why: String?

    /// Whether the watch also ends a download quiet for the stall window. A listing's data task reports no bytes as
    /// they arrive, so its stall is URLSession's idle timeout and the watch holds it only to the deadline.
    private let watchesStall: Bool

    init(url: String, size: Int64?, budget: DownloadBudget, watchesStall: Bool = true) {
        self.url = url; self.size = size; self.budget = budget; self.watchesStall = watchesStall
    }

    var reason: String? { lock.withLock { why } }

    func follow(_ task: URLSessionTask) {
        let cancel = lock.withLock { () -> Bool in self.task = task; return why != nil }
        if cancel { task.cancel() }
    }

    func arrived(_ total: Int64) { lock.withLock { bytes = total; last = .now } }

    func stalled() -> String { budget.stalled(url, at: lock.withLock { bytes }, of: size) }

    /// Stop the download with `reason`, once.
    func stop(_ reason: String) {
        let task = lock.withLock { () -> URLSessionTask? in
            guard why == nil else { return nil }
            why = reason
            return self.task
        }
        task?.cancel()
    }

    /// Check the limits a few times a stall window until the download ends (the caller cancels this task).
    func guardDownload() async {
        let step = min(1.0, max(0.05, budget.stallSeconds / 4))
        while !Task.isCancelled {
            try? await Task.sleep(nanoseconds: UInt64(step * 1e9))
            if Task.isCancelled { return }
            let (quiet, got) = lock.withLock { (ContinuousClock.now - last, bytes) }
            let quietSeconds = Double(quiet.components.seconds) + Double(quiet.components.attoseconds) / 1e18
            if watchesStall, quietSeconds >= budget.stallSeconds { return stop(budget.stalled(url, at: got, of: size)) }
            if budget.remainingSeconds <= 0 { return stop(budget.tooLong(url, at: got, of: size)) }
        }
    }
}

/// `autoreleasepool` where it exists, a plain call where it does not. The chunks
/// a streaming hash reads are autoreleased on Darwin, so without a pool per
/// iteration they stay live to the end of the loop and peak memory tracks the
/// file size regardless of the chunking.
@inline(__always)
func withReleasePool<T>(_ body: () throws -> T) rethrows -> T {
    #if canImport(ObjectiveC)
    return try autoreleasepool(invoking: body)
    #else
    return try body()
    #endif
}

extension FoundationFileSystem: CacheDisk {
    func isDirectory(_ path: String) -> Bool {
        (try? FileManager.default.attributesOfItem(atPath: path)[.type] as? FileAttributeType) == .typeDirectory
    }

    func unlinkFile(_ path: String) {
        if (try? FileManager.default.attributesOfItem(atPath: path)[.type] as? FileAttributeType) == .typeRegular {
            remove(path)
        }
    }

    func removeEmptyDirectory(_ path: String) {
        if (try? FileManager.default.contentsOfDirectory(atPath: path))?.isEmpty == true { remove(path) }
    }
}

/// `FileManager`-backed filesystem.
public struct FoundationFileSystem: FileSystem {
    private let cacheRoot: String?

    /// - Parameter cacheRoot: base for the managed cache layout. `nil` asks
    ///   `FileManager` for the platform's caches directory.
    public init(cacheRoot: String? = nil) {
        self.cacheRoot = cacheRoot.flatMap { $0.isEmpty ? nil : $0 }
    }

    public func exists(_ path: String) -> Bool { FileManager.default.fileExists(atPath: path) }

    public func size(_ path: String) -> Int64? {
        guard let attrs = try? FileManager.default.attributesOfItem(atPath: path) else { return nil }
        if let n = attrs[.size] as? NSNumber { return n.int64Value }
        if let i = attrs[.size] as? Int { return Int64(i) }
        return nil
    }

    public func stamp(_ path: String) -> FileStamp? {
        guard let attrs = try? FileManager.default.attributesOfItem(atPath: path), let size = size(path),
              let modified = attrs[.modificationDate] as? Date else { return nil }
        let inode = (attrs[.systemFileNumber] as? NSNumber)?.uint64Value ?? (attrs[.systemFileNumber] as? Int).map(UInt64.init) ?? 0
        return FileStamp(size: size, modified: Int64((modified.timeIntervalSince1970 * 1e9).rounded()), inode: inode)
    }

    public func read(_ path: String) throws -> [UInt8] {
        [UInt8](try Data(contentsOf: URL(fileURLWithPath: path)))
    }

    /// Hash in 1 MB chunks so peak memory does not track the file size.
    public func digest(_ path: String) throws -> (size: Int64, sha256: String) {
        guard let handle = FileHandle(forReadingAtPath: path) else {
            throw ModelStoreError.io("cannot open \(path)")
        }
        defer { try? handle.close() }
        var hasher = SHA256()
        var total: Int64 = 0
        var done = false
        while !done {
            try withReleasePool {
                let chunk = try handle.read(upToCount: 1 << 20) ?? Data()
                if chunk.isEmpty { done = true; return }
                total += Int64(chunk.count)
                chunk.withUnsafeBytes { raw in
                    hasher.update(raw.bindMemory(to: UInt8.self))
                }
            }
        }
        return (total, SHA256.hex(hasher.finalize()))
    }

    public func write(_ path: String, _ bytes: [UInt8]) throws {
        try Data(bytes).write(to: URL(fileURLWithPath: path), options: .atomic)
    }

    public func makeDirectory(_ path: String) throws {
        try FileManager.default.createDirectory(atPath: path, withIntermediateDirectories: true)
    }

    public func move(_ from: String, to: String) throws {
        try? FileManager.default.removeItem(atPath: to)
        try FileManager.default.moveItem(atPath: from, toPath: to)
    }

    public func remove(_ path: String) { try? FileManager.default.removeItem(atPath: path) }

    public func listDirectory(_ path: String) -> [String] {
        (try? FileManager.default.contentsOfDirectory(atPath: path)) ?? []
    }

    public func defaultCacheRoot() -> String {
        if let cacheRoot { return cacheRoot }
        #if os(Windows)
        // Foundation's caches folder on Windows is %TEMP%, which Storage Sense empties; ~/.cache is where the Node SDK keeps them.
        return (NSHomeDirectory() as NSString).appendingPathComponent(".cache")
        #else
        if let url = FileManager.default.urls(for: .cachesDirectory, in: .userDomainMask).first {
            return url.path
        }
        // Fallback: NSHomeDirectory() is portable (homeDirectoryForCurrentUser is
        // macOS/Linux-only, unavailable on iOS/tvOS/watchOS).
        return NSHomeDirectory() + "/.cache"
        #endif
    }
}

public extension StoredModel {
    static func platformLocal(rootPath: String) throws -> StoredModel {
        StoredModel(rootPath: rootPath, fileSystem: FoundationFileSystem())
    }
}

public extension ModelStore {
    /// Default Apple/Linux store: URLSession + FileManager, or the Xet
    /// transport where the `Xet` trait put it in the graph (Apple only; it keeps
    /// URLSession underneath as its fallback).
    ///
    /// - Parameter cacheRoot: base for the managed cache layout. `nil` uses the
    ///   platform caches directory, which is the usual case on Apple and Linux.
    init(cacheRoot: String? = nil, endpoint: String = "https://huggingface.co") {
        self.init(transport: ModelStore.platformTransport(),
                  fileSystem: FoundationFileSystem(cacheRoot: cacheRoot), endpoint: endpoint)
    }

    /// The best transport this build has. `canImport` rather than a platform
    /// check: the Xet module is in the graph only for an Apple build that
    /// enabled the trait (see XetTransport.swift).
    static func platformTransport() -> any ModelTransport {
        #if canImport(Xet)
        return acceleratedTransport()
        #else
        return FoundationTransport()
        #endif
    }

    /// An explicit `cacheRoot` wins; `nil` falls back to FileManager's caches
    /// directory.
    static func platformDefault(cacheRoot: String?) throws -> ModelStore {
        ModelStore(cacheRoot: cacheRoot)
    }
}
#endif
