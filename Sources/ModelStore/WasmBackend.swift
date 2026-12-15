// wasm backend: HTTP via JS `fetch`; filesystem via node's `fs` (whose *Sync
// methods match the synchronous FileSystem seam) on node, or in the browser an
// in-memory store kept in the origin private file system (MemoryFileSystem says
// how). The download and SHA-256 verification are the shared Swift ModelStore
// on every platform.
#if os(WASI)
import JSHost
import JavaScriptKit
import PlatformSupport
import JavaScriptEventLoop

/// Whether we are running under node (vs a browser).
public func jsIsNode() -> Bool {
    JSObject.global.process.object?.versions.object?.node.string != nil
}

/// The browser's filesystem. The store's calls are synchronous and the browser's
/// storage (the origin private file system) is not, so the files live in memory
/// and are copied in from storage before the store looks (``restore(_:files:)``) and
/// out to it after a download (``persist(_:)``). Storage holds the same layout
/// as every other platform's cache, manifest included, so a model downloads
/// once per revision. A class so writes made by the transport are visible to
/// the store and to the caller that reads the files back after downloading.
///
/// Storage is best effort: a browser without it, a private window or a full
/// quota leaves the model in memory, where it downloads again on the next load.
public final class MemoryFileSystem: FileSystem, @unchecked Sendable {
    private let cacheRoot: String
    private var files: [String: [UInt8]] = [:]
    /// Paths whose bytes storage already holds.
    private var stored: Set<String> = []

    public init(cacheRoot: String) { self.cacheRoot = cacheRoot }
    public func defaultCacheRoot() -> String { cacheRoot }
    public func exists(_ path: String) -> Bool { files[path] != nil }
    public func size(_ path: String) -> Int64? { files[path].map { Int64($0.count) } }
    public func read(_ path: String) throws -> [UInt8] {
        guard let b = files[path] else { throw ModelStoreError.io("read(\(path))") }
        return b
    }
    public func write(_ path: String, _ bytes: [UInt8]) throws { files[path] = bytes; stored.remove(path) }
    public func makeDirectory(_ path: String) throws {}
    public func move(_ from: String, to: String) throws {
        guard let b = files[from] else { throw ModelStoreError.io("move(\(from))") }
        files[to] = b; files[from] = nil
        stored.remove(to)
    }
    public func remove(_ path: String) { files[path] = nil }

    private func manifestPath(_ directory: String) -> String {
        directory + "/" + ModelStore.metadataDirectory + "/manifest"
    }

    public func restore(_ directory: String, files requested: [String]) async {
        let manifest = manifestPath(directory)
        do {
            // The whole manifest comes in, so a download here merges with every stored spec's
            // entries. Only the requested files' bytes do: a location can hold several models.
            if files[manifest] == nil {
                guard let bytes = try await BrowserStorage.read(manifest) else { return }
                files[manifest] = bytes
            }
            guard let parsed = files[manifest].flatMap(Manifest.parse) else { return }
            for entry in parsed.entries where ModelStore.belongs(entry.path, to: requested) {
                let path = directory + "/" + entry.path
                guard files[path] == nil, let file = try await BrowserStorage.read(path) else { continue }
                files[path] = file
                stored.insert(path)
            }
        } catch {
            jsTransportDebugLog("restore \(directory): \(error)")
        }
    }

    public func persist(_ directory: String) async {
        let manifest = manifestPath(directory)
        guard let parsed = files[manifest].flatMap(Manifest.parse) else { return }
        do {
            // The manifest goes last, as on disk: it is what marks the files complete.
            for entry in parsed.entries {
                let path = directory + "/" + entry.path
                guard !stored.contains(path), let file = files[path] else { continue }
                try await BrowserStorage.write(path, file)
                stored.insert(path)
            }
            // Another tab may have stored its own model here since this one read the manifest.
            let theirs = try await BrowserStorage.read(manifest).flatMap(Manifest.parse)
            let merged = (theirs.map(parsed.adding) ?? parsed).serialized()
            try await BrowserStorage.write(manifest, merged)
            files[manifest] = merged
        } catch {
            jsTransportDebugLog("persist \(directory): \(error)")
        }
    }
}

/// The origin private file system, by path. Every call can fail (no such API,
/// a private window, a full quota), and a JS exception raised through a
/// non-throwing JavaScriptKit call cannot be caught, so each goes through `call`.
private enum BrowserStorage {
    private static func call(_ object: JSObject, _ method: String, _ arguments: [ConvertibleToJSValue] = []) async throws -> JSValue {
        guard let function = object[method].function else {
            throw ModelStoreError.io("\(method): not in this browser")
        }
        let result: JSValue
        do {
            result = try function.throws(this: object, arguments: arguments)
        } catch {
            throw ModelStoreError.io("\(method): \(error)")
        }
        guard let promise = JSPromise(from: result) else { return result }
        do {
            return try await promise.value
        } catch {
            throw ModelStoreError.io("\(method): \(error)")
        }
    }

    private static func handle(_ value: JSValue, _ what: String) throws -> JSObject {
        guard let object = value.object else { throw ModelStoreError.io("\(what): no handle") }
        return object
    }

    /// The directory holding `path`, and the file's name in it.
    private static func locate(_ path: String, create: Bool) async throws -> (JSObject, String) {
        guard let storage = JSObject.global.navigator.object?.storage.object else {
            throw ModelStoreError.io("no storage in this browser")
        }
        var names = path.split(separator: "/").map(String.init)
        guard let name = names.popLast() else { throw ModelStoreError.io("no file in \(path)") }
        var directory = try handle(try await call(storage, "getDirectory"), "getDirectory")
        for component in names {
            directory = try handle(
                try await call(directory, "getDirectoryHandle", [component, options(create: create)]), component)
        }
        return (directory, name)
    }

    private static func options(create: Bool) -> JSValue {
        guard let options = JSObject.global.Object.function?.new() else { return .undefined }
        options.create = create.jsValue
        return .object(options)
    }

    /// The file's bytes, or `nil` when storage has no such file.
    static func read(_ path: String) async throws -> [UInt8]? {
        guard let (directory, name) = try? await locate(path, create: false),
              let file = try? await call(directory, "getFileHandle", [name]).object else { return nil }
        let blob = try handle(try await call(file, "getFile"), "getFile")
        let buffer = try await call(blob, "arrayBuffer")
        guard let constructor = JSObject.global.Uint8Array.function,
              let array = JSTypedArray<UInt8>(from: .object(constructor.new(buffer))) else {
            throw ModelStoreError.io("bytes(\(path))")
        }
        return array.withUnsafeBytes { Array($0) }
    }

    static func write(_ path: String, _ bytes: [UInt8]) async throws {
        let (directory, name) = try await locate(path, create: true)
        let file = try handle(try await call(directory, "getFileHandle", [name, options(create: true)]), name)
        let writable = try handle(try await call(file, "createWritable"), "createWritable")
        do {
            _ = try await call(writable, "write", [JSTypedArray<UInt8>(bytes)])
        } catch {
            _ = try? await call(writable, "abort")
            throw error
        }
        _ = try await call(writable, "close")
    }
}


/// node `fs` (sync) filesystem. The host injects node's `fs` as
/// `globalThis.__DalNodeFS` (a small object of the *Sync methods) - there is no
/// `require` under the WASI shim - so this is just the platform's file seam; the
/// download and verification logic stay in the shared Swift ModelStore.
/// Every node `fs` call can throw a JS exception (a missing path, a read-only
/// directory, a full disk). A JS exception raised through a non-throwing
/// JavaScriptKit call is not catchable in Swift: it unwinds into the host and
/// kills the process. So every call here goes through `throwing` and is turned
/// into a `ModelStoreError`, matching the POSIX and Foundation backends - a bad
/// `directory` must fail the load, not the process.
public struct JSFileSystem: FileSystem {
    private let cacheRoot: String
    private var fs: JSObject? { JSObject.global.__DalNodeFS.object }

    public init(cacheRoot: String) { self.cacheRoot = cacheRoot }
    public func defaultCacheRoot() -> String { cacheRoot }

    /// Call a node `fs` method, mapping a JS exception (or a missing seam) to a
    /// Swift error the store can handle.
    private func call(_ method: String, _ arguments: ConvertibleToJSValue...) throws -> JSValue {
        guard let fs, let function = fs[method].function else {
            throw ModelStoreError.io("\(method): missing from the __DalNodeFS host seam")
        }
        do {
            return try function.throws(this: fs, arguments: arguments)
        } catch {
            throw ModelStoreError.io("\(method): \(error)")
        }
    }

    public func exists(_ path: String) -> Bool {
        ((try? call("existsSync", path))?.boolean) ?? false
    }

    public func size(_ path: String) -> Int64? {
        // statSync throws on a missing path; both that and a non-file result are
        // "no size", which is what the store's callers expect.
        guard let stat = try? call("statSync", path).object, let n = stat.size.number else { return nil }
        return Int64(n)
    }

    public func read(_ path: String) throws -> [UInt8] {
        guard let array = JSTypedArray<UInt8>(from: try call("readFileSync", path)) else {
            throw ModelStoreError.io("readFileSync(\(path)): not a byte array")
        }
        return array.withUnsafeBytes { Array($0) }
    }

    public func write(_ path: String, _ bytes: [UInt8]) throws {
        _ = try call("writeFileSync", path, JSTypedArray<UInt8>(bytes))
    }

    public func makeDirectory(_ path: String) throws {
        let options = JSObject.global.Object.function!.new()
        options.recursive = true.jsValue
        _ = try call("mkdirSync", path, options)
    }

    public func move(_ from: String, to: String) throws {
        _ = try call("renameSync", from, to)
    }

    /// Best-effort, like every backend's `remove`: a missing or locked path is
    /// not an error (unlinkSync throws on both).
    public func remove(_ path: String) { _ = try? call("unlinkSync", path) }
}

// The download trace, at debug level (`__dalLogLevel = "debug"` on a JS host).
private func jsTransportDebugLog(_ message: @autoclosure () -> String) {
    Log.debug(message(), source: "http")
}

/// JS `fetch` transport. Writes downloaded bytes through the store's filesystem
/// so the same code path caches to node's `fs` or the browser's memory store.
public struct JSTransport: ModelTransport {
    private let fileSystem: FileSystem
    public init(fileSystem: FileSystem) { self.fileSystem = fileSystem }

    public func tree(_ url: String) async throws -> [RemoteEntry] {
        try await tree(url, within: DownloadBudget())
    }

    public func tree(_ url: String, within budget: DownloadBudget) async throws -> [RemoteEntry] {
        jsTransportDebugLog("tree \(url)")
        guard budget.remainingSeconds > 0 else { throw ModelStoreError.unreachable(budget.tooLong(url, at: 0, of: nil)) }
        let watch = JSDownloadWatch(url: url, size: nil, budget: budget)
        let arr = try await watch.during {
            let resp = try await fetch(url, signal: watch.signal)
            guard let jsonPromise = JSPromise(from: resp.json!()) else { throw ModelStoreError.io("json(\(url))") }
            return try await jsonPromise.value
        }
        let n = Int(arr.length.number ?? 0)
        var out: [RemoteEntry] = []
        for i in 0..<n {
            let e = arr[i]
            guard e.type.string == "file" else { continue }
            let sha = e.lfs.object?.oid.string
            out.append(RemoteEntry(path: e.path.string ?? "", size: Int64(e.size.number ?? 0), sha256: sha))
        }
        return out
    }

    public func download(_ url: String, to destinationPath: String, onBytes: @escaping @Sendable (Int64) -> Void) async throws {
        try await download(url, to: destinationPath, expecting: nil, within: DownloadBudget(), onBytes: onBytes)
    }

    /// Held to the budget by a watchdog that aborts the fetch: a stall ends the read that waits on it, and nothing
    /// is written to `destinationPath` unless the whole body arrived.
    public func download(_ url: String, to destinationPath: String, expecting size: Int64?, within budget: DownloadBudget,
                         onBytes: @escaping @Sendable (Int64) -> Void) async throws {
        jsTransportDebugLog("download \(url) -> \(destinationPath)")
        guard budget.remainingSeconds > 0 else { throw ModelStoreError.unreachable(budget.tooLong(url, at: 0, of: size)) }
        let watch = JSDownloadWatch(url: url, size: size, budget: budget)
        let bytes: [UInt8] = try await watch.during {
            let resp = try await fetch(url, signal: watch.signal)
            // Stream the body for fine-grained progress: read the ReadableStream
            // chunk by chunk, reporting cumulative bytes, then write the file.
            if let body = resp.body.object, let reader = body.getReader?().object {
                var all = [UInt8]()
                while true {
                    guard let readPromise = JSPromise(from: reader.read!()) else { throw ModelStoreError.io("read(\(url))") }
                    let result = try await readPromise.value
                    try watch.check()
                    if result.done.boolean == true { break }
                    if let chunk = JSTypedArray<UInt8>(from: result.value) {
                        chunk.withUnsafeBytes { all.append(contentsOf: $0) }
                        watch.arrived(Int64(all.count))
                        onBytes(Int64(all.count))
                    }
                }
                return all
            }
            // Fallback (no streaming body): whole-body arrayBuffer.
            guard let bufPromise = JSPromise(from: resp.arrayBuffer!()) else { throw ModelStoreError.io("arrayBuffer(\(url))") }
            let u8 = JSObject.global.Uint8Array.function!.new(try await bufPromise.value)
            guard let arr = JSTypedArray<UInt8>(from: u8) else { throw ModelStoreError.io("bytes(\(url))") }
            let bytes = arr.withUnsafeBytes { Array($0) }
            onBytes(Int64(bytes.count))
            return bytes
        }
        try fileSystem.write(destinationPath, bytes)
    }

    private func fetch(_ url: String, signal: JSValue) async throws -> JSObject {
        jsTransportDebugLog("fetch \(url)")
        guard let object = JSObject.global.Object.function else { throw ModelStoreError.io("fetch(\(url))") }
        let options = object.new()
        if let authorization = hubAuthorization(for: url) {
            let headers = object.new()
            headers["Authorization"] = authorization.jsValue
            options["headers"] = .object(headers)
        }
        if !signal.isUndefined { options["signal"] = signal }
        // `this: JSObject.global` is required, not cosmetic: a browser's `fetch`
        // is a Window method and throws "Illegal invocation" when called
        // detached. Node tolerates a detached call, so only a real browser
        // catches this, not the Node-hosted WASI suite.
        guard let fetch = JSObject.global.fetch.function,
              let promise = JSPromise(from: fetch(this: JSObject.global, url, options)) else {
            throw ModelStoreError.io("fetch(\(url))")
        }
        let value = try await promise.value
        let status = Int(value.object?.status.number ?? 0)
        jsTransportDebugLog("fetch \(url) -> status \(status)")
        guard let resp = value.object, (resp.ok.boolean ?? false) || (resp.status.number ?? 0) < 400 else {
            throw ModelStoreError.io("fetch(\(url)) not ok")
        }
        return resp
    }
}

/// One request's limits on wasm: an AbortController the watchdog aborts when the stall window or the deadline
/// passes, and the reason it did. The read loop and the watchdog share the one JS thread.
final class JSDownloadWatch: @unchecked Sendable {
    private let url: String
    private let size: Int64?
    private let budget: DownloadBudget
    private let controller: JSObject?
    private var bytes: Int64 = 0
    private var last = ContinuousClock.now
    private(set) var reason: String?

    init(url: String, size: Int64?, budget: DownloadBudget) {
        self.url = url; self.size = size; self.budget = budget
        controller = JSObject.global.AbortController.function?.new()
    }

    /// The fetch's `signal`, or undefined where the host has no AbortController.
    var signal: JSValue { controller?.signal ?? .undefined }

    func arrived(_ total: Int64) { bytes = total; last = .now }

    /// Throws the reason the watchdog stopped the request, once it has.
    func check() throws { if let reason { throw ModelStoreError.unreachable(reason) } }

    func stop(_ why: String) {
        guard reason == nil else { return }
        reason = why
        _ = controller?.abort?()
    }

    /// `body`, watched: an abort's rejection reads as the limit that caused it.
    func during<T>(_ body: () async throws -> T) async throws -> T {
        let dog = Task { await self.watch() }
        defer { dog.cancel() }
        do {
            let value = try await body()
            try check()
            return value
        } catch {
            try check()
            throw error
        }
    }

    private func watch() async {
        let step = min(1.0, max(0.05, budget.stallSeconds / 4))
        while !Task.isCancelled {
            try? await Task.sleep(nanoseconds: UInt64(step * 1e9))
            if Task.isCancelled || reason != nil { return }
            let quiet = ContinuousClock.now - last
            if Double(quiet.components.seconds) + Double(quiet.components.attoseconds) / 1e18 >= budget.stallSeconds {
                return stop(budget.stalled(url, at: bytes, of: size))
            }
            if budget.remainingSeconds <= 0 { return stop(budget.tooLong(url, at: bytes, of: size)) }
        }
    }
}

public extension StoredModel {
    static func platformLocal(rootPath: String) throws -> StoredModel {
        guard jsIsNode() else {
            throw ModelStoreError.io("local model directories are only available under node")
        }
        return StoredModel(rootPath: rootPath, fileSystem: JSFileSystem(cacheRoot: rootPath))
    }

    /// Hand the model to the JS host so it can compile it: the cached path under
    /// node (avoiding a large copy across the wasm boundary), the bytes in the
    /// browser, whose store is in memory. The host's typed contract lives in
    /// `Sources/JSHost/Host.swift`.
    /// `name` is what the sessions that run it call it: unique to the instance that loads it.
    func createJavaScriptSession(modelFile: String, name: String) async throws {
        do {
            if jsIsNode() {
                try await dalModelHost.createSessionFromPath(path(modelFile), name)
            } else {
                try await dalModelHost.createSessionFromBytes(JSUint8Array(try read(modelFile)), name)
            }
        } catch let error as JSException {
            throw ModelStoreError.io("the host could not compile the model: \(error)")
        }
    }
}

public extension ModelStore {
    /// `cacheRoot` is the base for the managed nested layout (node `~/.cache`);
    /// empty in the browser, where the layout sits at the root of the origin's
    /// private file system.
    static func platformDefault(cacheRoot: String?) throws -> ModelStore {
        ModelStore.js(cacheRoot: cacheRoot ?? "").0
    }

    /// Default wasm store: JS `fetch` + node `fs` or, in the browser, the
    /// in-memory filesystem kept in storage. Returns the filesystem too so the
    /// caller can read the downloaded files back from the same store.
    static func js(cacheRoot: String, endpoint: String = "https://huggingface.co") -> (ModelStore, FileSystem) {
        let fs: FileSystem = jsIsNode() ? JSFileSystem(cacheRoot: cacheRoot) : MemoryFileSystem(cacheRoot: cacheRoot)
        return (ModelStore(transport: JSTransport(fileSystem: fs), fileSystem: fs, endpoint: endpoint), fs)
    }
}
#endif
