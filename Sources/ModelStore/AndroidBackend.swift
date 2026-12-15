// Android transport: the host (Kotlin, java.net/OkHttp) performs HTTP via the
// CHostBridge callbacks; Swift keeps the filesystem (POSIX) and verification.
// A runtime shim installs `host_set_http_tree` / `host_set_http_download`.
#if os(Android)
import CHostBridge
import CStrings
import PlatformSupport

public struct CHostBridgeTransport: ModelTransport {
    public init() {}

    public func tree(_ url: String) async throws -> [RemoteEntry] {
        try await tree(url, within: DownloadBudget())
    }

    /// The host holds the listing to the budget as it does a download.
    public func tree(_ url: String, within budget: DownloadBudget) async throws -> [RemoteEntry] {
        let remaining = budget.remainingSeconds
        guard remaining > 0 else { throw ModelStoreError.unreachable(budget.tooLong(url, at: 0, of: nil)) }
        guard let raw = url.withCString({ host_http_tree($0, hostMillis(budget.stallSeconds), hostMillis(remaining)) }) else {
            if budget.remainingSeconds <= 0 { throw ModelStoreError.unreachable(budget.tooLong(url, at: 0, of: nil)) }
            throw ModelStoreError.unreachable("the model's file list didn't download from \(url): no network, or the request failed")
        }
        defer { host_free(raw) }
        // one file per line: "path\tsize\tsha256" (empty sha256 for non-LFS)
        var out: [RemoteEntry] = []
        for line in decodeCString(raw).split(separator: "\n") {
            let cols = line.split(separator: "\t", omittingEmptySubsequences: false)
            guard cols.count == 3, let size = Int64(cols[1]) else { continue }
            out.append(RemoteEntry(path: String(cols[0]), size: size,
                                   sha256: cols[2].isEmpty ? nil : String(cols[2])))
        }
        return out
    }

    public func download(_ url: String, to destinationPath: String, onBytes: @escaping @Sendable (Int64) -> Void) async throws {
        try await download(url, to: destinationPath, expecting: nil, within: DownloadBudget(), onBytes: onBytes)
    }

    /// The host enforces both limits: java.net's read timeout is the stall window, and it checks the deadline
    /// between reads.
    public func download(_ url: String, to destinationPath: String, expecting size: Int64?, within budget: DownloadBudget,
                         onBytes: @escaping @Sendable (Int64) -> Void) async throws {
        let remaining = budget.remainingSeconds
        guard remaining > 0 else { throw ModelStoreError.unreachable(budget.tooLong(url, at: 0, of: size)) }
        // Bridge the host's progress callbacks to `onBytes` via a context box.
        // The host calls `progress(ctx, cumulativeBytes)` during the download for
        // fine-grained progress (and once at the end regardless).
        final class Box { let cb: @Sendable (Int64) -> Void; init(_ cb: @escaping @Sendable (Int64) -> Void) { self.cb = cb } }
        let box = Box(onBytes)
        let ctx = Unmanaged.passRetained(box).toOpaque()
        defer { Unmanaged<Box>.fromOpaque(ctx).release() }
        let progress: @convention(c) (UnsafeMutableRawPointer?, Int64) -> Void = { ctx, bytes in
            guard let ctx else { return }
            Unmanaged<Box>.fromOpaque(ctx).takeUnretainedValue().cb(bytes)
        }
        let why = url.withCString { u in destinationPath.withCString { d in
            host_http_download(u, d, hostMillis(budget.stallSeconds), hostMillis(remaining), ctx, progress)
        } }
        guard let why else { return }
        defer { host_free(why) }
        throw ModelStoreError.unreachable(decodeCString(why))
    }
}

/// Seconds as the host bridge takes them: milliseconds, -1 for no limit.
private func hostMillis(_ s: Double) -> Int64 { s.isFinite ? Int64(min(s * 1000, Double(Int64.max / 2)).rounded(.up)) : -1 }

public extension StoredModel {
    static func platformLocal(rootPath: String) throws -> StoredModel {
        StoredModel(rootPath: rootPath, fileSystem: POSIXFileSystem(cacheRoot: rootPath))
    }
}

public extension ModelStore {
    /// `cacheRoot` is the app's cache directory (from the host `Context`); the
    /// managed nested layout lives under it.
    static func platformDefault(cacheRoot: String?) throws -> ModelStore {
        guard let cacheRoot, !cacheRoot.isEmpty else {
            throw ModelStoreError.io("Android model installation requires a cache root")
        }
        return ModelStore(cacheRoot: cacheRoot)
    }

    /// Default Android store: host HTTP (CHostBridge) + POSIX filesystem.
    /// - Parameter cacheRoot: the app's cache directory (from the host `Context`).
    init(cacheRoot: String, endpoint: String = "https://huggingface.co") {
        self.init(transport: CHostBridgeTransport(),
                  fileSystem: POSIXFileSystem(cacheRoot: cacheRoot), endpoint: endpoint)
    }
}
#endif
