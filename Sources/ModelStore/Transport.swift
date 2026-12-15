// The two per-platform seams (Foundation-free protocols): HTTP transport and
// filesystem. Apple/Linux back them with URLSession/FileManager
// (FoundationBackend.swift); Android and wasm back them with the host
// (java.net / JS fetch, POSIX / node fs). URLs and paths are plain strings so
// nothing Foundation crosses the seam.

import PlatformSupport

/// One file in a repo, from the Hub tree listing.
public struct RemoteEntry: Sendable, Equatable {
    /// Repo-relative path.
    public let path: String
    /// Size in bytes.
    public let size: Int64
    /// Content SHA-256 for LFS files (the large weights); `nil` for small
    /// git-tracked files, whose hash is computed on download instead.
    public let sha256: String?

    public init(path: String, size: Int64, sha256: String?) {
        self.path = path; self.size = size; self.sha256 = sha256
    }
}

/// HTTP seam. `tree` lists a repo's files (Hub tree API: path + size + LFS
/// sha256, folders included) so one call resolves folders and supplies
/// verification hashes; `download` streams a file, reporting cumulative bytes.
public protocol ModelTransport: Sendable {
    func tree(_ url: String) async throws -> [RemoteEntry]
    /// `tree` within `budget`, the same one the model's downloads then share: the listing fails with
    /// ``ModelStoreError/unreachable(_:)`` once `budget.stallSeconds` pass without a byte or the deadline passes.
    func tree(_ url: String, within budget: DownloadBudget) async throws -> [RemoteEntry]
    /// Tag names published for a repo (the Hub refs API). Only ranged
    /// ``RevisionRequirement`` resolution calls this; backends without it
    /// throw, and resolution falls back to the downloaded cache.
    func tags(_ url: String) async throws -> [String]
    func download(_ url: String, to destinationPath: String, onBytes: @escaping @Sendable (Int64) -> Void) async throws
    /// `download` within `budget`: the file fails with ``ModelStoreError/unreachable(_:)`` once
    /// `budget.stallSeconds` pass without a byte or the budget's deadline passes, and nothing is left at
    /// `destinationPath` that the store would keep. `size` is what the listing says the file holds, for the message.
    func download(_ url: String, to destinationPath: String, expecting size: Int64?, within budget: DownloadBudget,
                  onBytes: @escaping @Sendable (Int64) -> Void) async throws
    /// Called once when the store stops downloading a model, on success and on
    /// failure alike. A stateless transport ignores it; one that keeps
    /// connections alive across a model's files (the Xet transport) releases
    /// them here, so nothing outlives the download it was opened for.
    func finishDownloads() async
}

public extension ModelTransport {
    /// Default for backends without a refs call (Android host bridge, wasm):
    /// ranged resolution then relies on its cache fallback.
    func tags(_ url: String) async throws -> [String] {
        throw ModelStoreError.io("tag listing not supported by this transport")
    }

    /// Most transports hold nothing between files.
    func finishDownloads() async {}

    /// A transport with no limits of its own (a test's): the plain listing.
    func tree(_ url: String, within budget: DownloadBudget) async throws -> [RemoteEntry] {
        try await tree(url)
    }

    /// A transport with no limits of its own (a test's): the plain download.
    func download(_ url: String, to destinationPath: String, expecting size: Int64?, within budget: DownloadBudget,
                  onBytes: @escaping @Sendable (Int64) -> Void) async throws {
        try await download(url, to: destinationPath, onBytes: onBytes)
    }
}

/// Filesystem seam: the small set of operations the store needs. `move` must be
/// atomic on the same volume (rename), so a crash never leaves a half file at a
/// final path.
/// What changes when a file's bytes are replaced or rewritten: its size, modification time (nanoseconds since 1970)
/// and file number. The store records it beside a file's SHA-256 and hashes the file again only when it changes.
public struct FileStamp: Equatable, Sendable {
    public let size: Int64
    public let modified: Int64
    public let inode: UInt64

    public init(size: Int64, modified: Int64, inode: UInt64) {
        self.size = size; self.modified = modified; self.inode = inode
    }
}

public protocol FileSystem: Sendable {
    func exists(_ path: String) -> Bool
    func size(_ path: String) -> Int64?
    func read(_ path: String) throws -> [UInt8]
    func write(_ path: String, _ bytes: [UInt8]) throws
    func makeDirectory(_ path: String) throws           // mkdir -p
    func move(_ from: String, to: String) throws        // atomic rename
    func remove(_ path: String)                         // best-effort
    /// Default cache root when a model gives no `cacheDirectory`.
    func defaultCacheRoot() -> String
    /// Names of the entries directly under `path` (not recursive). A missing
    /// or unreadable directory is `[]`.
    func listDirectory(_ path: String) -> [String]
    /// Size and SHA256 of a file without holding it in memory.
    ///
    /// Reading a file whole to hash it costs the size of the largest file twice
    /// over (the `Data` and the `[UInt8]` copy): checking Voz's 449 MB would
    /// take 914 MB against the 91 MB running it needs, on every launch.
    func digest(_ path: String) throws -> (size: Int64, sha256: String)
    /// The file's ``FileStamp``, or nil where the backend has none, and then the store hashes the file each time.
    func stamp(_ path: String) -> FileStamp?
    /// Bring `files` (a spec's entries, folders ending in `/`) stored for
    /// `directory` within reach of the synchronous calls, before the store
    /// looks there. Only a backend whose real storage is asynchronous (the
    /// browser's) has anything to do.
    func restore(_ directory: String, files: [String]) async
    /// Keep `directory`'s files past this process, once its manifest is
    /// written. Every other backend's writes already last.
    func persist(_ directory: String) async
}

public extension FileSystem {
    /// Backends that cannot stream fall back to the whole-file read.
    func digest(_ path: String) throws -> (size: Int64, sha256: String) {
        let bytes = try read(path)
        return (Int64(bytes.count), SHA256.hexDigest(bytes))
    }
}

public extension FileSystem {
    /// Backends without directory enumeration (the wasm in-memory store) list
    /// nothing rather than failing to conform.
    func listDirectory(_ path: String) -> [String] { [] }
}

public extension FileSystem {
    func restore(_ directory: String, files: [String]) async {}
    func persist(_ directory: String) async {}
}

public enum ModelStoreError: Error, CustomStringConvertible {
    /// The repo, revision, or requested paths are empty or unsafe.
    case invalidSpec
    /// The remote returned an invalid or unsafe entry.
    case invalidResponse(String)
    /// No file manifest was declared for the current platform.
    case unsupportedPlatform(String)
    /// A required file is absent from a user-supplied model directory.
    case localFileMissing(String)
    /// A requested file or folder is not in the repo at that revision.
    case notInRepo(String)
    /// A download completed but failed its size/hash integrity check.
    case integrityCheckFailed(String)
    /// A transport/HTTP or filesystem failure.
    case io(String)
    /// The server gave no answer, or one other than "not found": no network, a TLS failure, an HTTP error.
    case unreachable(String)
    /// A file's SHA-256 is not the one the model's catalog entry pins: the reason names the file and both hashes.
    case pinMismatch(String)

    /// A file the platform declares is not in the directory you gave or not in the repo at this revision.
    public var isMissingFile: Bool {
        switch self {
        case .notInRepo, .localFileMissing: true
        default: false
        }
    }

    public var description: String {
        switch self {
        case .invalidSpec: "invalid model specification"
        case let .invalidResponse(message): message
        case let .unsupportedPlatform(platform): "model does not support \(platform)"
        case let .localFileMissing(path): "required local model file is missing: \(path)"
        case let .notInRepo(f): "\(f) is not in the repo at that revision"
        case let .integrityCheckFailed(f): "integrity check failed for \(f)"
        case let .io(m): m
        case let .unreachable(m): m
        case let .pinMismatch(m): m
        }
    }
}

public extension FileSystem {
    func stamp(_ path: String) -> FileStamp? { nil }
}

// Cleanup must neither follow directory symlinks nor recursively delete untracked files.
protocol CacheDisk: FileSystem {
    func isDirectory(_ path: String) -> Bool
    func unlinkFile(_ path: String)
    func removeEmptyDirectory(_ path: String)
}
