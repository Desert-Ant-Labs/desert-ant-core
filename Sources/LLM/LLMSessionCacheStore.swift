#if canImport(AntKernels)
#if os(Android)
import FoundationEssentials
#else
import Foundation
#endif
#if canImport(Darwin)
import Darwin
#elseif canImport(Glibc)
import Glibc
#elseif canImport(Android)
import Android
#endif

/// Summary of a persistent LLM session checkpoint directory on disk.
public struct LLMSessionCacheInfo: Sendable, Equatable {
    /// Logical token count stored in the checkpoint.
    public let position: Int
    /// Maximum context length of the model that wrote the checkpoint.
    public let maxContext: Int
    /// KV page size in tokens used in the on-disk page file.
    public let pageTokens: Int
    /// Optional token history stored in the checkpoint header.
    public let tokenIDs: [Int32]
    /// Whether speculative MTP draft KV and hidden state were saved.
    public let hasMtpState: Bool
    /// Allocated on-disk size of the state metadata file in bytes.
    public let stateBytes: UInt64
    /// Allocated on-disk size of the KV page file in bytes.
    public let kvBytes: UInt64

    /// Total allocated size on disk (`stateBytes + kvBytes`).
    public var totalBytes: UInt64 { stateBytes &+ kvBytes }

    public init(
        position: Int,
        maxContext: Int,
        pageTokens: Int,
        tokenIDs: [Int32],
        hasMtpState: Bool,
        stateBytes: UInt64,
        kvBytes: UInt64
    ) {
        self.position = position
        self.maxContext = maxContext
        self.pageTokens = pageTokens
        self.tokenIDs = tokenIDs
        self.hasMtpState = hasMtpState
        self.stateBytes = stateBytes
        self.kvBytes = kvBytes
    }
}

/// One persisted session checkpoint managed by `LLMSessionCacheStore`.
public struct LLMSessionCacheEntry: Sendable, Equatable {
    public let id: String
    public let directory: URL
    public let sizeBytes: UInt64
    public let lastAccessedAt: Date

    public init(id: String, directory: URL, sizeBytes: UInt64, lastAccessedAt: Date) {
        self.id = id
        self.directory = directory
        self.sizeBytes = sizeBytes
        self.lastAccessedAt = lastAccessedAt
    }
}

internal struct LLMSessionCacheSidecar: Codable, Sendable {
    struct StoredMessage: Codable, Sendable {
        let role: String
        let content: String
    }

    let version: Int
    let position: Int
    let pendingToken: Int?
    let unalignedMTPPrefix: [Int]?
    let hasTurns: Bool
    let turnMessages: [StoredMessage]
    let lastTurnTokens: [Int]

    static let fileName = "session.json"

    init(
        position: Int,
        pendingToken: Int?,
        unalignedMTPPrefix: [Int]?,
        hasTurns: Bool,
        turnMessages: [LLMMessage],
        lastTurnTokens: [Int]
    ) {
        self.version = 1
        self.position = position
        self.pendingToken = pendingToken
        self.unalignedMTPPrefix = unalignedMTPPrefix
        self.hasTurns = hasTurns
        self.turnMessages = turnMessages.map { StoredMessage(role: $0.role.rawValue, content: $0.content) }
        self.lastTurnTokens = lastTurnTokens
    }

    func decodedMessages() -> [LLMMessage] {
        turnMessages.compactMap { msg in
            guard let role = LLMMessage.Role(rawValue: msg.role) else { return nil }
            return LLMMessage(role: role, content: msg.content)
        }
    }

    func writeAtomically(to directory: URL) throws {
        let data = try JSONEncoder().encode(self)
        let dest = directory.appendingPathComponent(Self.fileName)
        let tmp = directory.appendingPathComponent("\(Self.fileName).tmp.\(UUID().uuidString)")
        try data.write(to: tmp)
        #if canImport(Darwin) || canImport(Glibc) || canImport(Android)
        if rename(tmp.path, dest.path) != 0 {
            _ = unlink(tmp.path)
            throw LLMError.invalidInput("failed to commit session sidecar \(dest.path)")
        }
        #else
        if FileManager.default.fileExists(atPath: dest.path) {
            try FileManager.default.removeItem(at: dest)
        }
        try FileManager.default.moveItem(at: tmp, to: dest)
        #endif
    }

    static func readIfPresent(from directory: URL) -> LLMSessionCacheSidecar? {
        let url = directory.appendingPathComponent(Self.fileName)
        guard let data = try? Data(contentsOf: url),
              let decoded = try? JSONDecoder().decode(LLMSessionCacheSidecar.self, from: data),
              decoded.version == 1 else {
            return nil
        }
        return decoded
    }
}

/// LRU disk manager for persistent `LLMSession` checkpoints.
///
/// Stores each session in `<rootDirectory>/<sessionID>/`, measures real sparse-allocated disk usage,
/// and evicts the least-recently-used inactive sessions when total storage exceeds `maxBytes`.
public final class LLMSessionCacheStore: @unchecked Sendable {
    /// Default disk budget for persisted session checkpoints (30GB).
    public static let defaultMaxBytes: UInt64 = 30 * 1024 * 1024 * 1024

    public let rootDirectory: URL
    public let maxBytes: UInt64
    private let lock = LLMLock()
    /// Per-session-ID locks serializing `save`, `load`, and `remove` on the same session ID
    /// without blocking concurrent operations on distinct session IDs.
    private var sessionLocks: [String: LLMLock] = [:]
    /// Active operation counts per session ID so `prune` never deletes an in-flight checkpoint
    /// and idle entries in `sessionLocks` are reclaimed when operations finish.
    private var inFlightCounts: [String: Int] = [:]

    public init(rootDirectory: URL, maxBytes: UInt64 = LLMSessionCacheStore.defaultMaxBytes) {
        self.rootDirectory = rootDirectory
        self.maxBytes = maxBytes
    }

    /// Serializes access to a single `sessionID` and marks it in-flight so concurrent `prune` calls
    /// skip it while disk I/O is running. Lock ordering is always `lock` (brief) -> `sessionLock`
    /// -> `lock` (brief inside `touch`/`prune`), never acquiring `sessionLock` while holding `lock`.
    package func withSessionLock<T>(id: String, _ body: () throws -> T) rethrows -> T {
        lock.lock()
        inFlightCounts[id, default: 0] += 1
        let sessionLock: LLMLock
        if let existing = sessionLocks[id] {
            sessionLock = existing
        } else {
            let created = LLMLock()
            sessionLocks[id] = created
            sessionLock = created
        }
        lock.unlock()

        defer {
            lock.lock()
            let remaining = (inFlightCounts[id] ?? 1) - 1
            if remaining <= 0 {
                inFlightCounts.removeValue(forKey: id)
                sessionLocks.removeValue(forKey: id)
            } else {
                inFlightCounts[id] = remaining
            }
            lock.unlock()
        }

        sessionLock.lock()
        defer { sessionLock.unlock() }
        return try body()
    }

    /// Validates `sessionID` and returns its checkpoint directory under `rootDirectory`.
    public func directory(forSessionID id: String) throws -> URL {
        guard Self.isValidSessionID(id) else {
            throw LLMError.invalidInput("invalid session cache id '\(id)' (use 1-128 ASCII letters, digits, '.', '_', or '-')")
        }
        return rootDirectory.appendingPathComponent(id, isDirectory: true)
    }

    /// Saves `session` under `sessionID`, updates its LRU timestamp, and prunes inactive older
    /// checkpoints if total disk usage exceeds `maxBytes`.
    @discardableResult
    public func save(
        _ session: LLMSession,
        sessionID id: String,
        tokenIDs: [Int32] = [],
        keeping activeSessionIDs: Set<String> = []
    ) throws -> LLMSessionCacheInfo {
        let dir = try directory(forSessionID: id)
        let info = try withSessionLock(id: id) {
            try FileManager.default.createDirectory(at: rootDirectory, withIntermediateDirectories: true)
            let saved = try session.saveSessionCache(to: dir, tokenIDs: tokenIDs)
            touch(sessionID: id)
            return saved
        }
        var protected = activeSessionIDs
        protected.insert(id)
        _ = try prune(keeping: protected)
        return info
    }

    /// Loads checkpoint `sessionID` into `session` and updates its LRU timestamp.
    @discardableResult
    public func load(into session: LLMSession, sessionID id: String) throws -> LLMSessionCacheInfo {
        let dir = try directory(forSessionID: id)
        return try withSessionLock(id: id) {
            let info = try session.loadSessionCache(from: dir)
            touch(sessionID: id)
            return info
        }
    }

    /// Updates the LRU access timestamp of a stored session directory.
    public func touch(sessionID id: String, date: Date = Date()) {
        guard Self.isValidSessionID(id) else { return }
        lock.lock(); defer { lock.unlock() }
        let dir = rootDirectory.appendingPathComponent(id, isDirectory: true)
        guard FileManager.default.fileExists(atPath: dir.path) else { return }
        // Update regular checkpoint files first: FileManager.setAttributes on a directory
        // fails with ERROR_ACCESS_DENIED (Win32 error 5) on Windows.
        for name in [LLMSessionCacheSidecar.fileName, "state.bin"] {
            let file = dir.appendingPathComponent(name)
            if Self.isRegularFile(file.path) {
                try? FileManager.default.setAttributes([.modificationDate: date], ofItemAtPath: file.path)
            }
        }
        try? FileManager.default.setAttributes([.modificationDate: date], ofItemAtPath: dir.path)
    }

    /// Lists all session checkpoint directories under `rootDirectory`, sorted newest-first.
    public func list() -> [LLMSessionCacheEntry] {
        lock.lock(); defer { lock.unlock() }
        return listLocked()
    }

    /// Total allocated disk bytes across all stored session checkpoints.
    public func totalBytes() -> UInt64 {
        lock.lock(); defer { lock.unlock() }
        return listLocked().reduce(0) { $0 &+ $1.sizeBytes }
    }

    /// Deletes a single session checkpoint directory if present.
    public func remove(sessionID id: String) throws {
        let dir = try directory(forSessionID: id)
        try withSessionLock(id: id) {
            lock.lock(); defer { lock.unlock() }
            if FileManager.default.fileExists(atPath: dir.path) {
                try FileManager.default.removeItem(at: dir)
            }
        }
    }

    /// Evicts least-recently-used inactive session checkpoints until total disk usage is at or
    /// below `overrideMaxBytes ?? maxBytes`. Never deletes IDs present in `activeSessionIDs` or
    /// currently in-flight inside `save`, `load`, or `remove`.
    /// Returns the evicted session IDs in eviction order (oldest first).
    @discardableResult
    public func prune(keeping activeSessionIDs: Set<String> = [], maxBytes overrideMaxBytes: UInt64? = nil) throws -> [String] {
        let limit = overrideMaxBytes ?? maxBytes
        lock.lock(); defer { lock.unlock() }
        let entries = listLocked() // sorted newest-first
        var total = entries.reduce(UInt64(0)) { $0 &+ $1.sizeBytes }
        guard total > limit else { return [] }

        var evicted: [String] = []
        // Walk oldest-first so the least-recently-used inactive sessions are evicted first.
        for entry in entries.reversed() {
            if total <= limit { break }
            if activeSessionIDs.contains(entry.id) || (inFlightCounts[entry.id] ?? 0) > 0 { continue }
            do {
                try FileManager.default.removeItem(at: entry.directory)
                total = total >= entry.sizeBytes ? (total - entry.sizeBytes) : 0
                evicted.append(entry.id)
            } catch {
                // Skip entries that vanished concurrently; rethrow unexpected filesystem errors.
                if FileManager.default.fileExists(atPath: entry.directory.path) {
                    throw error
                }
            }
        }
        return evicted
    }

    // MARK: - Helpers

    static func isValidSessionID(_ id: String) -> Bool {
        guard !id.isEmpty, id.count <= 128, id != ".", id != ".." else { return false }
        for b in id.utf8 {
            let ok = (b >= 48 && b <= 57) // 0-9
                || (b >= 65 && b <= 90) // A-Z
                || (b >= 97 && b <= 122) // a-z
                || b == 45 || b == 46 || b == 95 // '-', '.', '_'
            if !ok { return false }
        }
        return true
    }

    private func listLocked() -> [LLMSessionCacheEntry] {
        guard let names = try? FileManager.default.contentsOfDirectory(atPath: rootDirectory.path) else {
            return []
        }
        var entries: [LLMSessionCacheEntry] = []
        for name in names where Self.isValidSessionID(name) {
            let dir = rootDirectory.appendingPathComponent(name, isDirectory: true)
            guard Self.isDirectory(dir.path), Self.isCheckpointDirectory(dir) else {
                continue
            }
            let size = Self.directoryAllocatedBytes(dir)
            let mtime = Self.directoryModifiedDate(dir)
            entries.append(LLMSessionCacheEntry(id: name, directory: dir, sizeBytes: size, lastAccessedAt: mtime))
        }
        entries.sort { lhs, rhs in
            if lhs.lastAccessedAt != rhs.lastAccessedAt {
                return lhs.lastAccessedAt > rhs.lastAccessedAt
            }
            return lhs.id < rhs.id
        }
        return entries
    }

    private static func isCheckpointDirectory(_ dir: URL) -> Bool {
        let stateFile = dir.appendingPathComponent("state.bin").path
        let sidecarFile = dir.appendingPathComponent(LLMSessionCacheSidecar.fileName).path
        return isRegularFile(stateFile) || isRegularFile(sidecarFile)
    }

    private static func isRegularFile(_ path: String) -> Bool {
        #if canImport(Darwin) || canImport(Glibc) || canImport(Android)
        var st = stat()
        return lstat(path, &st) == 0 && (UInt32(st.st_mode) & UInt32(S_IFMT)) == UInt32(S_IFREG)
        #else
        if let attrs = try? FileManager.default.attributesOfItem(atPath: path),
           let type = attrs[.type] as? FileAttributeType {
            return type == .typeRegular
        }
        return false
        #endif
    }

    private static func isDirectory(_ path: String) -> Bool {
        #if canImport(Darwin) || canImport(Glibc) || canImport(Android)
        var st = stat()
        return lstat(path, &st) == 0 && (UInt32(st.st_mode) & UInt32(S_IFMT)) == UInt32(S_IFDIR)
        #else
        if let attrs = try? FileManager.default.attributesOfItem(atPath: path),
           let type = attrs[.type] as? FileAttributeType {
            return type == .typeDirectory
        }
        return false
        #endif
    }

    private static func directoryModifiedDate(_ directory: URL) -> Date {
        for name in [LLMSessionCacheSidecar.fileName, "state.bin"] {
            let path = directory.appendingPathComponent(name).path
            if isRegularFile(path),
               let attrs = try? FileManager.default.attributesOfItem(atPath: path),
               let mdate = attrs[.modificationDate] as? Date {
                return mdate
            }
        }
        if let attrs = try? FileManager.default.attributesOfItem(atPath: directory.path),
           let mdate = attrs[.modificationDate] as? Date {
            return mdate
        }
        return Date.distantPast
    }

    private static func directoryAllocatedBytes(_ directory: URL) -> UInt64 {
        guard let items = try? FileManager.default.contentsOfDirectory(atPath: directory.path) else {
            return 0
        }
        var sum: UInt64 = 0
        for name in items {
            let path = directory.appendingPathComponent(name).path
            #if canImport(Darwin) || canImport(Glibc) || canImport(Android)
            var st = stat()
            if lstat(path, &st) == 0, (UInt32(st.st_mode) & UInt32(S_IFMT)) == UInt32(S_IFREG) {
                let blocks: UInt64 = st.st_blocks > 0 ? UInt64(st.st_blocks) : 0
                let (alloc, ov) = blocks.multipliedReportingOverflow(by: 512)
                let fallback: UInt64 = st.st_size > 0 ? UInt64(st.st_size) : 0
                sum &+= (!ov && alloc > 0 ? alloc : fallback)
            }
            #else
            if let attrs = try? FileManager.default.attributesOfItem(atPath: path),
               let sz = LLMPlatform.number(attrs[.size]) {
                sum &+= sz
            }
            #endif
        }
        return sum
    }
}
#endif
