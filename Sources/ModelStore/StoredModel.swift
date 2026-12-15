/// A downloaded model rooted in the store's filesystem.
///
/// This keeps platform filesystem details out of model packages. Consumers can
/// read sidecar files and pass artifact paths to their inference runtime without
/// constructing paths or choosing a filesystem backend themselves.
public struct StoredModel: Sendable {
    public let rootPath: String
    private let fileSystem: FileSystem
    // Both sets of files can live in one folder, even when the alternate failed its pin check.
    private(set) var runtimeOverride: ModelRuntime?

    var asFallback: StoredModel {
        var files = self
        files.runtimeOverride = .platformDefault
        return files
    }

    public init(rootPath: String, fileSystem: FileSystem) {
        self.rootPath = rootPath
        self.fileSystem = fileSystem
    }

    /// The platform path for a repo-relative artifact.
    public func path(_ relativePath: String) -> String {
        Self.join(rootPath, relativePath)
    }

    /// Whether a repo-relative file or directory exists.
    public func exists(_ relativePath: String) -> Bool {
        fileSystem.exists(path(relativePath))
    }

    /// Ensure every declared path is present, throwing `localFileMissing`
    /// otherwise. Trailing-slash directory entries are matched as directories.
    public func requireFiles(_ relativePaths: [String]) throws {
        for entry in relativePaths {
            let relativePath = entry.hasSuffix("/") ? String(entry.dropLast()) : entry
            guard exists(relativePath) else {
                throw ModelStoreError.localFileMissing(path(relativePath))
            }
        }
    }

    /// The SHA-256 the store recorded for a repo-relative file when it downloaded it (the store checks the file still
    /// matches each time it resolves the model); nil for a file you placed in a directory.
    package func recordedSHA256(_ relativePath: String) -> String? {
        guard let bytes = try? read(ModelStore.metadataDirectory + "/manifest"), let manifest = Manifest.parse(bytes) else { return nil }
        return manifest.entries.first { $0.path == relativePath }?.sha256.lowercased()
    }

    /// The SHA-256 (lowercase hex) of a repo-relative file, hashed without holding it in memory.
    public func sha256(_ relativePath: String) throws -> String {
        try fileSystem.digest(path(relativePath)).sha256
    }

    /// Read a repo-relative artifact.
    public func read(_ relativePath: String) throws -> [UInt8] {
        try fileSystem.read(path(relativePath))
    }

    /// Read a UTF-8 text artifact.
    public func readString(_ relativePath: String) throws -> String {
        let bytes = try read(relativePath)
        // `String(validating:as:)` needs macOS 15+, so validate by round-trip
        // (decode replaces invalid sequences, so re-encoding then differs).
        let string = String(decoding: bytes, as: UTF8.self)
        guard Array(string.utf8) == bytes else {
            throw ModelStoreError.io("\(relativePath) is not valid UTF-8")
        }
        return string
    }

    /// Size and SHA-256 (lowercase hex) of a repo-relative file, streamed where the backend can.
    public func digest(_ relativePath: String) throws -> (size: Int64, sha256: String) {
        try fileSystem.digest(path(relativePath))
    }

    static func join(_ lhs: String, _ rhs: String) -> String {
        guard !lhs.isEmpty else { return rhs }
        guard !rhs.isEmpty else { return lhs }
        return lhs.hasSuffix("/") ? lhs + rhs : lhs + "/" + rhs
    }
}
