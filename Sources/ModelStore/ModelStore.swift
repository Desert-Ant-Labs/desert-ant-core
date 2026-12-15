
import PlatformSupport

/// One total download progress across all of a model's files: bytes downloaded
/// out of the combined size of every file (not per file).
public struct DownloadProgress: Sendable {
    public let completedBytes: Int64
    public let totalBytes: Int64
    /// 0...1 = completedBytes / totalBytes.
    public var fraction: Double {
        if totalBytes > 0 { return min(1, Double(completedBytes) / Double(totalBytes)) }
        return completedBytes > 0 ? 1 : 0
    }
}

/// Downloads Hugging Face model files on demand, caches them, and verifies
/// integrity so a crash or corruption never yields a broken model. Everything
/// works offline once a model is downloaded; otherwise it downloads. All the
/// logic here is Foundation-free; the HTTP and filesystem seams
/// (`ModelTransport`, `FileSystem`) are the only platform-specific parts.
public struct ModelStore: Sendable {
    private let transport: ModelTransport
    private let fs: FileSystem
    private let endpoint: String

    public init(transport: ModelTransport, fileSystem: FileSystem, endpoint: String = "https://huggingface.co") {
        self.transport = transport
        self.fs = fileSystem
        self.endpoint = endpoint
    }

    // MARK: paths / urls

    /// The directory holding a model's files (present or not). Consumers open
    /// artifacts under here, e.g. `location(of:) + "/redact.mlmodelc"`.
    ///
    /// A `cacheDirectory` is used directly as the model's directory, so you can
    /// point at a folder you already populated and it is reused as-is. With no
    /// `cacheDirectory`, a managed per-model/revision path under the platform
    /// cache is used (so multiple models never collide).
    public func location(of model: ModelSpec) -> String {
        if let directory = model.cacheDirectory { return directory }
        return join(fs.defaultCacheRoot(), "desert-ant-models", model.repo, model.revision)
    }

    /// Access files at this model's cache location using the store's platform
    /// filesystem. The files are only guaranteed to exist after `download` or
    /// when `isDownloaded` returns true.
    public func storedModel(for model: ModelSpec) -> StoredModel {
        StoredModel(rootPath: location(of: model), fileSystem: fs)
    }
    /// Directory holding the store's own bookkeeping (manifest, `.part` temps)
    /// inside a model's location. Its presence marks a location as download-
    /// managed rather than user-provided.
    static let metadataDirectory = ".dal-meta"

    private func manifestPath(_ model: ModelSpec) -> String { join(location(of: model), Self.metadataDirectory, "manifest") }
    private func stampsPath(_ model: ModelSpec) -> String { join(location(of: model), Self.metadataDirectory, "stamps") }
    private func filePath(_ model: ModelSpec, _ file: String) -> String { join(location(of: model), file) }
    private func fileURL(_ model: ModelSpec, _ file: String) -> String {
        "\(endpoint)/\(hubRepo(model.repo))/resolve/\(model.revision)/\(file)"
    }
    private func treeURL(_ model: ModelSpec) -> String {
        "\(endpoint)/api/models/\(hubRepo(model.repo))/tree/\(model.revision)?recursive=true"
    }

    // MARK: public API

    /// Whether the model is fully present and intact. Reads the resolved
    /// manifest written at download time (so it knows the exact files, folders
    /// already expanded) and checks each of this spec's files against its
    /// recorded SHA-256, hashing it again only when its size, modification time
    /// or file number changed since the store last hashed it. A truncated or
    /// replaced file reports `false` and re-downloads. Fully offline.
    ///
    /// Specs that share a location (one repo and revision, different files) share
    /// its manifest: each counts as downloaded once every file it asks for is
    /// recorded there, whatever else the other specs added.
    public func isDownloaded(_ model: ModelSpec) -> Bool {
        guard isValid(model),
              let bytes = try? fs.read(manifestPath(model)),
              let manifest = Manifest.parse(bytes),
              model.files.allSatisfy(manifest.requested.contains) else { return false }
        let entries = manifest.entries.filter { Self.belongs($0.path, to: model.files) }
        guard !entries.isEmpty else { return false }
        var stamps = Stamps.parse(try? fs.read(stampsPath(model)))
        var hashed = false
        for e in entries {
            guard isSafeRelativePath(e.path), e.size >= 0,
                  e.sha256.count == 64, e.sha256.allSatisfy({ $0.isHexDigit }),
                  model.sha256[e.path].map({ $0.lowercased() == e.sha256.lowercased() }) ?? true else { return false }
            let path = filePath(model, e.path)
            let stamp = fs.stamp(path)
            if let stamp, stamp.size == e.size, stamps.entries[e.path] == .init(stamp: stamp, sha256: e.sha256) { continue }
            guard let d = try? fs.digest(path), d.size == e.size, d.sha256 == e.sha256 else { return false }
            if let stamp { stamps.entries[e.path] = .init(stamp: stamp, sha256: e.sha256); hashed = true }
        }
        if hashed { try? fs.write(stampsPath(model), stamps.serialized()) }
        return true
    }

    /// Throws ``ModelStoreError/pinMismatch(_:)`` when `model` pins `path` to another SHA-256 than `sha256`.
    static func checkPin(_ model: ModelSpec, _ path: String, _ sha256: String) throws {
        guard let pinned = model.sha256[path], pinned.lowercased() != sha256.lowercased() else { return }
        throw ModelStoreError.pinMismatch("\(path) has sha256 \(sha256), not the pinned \(pinned)")
    }

    /// Whether a resolved file is one of `requested`, itself or inside a requested folder.
    static func belongs(_ path: String, to requested: [String]) -> Bool {
        requested.contains { $0.hasSuffix("/") ? path.hasPrefix($0) || path == String($0.dropLast()) : path == $0 }
    }

    /// Ensure the model is present and valid, downloading only what is missing.
    /// A no-op (no network) when already downloaded. `files` may name exact
    /// files or folders (a trailing `/`), which the Hub tree call expands.
    /// Downloads go to a `.part` temp file, are size- and SHA256-verified, then
    /// atomically moved into place; the manifest is written last, so a crash
    /// mid-download never yields a "downloaded" but broken model.
    @discardableResult
    public func download(
        _ model: ModelSpec,
        progress: @Sendable @escaping (DownloadProgress) -> Void = { _ in }
    ) async throws -> StoredModel {
        guard isValid(model) else { throw ModelStoreError.invalidSpec }
        // One download at a time per location: two callers racing one model
        // would otherwise write the same `.part` temps and corrupt the result
        // (see DownloadCoordinator). A caller that waited finds the files the
        // first one fetched and downloads only what its own spec still lacks.
        return try await DownloadCoordinator.shared.run(location: coordinationKey(model)) {
            let stored = try await self.performDownload(model, progress: progress)
            self.cleanCache(after: model)
            return stored
        }
    }

    @discardableResult
    private func performDownload(
        _ model: ModelSpec,
        progress: @Sendable @escaping (DownloadProgress) -> Void
    ) async throws -> StoredModel {
        try fs.makeDirectory(location(of: model))
        await fs.restore(location(of: model), files: model.files)
        if isDownloaded(model) {
            if let bytes = try? fs.read(manifestPath(model)), let m = Manifest.parse(bytes) {
                let total = m.entries.reduce(0) { $0 + $1.size }
                progress(DownloadProgress(completedBytes: total, totalBytes: total))
            }
            return storedModel(for: model)
        }

        // The limits hold from the first request: the listing's time counts against the model's deadline.
        let budget = DownloadBudget()
        // One tree call resolves folders and gives size + LFS sha256 per file.
        let tree = try await transport.tree(treeURL(model), within: budget)
        let resolved = try resolve(model.files, in: tree, repo: model.repo)
        // A pinned file the Hub already describes by its LFS hash is refused before any byte is fetched.
        for entry in resolved { if let sha = entry.sha256 { try Self.checkPin(model, entry.path, sha) } }

        let manifest: [Manifest.Entry]
        do {
            manifest = try await fetchAll(model, resolved, within: budget, progress: progress)
        } catch {
            // The transport gets its end-of-model signal whether or not the
            // model arrived, or a failed download leaks its connections.
            await transport.finishDownloads()
            throw error
        }
        await transport.finishDownloads()

        // Every file is hashed as it arrives, so this covers the small ones the Hub gives no LFS hash for.
        for entry in manifest { try Self.checkPin(model, entry.path, entry.sha256) }
        try recordInManifest(model, manifest)
        await fs.persist(location(of: model))
        return storedModel(for: model)
    }

    /// Records files you placed at `model`'s location in its manifest, hashed as they are, so the location's other
    /// specs can download into it without making yours look missing: a location with a manifest is download-managed,
    /// and only files it records count as present.
    public func record(_ model: ModelSpec) async throws {
        guard isValid(model) else { throw ModelStoreError.invalidSpec }
        // A download at this location rewrites the same manifest: one at a time, or one loses the other's entries.
        let store = self
        try await DownloadCoordinator.shared.run(location: coordinationKey(model)) { try store.recordNow(model) }
    }

    private func recordNow(_ model: ModelSpec) throws {
        let root = location(of: model)
        var entries: [Manifest.Entry] = []
        for requested in model.files {
            let paths = requested.hasSuffix("/") ? filesUnder(root, String(requested.dropLast())) : [requested]
            guard !paths.isEmpty else { throw ModelStoreError.localFileMissing(requested) }
            for path in paths {
                let d = try fs.digest(join(root, path))
                entries.append(.init(path: path, size: d.size, sha256: d.sha256))
            }
        }
        try recordInManifest(model, entries)
    }

    /// Writes `model`'s entries into its location's manifest, keeping what the location's other specs recorded, so
    /// each stays downloaded.
    private func recordInManifest(_ model: ModelSpec, _ entries: [Manifest.Entry]) throws {
        var merged = Manifest(requested: model.files, entries: entries)
        if let bytes = try? fs.read(manifestPath(model)), let previous = Manifest.parse(bytes) {
            merged.requested = previous.requested.filter { !model.files.contains($0) } + model.files
            merged.entries = previous.entries.filter { !Self.belongs($0.path, to: model.files) } + entries
        }
        try fs.makeDirectory(parentDir(manifestPath(model)))
        try fs.write(manifestPath(model), merged.serialized())
        // Each file was hashed as it arrived: its stamp now spares the next launch hashing it again.
        var stamps = Stamps.parse(try? fs.read(stampsPath(model)))
        for e in entries {
            if let stamp = fs.stamp(filePath(model, e.path)) { stamps.entries[e.path] = .init(stamp: stamp, sha256: e.sha256) }
        }
        try? fs.write(stampsPath(model), stamps.serialized())
    }

    /// The files inside `folder` (relative to `root`), every level down, as repo-relative paths.
    private func filesUnder(_ root: String, _ folder: String) -> [String] {
        fs.listDirectory(join(root, folder)).sorted().flatMap { name -> [String] in
            let path = folder + "/" + name
            let inside = filesUnder(root, path)
            return inside.isEmpty ? (fs.size(join(root, path)) != nil ? [path] : []) : inside
        }
    }

    /// Fetch every resolved file, reporting one combined progress across them.
    private func fetchAll(
        _ model: ModelSpec,
        _ resolved: [RemoteEntry],
        within budget: DownloadBudget,
        progress: @Sendable @escaping (DownloadProgress) -> Void
    ) async throws -> [Manifest.Entry] {
        let totalBytes = resolved.reduce(0) { $0 + $1.size }
        var completedBytes: Int64 = 0
        let report: @Sendable (Int64) -> Void = { done in
            progress(DownloadProgress(completedBytes: done, totalBytes: totalBytes))
        }
        report(0)

        var manifest: [Manifest.Entry] = []
        for e in resolved {
            let dest = filePath(model, e.path)
            // Skip a file already present and matching its LFS hash (resumes a
            // partial prior run without re-downloading verified LFS files).
            if let expected = e.sha256, fs.size(dest) == e.size, let d = try? fs.digest(dest),
               d.sha256 == expected {
                completedBytes += e.size
                manifest.append(.init(path: e.path, size: e.size, sha256: expected))
                report(completedBytes)
                continue
            }
            let base = completedBytes
            let sha = try await fetch(model, e, within: budget) { fileBytes in report(base + fileBytes) }
            completedBytes += fs.size(dest) ?? e.size
            manifest.append(.init(path: e.path, size: e.size, sha256: sha))
            report(completedBytes)
        }
        return manifest
    }

    /// Directories of every revision of `repo` present in the managed cache,
    /// sorted by revision. Only completed downloads are listed (the store's
    /// manifest marks completion); an interrupted download is not. The last
    /// path component of each entry is the revision. Locations you populated
    /// yourself (an explicit `cacheDirectory`) are outside the managed layout
    /// and are not listed.
    public func downloadedModels(repo: String) -> [String] {
        let base = join(fs.defaultCacheRoot(), "desert-ant-models", repo)
        return downloadedRevisions(repo: repo).map { join(base, $0) }
    }

    /// The revisions of `repo` with a completed download in the managed cache,
    /// sorted. (`downloadedModels(repo:)` returns the same entries as paths.)
    public func downloadedRevisions(repo: String) -> [String] {
        let base = join(fs.defaultCacheRoot(), "desert-ant-models", repo)
        return fs.listDirectory(base)
            .filter { fs.exists(join(base, $0, Self.metadataDirectory, "manifest")) }
            .sorted()
    }

    /// Resolve a ``RevisionRequirement`` to a concrete revision for `repo`.
    /// `exact` needs nothing. A range asks the Hub for the repo's tags; when
    /// that fails (offline, or a transport without a refs call), it falls back
    /// to the newest *downloaded* revision in range, then to the range's `from`,
    /// so a device that downloaded once keeps working offline, and a fresh
    /// offline install still points at a valid revision to try.
    public func resolveRevision(_ requirement: RevisionRequirement, repo: String) async -> String {
        switch requirement {
        case .exact(let revision):
            return revision
        case .from(let from):
            if let tags = try? await transport.tags("\(endpoint)/api/models/\(hubRepo(repo))/refs"),
               let best = requirement.bestMatch(in: tags) {
                return best
            }
            return requirement.bestMatch(in: downloadedRevisions(repo: repo)) ?? from
        }
    }

    // MARK: internals

    /// Expand the requested files/folders against the repo tree.
    private func resolve(_ requested: [String], in tree: [RemoteEntry], repo: String) throws -> [RemoteEntry] {
        var out: [RemoteEntry] = []
        var seen = Set<String>()
        func add(_ entry: RemoteEntry) throws {
            guard isSafeRelativePath(entry.path), entry.size >= 0 else {
                throw ModelStoreError.invalidResponse("unsafe tree entry: \(entry.path)")
            }
            if seen.insert(entry.path).inserted { out.append(entry) }
        }
        for req in requested {
            if req.hasSuffix("/") {
                let matches = tree.filter { $0.path == String(req.dropLast()) || $0.path.hasPrefix(req) }
                guard !matches.isEmpty else { throw ModelStoreError.notInRepo("\(repo)/\(req)") }
                try matches.forEach(add)
            } else {
                guard let e = tree.first(where: { $0.path == req }) else {
                    throw ModelStoreError.notInRepo("\(repo)/\(req)")
                }
                try add(e)
            }
        }
        return out
    }

    /// Download one file to a temp path, verify size + (LFS) SHA-256, atomically
    /// move into place, and return the content SHA-256.
    private func fetch(_ model: ModelSpec, _ e: RemoteEntry, within budget: DownloadBudget,
                       onBytes: @Sendable @escaping (Int64) -> Void) async throws -> String {
        let dest = filePath(model, e.path)
        let part = join(location(of: model), Self.metadataDirectory, e.path + ".part")
        try fs.makeDirectory(parentDir(dest))
        try fs.makeDirectory(parentDir(part))
        fs.remove(part)

        do {
            try await transport.download(fileURL(model, e.path), to: part, expecting: e.size, within: budget, onBytes: onBytes)
        } catch {
            fs.remove(part)  // don't leave a half-written temp file behind
            throw error
        }

        guard let got = fs.size(part), got == e.size else {
            let actual = fs.size(part).map(String.init) ?? "missing"
            fs.remove(part)
            throw ModelStoreError.integrityCheckFailed("\(e.path): size \(actual) != \(e.size)")
        }
        let sha = try fs.digest(part).sha256
        if let expected = e.sha256, sha != expected {
            fs.remove(part)
            throw ModelStoreError.integrityCheckFailed("\(e.path): sha256 mismatch")
        }
        try fs.move(part, to: dest)
        return sha
    }

    private func isValid(_ model: ModelSpec) -> Bool {
        guard isSafeRelativePath(model.repo), isSafeRelativePath(model.revision),
              !model.files.isEmpty else { return false }
        return model.files.allSatisfy(isSafeRelativePath)
    }

    /// Reject absolute paths, traversal, control separators used by the
    /// manifest, and empty path components. This protects every filesystem and
    /// URL backend at the shared orchestration layer.
    private func isSafeRelativePath(_ path: String) -> Bool {
        let trimmed = path.hasSuffix("/") ? String(path.dropLast()) : path
        guard !trimmed.isEmpty, !trimmed.hasPrefix("/"),
              !trimmed.contains("\t"), !trimmed.contains("\n"), !trimmed.contains("\r") else { return false }
        return trimmed.split(separator: "/", omittingEmptySubsequences: false)
            .allSatisfy { !$0.isEmpty && $0 != "." && $0 != ".." }
    }

    // A replacement can retire files in another revision of the same managed repo.
    private func coordinationKey(_ model: ModelSpec) -> String {
        model.cacheDirectory ?? parentDir(location(of: model))
    }

    // A detector or language variant can be installed independently of its siblings.
    private func obsolete(_ file: String, in manifest: Manifest, replacedBy model: ModelSpec, sameRevision same: Bool) -> Bool {
        let installed = same ? manifest.requested : model.files
        if same && model.files.contains(file) { return false }
        if model.repo.hasSuffix("/clear") {
            for stem in ["clear-natural", "clear-studio"] where file.contains(stem) {
                if !installed.contains("ant/\(stem).antk") { return false }
            }
        }
        if model.repo.hasSuffix("/gist") {
            let english = file.hasPrefix("en/") || file.hasPrefix("en_") || file == "ant/gist-en.antk"
            if !installed.contains(english ? "ant/gist-en.antk" : "ant/gist.antk") { return false }
        }
        if model.repo.hasSuffix("/face"), file.hasPrefix("face.") || file == "ant/face.antk" {
            if !installed.contains("ant/face.antk") { return false }
        }
        if !same {
            // Editions and draft heads share a repo and tokenizer but upgrade independently.
            if file.hasSuffix(".antk") && file != "en/ant/gist.antk" {
                return installed.contains(file)
            }
            if file == "tokenizer.json" || file.hasSuffix("/tokenizer.json") {
                return !manifest.requested.contains { $0.hasSuffix(".antk") && !installed.contains($0) }
            }
            return true
        }
        let name = file.hasSuffix("/") ? String(file.dropLast()) : file
        if [".mlmodelc", ".mlmodelc.zip", ".tflite", ".onnx", ".aimodel"].contains(where: name.hasSuffix) { return true }
        if model.repo.hasSuffix("/gist") && file.hasPrefix("en/") { return true }
        if model.repo.hasSuffix("/voz") && file.hasPrefix("meta.") && file != "meta.web.json" && file != "meta.json" { return true }
        return file.contains("/") && installed.contains(String(file.split(separator: "/").last ?? ""))
    }

    private func cleanCache(after model: ModelSpec) {
        guard model.cacheDirectory == nil, model.repo.hasPrefix("desert-ant-labs/"),
              model.repo.split(separator: "/").count == 2, !model.repo.contains("\\"),
              let current = SemanticVersion(tag: model.revision),
              model.files.contains(where: { $0.hasPrefix("ant/") && $0.hasSuffix(".antk") }),
              let disk = fs as? CacheDisk else { return }
        let base = parentDir(location(of: model))
        guard disk.isDirectory(parentDir(base)), disk.isDirectory(base) else { return }
        for tag in fs.listDirectory(base) {
            guard let version = SemanticVersion(tag: tag), version < current || tag == model.revision else { continue }
            let root = join(base, tag)
            let meta = join(root, Self.metadataDirectory)
            let path = join(meta, "manifest")
            guard disk.isDirectory(root), disk.isDirectory(meta),
                  let data = try? fs.read(path), var manifest = Manifest.parse(data) else { continue }

            let retired = manifest.requested.filter {
                obsolete($0, in: manifest, replacedBy: model, sameRevision: tag == model.revision)
            }
            guard !retired.isEmpty else { continue }
            let keep = manifest.requested.filter { !retired.contains($0) }
            func remove(_ entry: Manifest.Entry) -> Bool {
                Self.belongs(entry.path, to: retired) && !Self.belongs(entry.path, to: keep)
            }
            let removed = manifest.entries.filter(remove)
            var complete = true
            for entry in removed {
                let file = entry.path
                guard isSafeRelativePath(file), !file.contains("\\"), !file.contains(":"), !file.hasSuffix("/") else { continue }
                let folders = ancestors(of: file, under: root)
                guard folders.allSatisfy(disk.isDirectory) else { continue }
                disk.unlinkFile(join(root, file))
                if fs.exists(join(root, file)) { complete = false }
                for folder in folders.reversed() { disk.removeEmptyDirectory(folder) }
                // Temporary downloads leave a parallel directory tree under .dal-meta.
                let staging = ancestors(of: file, under: meta)
                if staging.allSatisfy(disk.isDirectory) {
                    for folder in staging.reversed() { disk.removeEmptyDirectory(folder) }
                }
            }
            guard complete else { continue }
            if keep.isEmpty {
                fs.remove(path)
                fs.remove(join(meta, "stamps"))
                fs.remove(join(root, ".antcompiled"))
                disk.removeEmptyDirectory(meta)
                disk.removeEmptyDirectory(root)
            } else {
                manifest.requested = keep
                manifest.entries.removeAll(where: remove)
                try? fs.write(path, manifest.serialized())
                let stampsPath = join(meta, "stamps")
                var stamps = Stamps.parse(try? fs.read(stampsPath))
                for entry in removed { stamps.entries.removeValue(forKey: entry.path) }
                try? fs.write(stampsPath, stamps.serialized())
            }
        }
    }

    private func ancestors(of file: String, under root: String) -> [String] {
        var parent = root
        return file.split(separator: "/").dropLast().map {
            parent = join(parent, String($0))
            return parent
        }
    }

    // MARK: path helpers (POSIX-style, all target platforms use "/")

    private func join(_ parts: String...) -> String {
        var out = ""
        for p in parts where !p.isEmpty {
            if out.isEmpty { out = p } else { out += out.hasSuffix("/") ? p : "/" + p }
        }
        return out
    }
    private func parentDir(_ path: String) -> String {
        guard let slash = path.lastIndex(of: "/") else { return "." }
        return String(path[..<slash])
    }
}
