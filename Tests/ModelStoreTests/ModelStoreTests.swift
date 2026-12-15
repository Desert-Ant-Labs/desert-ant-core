// ModelStore's default transport/filesystem are Foundation/POSIX-backed, which
// are unavailable on WASI (the app there supplies its own), so the suite is
// Apple/Linux only.
#if !os(WASI)
import Testing
import Foundation
import PlatformSupport
@testable import ModelStore

/// In-memory transport. `tree` lists the mock's files (reporting each file's
/// SHA-256 as an LFS hash unless `lfs: false`); `download` serves the bytes for
/// the requested path. `sizeOverride`/`shaOverride` simulate a corrupt tree.
final class MockTransport: ModelTransport, @unchecked Sendable {
    let files: [String: [UInt8]]   // repo-relative path -> bytes
    let lfs: Bool
    let sizeOverride: Int64?
    let shaOverride: String?
    private let lock = NSLock()
    private(set) var treeCount = 0
    private(set) var downloadCount = 0

    init(_ files: [String: [UInt8]], lfs: Bool = true, sizeOverride: Int64? = nil, shaOverride: String? = nil) {
        self.files = files; self.lfs = lfs; self.sizeOverride = sizeOverride; self.shaOverride = shaOverride
    }

    func tree(_ url: String) async throws -> [RemoteEntry] {
        lock.withLock { treeCount += 1 }
        return files.map { path, bytes in
            RemoteEntry(path: path, size: sizeOverride ?? Int64(bytes.count),
                        sha256: lfs ? (shaOverride ?? SHA256.hexDigest(bytes)) : nil)
        }
    }

    func download(_ url: String, to destinationPath: String, onBytes: @escaping @Sendable (Int64) -> Void) async throws {
        lock.withLock { downloadCount += 1 }
        guard let r = url.range(of: "/resolve/") else { throw ModelStoreError.io("bad url") }
        let rest = url[r.upperBound...]  // "<rev>/<path>"
        guard let slash = rest.firstIndex(of: "/") else { throw ModelStoreError.io("bad url") }
        let path = String(rest[rest.index(after: slash)...])
        guard let bytes = files[path] else { throw ModelStoreError.io("404 \(path)") }
        try FoundationFileSystem().write(destinationPath, bytes)
        onBytes(Int64(bytes.count))
    }
}

/// Throws on any call: proves the offline path never touches the network.
struct OfflineTransport: ModelTransport {
    func tree(_ url: String) async throws -> [RemoteEntry] { throw ModelStoreError.io("offline") }
    func download(_ url: String, to path: String, onBytes: @escaping @Sendable (Int64) -> Void) async throws { throw ModelStoreError.io("offline") }
}

/// Trees fine, but every download throws mid-transfer (a dropped connection).
final class DroppingTransport: ModelTransport, @unchecked Sendable {
    let files: [String: [UInt8]]
    init(_ files: [String: [UInt8]]) { self.files = files }
    func tree(_ url: String) async throws -> [RemoteEntry] {
        files.map { RemoteEntry(path: $0.key, size: Int64($0.value.count), sha256: SHA256.hexDigest($0.value)) }
    }
    func download(_ url: String, to destinationPath: String, onBytes: @escaping @Sendable (Int64) -> Void) async throws {
        // Write a half file, then fail (as a real interrupted transfer would).
        try FoundationFileSystem().write(destinationPath, [0, 1, 2])
        throw ModelStoreError.io("connection dropped")
    }
}

/// Counts the end-of-model signal the store owes a stateful transport.
final class SessionTransport: ModelTransport, @unchecked Sendable {
    let inner: ModelTransport
    private let lock = NSLock()
    private var finishes = 0
    var finishCount: Int { lock.withLock { finishes } }

    init(_ inner: ModelTransport) { self.inner = inner }
    func tree(_ url: String) async throws -> [RemoteEntry] { try await inner.tree(url) }
    func download(_ url: String, to path: String, onBytes: @escaping @Sendable (Int64) -> Void) async throws {
        try await inner.download(url, to: path, onBytes: onBytes)
    }
    func finishDownloads() async { lock.withLock { finishes += 1 } }
}

/// Lists only within a budget, and remembers the deadline it was given; the unbounded listing throws.
final class BudgetedTreeTransport: ModelTransport, @unchecked Sendable {
    let inner: MockTransport
    private let lock = NSLock()
    private var given: Double?
    var listedWithin: Double? { lock.withLock { given } }

    init(_ inner: MockTransport) { self.inner = inner }
    func tree(_ url: String) async throws -> [RemoteEntry] { throw ModelStoreError.io("listed with no budget") }
    func tree(_ url: String, within budget: DownloadBudget) async throws -> [RemoteEntry] {
        lock.withLock { given = budget.fetchSeconds }
        return try await inner.tree(url)
    }
    func download(_ url: String, to path: String, onBytes: @escaping @Sendable (Int64) -> Void) async throws {
        try await inner.download(url, to: path, onBytes: onBytes)
    }
}

/// Records every whole-file read, so a test can prove a weight file was hashed without one.
final class ReadRecordingFileSystem: FileSystem, @unchecked Sendable {
    private let inner = FoundationFileSystem()
    private let lock = NSLock()
    private var paths: [String] = []
    var reads: [String] { lock.withLock { paths } }

    func read(_ path: String) throws -> [UInt8] {
        lock.withLock { paths.append(path) }
        return try inner.read(path)
    }
    func digest(_ path: String) throws -> (size: Int64, sha256: String) { try inner.digest(path) }
    func exists(_ path: String) -> Bool { inner.exists(path) }
    func size(_ path: String) -> Int64? { inner.size(path) }
    func write(_ path: String, _ bytes: [UInt8]) throws { try inner.write(path, bytes) }
    func makeDirectory(_ path: String) throws { try inner.makeDirectory(path) }
    func move(_ from: String, to: String) throws { try inner.move(from, to: to) }
    func remove(_ path: String) { inner.remove(path) }
    func defaultCacheRoot() -> String { inner.defaultCacheRoot() }
    func listDirectory(_ path: String) -> [String] { inner.listDirectory(path) }
}

final class LockedDouble: @unchecked Sendable {
    private let lock = NSLock(); private var value = 0.0
    func set(_ v: Double) { lock.withLock { value = v } }
    func get() -> Double { lock.withLock { value } }
}

/// A disk that forgets, over storage that is only reachable asynchronously: the browser's arrangement. `forget()`
/// is a page reload.
final class StoredElsewhereFileSystem: FileSystem, @unchecked Sendable {
    private let disk = FoundationFileSystem()
    private let root: String
    private var storage: [String: [UInt8]] = [:]

    init(root: String) { self.root = root }
    func forget() { try? FileManager.default.removeItem(atPath: root) }

    func exists(_ path: String) -> Bool { disk.exists(path) }
    func size(_ path: String) -> Int64? { disk.size(path) }
    func read(_ path: String) throws -> [UInt8] { try disk.read(path) }
    func write(_ path: String, _ bytes: [UInt8]) throws { try disk.write(path, bytes) }
    func makeDirectory(_ path: String) throws { try disk.makeDirectory(path) }
    func move(_ from: String, to: String) throws { try disk.move(from, to: to) }
    func remove(_ path: String) { disk.remove(path) }
    func defaultCacheRoot() -> String { root }

    func restore(_ directory: String, files: [String]) async {
        for (path, bytes) in storage where path.hasPrefix(directory + "/") {
            let name = String(path.dropFirst(directory.count + 1))
            guard name.hasPrefix(ModelStore.metadataDirectory) || ModelStore.belongs(name, to: files) else { continue }
            try? disk.makeDirectory((path as NSString).deletingLastPathComponent)
            try? disk.write(path, bytes)
        }
    }

    func persist(_ directory: String) async {
        for name in FileManager.default.enumerator(atPath: directory)?.allObjects as? [String] ?? [] {
            if let bytes = try? disk.read(directory + "/" + name) { storage[directory + "/" + name] = bytes }
        }
    }
}

final class ModelStoreTests {
    private let tmp: String
    private let endpoint = "https://hub.test"

    init() { tmp = NSTemporaryDirectory() + "dal-modelstore-\(UUID().uuidString)" }
    deinit { try? FileManager.default.removeItem(atPath: tmp) }

    private func model(_ files: [String], fs: FileSystem? = nil) -> ModelSpec {
        ModelSpec(repo: "desert-ant-labs/redact", revision: "v0.2.1", files: files,
              cacheDirectory: fs == nil ? tmp : nil)
    }
    private func store(_ t: ModelTransport, _ fs: FileSystem = FoundationFileSystem()) -> ModelStore {
        ModelStore(transport: t, fileSystem: fs, endpoint: endpoint)
    }

    @Test func upgradeRetiresOnlyReplacedManagedFiles() async throws {
        var disks: [FileSystem] = [FoundationFileSystem(cacheRoot: tmp + "/foundation")]
        #if canImport(Darwin) || canImport(Glibc)
        disks.append(POSIXFileSystem(cacheRoot: tmp + "/posix"))
        #endif
        for disk in disks {
            let repo = "desert-ant-labs/clear"
            let old = ["clear-studio.mlmodelc/weights/weight.bin", "clear-studio.tflite"]
            let weights = "ant/clear-studio.antk"
            let files = Dictionary(uniqueKeysWithValues: (old + ["clear-natural.tflite", weights]).map { ($0, [UInt8(1)]) })
            let s = store(MockTransport(files), disk)
            func legacy(_ tag: String, directory: String? = nil) -> ModelSpec {
                ModelSpec(repo: repo, revision: tag, files: ["clear-studio.mlmodelc/", old[1]], cacheDirectory: directory)
            }
            let previous = legacy("v0.9.0")
            let current = legacy("v0.10.0")
            let other = ModelSpec(repo: repo, revision: current.revision, files: ["clear-natural.tflite"])
            let next = ModelSpec(repo: repo, revision: current.revision, files: [weights])
            let custom = disk.defaultCacheRoot() + "/app"
            let preserved = [other, legacy("main"), legacy("v0.11.0"), legacy("v0.8.0", directory: custom)]
            for spec in [previous, current] + preserved { _ = try await s.download(spec) }
            let note = s.location(of: previous) + "/notes"
            try disk.write(note, [8])
            let broken = store(MockTransport(files, shaOverride: "bad"), disk)
            await #expect(throws: ModelStoreError.self) { try await broken.download(next) }
            #expect(s.isDownloaded(previous))
            #expect(s.isDownloaded(current))
            _ = try await s.download(next)
            _ = try await s.download(ModelSpec(repo: repo, revision: next.revision, files: [weights], cacheDirectory: custom))
            for spec in preserved { #expect(s.isDownloaded(spec)) }
            for spec in [previous, current] {
                #expect(!s.isDownloaded(spec))
                let stored = s.storedModel(for: spec)
                for file in old { #expect(!stored.exists(file)) }
            }
            #expect(try disk.read(note) == [8])
            #expect(s.isDownloaded(next))
            #expect(!s.downloadedRevisions(repo: repo).contains(previous.revision))
        }
    }

    @Test func editionsAndDraftHeadsKeepTheirSharedTokenizerUntilAllAreUpgraded() async throws {
        let disk = FoundationFileSystem(cacheRoot: tmp)
        let repo = "desert-ant-labs/gemma4-e2b"
        let weights = ["ant/gemma4-e2b-nl4.antk", "ant/gemma4-e2b-silver.antk", "ant/gemma4-e2b-eagle3.antk"]
        let files = weights + ["ant/tokenizer.json", "tokenizer.json"]
        let s = store(MockTransport(Dictionary(uniqueKeysWithValues: files.map { ($0, [UInt8(1)]) })), disk)
        let old = weights.map { ModelSpec(repo: repo, revision: "v0.1.0", files: [$0, "ant/tokenizer.json"]) }
        for spec in old { _ = try await s.download(spec) }
        for (index, weight) in weights.enumerated() {
            let next = ModelSpec(repo: repo, revision: "v0.2.0", files: [weight, "tokenizer.json"])
            _ = try await s.download(next)
            #expect(s.isDownloaded(next))
            let previous = s.storedModel(for: old[index])
            #expect(!previous.exists(weight))
            for sibling in old.dropFirst(index + 1) { #expect(s.isDownloaded(sibling)) }
        }
        let previousRoot = s.location(of: old[0])
        #expect(!disk.exists(previousRoot))
    }

    @Test func upgradeRemovesTheOldCacheTreeAndSkipsSymlinks() async throws {
        let disk = FoundationFileSystem(cacheRoot: tmp)
        let repo = "desert-ant-labs/gist"
        let old = ModelSpec(repo: repo, revision: "v2.2.0", files: ["en/gist.mlmodelc/"])
        let new = ModelSpec(repo: repo, revision: "v2.3.0", files: ["ant/gist-en.antk"])
        let s = store(MockTransport(["en/gist.mlmodelc/weights/weight.bin": [1], "ant/gist-en.antk": [2]]), disk)
        _ = try await s.download(old)
        let root = s.location(of: old)
        try disk.makeDirectory(root + "/.antcompiled")
        try disk.write(root + "/.antcompiled/model", [1])
        #if !os(Windows)
        let linked = ModelSpec(repo: repo, revision: "v2.1.0", files: old.files)
        _ = try await s.download(linked)
        let folder = s.location(of: linked) + "/en"
        let outside = tmp + "/outside"
        try FileManager.default.moveItem(atPath: folder, toPath: outside)
        try FileManager.default.createSymbolicLink(atPath: folder, withDestinationPath: outside)
        #endif
        _ = try await s.download(new)
        #expect(!disk.exists(root))
        #if !os(Windows)
        #expect(try disk.read(outside + "/gist.mlmodelc/weights/weight.bin") == [1])
        #endif
    }

    @Test func movedSidecarsAreRetiredOnACompleteInstall() async throws {
        let disk = FoundationFileSystem(cacheRoot: tmp)
        let old = model(["ant/config.json", "old/model.onnx"], fs: disk)
        let next = model(["config.json", "ant/model.antk"], fs: disk)
        let s = store(MockTransport(["ant/config.json": [1], "old/model.onnx": [2], "config.json": [1], "ant/model.antk": [3]]), disk)
        _ = try await s.download(old)
        _ = try await s.download(next)
        #expect(s.isDownloaded(next))
        let previous = s.storedModel(for: old)
        for file in old.files { #expect(!previous.exists(file)) }
    }

    @Test func downloadVerifyAndOfflineReuse() async throws {
        let payload = ["redact.tflite": [UInt8](repeating: 0x41, count: 5000),
                       "redact.mlmodelc/weights/weight.bin": [UInt8](repeating: 0x7, count: 800),
                       "labels.json": Array("{}".utf8)]
        let s = store(MockTransport(payload, lfs: false))  // labels/small files: no LFS hash
        let m = model(["redact.tflite", "redact.mlmodelc/weights/weight.bin", "labels.json"])

        #expect(!s.isDownloaded(m))
        let last = LockedDouble()
        let downloaded = try await s.download(m) { p in last.set(p.fraction) }
        #expect(abs(last.get() - 1.0) <= 0.0001)
        #expect(try downloaded.read("labels.json") == payload["labels.json"])
        #expect(try downloaded.readString("labels.json") == "{}")
        #expect(FileManager.default.fileExists(atPath: s.location(of: m) + "/redact.mlmodelc/weights/weight.bin"))
        #expect(s.isDownloaded(m))

        // Offline: manifest present + valid, so a throwing transport is untouched.
        let offline = store(OfflineTransport())
        #expect(offline.isDownloaded(m))
        try await offline.download(m)
    }

    /// The file listing runs within the model's download budget, the one its files then share.
    @Test func theListingRunsWithinTheModelsBudget() async throws {
        let t = BudgetedTreeTransport(MockTransport(["redact.tflite": [UInt8](repeating: 0x41, count: 100)]))
        let m = model(["redact.tflite"])
        try await store(t).download(m)
        #expect(t.listedWithin == DownloadLimits.fetchSeconds)
        #expect(store(t).isDownloaded(m))
    }

    @Test func folderExpansion() async throws {
        // Pass a folder ("redact.mlmodelc/"); the tree expands it to its files.
        let payload = ["redact.mlmodelc/model.mil": [UInt8](repeating: 1, count: 500),
                       "redact.mlmodelc/coremldata.bin": [UInt8](repeating: 2, count: 60),
                       "redact.mlmodelc/weights/weight.bin": [UInt8](repeating: 3, count: 9000),
                       "redact_tokenizer.bin": [UInt8](repeating: 4, count: 300),
                       "README.md": Array("ignore me".utf8)]  // in repo but not requested
        let t = MockTransport(payload)
        let s = store(t)
        let m = model(["redact.mlmodelc/", "redact_tokenizer.bin"])

        try await s.download(m)
        #expect(t.downloadCount == 4)  // 3 mlmodelc files + tokenizer, NOT README
        #expect(s.isDownloaded(m))
        for f in ["redact.mlmodelc/model.mil", "redact.mlmodelc/coremldata.bin",
                  "redact.mlmodelc/weights/weight.bin", "redact_tokenizer.bin"] {
            #expect(FileManager.default.fileExists(atPath: s.location(of: m) + "/" + f), "\(f)")
        }
        #expect(!FileManager.default.fileExists(atPath: s.location(of: m) + "/README.md"))

        // Offline reuse works for a folder model (manifest recorded the expansion).
        #expect(store(OfflineTransport()).isDownloaded(m))
    }

    @Test func modelDistributionSelectsAndInstallsArtifacts() async throws {
        // The download machinery, with the platform default in the build (arm64 Windows has no LiteRT).
        try await ModelRuntime.$outOfBuild.withValue([]) {
            let payload = ["model.tflite": [UInt8](repeating: 3, count: 8),
                           "tokenizer.bin": [UInt8](repeating: 4, count: 5)]
            let distribution = ModelDistribution(
                repo: "desert-ant-labs/example",
                revision: "v1",
                files: [.current: ["model.tflite", "tokenizer.bin"]]
            )
            let fs = FoundationFileSystem()
            let customStore = store(MockTransport(payload), fs)
            let spec = ModelSpec(
                repo: distribution.repo,
                revision: distribution.revision,
                files: try #require(distribution.currentFiles),
                cacheDirectory: tmp
            )
            let files = try await customStore.download(spec)
            #expect(files.path("model.tflite").hasSuffix("/model.tflite"))
            #expect(try files.read("tokenizer.bin") == payload["tokenizer.bin"])

            let local = tmp + "/local"
            try fs.makeDirectory(local)
            try fs.write(local + "/model.tflite", payload["model.tflite"]!)
            try fs.write(local + "/tokenizer.bin", payload["tokenizer.bin"]!)
            let localFiles = try distribution.load(from: local)
            #expect(localFiles.path("model.tflite") == local + "/model.tflite")

            fs.remove(local + "/tokenizer.bin")
            do { _ = try distribution.load(from: local); Issue.record("expected missing local file") }
            catch let error as ModelStoreError {
                guard case .localFileMissing = error else { Issue.record("\(error)"); return }
            }
        }
    }

    @Test func resolveAdoptsUserFilesButNotInterruptedDownloads() async throws {
        // The download machinery, with the platform default in the build (arm64 Windows has no LiteRT).
        try await ModelRuntime.$outOfBuild.withValue([]) {
            let payload = ["model.tflite": [UInt8](repeating: 3, count: 8),
                           "tokenizer.bin": [UInt8](repeating: 4, count: 5)]
            let distribution = ModelDistribution(
                repo: "desert-ant-labs/example", revision: "v1",
                files: [.current: ["model.tflite", "tokenizer.bin"]]
            )
            let fs = FoundationFileSystem()
            let dir = tmp + "/model"
            try fs.makeDirectory(dir)
            for (name, bytes) in payload { try fs.write(dir + "/" + name, bytes) }

            // Files you placed (no `.dal-meta`) are adopted offline.
            #expect(distribution.isAvailable(cacheDirectory: dir))
            let files = try await distribution.resolve(cacheDirectory: dir)
            #expect(try files.read("model.tflite") == payload["model.tflite"])

            // An interrupted download (a `.dal-meta` marker, no verified manifest)
            // is not adopted as available.
            try fs.makeDirectory(dir + "/" + ModelStore.metadataDirectory)
            #expect(!distribution.isAvailable(cacheDirectory: dir))
        }
    }

    @Test func failedDownloadIsNotCached() async throws {
        let s = store(DroppingTransport(["redact.tflite": [UInt8](repeating: 9, count: 4096)]))
        let m = model(["redact.tflite"])
        do { try await s.download(m); Issue.record("expected the dropped download to throw") }
        catch let error as ModelStoreError { if case .io = error {} else { Issue.record("\(error)") } }

        // Never treated as downloaded, and no half-written temp or file remains.
        #expect(!s.isDownloaded(m))
        #expect(!FileManager.default.fileExists(atPath: s.location(of: m) + "/redact.tflite"))
        #expect(!FileManager.default.fileExists(atPath: s.location(of: m) + "/.dal-meta/redact.tflite.part"))
    }

    @Test func manifestIsSpecificToRequestedFiles() async throws {
        let payload = ["a.bin": [UInt8](repeating: 1, count: 4),
                       "b.bin": [UInt8](repeating: 2, count: 4)]
        let s = store(MockTransport(payload))
        let a = model(["a.bin"])
        let b = model(["b.bin"])

        try await s.download(a)
        #expect(s.isDownloaded(a))
        #expect(!s.isDownloaded(b))
    }

    /// Files you placed stay usable offline once another spec downloads into the same folder, when recorded first.
    @Test func placedFilesRecordedBesideADownload() async throws {
        let fs = FoundationFileSystem()
        try fs.makeDirectory(tmp + "/eye.mlmodelc/weights")
        try fs.write(tmp + "/eye.mlmodelc/weights/weight.bin", [UInt8](repeating: 5, count: 30))
        try fs.write(tmp + "/eye.mlmodelc/model.mil", [UInt8](repeating: 6, count: 10))
        try fs.write(tmp + "/eye_meta.json", Array("{}".utf8))
        let placed = model(["eye.mlmodelc/", "eye_meta.json"])
        let detector = model(["face_detect.tflite"])
        let s = store(MockTransport(["face_detect.tflite": [UInt8](repeating: 7, count: 20)]))

        try await s.record(placed)
        try await s.download(detector)
        let offline = store(OfflineTransport())
        #expect(offline.isDownloaded(placed) && offline.isDownloaded(detector))

        try fs.write(tmp + "/eye_meta.json", Array("changed".utf8))
        #expect(!offline.isDownloaded(placed), "a recorded file that changed is no longer intact")
    }

    /// A backend whose storage is asynchronous downloads a model once: the next process finds it there, with no
    /// network, and fetches again only what storage lost.
    @Test func storageReachedAsynchronouslyIsReused() async throws {
        let fs = StoredElsewhereFileSystem(root: tmp)
        let payload = ["redact.tflite": [UInt8](repeating: 0x41, count: 5000), "labels.json": Array("{}".utf8)]
        let m = model(["redact.tflite", "labels.json"], fs: fs)
        try await store(MockTransport(payload), fs).download(m)

        fs.forget()
        let files = try await store(OfflineTransport(), fs).download(m)
        #expect(try files.read("redact.tflite") == payload["redact.tflite"])

        fs.forget()
        let again = MockTransport(payload)
        try await store(again, fs).download(model(["redact.tflite"], fs: fs))
        #expect(again.downloadCount == 0, "a spec the manifest already covers downloads nothing")
        #expect(!fs.exists(store(again, fs).location(of: m) + "/labels.json"), "only the requested files leave storage")

        try await store(again, fs).download(m)
        #expect(again.downloadCount == 0, "the manifest still covers the files left in storage")
    }

    @Test func manifestsFromTwoWritersKeepEachOthersEntries() {
        let shared = Manifest.Entry(path: "labels.json", size: 2, sha256: "a")
        let mine = Manifest(requested: ["labels.json", "small.tflite"],
                            entries: [shared, .init(path: "small.tflite", size: 5, sha256: "b")])
        let theirs = Manifest(requested: ["labels.json", "large.tflite"],
                              entries: [shared, .init(path: "large.tflite", size: 9, sha256: "c")])
        let merged = mine.adding(theirs)
        #expect(merged.requested == ["labels.json", "small.tflite", "large.tflite"])
        #expect(merged.entries.map(\.path) == ["labels.json", "small.tflite", "large.tflite"])
        #expect(Manifest.parse(merged.serialized()) == merged)
    }

    /// Records and downloads at one location never lose each other's manifest entries, however they overlap.
    @Test func concurrentRecordsAndDownloadsKeepEveryEntry() async throws {
        let fs = FoundationFileSystem()
        try fs.makeDirectory(tmp)
        for k in 0..<8 { try fs.write(tmp + "/placed\(k).bin", [UInt8](repeating: UInt8(k), count: 10 + k)) }
        let placed = (0..<8).map { model(["placed\($0).bin"]) }
        var remote: [String: [UInt8]] = [:]
        for k in 0..<8 { remote["remote\(k).bin"] = [UInt8](repeating: UInt8(100 + k), count: 20 + k) }
        let s = store(MockTransport(remote))
        let downloaded = (0..<8).map { model(["remote\($0).bin"]) }
        try await withThrowingTaskGroup(of: Void.self) { group in
            for k in 0..<8 {
                group.addTask { try await s.record(placed[k]) }
                group.addTask { _ = try await s.download(downloaded[k]) }
            }
            try await group.waitForAll()
        }
        let offline = store(OfflineTransport())
        for k in 0..<8 {
            #expect(offline.isDownloaded(placed[k]) && offline.isDownloaded(downloaded[k]), "file \(k)")
        }
    }

    @Test func specsThatShareALocationEachStayDownloaded() async throws {
        let payload = ["detect.mlmodelc/model.mil": [UInt8](repeating: 1, count: 40),
                       "embed.mlmodelc/model.mil": [UInt8](repeating: 2, count: 60)]
        let t = MockTransport(payload)
        let s = store(t)
        let detector = model(["detect.mlmodelc/"])
        let both = model(["detect.mlmodelc/", "embed.mlmodelc/"])

        try await s.download(detector)
        #expect(s.isDownloaded(detector) && !s.isDownloaded(both))
        try await s.download(both)
        #expect(t.downloadCount == 2, "the detector is not fetched twice")
        let offline = store(OfflineTransport())
        #expect(offline.isDownloaded(detector) && offline.isDownloaded(both))
        try await offline.download(detector)

        // Asked for together, each gets its own files.
        try FileManager.default.removeItem(atPath: tmp)
        let u = MockTransport(payload)
        let racing = store(u)
        async let one = racing.download(detector)
        async let two = racing.download(both)
        _ = try await (one, two)
        #expect(racing.isDownloaded(detector) && racing.isDownloaded(both))
        #expect(u.downloadCount == 2)
    }

    @Test func unsafePathsAndTreeEntriesAreRejected() async throws {
        let s = store(MockTransport(["../escape": [1]]))
        do { try await s.download(model(["../escape"])); Issue.record("expected invalid spec") }
        catch let error as ModelStoreError {
            guard case .invalidSpec = error else { Issue.record("\(error)"); return }
        }

        let unsafeTree = store(MockTransport(["weights/../escape": [1]]))
        let folder = model(["weights/"])
        do { try await unsafeTree.download(folder); Issue.record("expected invalid response") }
        catch let error as ModelStoreError {
            guard case .invalidResponse = error else { Issue.record("\(error)"); return }
        }
    }

    @Test func missingFileOrFolderThrows() async throws {
        let t = MockTransport(["redact.tflite": [UInt8](repeating: 1, count: 10)])
        let s = store(t)
        do { try await s.download(model(["nope.bin"])); Issue.record("expected notInRepo") }
        catch let e as ModelStoreError { if case .notInRepo = e {} else { Issue.record("\(e)") } }
        do { try await s.download(model(["missing.mlmodelc/"])); Issue.record("expected notInRepo") }
        catch let e as ModelStoreError { if case .notInRepo = e {} else { Issue.record("\(e)") } }
    }

    @Test func corruptionIsDetectedAndReDownloaded() async throws {
        let good = [UInt8](repeating: 0x9, count: 4096)
        let t = MockTransport(["redact.tflite": good])
        let s = store(t)
        let m = model(["redact.tflite"])
        try await s.download(m)
        #expect(s.isDownloaded(m))

        try FoundationFileSystem().write(s.location(of: m) + "/redact.tflite", [UInt8](repeating: 0xFF, count: 4096))
        #expect(!s.isDownloaded(m))   // the rewrite changed the file's stamp, so it is hashed again
        try await s.download(m)
        #expect(t.downloadCount == 2)  // re-fetched
        #expect(s.isDownloaded(m))
    }

    @Test func downloadAndResumeHashWithoutReadingTheFileWhole() async throws {
        let t = MockTransport(["redact.tflite": [UInt8](repeating: 0x5, count: 4096)])
        let fs = ReadRecordingFileSystem()
        let s = store(t, fs)
        let m = model(["redact.tflite"])
        try await s.download(m)

        // Without its manifest the download is unfinished: the next one takes the resume path.
        let manifest = s.location(of: m) + "/" + ModelStore.metadataDirectory + "/manifest"
        try FileManager.default.removeItem(atPath: manifest)
        try await s.download(m)

        #expect(t.downloadCount == 1)
        #expect(s.isDownloaded(m))
        // Only the store's own bookkeeping (its manifest and stamps) is read whole, never a model file.
        let meta = s.location(of: m) + "/" + ModelStore.metadataDirectory + "/"
        #expect(fs.reads.allSatisfy { $0.hasPrefix(meta) }, "read whole: \(fs.reads)")
    }

    @Test func sizeMismatchIsRejected() async throws {
        let t = MockTransport(["redact.tflite": [UInt8](repeating: 0x3, count: 2048)], sizeOverride: 9999)
        let s = store(t)
        let m = model(["redact.tflite"])
        do { try await s.download(m); Issue.record("expected integrity failure") }
        catch let e as ModelStoreError { if case .integrityCheckFailed = e {} else { Issue.record("\(e)") } }
        #expect(!s.isDownloaded(m))
        #expect(!FileManager.default.fileExists(atPath: s.location(of: m) + "/redact.tflite"))
    }

    @Test func hashMismatchIsRejected() async throws {
        let t = MockTransport(["redact.tflite": [UInt8](repeating: 0x3, count: 2048)],
                              shaOverride: String(repeating: "a", count: 64))
        let s = store(t)
        let m = model(["redact.tflite"])
        do { try await s.download(m); Issue.record("expected integrity failure") }
        catch let e as ModelStoreError { if case .integrityCheckFailed = e {} else { Issue.record("\(e)") } }
        #expect(!s.isDownloaded(m))
    }

    @Test func transportSessionEndsOnSuccessAndOnFailure() async throws {
        let payload = ["redact.tflite": [UInt8](repeating: 0x41, count: 512)]
        let ok = SessionTransport(MockTransport(payload))
        try await store(ok).download(model(["redact.tflite"]))
        #expect(ok.finishCount == 1)

        // A different file, or the manifest just written would make this a
        // cached no-op that never reaches the transport at all.
        let dropped = SessionTransport(DroppingTransport(["labels.json": Array("{}".utf8)]))
        _ = try? await store(dropped).download(model(["labels.json"]))
        #expect(dropped.finishCount == 1)
    }

    @Test func xetPointerFromHubHeaders() {
        let resolve = "https://huggingface.co/desert-ant-labs/redact/resolve/v0.4.0/redact.tflite"
        let hash = String(repeating: "a1", count: 32)
        let link = "<https://huggingface.co/api/models/desert-ant-labs/redact/xet-read-token/abc>;"
            + " rel=\"xet-auth\", <https://cas-server.xethub.hf.co/v1/reconstructions/\(hash)>;"
            + " rel=\"xet-reconstruction-info\""

        let pointer = XetPointer.from(xetHash: hash, link: link, resolveURL: resolve)
        #expect(pointer?.fileID == hash)
        #expect(pointer?.refreshURL == "https://huggingface.co/api/models/desert-ant-labs/redact/xet-read-token/abc")

        // No Link header: the token endpoint is derived from the resolve URL.
        #expect(XetPointer.from(xetHash: hash, link: nil, resolveURL: resolve)?.refreshURL
            == "https://huggingface.co/api/models/desert-ant-labs/redact/xet-read-token/v0.4.0")

        // Not Xet-backed, or nonsense: no pointer, so the caller downloads the
        // ordinary way rather than failing.
        #expect(XetPointer.from(xetHash: nil, link: link, resolveURL: resolve) == nil)
        #expect(XetPointer.from(xetHash: "short", link: link, resolveURL: resolve) == nil)
        #expect(XetPointer.from(xetHash: String(repeating: "z", count: 64), link: link, resolveURL: resolve) == nil)
        #expect(XetPointer.from(xetHash: hash, link: "<x>; rel=\"other\"", resolveURL: "not a url") == nil)
    }

    @Test func xetLinkParsingIgnoresCommasInsideURLs() {
        // The Hub's signed CDN URLs carry commas in their query strings, so
        // splitting the header on every comma finds the wrong target.
        let link = "<https://cdn.test/x?p=a,b,c>; rel=\"xet-reconstruction-info\","
            + "<https://hub.test/api/models/o/r/xet-read-token/main>;rel=xet-auth"
        #expect(XetPointer.authURL(inLink: link) == "https://hub.test/api/models/o/r/xet-read-token/main")
        #expect(XetPointer.authURL(inLink: "<https://hub.test/a>; rel=\"canonical\"") == nil)
        // Only https targets: a token request must not be downgraded.
        #expect(XetPointer.authURL(inLink: "<http://hub.test/a>; rel=\"xet-auth\"") == nil)
    }

    @Test func xetReadTokenURLFromResolveURL() {
        #expect(XetPointer.readTokenURL(forResolveURL:
            "https://hub.test/owner/repo/resolve/main/dir/file.bin")
            == "https://hub.test/api/models/owner/repo/xet-read-token/main")
        #expect(XetPointer.readTokenURL(forResolveURL: "https://hub.test/owner/repo/blob/main/f") == nil)
        #expect(XetPointer.readTokenURL(forResolveURL: "https://hub.test/resolve/main/f") == nil)
    }

    #if os(Android) || canImport(Glibc) || canImport(Darwin)  // no POSIXFileSystem on Windows/wasm
    @Test func posixFileSystemBackend() async throws {
        // The Android FS backend is raw POSIX, identical on Linux.
        let payload = ["redact.tflite": [UInt8](repeating: 0x2b, count: 6000),
                       "redact.mlmodelc/weights/weight.bin": [UInt8](repeating: 0x11, count: 1234)]
        let posix = POSIXFileSystem(cacheRoot: tmp)
        let s = store(MockTransport(payload), posix)
        let m = ModelSpec(repo: "desert-ant-labs/redact", revision: "v0.2.1", files: Array(payload.keys))

        try await s.download(m)
        #expect(s.isDownloaded(m))
        #expect(posix.exists(s.location(of: m) + "/redact.mlmodelc/weights/weight.bin"))

        try posix.write(s.location(of: m) + "/redact.tflite", [UInt8](repeating: 0, count: 6000))
        #expect(!s.isDownloaded(m))
    }
    #endif
}
#endif
