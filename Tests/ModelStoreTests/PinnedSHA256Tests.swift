#if !os(WASI)
import Foundation
import PlatformSupport
import Testing
@testable import ModelStore

/// A file a catalog entry pins by SHA-256 opens only with those bytes: the store refuses other bytes after a download,
/// and the distribution refuses them before opening, cached or placed in a directory.
struct PinnedSHA256Tests {
    let good = [UInt8](repeating: 0x41, count: 4096)
    let other = [UInt8](repeating: 0x42, count: 4096)
    let endpoint = "https://hub.test"

    func temporary() -> String { NSTemporaryDirectory() + "dal-pin-\(UUID().uuidString)" }

    func spec(_ dir: String, pin: [UInt8]) -> ModelSpec {
        ModelSpec(repo: "desert-ant-labs/pin", revision: "v1.0.0", files: ["ant/m.antk", "config.json"], cacheDirectory: dir,
                  sha256: ["ant/m.antk": SHA256.hexDigest(pin)])
    }

    static func refused(_ error: any Error, _ path: String) -> Bool {
        guard case ModelStoreError.pinMismatch(let reason) = error else { return false }
        return reason.hasPrefix("\(path) has sha256 ") && reason.contains("not the pinned")
    }

    @Test(arguments: [true, false]) func aDownloadWithOtherBytesIsRefusedAndNotRecorded(lfs: Bool) async throws {
        let dir = temporary()
        defer { try? FileManager.default.removeItem(atPath: dir) }
        let transport = MockTransport(["ant/m.antk": other, "config.json": Array("{}".utf8)], lfs: lfs)
        let store = ModelStore(transport: transport, fileSystem: FoundationFileSystem(), endpoint: endpoint)
        let model = spec(dir, pin: good)
        await #expect { try await store.download(model) } throws: { Self.refused($0, "ant/m.antk") }
        #expect(!store.isDownloaded(model))
        // The Hub's LFS hash refuses the file before a byte of it is fetched.
        if lfs { #expect(transport.downloadCount == 0) }
    }

    @Test func aDownloadWithThePinnedBytesIsRecorded() async throws {
        let dir = temporary()
        defer { try? FileManager.default.removeItem(atPath: dir) }
        let store = ModelStore(transport: MockTransport(["ant/m.antk": good, "config.json": Array("{}".utf8)]),
                               fileSystem: FoundationFileSystem(), endpoint: endpoint)
        try await store.download(spec(dir, pin: good))
        #expect(store.isDownloaded(spec(dir, pin: good)))
        // A pin that moves after the download makes the cached copy count as not downloaded.
        #expect(!store.isDownloaded(spec(dir, pin: other)))
    }

    @Test func aCachedFileIsHashedOnceUntilItChanges() async throws {
        let dir = temporary()
        defer { try? FileManager.default.removeItem(atPath: dir) }
        let fs = CountingFileSystem()
        let store = ModelStore(transport: MockTransport(["ant/m.antk": good, "config.json": Array("{}".utf8)]),
                               fileSystem: fs, endpoint: endpoint)
        let model = spec(dir, pin: good)
        try await store.download(model)
        // The download hashed each file as it arrived, so later checks only read its stamp.
        let afterDownload = fs.digests
        #expect(store.isDownloaded(model))
        #expect(store.isDownloaded(model))
        #expect(fs.digests == afterDownload)

        // Stamps that are lost cost one hash, then are back.
        try FileManager.default.removeItem(atPath: dir + "/.dal-meta/stamps")
        #expect(store.isDownloaded(model))
        #expect(fs.digests == afterDownload + 2)
        #expect(store.isDownloaded(model))
        #expect(fs.digests == afterDownload + 2)

        // Other bytes of the same size change the stamp, so the file is hashed again and no longer counts.
        try Data(other).write(to: URL(fileURLWithPath: dir + "/ant/m.antk"))
        #expect(!store.isDownloaded(model))
    }

    /// The files are the Ant Kernels' on this device, so the list holds on arm64 Windows too, which has no
    /// platform-default runtime.
    func distribution(pin: [UInt8], hex: String? = nil) -> ModelDistribution {
        let files = ["ant/m.antk", "config.json"]
        return ModelDistribution(repo: "desert-ant-labs/pin", revision: "v1.0.0", files: [.current: files],
                                 runtimeFiles: [.antKernels: files], antKernelsTargets: .current,
                                 sha256: ["ant/m.antk": hex ?? SHA256.hexDigest(pin)])
    }

    func placed(_ bytes: [UInt8]) throws -> String {
        let dir = temporary()
        try FileManager.default.createDirectory(atPath: dir + "/ant", withIntermediateDirectories: true)
        try Data(bytes).write(to: URL(fileURLWithPath: dir + "/ant/m.antk"))
        try Data("{}".utf8).write(to: URL(fileURLWithPath: dir + "/config.json"))
        return dir
    }

    @Test func aPlacedFileWithOtherBytesIsRefusedBeforeItOpens() async throws {
        let dir = try placed(other)
        defer { try? FileManager.default.removeItem(atPath: dir) }
        await #expect { _ = try await distribution(pin: good).resolve(cacheDirectory: dir) } throws: {
            Self.refused($0, "ant/m.antk")
        }
        #expect(try await distribution(pin: other).resolve(cacheDirectory: dir).exists("ant/m.antk"))
    }

    @Test func aPinUpperOrLowerCaseMatches() async throws {
        let dir = try placed(good)
        defer { try? FileManager.default.removeItem(atPath: dir) }
        let upper = distribution(pin: good, hex: SHA256.hexDigest(good).uppercased())
        #expect(try await upper.resolve(cacheDirectory: dir).exists("ant/m.antk"))
    }
    /// A model with Ant Kernels files and a platform default, pinned on the Ant Kernels' file.
    func withFallback(pin: [UInt8]) -> ModelDistribution {
        ModelDistribution(repo: "desert-ant-labs/pin", revision: "v1.0.0", files: [.current: ["m.tflite", "config.json"]],
                          runtimeFiles: [.antKernels: ["ant/m.antk", "config.json"]], antKernelsTargets: .current,
                          sha256: ["ant/m.antk": SHA256.hexDigest(pin)])
    }

    @Test func aPlacedFileThatFailedItsPinCheckCannotBeSelectedAgain() async throws {
        let d = withFallback(pin: good)
        guard d.hasFallback else { return }
        let dir = try placed(other)
        defer { try? FileManager.default.removeItem(atPath: dir) }
        try Data([1]).write(to: URL(fileURLWithPath: dir + "/m.tflite"))
        let files = try await d.resolve(cacheDirectory: dir)
        #expect(files.exists("ant/m.antk"))
        #expect(d.runtime(of: files) == .platformDefault)
        let matching = withFallback(pin: other)
        let verified = try await matching.resolve(cacheDirectory: dir)
        #expect(matching.runtime(of: verified) == .antKernels)
    }

    /// `.everyRuntime` keeps the pins, and a mismatched file in that download is refused at once, with no second
    /// download of the alternate's list. A file missing from the repo still hands the load to the alternate's list.
    /// `storeRefuses`: the download refuses the bytes itself, as ``ModelStore`` does; otherwise they arrive, as in a
    /// cache that changed since its download, and the distribution refuses them.
    @Test(arguments: [true, false])
    func theEveryRuntimeDownloadChecksPinsAndFallsBackOnlyOnAMissingFile(storeRefuses: Bool) async throws {
        let refusing = withFallback(pin: good)
        guard refusing.hasFallback, let every = refusing.everyRuntime else { return }
        #expect(every.sha256 == refusing.sha256)
        let dir = try placed(other)
        defer { try? FileManager.default.removeItem(atPath: dir) }
        try Data("tflite".utf8).write(to: URL(fileURLWithPath: dir + "/m.tflite"))
        let store = StoredModel(rootPath: dir, fileSystem: FoundationFileSystem())

        var installs: [[String]] = []
        await #expect {
            _ = try await refusing.resolve(cacheDirectory: nil, everyRuntime: every) { model in
                installs.append(model.currentFiles ?? [])
                if storeRefuses {
                    throw ModelStoreError.pinMismatch("ant/m.antk has sha256 \(SHA256.hexDigest(other)), not the pinned")
                }
                return store
            }
        } throws: { Self.refused($0, "ant/m.antk") }
        #expect(installs == [every.currentFiles ?? []])

        let matching = withFallback(pin: other)
        installs = []
        let files = try await matching.resolve(cacheDirectory: nil, everyRuntime: matching.everyRuntime) { model in
            installs.append(model.currentFiles ?? [])
            if installs.count == 1 { throw ModelStoreError.notInRepo("m.tflite") }
            return store
        }
        #expect(files.exists("ant/m.antk"))
        #expect(installs == [matching.everyRuntime?.currentFiles ?? [], matching.currentFiles ?? []])
    }
}
/// The store's filesystem, counting the files it hashes.
final class CountingFileSystem: FileSystem, @unchecked Sendable {
    private let inner = FoundationFileSystem()
    private let lock = NSLock()
    private var count = 0
    var digests: Int { lock.withLock { count } }

    func exists(_ path: String) -> Bool { inner.exists(path) }
    func size(_ path: String) -> Int64? { inner.size(path) }
    func read(_ path: String) throws -> [UInt8] { try inner.read(path) }
    func write(_ path: String, _ bytes: [UInt8]) throws { try inner.write(path, bytes) }
    func makeDirectory(_ path: String) throws { try inner.makeDirectory(path) }
    func move(_ from: String, to: String) throws { try inner.move(from, to: to) }
    func remove(_ path: String) { inner.remove(path) }
    func defaultCacheRoot() -> String { inner.defaultCacheRoot() }
    func listDirectory(_ path: String) -> [String] { inner.listDirectory(path) }
    func digest(_ path: String) throws -> (size: Int64, sha256: String) {
        lock.withLock { count += 1 }
        return try inner.digest(path)
    }
    func stamp(_ path: String) -> FileStamp? { inner.stamp(path) }
    func restore(_ directory: String, files: [String]) async {}
    func persist(_ directory: String) async {}
}
#endif
