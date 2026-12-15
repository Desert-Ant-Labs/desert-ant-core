// Foundation transport/filesystem only (see ModelStoreTests); WASI-excluded.
#if !os(WASI)
import Testing
import Foundation
import PlatformSupport
@testable import ModelStore

/// Exercises the real Apple/Linux path end-to-end against the public
/// desert-ant-labs/redact repo: FoundationTransport HEAD (parses the LFS
/// x-linked-etag SHA-256), streamed download, SHA-256 verification, atomic move,
/// and offline reuse. Network + a real Ant Kernels file, so it is opt-in.
struct HubIntegrationTests {
    @Test(.enabled(if: ProcessInfo.processInfo.environment["HF_INTEGRATION"] == "1"))
    func realDownloadAndVerify() async throws {
        let tmp = NSTemporaryDirectory() + "dal-hf-\(UUID().uuidString)"
        defer { try? FileManager.default.removeItem(atPath: tmp) }

        let store = ModelStore()  // Foundation (URLSession + FileManager)
        let m = ModelSpec(repo: "desert-ant-labs/redact", revision: "v0.4.3",
                          files: ["ant/", "labels.json"], cacheDirectory: tmp)

        #expect(!store.isDownloaded(m))
        try await store.download(m) { p in print("progress: \(Int(p.fraction * 100))%") }
        #expect(store.isDownloaded(m))

        let dir = store.location(of: m)
        #expect(FileManager.default.fileExists(atPath: dir + "/labels.json"))
        let weight = try FoundationFileSystem().read(dir + "/ant/redact.antk")
        #expect(SHA256.hexDigest(weight) ==
                "8ddfc24a46cb656ad681313e6accc4433ec330e6b56be743706aaedfd8cb9f34")

        let offline = ModelStore(transport: OfflineTransport(), fileSystem: FoundationFileSystem())
        #expect(offline.isDownloaded(m))
    }
}
#endif
