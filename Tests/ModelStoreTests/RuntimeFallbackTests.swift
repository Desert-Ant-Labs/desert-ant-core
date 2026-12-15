#if !os(WASI)
import Foundation
import Testing
@testable import ModelStore

/// Where a model has an alternate runtime, a missing file hands it to the platform default and every other
/// failure is the caller's: a cancellation, and a Hub that didn't answer, never turn into a quiet switch.
struct RuntimeFallbackTests {
    /// A distribution whose alternate runtime is this host's, or nil where the host has only its default.
    static func distribution() -> ModelDistribution? {
        let base = ModelDistribution(repo: "r", revision: "v1", files: [.current: ["default.bin"]])
        let d = ModelDistribution(repo: "r", revision: "v1", files: [.current: ["default.bin"]],
                                  runtimeFiles: [base.preferredRuntime: ["alternate.bin"]], antKernelsTargets: .current)
        return d.hasFallback ? d : nil
    }

    /// Runs `resolve` in an empty folder with the alternate's download failing with `error`; returns the result
    /// or the error, and the files each download asked for.
    static func resolve(failing error: any Error) async -> (Result<StoredModel, any Error>, [[String]]) {
        guard let d = distribution() else { return (.failure(CancellationError()), []) }
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent("fallback-\(UUID().uuidString)").path
        defer { try? FileManager.default.removeItem(atPath: dir) }
        let asked = Asked()
        do {
            let files = try await d.resolve(cacheDirectory: dir) { wanted in
                asked.append(wanted.currentFiles ?? [])
                if wanted.currentFiles == ["alternate.bin"] { throw error }
                return try StoredModel.platformLocal(rootPath: dir)
            }
            return (.success(files), asked.values)
        } catch {
            return (.failure(error), asked.values)
        }
    }

    @Test func aFileMissingFromTheRepoHandsTheModelToTheDefault() async throws {
        guard Self.distribution() != nil else { return }
        for error in [ModelStoreError.notInRepo("alternate.bin"), .localFileMissing("alternate.bin")] {
            let (result, asked) = await Self.resolve(failing: error)
            _ = try result.get()
            #expect(asked == [["alternate.bin"], ["default.bin"]], "\(error)")
        }
    }

    @Test func aCancellationIsThrown() async {
        guard Self.distribution() != nil else { return }
        let (result, asked) = await Self.resolve(failing: CancellationError())
        #expect(throws: CancellationError.self) { try result.get() }
        #expect(asked == [["alternate.bin"]])
    }

    @Test func anUnreachableHubIsThrown() async {
        guard Self.distribution() != nil else { return }
        let (result, asked) = await Self.resolve(failing: ModelStoreError.unreachable("no network"))
        #expect { try result.get() } throws: {
            guard case ModelStoreError.unreachable("no network") = $0 else { return false }
            return true
        }
        #expect(asked == [["alternate.bin"]])
    }

    @Test func onlyMissingFilesAndLoadFailuresFallBack() {
        struct LoadFailed: Error {}
        #expect(ModelDistribution.fallsBack(after: LoadFailed()))
        #expect(ModelDistribution.fallsBack(after: ModelStoreError.notInRepo("x")))
        #expect(ModelDistribution.fallsBack(after: ModelStoreError.localFileMissing("x")))
        #expect(!ModelDistribution.fallsBack(after: CancellationError()))
        #expect(!ModelDistribution.fallsBack(after: ModelStoreError.unreachable("x")))
        #expect(!ModelDistribution.fallsBack(after: ModelStoreError.io("x")))
        #expect(!ModelDistribution.fallsBack(after: ModelStoreError.integrityCheckFailed("x")))
    }
}

private final class Asked: @unchecked Sendable {
    private let lock = NSLock()
    private var list: [[String]] = []
    var values: [[String]] { lock.withLock { list } }
    func append(_ files: [String]) { lock.withLock { list.append(files) } }
}
#endif
