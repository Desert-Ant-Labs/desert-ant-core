// The shell every model SDK is built on. The download path needs the Hub, so
// what is pinned here is the behaviour an SDK could get wrong: laziness, single-flight loading, progress, retry after failure, and
// offline availability.
import Foundation
import Testing
import DesertAnt

/// A model declaration that exists only here, pointing at a repo/revision no
/// test ever resolves - enough for the availability path, which is answered from
/// the filesystem alone.
private enum FakeModel: ModelDeclaration {
    static let id = "fake"
    static let product = "Fake"
    static let revision = "v0.0.1"
    static let sdkVersion = "0.0.1"
    static let summary = "A model that only exists in this test."
    static let files: [ModelPlatform: [String]] = Dictionary(
        uniqueKeysWithValues: ModelPlatform.allCases.map { ($0, ["fake.bin", "fake.json"]) })
    static func artifact(for platform: ModelPlatform) -> String { "fake.bin" }
}

private struct Runtime: Sendable, Hashable { let id: Int }

private struct LoadFailed: Error, Equatable {}

struct LoadedModelTests {
    @Test func constructionLoadsNothing() async throws {
        let builds = Counter()
        let model = LoadedModel<Runtime> {
            builds.increment()
            return Runtime(id: 1)
        }
        #expect(builds.value == 0, "construction must not build the runtime")
        _ = try await model.value()
        #expect(builds.value == 1)
    }

    @Test func theRuntimeIsBuiltOnceAndShared() async throws {
        let builds = Counter()
        let model = LoadedModel<Runtime> {
            builds.increment()
            return Runtime(id: builds.value)
        }
        // Concurrent first uses join one load rather than racing to build.
        let values = try await withThrowingTaskGroup(of: Runtime.self) { group in
            for _ in 0..<8 { group.addTask { try await model.value() } }
            var out: [Runtime] = []
            for try await value in group { out.append(value) }
            return out
        }
        #expect(builds.value == 1, "eight callers, one build")
        #expect(Set(values) == [Runtime(id: 1)])
        // A later call reuses it too.
        #expect(try await model.value() == Runtime(id: 1))
        #expect(builds.value == 1)
    }

    @Test func aFailedLoadIsNotCached() async throws {
        let attempts = Counter()
        let model = LoadedModel<Runtime> {
            attempts.increment()
            if attempts.value == 1 { throw LoadFailed() }
            return Runtime(id: attempts.value)
        }
        await #expect(throws: LoadFailed.self) { try await model.value() }
        // The failure must not be remembered: a retry gets a real value.
        #expect(try await model.value() == Runtime(id: 2))
        #expect(attempts.value == 2)
    }

    @Test func downloadReportsProgressAndEndsAtOne() async throws {
        let model = LoadedModel<Runtime> { Runtime(id: 1) }
        let fractions = Fractions()
        try await model.download { fractions.append($0) }
        #expect(fractions.values.last == 1)
        #expect(fractions.values == fractions.values.sorted(), "progress is monotonic")
        // Already loaded: a second download is a no-op that still reports done.
        try await model.download()
        #expect(model.isDownloaded(), "a supplied runtime needs no network")
    }

    @Test func availabilityIsAnsweredOfflineFromTheDirectory() async throws {
        // A directory with none of the model's files is not available, and asking
        // must not download anything.
        let model = LoadedModel(FakeModel.self, directory: "/desert-ant-tests/does-not-exist") { _ in
            Runtime(id: 1)
        }
        #expect(model.isDownloaded() == false)
    }
}

/// A load on the alternate runtime that fails hands the model to the platform default only when the files didn't
/// load; a cancellation or a Hub that didn't answer is thrown, and the next load tries the alternate again.
struct RuntimeFallbackLoadTests {
    /// A distribution whose alternate runtime is this host's, or nil where the host has only its default.
    static func distribution() -> ModelDistribution? {
        let base = ModelDistribution(repo: "r", revision: "v1", files: [.current: ["default.bin"]])
        guard base.preferredRuntime.runs(on: .current, antKernelsTargets: .current) else { return nil }
        let d = ModelDistribution(repo: "r", revision: "v1", files: [.current: ["default.bin"]],
                                  runtimeFiles: [base.preferredRuntime: ["alternate.bin"]], antKernelsTargets: .current)
        return d.hasFallback ? d : nil
    }

    /// Loads twice from a folder holding both runtimes' files, the alternate's build failing with `error`: the two
    /// outcomes and the runtimes each build was asked for.
    static func load(failing error: any Error & Sendable) async throws -> ([Bool], [Bool]) {
        guard let d = distribution() else { return ([], []) }
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent("fallback-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: dir) }
        for f in ["alternate.bin", "default.bin"] { try Data([1]).write(to: dir.appendingPathComponent(f)) }
        let builds = Builds()
        var outcomes: [Bool] = []
        for _ in 0..<2 {
            let model = LoadedModel(d, directory: dir.path) { _, chosen in
                let alternate = chosen.currentRuntime != .platformDefault
                builds.append(alternate)
                if alternate { throw error }
                return Runtime(id: 1)
            }
            do { _ = try await model.value(); outcomes.append(true) } catch { outcomes.append(false) }
        }
        return (outcomes, builds.values)
    }

    @Test func aRuntimeThatDoesNotLoadHandsTheModelToTheDefault() async throws {
        struct LoadFailed: Error {}
        guard Self.distribution() != nil else { return }
        let (outcomes, builds) = try await Self.load(failing: LoadFailed())
        #expect(outcomes == [true, true])
        #expect(builds == [true, false, false], "the failure is remembered for the folder")
    }

    @Test func aCancellationIsThrownAndNotRemembered() async throws {
        guard Self.distribution() != nil else { return }
        let (outcomes, builds) = try await Self.load(failing: CancellationError())
        #expect(outcomes == [false, false])
        #expect(builds == [true, true])
    }

    @Test func anUnreachableHubIsThrownAndNotRemembered() async throws {
        guard Self.distribution() != nil else { return }
        let (outcomes, builds) = try await Self.load(failing: ModelStoreError.unreachable("no network"))
        #expect(outcomes == [false, false])
        #expect(builds == [true, true])
    }
}

private final class Builds: @unchecked Sendable {
    private let lock = NSLock()
    private var list: [Bool] = []
    var values: [Bool] { lock.withLock { list } }
    func append(_ alternate: Bool) { lock.withLock { list.append(alternate) } }
}

/// Minimal shared counters (the closures are `@Sendable`, so they cannot capture
/// a local `var`).
private final class Counter: @unchecked Sendable {
    private(set) var value = 0
    func increment() { value += 1 }
}

private final class Fractions: @unchecked Sendable {
    private(set) var values: [Double] = []
    func append(_ value: Double) { values.append(value) }
}

// These load from a real directory. Under `js test` there is no `__DalNodeFS` seam (the shipped Node runtime installs
// one, see js/src/platform-node.js), so like ModelStoreTests they run everywhere but WASI.
#if !os(WASI)
/// A catalog entry that pins its file: a load over other bytes throws the model's own refusal and never builds.
private enum PinnedModel: ModelDeclaration {
    static let id = "pinned"
    static let product = "Pinned"
    static let revision = "v0.0.1"
    static let sdkVersion = "0.0.1"
    static let summary = "A pinned model that only exists in this test."
    static let files: [ModelPlatform: [String]] = Dictionary(uniqueKeysWithValues: ModelPlatform.allCases.map { ($0, ["m.bin"]) })
    // The Ant Kernels' list on this device, so arm64 Windows, with no platform-default runtime, has the file too.
    static let runtimeFiles: [ModelRuntime: [String]] = [.antKernels: ["m.bin"]]
    static let antKernelsTargets: AntKernelsTargets = .current
    // sha256 of the four bytes "good".
    static let sha256 = ["m.bin": "770e607624d689265ca6c44884d0807d9b054d23c473c106c72be9de08b7376c"]
    static func artifact(for platform: ModelPlatform) -> String { "m.bin" }
    static func refusal(_ reason: String) -> any Error { Refused(reason: reason) }
    struct Refused: Error { let reason: String }
}

struct PinnedLoadTests {
    func directory(_ bytes: String) throws -> URL {
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent("pinned-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        try Data(bytes.utf8).write(to: dir.appendingPathComponent("m.bin"))
        return dir
    }

    @Test func aWrongShaFileIsRefusedWithTheModelsError() async throws {
        let dir = try directory("evil")
        defer { try? FileManager.default.removeItem(at: dir) }
        let builds = Counter()
        let model = LoadedModel(PinnedModel.self, directory: dir.path) { _ in builds.increment(); return Runtime(id: 1) }
        await #expect { try await model.value() } throws: { error in
            guard let refused = error as? PinnedModel.Refused else { return false }
            return refused.reason.hasPrefix("m.bin has sha256 ") && refused.reason.hasSuffix("not the pinned \(PinnedModel.sha256["m.bin"]!)")
        }
        #expect(builds.value == 0)
    }

    @Test func thePinnedBytesLoad() async throws {
        let dir = try directory("good")
        defer { try? FileManager.default.removeItem(at: dir) }
        let model = LoadedModel(PinnedModel.self, directory: dir.path) { _ in Runtime(id: 1) }
        #expect(try await model.value() == Runtime(id: 1))
    }
}
#endif
