#if !os(WASI)
import Dispatch
import Foundation
import Testing
@testable import Inference

/// The selection spec as a matrix over the shared machinery: the walk, the kept self-test results, the crash guard and
/// the log line. A test whose name starts with a finding id (F7, F8, ...) fails at b0372933 and proves that finding of
/// the selection audit; every other test pins a rule that holds today.
///
/// The rules: (1) the fastest path that passes its gates, per device; (2) .cpuOnly is hard; (3) every fallback lands
/// on the next path in the same order; (4) downloads follow the chosen path; (5) the same device and build give the
/// same choice and output every run; (6) a GPU entry is off until its gate evidence is committed; (7) a choice and
/// every fallback are logged with the path and the reason.
// Serialized: a hung self-test holds a Dispatch worker until its case releases it, and the hang cases side by side
// (k up to 3, F7, F8) can take every worker Windows' pool has, so a check that passes at once misses its deadline.
@Suite(.serialized) struct SelectionMatrixTests {
    let dir = FileManager.default.temporaryDirectory.appendingPathComponent("selmatrix-\(UUID().uuidString)")
    static let gpu = RuntimeDevice(backend: "vulkan", vendor: 0x10de, device: 0x2b85, name: "NVIDIA GeForce RTX 5090",
                                   driverName: "NVIDIA", driverVersion: 7, uuid: Array(0..<16))
    /// Three GPU entries, then the CPU kernels: the default.
    static let policy = RuntimePolicy(preferences: [.init(deviceClass: .init(id: "nvidia", vendor: 0x10de),
                                                          entries: [.init(id: "a", backend: .init("vulkan")),
                                                                    .init(id: "b", backend: .init("vulkan")),
                                                                    .init(id: "c", backend: .init("vulkan")), .antCPU])])
    static let order = ["a", "b", "c", "ant-cpu"]

    /// The self-test deadline: long enough that a check that passes at once finishes inside it even when the suites
    /// running beside it hold every core, so only a hang runs past it.
    func setup(_ model: String = "voz", checkSeconds: Double = 1, guardEntries: Bool = false) -> RuntimeSelectionSetup {
        .init(model: model, revision: "v1", sdk: "6.0.1", directory: dir, checkSeconds: checkSeconds, guardEntries: guardEntries)
    }

    final class Calls: @unchecked Sendable {
        let lock = NSLock()
        var opened: [String] = [], checked: [String] = []
        func open(_ id: String) { lock.withLock { opened.append(id) } }
        func check(_ id: String) { lock.withLock { checked.append(id) } }
    }

    /// Where a path fails on its way to being chosen.
    enum Failure: String, CaseIterable, Sendable {
        case openThrows, checkThrows, mismatch, keptMismatch, hang
    }

    /// One launch over `policy`: `failing` entries fail at `how`. Returns the chosen entry and the calls.
    func launch(_ setup: RuntimeSelectionSetup, failing: Set<String> = [], how: Failure = .mismatch,
                release: DispatchSemaphore? = nil) -> (RuntimeSelection<String>, Calls) {
        let calls = Calls()
        let s = RuntimeSelect.run(setup, policy: Self.policy, device: Self.gpu, faults: .init(),
                                  open: { e in
                                      calls.open(e.id)
                                      if failing.contains(e.id), how == .openThrows { throw RuntimeInjectedFault() }
                                      return e.id
                                  },
                                  check: { e, _ in
                                      calls.check(e.id)
                                      guard failing.contains(e.id) else { return .passed }
                                      switch how {
                                      case .checkThrows: throw RuntimeInjectedFault()
                                      case .mismatch, .keptMismatch: return .mismatch("canary")
                                      case .hang: _ = release?.wait(timeout: .now() + 10); return .passed
                                      case .openThrows: return .passed
                                      }
                                  },
                                  close: { _ in })
        return (s, calls)
    }

    static func chosen(_ s: RuntimeSelection<String>) -> String? {
        switch s {
        case .selected(let e, _, _), .keptDefault(let e, _, _): e.id
        default: nil
        }
    }

    /// Rule 3: whatever fails on the first k paths (an open, a self-test that throws, hangs or gives wrong output, a
    /// kept mismatch), the walk lands on path k of the same order, never on a fixed or slower one.
    @Test(arguments: Failure.allCases, 1...3)
    func everyFailurePointLandsOnTheNextPathInOrder(how: Failure, k: Int) throws {
        defer { try? FileManager.default.removeItem(at: dir) }
        let failing = Set(Self.order.prefix(k))
        if how == .keptMismatch {
            var cache = RuntimeSelfTestCache(url: dir.appendingPathComponent("selftest.json"), sdk: "6.0.1")
            for id in failing {
                cache.record(RuntimeSelfTestCache.key(device: Self.gpu, model: "voz", revision: "v1", entry: id, graphs: ""), passed: false)
            }
            cache.save()
        }
        let release = DispatchSemaphore(value: 0)
        defer { for _ in 0..<k { release.signal() } }
        // A hang waits out the deadline once per failing path, so it gets a shorter one.
        let (s, calls) = launch(setup(checkSeconds: how == .hang ? 0.5 : 1), failing: failing, how: how, release: release)
        #expect(Self.chosen(s) == Self.order[k], "\(how) on the first \(k)")
        // Nothing past the chosen path is opened, and nothing is skipped before it but a kept mismatch.
        let opened = how == .keptMismatch ? Array(Self.order[k...k]) : Array(Self.order.prefix(k + 1))
        #expect(calls.opened == opened, "\(how) on the first \(k)")
    }

    /// Rule 2 at the policy level: the policy .cpuOnly binds runs only the default entry on every device.
    @Test func cpuOnlysPolicyRunsOnlyTheDefaultOnEveryDevice() {
        let p = RuntimePolicy.defaultOnly
        #expect(p.runsOnlyDefault)
        for d in [Self.gpu, RuntimeDevice(backend: "cuda", vendor: 0x10de, computeCapability: [9, 0], name: "NVIDIA H200",
                                          driverName: "NVIDIA", driverVersion: 1, uuid: Array(0..<16))] {
            #expect(p.plan(for: d).entries == [.antCPU])
        }
        #expect(p.runnableVendors(backend: "vulkan").isEmpty && p.runnableVendors(backend: "cuda").isEmpty)
    }

    /// Rule 6 at the policy level: an entry that is off, or approximate without evidence, never enters a plan, and an
    /// overlay can't turn on one that has no evidence.
    @Test func anEntryWithoutEvidenceNeverRuns() {
        let off = RuntimePolicy.Entry(id: "off", backend: .init("vulkan"), state: .off)
        let bare = RuntimePolicy.Entry(id: "bare", backend: .init("vulkan"), numerics: .approximate, tolerance: 0.99)
        let held = RuntimePolicy.Entry(id: "held", backend: .init("vulkan"), numerics: .approximate, tolerance: 0.99, state: .offWithEvidence)
        let p = RuntimePolicy(preferences: [.init(deviceClass: .init(id: "nvidia", vendor: 0x10de), entries: [off, bare, held, .antCPU])])
        #expect(p.plan(for: Self.gpu).entries == [.antCPU])
        #expect(p.runsOnlyDefault)
        let o = RuntimeOverlay(sdkVersion: "6.0.1", revision: "v1", expires: .distantFuture, enable: ["off", "bare", "held"])
        #expect(p.merged(with: o, sdkVersion: "6.0.1", revision: "v1").plan(for: Self.gpu).entries == [.antCPU])
    }

    /// Rule 5: the same device and build give the same choice on every load, across the kept results' rechecks.
    @Test func theSameDeviceGivesTheSameChoiceEveryLoad() {
        defer { try? FileManager.default.removeItem(at: dir) }
        var seen: Set<String?> = []
        for _ in 0..<(2 * RuntimeSelfTestCache.recheckEvery + 3) {
            seen.insert(Self.chosen(launch(setup(), failing: ["a"]).0))
        }
        #expect(seen == ["b"])
    }

    /// Concurrency: models selecting at once in one process keep every model's kept result.
    @Test func modelsSelectingAtOnceKeepEveryResult() throws {
        defer { try? FileManager.default.removeItem(at: dir) }
        let models = (0..<8).map { "m\($0)" }
        let results = Calls()
        DispatchQueue.concurrentPerform(iterations: models.count) { i in
            let s = launch(setup(models[i])).0
            results.open(Self.chosen(s) ?? "none")
        }
        #expect(results.opened == Array(repeating: "a", count: models.count))
        let cache = RuntimeSelfTestCache(url: dir.appendingPathComponent("selftest.json"), sdk: "6.0.1")
        #expect(Set(cache.entries.keys.map { $0.split(separator: "|")[0] }) == Set(models.map { Substring($0) }))
    }

    /// F7: a self-test that hangs is passed over, but nothing remembers it: every later launch opens the entry again
    /// and waits out the deadline (60s in Voz and Title), leaving another thread and GPU context
    /// behind each time. The spec's "timed once and cached" wants the next launch to skip it.
    @Test func F7_aHungSelfTestIsRememberedByTheNextLaunch() {
        defer { try? FileManager.default.removeItem(at: dir) }
        let release = DispatchSemaphore(value: 0)
        defer { release.signal(); release.signal() }
        let (first, _) = launch(setup(), failing: ["a"], how: .hang, release: release)
        #expect(Self.chosen(first) == "b")
        let (_, calls) = launch(setup(), failing: ["a"], how: .hang, release: release)
        #expect(!calls.checked.contains("a"), "the second launch ran a's self-test again: \(calls.checked)")
    }

    /// F17: a kept result is keyed by each graph's relative path and size alone, so a file replaced by another of the
    /// same size (a re-export, an app-filled folder) keeps the old file's kept pass for up to 20 loads.
    @Test func F17_aFileOfTheSameSizeWithOtherBytesIsAnotherGraph() throws {
        let fm = FileManager.default
        try fm.createDirectory(at: dir, withIntermediateDirectories: true)
        defer { try? fm.removeItem(at: dir) }
        let a = dir.appendingPathComponent("a/encoder.antk"), b = dir.appendingPathComponent("b/encoder.antk")
        for (url, byte) in [(a, UInt8(1)), (b, UInt8(2))] {
            try fm.createDirectory(at: url.deletingLastPathComponent(), withIntermediateDirectories: true)
            try Data(repeating: byte, count: 4096).write(to: url)
        }
        #expect(RuntimeSelfTestCache.fingerprint(of: a) != RuntimeSelfTestCache.fingerprint(of: b))
    }

    /// F18: the kept load count is read as written: a negative or corrupted count serves a kept result far past
    /// recheckEvery, and a hand-edited pass opens a GPU with no self-test.
    @Test func F18_aLoadCountOutsideItsRangeIsNotServed() throws {
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: dir) }
        let url = dir.appendingPathComponent("selftest.json")
        try Data(#"{"format":2,"sdk":"6.0.1","entries":{"k":{"passed":true,"loads":-1000000}}}"#.utf8).write(to: url)
        var cache = RuntimeSelfTestCache(url: url, sdk: "6.0.1")
        #expect(cache.result("k") == nil)
    }

    /// F21: the selection line reads the same for a pass kept from an earlier launch, which ran no self-test, as for a
    /// pass tested now, so a log can't tell whether this launch checked the GPU at all.
    @Test func F21_theLogLineSaysWhenAPassWasKeptRatherThanTested() {
        defer { try? FileManager.default.removeItem(at: dir) }
        _ = launch(setup())
        let (kept, calls) = launch(setup())
        #expect(calls.checked.isEmpty)
        let line = RuntimeSelect.line("voz", plan: Self.policy.plan(for: Self.gpu), kept, notes: [])
        #expect(line.contains("kept"), "\(line)")
    }

    // The crash guard, which Apple platforms don't build (RuntimeCrashGuard.swift).
    #if !canImport(Darwin)
    /// F8: a self-test that runs past its deadline is left running, yet its marker is removed and its scope's unclean
    /// count cleared as if it had returned: a driver that hangs and then takes the process down on the abandoned thread
    /// never adds up to a learned block.
    @Test func F8_aSelfTestPastItsDeadlineKeepsItsUncleanCount() throws {
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: dir) }
        let scope = RuntimeCrashGuard.Scope(Self.gpu)
        let dead = RuntimeCrashGuard.Marker(format: RuntimeCrashGuard.format, sdk: "6.0.1", process: UUID().uuidString, scope: scope)
        try JSONEncoder().encode(dead).write(to: dir.appendingPathComponent("opening-\(Int32.max)-\(UUID().uuidString).json"))
        // Every GPU entry on the device hangs, so none returns to clear the count the honest way.
        let release = DispatchSemaphore(value: 0)
        defer { for _ in 0..<3 { release.signal() } }
        let (s, _) = launch(setup(guardEntries: true), failing: ["a", "b", "c"], how: .hang, release: release)
        #expect(Self.chosen(s) == "ant-cpu")
        #expect(RuntimeCrashGuard(directory: dir, sdk: "6.0.1").uncleanCounts[RuntimeCrashGuard.key(scope)] == 1)
    }

    /// F16: a marker's file is named by the pid and a per-process counter, and two containers that share a selection
    /// directory both run as pid 1 from n = 1: each overwrites and deletes the other's markers. The process id the
    /// guard already makes is unique.
    @Test func F16_aMarkersFileIsNamedByTheProcessIdNotThePid() throws {
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: dir) }
        let url = RuntimeCrashGuard.begin(directory: dir)
        defer { RuntimeCrashGuard.end(url) }
        #expect(url.lastPathComponent.contains(RuntimeCrashGuard.process), "\(url.lastPathComponent)")
    }
    #endif
}

#if canImport(CoreML)
/// The compute units matrix on Apple platforms, for both shapes a model's Core ML policy takes (today .all: Emo, Eye,
/// Moderator, Shapes, Redact, Ear, Clear, Gist; today .cpuAndNPU: Clips, Who, Uhm, Align, Toxic, Voz's encoder).
@Suite struct CoreMLSelectionMatrixTests {
    static let units: [ComputeUnits] = [.all, .cpuOnly, .cpuAndGPU, .cpuAndNPU]

    /// .cpuOnly opens the CPU alone; a preference tries its units, then the model's own order, keeping its default;
    /// .all is the model's order.
    @Test(arguments: [ComputeUnits.all, .cpuAndNPU])
    func eachValuePicksItsOrder(today: ComputeUnits) {
        let model = CoreMLPolicy.policy(today: today)
        let own = model.preferences[0].entries.map(\.id)
        for u in Self.units {
            let p = CoreMLPolicy.policy(u, model: model)
            let ids = p.preferences[0].entries.map(\.id)
            switch u {
            case .cpuOnly: #expect(ids == ["coreml-cpuOnly"] && p.defaultEntry.id == "coreml-cpuOnly", "\(today) \(u)")
            case .all: #expect(p == model, "\(today) \(u)")
            default:
                let first = CoreMLPolicy.entry(u).id
                #expect(ids == [first] + own.filter { $0 != first }, "\(today) \(u)")
                #expect(p.defaultEntry == model.defaultEntry, "\(today) \(u)")
            }
        }
    }

    @Test func aFailedPreferenceLandsOnTheModelsOrder() throws {
        let model = CoreMLPolicy.policy(today: .cpuAndNPU)
        let policy = CoreMLPolicy.policy(.cpuAndGPU, model: model)
        var opened: [ComputeUnits] = []
        let units = try CoreMLPolicy.open(model: "m", policy: policy, pinned: false) { units in
            opened.append(units)
            if units == .cpuAndGPU { throw RuntimeInjectedFault() }
            return units
        }
        #expect(units == .cpuAndNPU)
        #expect(opened == [.cpuAndGPU, .cpuAndNPU])
    }
}
#endif
#endif
