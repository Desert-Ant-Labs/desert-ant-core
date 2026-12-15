#if !os(WASI)
import Foundation
import Testing
@testable import Inference

/// Every model load adds a loaded row with the CPU quota and the periods throttled during the load and its first runs;
/// a read that fails leaves both empty.
@Suite struct RuntimeLoadTests {
    let dir = FileManager.default.temporaryDirectory.appendingPathComponent("loads-\(UUID().uuidString)")

    /// A cpu.stat whose throttled count the test moves.
    final class Counter: @unchecked Sendable {
        var periods: UInt64? = 10
    }

    func host(_ c: Counter, quota: Double? = 2.5) -> RuntimeHost {
        RuntimeHost(quota: { quota }, throttledPeriods: { c.periods })
    }

    func rows() throws -> [RuntimeOutcomeLog.Row] {
        let url = dir.appendingPathComponent("outcomes-\(ProcessInfo.processInfo.processIdentifier).json")
        return try JSONDecoder().decode([RuntimeOutcomeLog.Row].self, from: Data(contentsOf: url))
    }

    @Test func aLoadsRowHoldsTheQuotaAndTheLoadsThrottling() throws {
        defer { try? FileManager.default.removeItem(at: dir) }
        let c = Counter()
        let load = RuntimeLoad(model: "voz", directory: dir, host: host(c))
        c.periods = 14
        load.loaded(entry: "ant-cpu")
        let r = try #require(try rows().first)
        #expect(r.result == "loaded" && r.entry == "ant-cpu")
        #expect(r.cpuQuota == 2.5 && r.throttledPeriods == 4)
    }

    @Test func theFirstRunsThrottlingGoesOnTheLoadsRow() throws {
        defer { try? FileManager.default.removeItem(at: dir) }
        let c = Counter()
        let load = RuntimeLoad(model: "voz-first", directory: dir, host: host(c))
        c.periods = 14
        load.loaded(entry: "vulkan.exact", deviceClass: "amd-780m")
        c.periods = 15; load.ran()
        c.periods = 17; load.ran()
        c.periods = 20; load.ran()
        #expect(try rows().first { $0.model == "voz-first" }?.throttledPeriods == 10)
        c.periods = 99; load.ran()  // past the first runs
        #expect(try rows().first { $0.model == "voz-first" }?.throttledPeriods == 10)
    }

    /// A GPU that opens after the load: the first run on it adds a loaded row for its entry, which takes the next first
    /// runs' throttling; runs on the same entry add nothing.
    @Test func aRunOnAnotherEntryAddsItsLoadedRow() throws {
        defer { try? FileManager.default.removeItem(at: dir) }
        let c = Counter()
        let load = RuntimeLoad(model: "voz-switch", directory: dir, host: host(c))
        load.loaded(entry: "ant-cpu")
        load.ran(entry: "ant-cpu")
        c.periods = 30
        load.ran(entry: "vulkan.exact", deviceClass: "nvidia-rtx5090")
        c.periods = 31; load.ran(entry: "vulkan.exact", deviceClass: "nvidia-rtx5090")
        c.periods = 33; load.ran(entry: "vulkan.exact", deviceClass: "nvidia-rtx5090")
        let mine = try rows().filter { $0.model == "voz-switch" && $0.result == "loaded" }
        #expect(Set(mine.map(\.entry)) == ["ant-cpu", "vulkan.exact"])
        let gpu = try #require(mine.first { $0.entry == "vulkan.exact" })
        #expect(gpu.deviceClass == "nvidia-rtx5090" && gpu.count == 1 && gpu.throttledPeriods == 3)
    }

    @Test func aReadErrorLeavesBothFieldsEmpty() throws {
        defer { try? FileManager.default.removeItem(at: dir) }
        let load = RuntimeLoad(model: "voz-none", directory: dir, host: .none)
        load.loaded(entry: "coreml")
        for _ in 0..<3 { load.ran() }
        let r = try #require(try rows().first { $0.model == "voz-none" })
        #expect(r.cpuQuota == nil && r.throttledPeriods == nil)
        let text = try String(contentsOf: dir.appendingPathComponent("outcomes-\(ProcessInfo.processInfo.processIdentifier).json"), encoding: .utf8)
        #expect(!text.contains("cpuQuota") && !text.contains("throttledPeriods"))
    }

    @Test func aCountThatWentBackOrFailedReadsAsNothing() throws {
        defer { try? FileManager.default.removeItem(at: dir) }
        let c = Counter()
        let load = RuntimeLoad(model: "voz-back", directory: dir, host: host(c, quota: nil))
        c.periods = 3  // the process moved cgroups
        load.loaded(entry: "ant-cpu")
        c.periods = nil
        for _ in 0..<3 { load.ran() }
        #expect(try rows().first { $0.model == "voz-back" }?.throttledPeriods == nil)
        #expect(RuntimeLoad.delta(nil, 5) == nil && RuntimeLoad.delta(5, 5) == 0)
    }

    /// The process's file keeps every load.

    @Test func loadsInOneProcessAddUp() throws {
        defer { try? FileManager.default.removeItem(at: dir) }
        let c = Counter()
        for (start, end) in [(10, 12), (20, 25)] as [(UInt64, UInt64)] {
            c.periods = start
            let load = RuntimeLoad(model: "voz-twice", directory: dir, host: host(c))
            c.periods = end
            load.loaded(entry: "ant-cpu")
        }
        RuntimeOutcomeLog.update(directory: dir) { $0.add(model: "redact", deviceClass: nil, entry: "coreml", result: "passed") }
        let all = try rows()
        let r = try #require(all.first { $0.model == "voz-twice" })
        #expect(r.count == 2 && r.throttledPeriods == 7)
        #expect(all.contains { $0.model == "redact" })
    }

    #if os(Linux)
    /// The system host on Linux reads an injected cgroup tree, v2 and v1.
    @Test func theCgroupHostReadsAnInjectedCpuStat() throws {
        defer { try? FileManager.default.removeItem(at: dir) }
        func write(_ text: String, _ path: String) throws {
            let url = dir.appendingPathComponent(path)
            try FileManager.default.createDirectory(at: url.deletingLastPathComponent(), withIntermediateDirectories: true)
            try text.write(to: url, atomically: true, encoding: .utf8)
        }
        try write("0::/pod\n", "v2/proc-cgroup")
        try write("1020000 100000\n", "v2/fs/pod/cpu.max")
        try write("nr_periods 9\nnr_throttled 6\nthrottled_usec 700\n", "v2/fs/pod/cpu.stat")
        let v2 = RuntimeHost.cgroup(procCgroup: dir.appendingPathComponent("v2/proc-cgroup").path, root: dir.appendingPathComponent("v2/fs").path)
        #expect(abs((v2.quota() ?? 0) - 10.2) < 1e-9 && v2.throttledPeriods() == 6)
        try write("4:cpu,cpuacct:/k\n", "v1/proc-cgroup")
        try write("nr_throttled 3\nthrottled_time 9000\n", "v1/fs/cpu/k/cpu.stat")
        let v1 = RuntimeHost.cgroup(procCgroup: dir.appendingPathComponent("v1/proc-cgroup").path, root: dir.appendingPathComponent("v1/fs").path)
        #expect(v1.quota() == nil && v1.throttledPeriods() == 3)
        let none = RuntimeHost.cgroup(procCgroup: dir.appendingPathComponent("missing").path, root: "/nonexistent")
        #expect(none.quota() == nil && none.throttledPeriods() == nil)
    }
    #endif
}
#endif
