#if !os(WASI)
import Dispatch
import Foundation
import Testing
@testable import Inference

/// Selection end to end: every fault and every unknown lands on the default entry, a hung self-test is abandoned
/// without a close, crashes in two launches block the device, and the cache and log are written.
@Suite struct RuntimeSelectTests {
    let dir = FileManager.default.temporaryDirectory.appendingPathComponent("select-\(UUID().uuidString)")
    let gpu = RuntimeDevice(backend: "vulkan", vendor: 0x10de, device: 0x2b85, name: "RTX 5090", driverName: "NVIDIA",
                            driverVersion: 7, uuid: Array(0..<16))
    var policy: RuntimePolicy {
        RuntimePolicy(preferences: [.init(deviceClass: .init(id: "nvidia", vendor: 0x10de),
                                          entries: [.init(id: "vulkan.exact", backend: .init("vulkan")), .antCPU])])
    }
    var setup: RuntimeSelectionSetup { .init(model: "voz", revision: "v1", sdk: "6.0.1", directory: dir, checkSeconds: 0.3) }

    final class Calls: @unchecked Sendable { var opened: [String] = [], closed: [String] = [] }

    func run(device: RuntimeDevice?, faults: RuntimeFaults = .init(), setup s: RuntimeSelectionSetup? = nil,
             check: @escaping (RuntimePolicy.Entry) throws -> RuntimeCheck = { _ in .passed }) -> (String?, Calls) {
        let calls = Calls()
        let r = RuntimeSelect.run(s ?? setup, policy: policy, device: device, faults: faults,
                                  open: { e in calls.opened.append(e.id); return e.id },
                                  check: { e, _ in try check(e) }, close: { calls.closed.append($0) })
        switch r {
        case .selected(let e, _, _), .keptDefault(let e, _, _): return (e.id, calls)
        default: return (nil, calls)
        }
    }

    @Test func noDeviceOrAnUnknownOneGetsOnlyTheDefault() {
        defer { try? FileManager.default.removeItem(at: dir) }
        let (none, c1) = run(device: nil)
        #expect(none == "ant-cpu" && c1.opened == ["ant-cpu"])
        var other = gpu; other.vendor = 0xffff
        let (unknown, c2) = run(device: other)
        #expect(unknown == "ant-cpu" && c2.opened == ["ant-cpu"])
    }

    @Test func aListedDeviceRunsItsGPUEntryAndKeepsTheResult() throws {
        defer { try? FileManager.default.removeItem(at: dir) }
        #expect(run(device: gpu).0 == "vulkan.exact")
        let cache = RuntimeSelfTestCache(url: dir.appendingPathComponent("selftest.json"), sdk: "6.0.1")
        #expect(cache.entries.values.map(\.passed) == [true])
        #expect(RuntimeOutcomeLog.files(in: dir).count == 1)
        // The kept pass opens the entry without its test.
        var tested = false
        #expect(run(device: gpu, check: { _ in tested = true; return .passed }).0 == "vulkan.exact")
        #expect(!tested)
    }

    /// An entry that passed and then failed at run time doesn't open on its kept pass: the next load, here a second
    /// engine on the same selection directory, tests it again; after a second run-time failure loads pass it over
    /// without opening it, until its recheck.
    @Test func anEntryThatFailedAtRunTimeIsTestedAgainThenPassedOver() throws {
        defer { try? FileManager.default.removeItem(at: dir) }
        #expect(run(device: gpu).0 == "vulkan.exact")
        RuntimeSelect.failedAtRunTime(setup, device: gpu, entry: "vulkan.exact")
        var tested = 0
        let (again, c1) = run(device: gpu, check: { e in if e.id == "vulkan.exact" { tested += 1 }; return .passed })
        #expect(again == "vulkan.exact" && c1.opened.first == "vulkan.exact")
        #expect(tested == 1, "the kept pass served after a run-time failure")
        RuntimeSelect.failedAtRunTime(setup, device: gpu, entry: "vulkan.exact")
        let (skipped, c2) = run(device: gpu)
        #expect(skipped == "ant-cpu")
        #expect(!c2.opened.contains("vulkan.exact"), "a GPU that failed at run time twice was opened again")
        let rows = RuntimeOutcomeLog.reading(directory: dir).rows
        #expect(rows.contains { $0.entry == "vulkan.exact" && $0.detail?.contains("failed at run time") == true })
        // Its recheck, recheckEvery loads on, tests it again.
        for _ in 1..<RuntimeSelfTestCache.recheckEvery { _ = run(device: gpu) }
        tested = 0
        #expect(run(device: gpu, check: { e in if e.id == "vulkan.exact" { tested += 1 }; return .passed }).0 == "vulkan.exact")
        #expect(tested == 1)
    }

    /// Two models selected in one process: the second adds its rows to the process's file.

    @Test func twoModelsInOneProcessKeepBothSetsOfRows() throws {
        defer { try? FileManager.default.removeItem(at: dir) }
        #expect(run(device: gpu, setup: .init(model: "voz", revision: "v1", sdk: "6.0.1", directory: dir)).0 == "vulkan.exact")
        #expect(run(device: gpu, setup: .init(model: "clear", revision: "v2", sdk: "6.0.1", directory: dir),
                    check: { e in e.id == "vulkan.exact" ? .mismatch("bits") : .passed }).0 == "ant-cpu")
        #expect(RuntimeOutcomeLog.files(in: dir).count == 1)
        let rows = RuntimeOutcomeLog.reading(directory: dir).rows
        #expect(rows.contains { $0.model == "voz" && $0.entry == "vulkan.exact" && $0.result == "passed" })
        #expect(rows.contains { $0.model == "clear" && $0.entry == "vulkan.exact" && $0.result == "mismatch" })
        #expect(rows.contains { $0.model == "clear" && $0.entry == "ant-cpu" && $0.result == "passed" })
        // A writer that reads the file back and saves it (Core ML's fallback row) keeps them, and the next load keeps its row.
        var log = RuntimeOutcomeLog.reading(directory: dir)
        log.add(model: "who", deviceClass: "apple", entry: "coreml.all", result: "fallback", detail: "broken output")
        log.save()
        RuntimeOutcomeLog.update(directory: dir) { $0.add(model: "uhm", deviceClass: nil, entry: "ant-cpu", result: "passed") }
        let after = RuntimeOutcomeLog.reading(directory: dir).rows
        #expect(Set(after.map(\.model)) == ["voz", "clear", "who", "uhm"])
    }

    /// The cap holds across loads: the file never passes maxRows or maxBytes however many models a process loads.
    @Test func loadsInOneProcessStayWithinTheCap() throws {
        defer { try? FileManager.default.removeItem(at: dir) }
        for i in 0..<60 {
            RuntimeOutcomeLog.update(directory: dir) {
                $0.add(model: "m\(i)", deviceClass: String(repeating: "c", count: 100), entry: "e", result: "error",
                       detail: String(repeating: "d", count: 80), now: Date(timeIntervalSince1970: Double(i)))
            }
        }
        let url = try #require(RuntimeOutcomeLog.files(in: dir).first)
        #expect(try Data(contentsOf: url).count < RuntimeOutcomeLog.maxBytes)
        let rows = RuntimeOutcomeLog.reading(directory: dir).rows
        #expect(rows.count <= RuntimeOutcomeLog.maxRows && rows.first?.model == "m59")
    }

    /// A thrown error logs as a throw and its type, never its description (which can hold a path or content); a real
    /// timeout keeps its "ran past" line.
    @Test func aThrowLogsAsAThrowWithItsType() {
        defer { try? FileManager.default.removeItem(at: dir) }
        struct Leaky: Error, CustomStringConvertible { var description: String { "/Users/someone/private.wav" } }
        #expect(RuntimeSelector.reason(Leaky()) == "threw Leaky")
        #expect(RuntimeSelector.reason(RuntimeInjectedFault()) == "threw RuntimeInjectedFault")
        #expect(RuntimeSelector.reason(RuntimeSelfTestTimeout(seconds: 60)) == "self-test ran past 60s")
        let s = RuntimeSelect.run(setup, policy: policy, device: gpu, faults: .init(selfTest: .throw),
                                  open: { $0.id }, check: { _, _ in .passed }, close: { _ in })
        #expect(s.attempts.first?.result == .error("threw RuntimeInjectedFault"))
    }

    @Test func everyInjectedSelfTestFaultLandsOnTheDefault() {
        for f in [RuntimeFaults.SelfTest.throw, .hang, .mismatch] {
            defer { try? FileManager.default.removeItem(at: dir) }
            #expect(run(device: gpu, faults: .init(selfTest: f)).0 == "ant-cpu", "\(f)")
        }
    }

    /// A self-test's clock runs only while it does: with Dispatch's shared pool full of blocked work, as in an app busy
    /// elsewhere or a process with self-tests abandoned earlier, a GPU whose test returns at once is still selected.
    @Test func aSelfTestRunsWhenDispatchsPoolIsFull() {
        defer { try? FileManager.default.removeItem(at: dir) }
        let gate = DispatchSemaphore(value: 0), blockers = 256
        for _ in 0..<blockers { DispatchQueue.global(qos: .userInitiated).async { gate.wait() } }
        defer { for _ in 0..<blockers { gate.signal() } }
        #expect(run(device: gpu).0 == "vulkan.exact")
        #expect(throws: Never.self) { try RuntimeSelect.deadline(0.3, entry: "e", abandoned: RuntimeSelect.Abandoned()) { 1 } }
    }

    /// Hung opens and self-tests, each left at its deadline, keep a thread of their own, never one of Dispatch's shared
    /// pool: after 64 of each, an app's work on the pool still runs.
    @Test func hungOpensAndSelfTestsLeaveDispatchsPoolFree() {
        let hung = DispatchSemaphore(value: 0), hangs = 64
        defer { for _ in 0..<(2 * hangs) { hung.signal() } }
        let s = RuntimeSelectionSetup(model: "voz", revision: "v1", sdk: "6.0.1", directory: nil, checkSeconds: 0.05, openSeconds: 0.05)
        final class Failures: @unchecked Sendable { let lock = NSLock(); var all: [String] = [] }
        let failures = Failures(), policy = policy, gpu = gpu
        // Each load waits out a deadline, so they run side by side, on threads outside the pool under test.
        let workers = 16, finished = DispatchSemaphore(value: 0)
        for w in 0..<workers {
            Thread {
                for i in stride(from: w, to: 2 * hangs, by: workers) {
                    let opens = i < hangs
                    let r = RuntimeSelect.run(s, policy: policy, device: gpu, faults: .init(),
                                              open: { e -> String in
                                                  if opens, e.id != "ant-cpu" { _ = hung.wait(timeout: .now() + 60) }
                                                  return e.id
                                              },
                                              check: { e, _ in
                                                  if !opens, e.id != "ant-cpu" { _ = hung.wait(timeout: .now() + 60) }
                                                  return .passed
                                              }, close: { _ in })
                    guard case .selected(let e, _, _) = r, e.id == "ant-cpu" else {
                        failures.lock.withLock { failures.all.append("load \(i) didn't leave the hung entry for the CPU kernels: \(r)") }
                        continue
                    }
                }
                finished.signal()
            }.start()
        }
        for _ in 0..<workers { finished.wait() }
        #expect(failures.all.isEmpty, "\(failures.all)")
        let work = 64, ran = DispatchSemaphore(value: 0)
        for _ in 0..<work { DispatchQueue.global(qos: .userInitiated).async { ran.signal() } }
        let all = (0..<work).allSatisfy { _ in ran.wait(timeout: .now() + 10) == .success }
        #expect(all, "the shared pool's work didn't run beside the hung opens and self-tests")
    }

    @Test func aHungSelfTestIsAbandonedWithoutAClose() {
        defer { try? FileManager.default.removeItem(at: dir) }
        let release = DispatchSemaphore(value: 0)
        let (chosen, calls) = run(device: gpu, check: { e in
            if e.id == "vulkan.exact" { _ = release.wait(timeout: .now() + 5) }
            return .passed
        })
        release.signal()
        #expect(chosen == "ant-cpu")
        #expect(calls.opened == ["vulkan.exact", "ant-cpu"] && calls.closed.isEmpty)
    }

    // The crash guard, which Apple platforms don't build (RuntimeCrashGuard.swift).
    #if !canImport(Darwin)
    @Test func twoCrashesBlockTheDeviceAndDriver() throws {
        defer { try? FileManager.default.removeItem(at: dir) }
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        // Two processes that are gone (no lock file is there) and crashed inside the open: two unclean opens.
        for n in 1...2 {
            let m = RuntimeCrashGuard.Marker(format: RuntimeCrashGuard.format, sdk: "6.0.1", process: UUID().uuidString, scope: .init(gpu))
            try JSONEncoder().encode(m).write(to: dir.appendingPathComponent("opening-\(n)-1.json"))
        }
        let (chosen, calls) = run(device: gpu)
        #expect(chosen == "ant-cpu" && calls.opened == ["ant-cpu"])
    }

    /// A launch that died in the self-test, then one whose open returns: the count stands until the self-test returns
    /// too, so a self-test that crashes every launch blocks at two in a row. The returned open still clears the
    /// compile-stage count, and a kept pass, which runs no self-test, clears the rest once the walk ends.
    @Test func anOpenThatReturnsLeavesTheCountUntilItsSelfTestReturns() throws {
        defer { try? FileManager.default.removeItem(at: dir) }
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        let scope = RuntimeCrashGuard.Scope(gpu)
        func died(_ stage: String? = nil) throws {
            let m = RuntimeCrashGuard.Marker(format: RuntimeCrashGuard.format, sdk: "6.0.1", process: UUID().uuidString, scope: scope,
                                             stage: stage)
            try JSONEncoder().encode(m).write(to: dir.appendingPathComponent("opening-\(Int32.max)-\(UUID().uuidString).json"))
        }
        func relaunch() {
            RuntimeCrashGuard.state.lock.wait()
            RuntimeCrashGuard.state.recovered = RuntimeCrashGuard.state.recovered.filter { !$0.key.hasPrefix(dir.path) }
            RuntimeCrashGuard.state.lock.signal()
        }
        var counts: [String: Int] { RuntimeCrashGuard(directory: dir, sdk: "6.0.1").uncleanCounts }
        let guarded = RuntimeSelectionSetup(model: "voz", revision: "v1", sdk: "6.0.1", directory: dir, checkSeconds: 5, guardEntries: true)
        var during: [String: Int]?
        try died()
        try died(RuntimeCrashGuard.compileStage)
        #expect(run(device: gpu, setup: guarded, check: { e in
            if e.id == "vulkan.exact" { during = counts }
            return .passed
        }).0 == "vulkan.exact")
        #expect(during == [RuntimeCrashGuard.key(scope): 1])
        #expect(counts.isEmpty)
        // The next launch serves the kept pass: no self-test, and the count clears once the walk ends.
        relaunch()
        try died()
        var tested = false
        #expect(run(device: gpu, setup: guarded, check: { _ in tested = true; return .passed }).0 == "vulkan.exact")
        #expect(!tested && counts.isEmpty)
    }
    #endif

    /// The same GPU listed Vulkan first: the walk still follows the class's order, cuda.lut before vulkan.exact. The
    /// listed device's own entries went first, so a model that lists Vulkan before CUDA never reached a faster CUDA entry
    /// that passes.
    @Test func theClassOrderBeatsTheListingOrder() {
        let devices = [Self.vulkanGPU, Self.cudaGPU]
        #expect(walk(devices) == ("cuda.lut", ["cuda.lut@cuda"]))
        #expect(walk(devices, fails: ["cuda.lut"]) == ("vulkan.exact", ["cuda.lut@cuda", "vulkan.exact@vulkan"]))
        #expect(walk(devices, fails: ["cuda.lut", "vulkan.exact"]) == ("ant-cpu", ["cuda.lut@cuda", "vulkan.exact@vulkan", "ant-cpu@cpu"]))
    }

    // GPU device listing, which Apple platforms don't build (RuntimeSelect.devices).
    #if !canImport(Darwin)
    @Test func aDevicesFaultWithUnknownIdsFindsNoDevice() throws {
        let unknown = RuntimeDevice(backend: "vulkan", vendor: 0xabcd, device: 1, name: "x", driverName: "y", driverVersion: 1, uuid: Array(repeating: 0, count: 16))
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: dir) }
        let path = dir.appendingPathComponent("devices.json")
        try JSONEncoder().encode([unknown]).write(to: path)
        let f = RuntimeFaults.parse("devices=\(path.path),selftest=hang")
        #expect(f.selfTest == .hang && f.devices == [unknown])
        #expect(RuntimeSelect.device(backends: [], policy: policy, setup: setup, faults: f) == nil)
        // A devices file that doesn't parse is no devices.
        #expect(RuntimeFaults.parse("devices=/nonexistent").devices == [])
    }

    /// A backend that counts its device listings.
    enum Counting: AntGPUBackend {
        static let id = "vulkan"
        nonisolated(unsafe) static var listed = 0
        static func devices() -> Result<[AntGPUDeviceInfo], Error> { listed += 1; return .success([]) }
        static func open(device: AntGPUDeviceInfo, entry: RuntimePolicy.Entry, files: AntModelFiles) throws -> AntGPUOpened {
            throw AntGPUError.deviceLost(processWide: false)
        }
    }

    @Test func aPolicyThatRunsOnlyTheDefaultListsNoDevice() {
        defer { try? FileManager.default.removeItem(at: dir) }
        #expect(RuntimePolicy.defaultOnly.runsOnlyDefault)
        var off = policy
        off.preferences[0].entries[0].state = .off
        #expect(off.runsOnlyDefault && !policy.runsOnlyDefault)
        Counting.listed = 0
        #expect(RuntimeSelect.device(backends: [Counting.self], policy: .defaultOnly, setup: setup) == nil)
        #expect(RuntimeSelect.device(backends: [Counting.self], policy: off, setup: setup) == nil)
        #expect(Counting.listed == 0)
        _ = RuntimeSelect.device(backends: [Counting.self], policy: policy, setup: setup, drivers: { _ in true })
        #expect(Counting.listed == 1)
    }

    /// A backend with its own library, at the build `build`, that counts its device listings.
    enum Library: AntGPUBackend {
        static let id = "cuda"
        nonisolated(unsafe) static var listed = 0
        nonisolated(unsafe) static var build = "a"
        static func library() -> String? { build }
        static func devices() -> Result<[AntGPUDeviceInfo], Error> { listed += 1; return .success([]) }
        static func open(device: AntGPUDeviceInfo, entry: RuntimePolicy.Entry, files: AntModelFiles) throws -> AntGPUOpened {
            throw AntGPUError.deviceLost(processWide: false)
        }
    }

    /// Listing that crashed on one library build stays off for that build; a fixed library lists again.
    @Test func aListingBlockHoldsOnlyTheLibraryBuildThatCrashed() throws {
        defer { try? FileManager.default.removeItem(at: dir) }
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        let learned = RuntimeCrashGuard.Learned(format: RuntimeCrashGuard.learnedFormat, sdk: "6.0.1",
                                                blocks: [.init(backend: "cuda", library: "a")])
        try JSONEncoder().encode(learned).write(to: dir.appendingPathComponent("learned-blocks.json"))
        Library.listed = 0; Library.build = "a"
        _ = RuntimeSelect.devices(backends: [Library.self], policy: Self.both, setup: setup, faults: .init(), drivers: { _ in true })
        #expect(Library.listed == 0)
        Library.build = "b"
        _ = RuntimeSelect.devices(backends: [Library.self], policy: Self.both, setup: setup, faults: .init(), drivers: { _ in true })
        #expect(Library.listed == 1)
    }

    /// A backend that counts its device listings, for the driver checks.
    enum CountingDrivers: AntGPUBackend {
        static let id = "vulkan"
        nonisolated(unsafe) static var listed = 0
        static func devices() -> Result<[AntGPUDeviceInfo], Error> { listed += 1; return .success([]) }
        static func open(device: AntGPUDeviceInfo, entry: RuntimePolicy.Entry, files: AntModelFiles) throws -> AntGPUOpened {
            throw AntGPUError.deviceLost(processWide: false)
        }
    }
    #endif

    /// One GPU as CUDA and as Vulkan list it: the same UUID.
    static let cudaGPU = RuntimeDevice(backend: "cuda", vendor: 0x10de, computeCapability: [12, 0], name: "NVIDIA GeForce RTX 5090",
                                       driverName: "NVIDIA", driverVersion: 12090, uuid: Array(0..<16))
    static let vulkanGPU = RuntimeDevice(backend: "vulkan", vendor: 0x10de, device: 0x2b85, name: "NVIDIA GeForce RTX 5090",
                                         driverName: "NVIDIA", driverVersion: 7, uuid: Array(0..<16))
    static let both = RuntimePolicy(preferences: [.init(deviceClass: .init(id: "rtx5090", vendor: 0x10de, nameContains: "RTX 5090"),
                                                        entries: [.init(id: "cuda.lut", backend: .init("cuda")),
                                                                  .init(id: "vulkan.exact", backend: .init("vulkan")), .antCPU])])

    /// The walk over a device and its siblings; `fails` names the entries whose self-test mismatches. Returns the
    /// selected entry and each entry's device as opened.
    func walk(_ devices: [RuntimeDevice], fails: Set<String> = [], directory: URL? = nil) -> (String?, [String]) {
        let calls = Calls()
        let r = RuntimeSelect.run(.init(model: "voz", revision: "v1", sdk: "6.0.1", directory: directory, guardEntries: true),
                                  policy: Self.both, device: devices.first, siblings: Array(devices.dropFirst()), faults: .init(),
                                  open: { e in
                                      let on = devices.first { $0.backend == e.backend.id }
                                      calls.opened.append(e.id + "@" + (on?.backend ?? "cpu")); return e.id
                                  },
                                  check: { e, _ in fails.contains(e.id) ? .mismatch("canary") : .passed }, close: { _ in })
        switch r {
        case .selected(let e, _, _), .keptDefault(let e, _, _): return (e.id, calls.opened)
        default: return (nil, calls.opened)
        }
    }

    // GPU device listing, which Apple platforms don't build (RuntimeSelect.devices).
    #if !canImport(Darwin)
    /// The same GPU through CUDA then Vulkan: cuda.lut first, vulkan.exact when it fails, the CPU kernels when both do.
    @Test func aFailedCUDAEntryFallsToVulkanOnTheSameGPU() {
        let s = RuntimeSelectionSetup(model: "voz", revision: "v1", sdk: "6.0.1", directory: nil)
        let devices = RuntimeSelect.devices(backends: [], policy: Self.both, setup: s, faults: .init(devices: [Self.cudaGPU, Self.vulkanGPU]))
        #expect(devices == [Self.cudaGPU, Self.vulkanGPU])
        #expect(walk(devices) == ("cuda.lut", ["cuda.lut@cuda"]))
        #expect(walk(devices, fails: ["cuda.lut"]) == ("vulkan.exact", ["cuda.lut@cuda", "vulkan.exact@vulkan"]))
        #expect(walk(devices, fails: ["cuda.lut", "vulkan.exact"]) == ("ant-cpu", ["cuda.lut@cuda", "vulkan.exact@vulkan", "ant-cpu@cpu"]))
        // Vulkan still needs its own class: a policy without a Vulkan entry ends on the CPU kernels.
        var cudaOnly = Self.both; cudaOnly.preferences[0].entries.remove(at: 1)
        let r = RuntimeSelect.run(.init(model: "voz", revision: "v1", sdk: "6.0.1", directory: nil), policy: cudaOnly,
                                  device: Self.cudaGPU, siblings: [Self.vulkanGPU], faults: .init(),
                                  open: { $0.id }, check: { e, _ in e.id == "cuda.lut" ? .mismatch("canary") : .passed }, close: { _ in })
        if case .selected(let e, _, _) = r { #expect(e.id == "ant-cpu") } else { Issue.record("\(r)") }
    }

    /// Two GPUs with different UUIDs are never paired, nor is a UUID of zeros (a driver that gives none).
    @Test func aUUIDMismatchPairsNoGPUs() {
        var other = Self.vulkanGPU; other.uuid = Array(16..<32)
        let s = RuntimeSelectionSetup(model: "voz", revision: "v1", sdk: "6.0.1", directory: nil)
        #expect(RuntimeSelect.devices(backends: [], policy: Self.both, setup: s, faults: .init(devices: [Self.cudaGPU, other])) == [Self.cudaGPU])
        var zeroC = Self.cudaGPU, zeroV = Self.vulkanGPU
        zeroC.uuid = Array(repeating: 0, count: 16); zeroV.uuid = zeroC.uuid
        #expect(RuntimeSelect.devices(backends: [], policy: Self.both, setup: s, faults: .init(devices: [zeroC, zeroV])) == [zeroC])
        // A sibling handed to the walk with another UUID is ignored too.
        #expect(walk([Self.cudaGPU, other], fails: ["cuda.lut"]) == ("ant-cpu", ["cuda.lut@cuda", "ant-cpu@cpu"]))
    }
    #endif

    // The crash guard, which Apple platforms don't build (RuntimeCrashGuard.swift).
    #if !canImport(Darwin)
    /// Crashes that block CUDA on the GPU leave Vulkan on it in the walk.
    @Test func aBlockOnOneBackendLeavesTheOther() throws {
        let d = dir.appendingPathComponent("sibling")
        try FileManager.default.createDirectory(at: d, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: dir) }
        for p in 1...2 {
            let m = RuntimeCrashGuard.Marker(format: RuntimeCrashGuard.format, sdk: "6.0.1", process: "SIBLING-DEAD-\(p)",
                                             scope: .init(Self.cudaGPU))
            try JSONEncoder().encode(m).write(to: d.appendingPathComponent("opening-9999\(p)-1.json"))
        }
        #expect(walk([Self.cudaGPU, Self.vulkanGPU], directory: d) == ("vulkan.exact", ["vulkan.exact@vulkan"]))
        #expect(RuntimeCrashGuard(directory: d, sdk: "6.0.1").recover().contains { $0.covers(Self.cudaGPU) && !$0.covers(Self.vulkanGPU) })
    }
    #endif

    // GPU device listing, which Apple platforms don't build (RuntimeSelect.devices).
    #if !canImport(Darwin)
    /// A backend whose listing doesn't return.
    enum Stuck: AntGPUBackend {
        static let id = "vulkan"
        static func devices() -> Result<[AntGPUDeviceInfo], Error> { Thread.sleep(forTimeInterval: 5); return .success([]) }
        static func open(device: AntGPUDeviceInfo, entry: RuntimePolicy.Entry, files: AntModelFiles) throws -> AntGPUOpened {
            throw AntGPUError.deviceLost(processWide: false)
        }
    }

    /// A listing stuck in the driver holds the load only until its deadline, then the CPU kernels run.
    @Test func aStuckDeviceListingEndsAtItsDeadline() {
        defer { try? FileManager.default.removeItem(at: dir) }
        let started = Date()
        let s = RuntimeSelectionSetup(model: "voz", revision: "v1", sdk: "6.0.1", directory: dir, listSeconds: 0.2)
        #expect(RuntimeSelect.device(backends: [Stuck.self], policy: policy, setup: s, drivers: { _ in true }) == nil)
        #expect(-started.timeIntervalSinceNow < 2)
    }

    /// An entry that runs on NVIDIA alone: a machine without NVIDIA's driver never lists a device, and only the vendors
    /// with an entry that may run are asked about.
    @Test func aMachineWithNoMatchingDriverListsNoDevice() {
        defer { try? FileManager.default.removeItem(at: dir) }
        #expect(policy.runnableVendors(backend: "vulkan") == [0x10de])
        #expect(policy.runnableVendors(backend: "cuda").isEmpty)
        CountingDrivers.listed = 0
        var asked: [UInt32] = []
        #expect(RuntimeSelect.device(backends: [CountingDrivers.self], policy: policy, setup: setup,
                                     drivers: { asked.append($0); return false }) == nil)
        #expect(CountingDrivers.listed == 0 && asked == [0x10de])
        #expect(RuntimeSelect.once.said.contains("no driver here for a GPU the policy runs an entry on (vendors 10de); the CPU kernels encode"))
        // A vendor with no check fails closed: unlisted, unless the build lists unchecked vendors (debug and bench).
        _ = RuntimeSelect.device(backends: [CountingDrivers.self], policy: policy, setup: setup, drivers: { _ in nil }, unchecked: false)
        #expect(CountingDrivers.listed == 0)
        _ = RuntimeSelect.device(backends: [CountingDrivers.self], policy: policy, setup: setup, drivers: { _ in nil }, unchecked: true)
        #expect(CountingDrivers.listed == 1)
        #if DEBUG || DESERTANT_BENCH
        #expect(RuntimeDrivers.listsUnchecked)
        #else
        #expect(!RuntimeDrivers.listsUnchecked)
        #endif
        _ = RuntimeSelect.device(backends: [CountingDrivers.self], policy: policy, setup: setup, drivers: { _ in true })
        #expect(CountingDrivers.listed == 2)
    }
    #endif

    @Test func policyAndOverlayFaultsOnlyLog() throws {
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: dir) }
        let bad = dir.appendingPathComponent("bad.json")
        try Data("{".utf8).write(to: bad)
        let f = RuntimeFaults.parse("policy=\(bad.path),overlay=\(bad.path)")
        #expect(f.notes == ["policy file unreadable, the compiled policy runs", "overlay file unsigned or unreadable, ignored"])
        #expect(f.devices == nil && f.selfTest == nil)
    }
}
#endif
