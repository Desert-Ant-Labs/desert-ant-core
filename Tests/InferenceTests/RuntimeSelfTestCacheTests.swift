#if !os(WASI)
import Foundation
import Testing
@testable import Inference
@testable import ModelStore
import PlatformSupport

/// Kept self-test results: served for 20 loads, then tested again; keyed by device, driver and model; a file in another
/// format, from another SDK or corrupt is discarded; the walk skips the test on a kept pass and the open on a kept mismatch.
@Suite struct RuntimeSelfTestCacheTests {
    let dir = FileManager.default.temporaryDirectory.appendingPathComponent("selftest-\(UUID().uuidString)")
    var url: URL { dir.appendingPathComponent("selftest.json") }
    let device = RuntimeDevice(backend: "vulkan", vendor: 0x10de, device: 0x2b85, name: "RTX 5090", driverName: "NVIDIA",
                               driverVersion: 7, driverBuild: "590.48", uuid: Array(0..<16))

    @Test func aResultSurvivesALaunchAndServesTwentyLoads() {
        var c = RuntimeSelfTestCache(url: url, sdk: "6.0.1")
        let k = RuntimeSelfTestCache.key(device: device, model: "voz", revision: "v1", entry: "vulkan.exact", graphs: "")
        #expect(c.result(k) == nil)
        c.record(k, passed: true)
        c.save()
        var next = RuntimeSelfTestCache(url: url, sdk: "6.0.1")
        for _ in 0..<RuntimeSelfTestCache.recheckEvery { #expect(next.result(k) == true) }
        #expect(next.result(k) == nil)
        try? FileManager.default.removeItem(at: dir)
    }

    /// Two loads in one process read the file before either saves: each save keeps the other's results.
    @Test func concurrentLoadsKeepEachOthersResults() {
        defer { try? FileManager.default.removeItem(at: dir) }
        let voz = RuntimeSelfTestCache.key(device: device, model: "voz", revision: "v1", entry: "vulkan.exact", graphs: "")
        let clear = RuntimeSelfTestCache.key(device: device, model: "clear", revision: "v2", entry: "vulkan.exact", graphs: "")
        var seed = RuntimeSelfTestCache(url: url, sdk: "6.0.1")
        seed.record(voz, passed: true)
        seed.save()
        var a = RuntimeSelfTestCache(url: url, sdk: "6.0.1")
        var b = RuntimeSelfTestCache(url: url, sdk: "6.0.1")
        #expect(a.result(voz) == true)
        b.record(clear, passed: false)
        b.save()
        a.save()
        let after = RuntimeSelfTestCache(url: url, sdk: "6.0.1").entries
        #expect(after[clear]?.passed == false)
        #expect(after[voz] == .init(passed: true, loads: 1))
    }

    @Test func theKeyChangesWithTheDriverTheBuildTheRevisionAndTheModel() {
        let k = RuntimeSelfTestCache.key(device: device, model: "voz", revision: "v1", entry: "e", graphs: "")
        var d = device; d.driverVersion += 1
        var b = device; b.driverBuild = "590.49"
        #expect(Set([k, RuntimeSelfTestCache.key(device: d, model: "voz", revision: "v1", entry: "e", graphs: ""),
                     RuntimeSelfTestCache.key(device: b, model: "voz", revision: "v1", entry: "e", graphs: ""),
                     RuntimeSelfTestCache.key(device: device, model: "voz", revision: "v2", entry: "e", graphs: ""),
                     RuntimeSelfTestCache.key(device: device, model: "voz-decoder", revision: "v1", entry: "e", graphs: "")]).count == 5)
    }

    /// A backend library loaded apart from the SDK (libantcuda.so) keys the result by its build; a device without one
    /// keeps the ten-field key, and a "|" in the build never shifts the entry field.
    @Test func theKeyNamesTheBackendLibrarysBuild() {
        let k = RuntimeSelfTestCache.key(device: device, model: "voz", revision: "v1", entry: "cuda.q4", graphs: "")
        var a = device; a.library = "CUDA 12.9, commit a"
        var b = device; b.library = "CUDA 12.9, commit b"
        var bar = device; bar.library = "CUDA|12.9"
        let ka = RuntimeSelfTestCache.key(device: a, model: "voz", revision: "v1", entry: "cuda.q4", graphs: "")
        let kb = RuntimeSelfTestCache.key(device: b, model: "voz", revision: "v1", entry: "cuda.q4", graphs: "")
        let kbar = RuntimeSelfTestCache.key(device: bar, model: "voz", revision: "v1", entry: "cuda.q4", graphs: "")
        #expect(Set([k, ka, kb]).count == 3)
        #expect(k.split(separator: "|", omittingEmptySubsequences: false).count == 10)
        #expect(kbar.split(separator: "|", omittingEmptySubsequences: false).count == 11)
        #expect(RuntimeSelfTestCache.currentKey(ka) == ka)
    }

    /// Two variants of one model (Clear's studio and natural) and a model directory an app filled with other files each
    /// keep their own result, though model, revision and entry are the same; so does a graph set checked in another order.
    @Test func theKeyNamesTheGraphsCheckedAndTheirFiles() throws {
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: dir) }
        func graph(_ name: String, _ files: [String: Int], in folder: URL? = nil) throws -> RuntimeSelfTestCache.Graph {
            let package = (folder ?? dir).appendingPathComponent(name)
            for (f, n) in files {
                let u = package.appendingPathComponent(f)
                try FileManager.default.createDirectory(at: u.deletingLastPathComponent(), withIntermediateDirectories: true)
                try Data(repeating: 1, count: n).write(to: u)
            }
            return .init(file: name, url: package)
        }
        let studio = try graph("clear-studio.mlmodelc", ["model.mil": 10, "weights/weight.bin": 100])
        let natural = try graph("clear-natural.mlmodelc", ["model.mil": 10, "weights/weight.bin": 100])
        let other = dir.appendingPathComponent("app")
        let custom = try graph("clear-studio.mlmodelc", ["model.mil": 10, "weights/weight.bin": 101], in: other)
        func key(_ g: [RuntimeSelfTestCache.Graph]) -> String {
            RuntimeSelfTestCache.key(device: device, model: "clear", revision: "v1", entry: "coreml-all", graphs: RuntimeSelfTestCache.Graph.key(g))
        }
        #expect(Set([key([studio]), key([natural]), key([custom]), key([studio, natural])]).count == 4)
        #expect(key([studio, natural]) == key([natural, studio, natural]))
        // The same files elsewhere are the same graph.
        let copy = try graph("clear-studio.mlmodelc", ["model.mil": 10, "weights/weight.bin": 100], in: dir.appendingPathComponent("copy"))
        #expect(key([copy]) == key([studio]))
        // A single file, by name and size; one that isn't there.
        let file = dir.appendingPathComponent("encoder.antk")
        try Data(repeating: 0, count: 8).write(to: file)
        let before = RuntimeSelfTestCache.fingerprint(of: file)
        try Data(repeating: 0, count: 9).write(to: file)
        #expect(before != RuntimeSelfTestCache.fingerprint(of: file))
        #expect(RuntimeSelfTestCache.fingerprint(of: dir.appendingPathComponent("missing")) == "none")
    }

    /// Through selection: a pass kept for one variant's graph doesn't skip the other variant's self-test.
    @Test func aPassForOneVariantDoesNotServeAnother() throws {
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: dir) }
        let policy = RuntimePolicy(preferences: [.init(deviceClass: .init(id: "nvidia", vendor: 0x10de),
                                                       entries: [.init(id: "vulkan.exact", backend: .init("vulkan")), .antCPU])])
        var checked: [String] = []
        for name in ["clear-studio.tflite", "clear-natural.tflite", "clear-studio.tflite"] {
            let u = dir.appendingPathComponent(name)
            if !FileManager.default.fileExists(atPath: u.path) { try Data(repeating: 2, count: name.count).write(to: u) }
            let setup = RuntimeSelectionSetup(model: "clear", revision: "v1", sdk: "6.0.1", directory: dir, graphs: [.init(file: name, url: u)])
            _ = RuntimeSelect.run(setup, policy: policy, device: device, faults: .init(), open: { $0.id },
                                  check: { e, _ in if e.id == "vulkan.exact" { checked.append(name) }; return .passed }, close: { _ in })
        }
        #expect(checked == ["clear-studio.tflite", "clear-natural.tflite"])
    }

    @Test func aFileFromAnotherSDKInAnotherFormatOrCorruptIsDiscarded() throws {
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: dir) }
        let entries = #""entries":{"k":{"passed":true,"loads":0}}"#
        for body in [#"{"format":2,"sdk":"6.0.0","# + entries + "}", #"{"format":1,"sdk":"6.0.1","# + entries + "}",
                     #"{"format":2,"sdk":"6.0.1","entries":{"k":{"passed":"yes"}}}"#, "\u{0}garbage"] {
            try Data(body.utf8).write(to: url)
            #expect(RuntimeSelfTestCache(url: url, sdk: "6.0.1").entries.isEmpty, "\(body)")
        }
        try Data((#"{"format":2,"sdk":"6.0.1","# + entries + "}").utf8).write(to: url)
        #expect(RuntimeSelfTestCache(url: url, sdk: "6.0.1").entries["k"]?.passed == true)
    }

    @Test func theWalkSkipsTheTestOnAKeptPassAndTheOpenOnAKeptMismatch() {
        let a = RuntimePolicy.Entry(id: "a", backend: .init("vulkan")), b = RuntimePolicy.Entry(id: "b", backend: .init("ant-cpu"))
        var opened: [String] = [], checked: [String] = [], recorded: [String: Bool] = [:]
        let plan = RuntimePolicy.Plan(deviceClass: nil, entries: [a, b], blocked: nil)
        let r = RuntimeSelector.walk(plan, defaultID: "b", open: { opened.append($0.id); return $0.id },
                                     check: { e, _ in checked.append(e.id); return .passed }, close: { _ in },
                                     cached: { $0.id == "a" ? false : true }, record: { recorded[$0.id] = $1 })
        guard case .selected(let e, _, _) = r else { Issue.record("\(r)"); return }
        #expect(e.id == "b" && opened == ["b"] && checked.isEmpty && recorded.isEmpty)
        // Without a kept result the test runs and its result is recorded.
        _ = RuntimeSelector.walk(plan, defaultID: "b", open: { $0.id }, check: { e, _ in e.id == "a" ? .mismatch("x") : .passed },
                                 close: { _ in }, record: { recorded[$0.id] = $1 })
        #expect(recorded == ["a": false, "b": true])
    }

    /// A file larger than the fingerprint's two samples: a byte changed in its head or its tail is another graph, and the
    /// same bytes again (a copy) are the same graph.
    @Test func aLargeFilesFingerprintFollowsItsHeadAndTail() throws {
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: dir) }
        let n = 3 * RuntimeSelfTestCache.sampleBytes, file = dir.appendingPathComponent("encoder.antk")
        var bytes = [UInt8](repeating: 7, count: n)
        try Data(bytes).write(to: file)
        let base = RuntimeSelfTestCache.fingerprint(of: file)
        try Data(bytes).write(to: dir.appendingPathComponent("copy.antk"))
        #expect(RuntimeSelfTestCache.fingerprint(of: dir.appendingPathComponent("copy.antk")) != "none")
        for at in [0, n - 1] {
            bytes[at] ^= 1
            try Data(bytes).write(to: file)
            #expect(RuntimeSelfTestCache.fingerprint(of: file) != base, "byte \(at)")
            bytes[at] ^= 1
        }
        try Data(bytes).write(to: file)
        #expect(RuntimeSelfTestCache.fingerprint(of: file) == base)
    }

    /// Two downloads of a model file with the same name and size that differ only in the middle (a retrained model of
    /// the same shape) never share a pass: each is named by the sha256 its store manifest records. The same two files
    /// loaded by path share a fingerprint, and a file replaced after its manifest was written falls back to it.
    @Test func filesThatDifferOnlyInTheMiddleNeverShareAPass() throws {
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: dir) }
        let n = 3 * RuntimeSelfTestCache.sampleBytes
        func store(_ revision: String, middle: UInt8) throws -> URL {
            var bytes = [UInt8](repeating: 7, count: n); bytes[n / 2] = middle
            let location = dir.appendingPathComponent(revision), file = location.appendingPathComponent("ant/encoder.antk")
            try FileManager.default.createDirectory(at: file.deletingLastPathComponent(), withIntermediateDirectories: true)
            try Data(bytes).write(to: file)
            let meta = location.appendingPathComponent(StoredFiles.metadataDirectory)
            try FileManager.default.createDirectory(at: meta, withIntermediateDirectories: true)
            let m = Manifest(requested: ["ant/encoder.antk"],
                             entries: [.init(path: "ant/encoder.antk", size: Int64(n), sha256: SHA256.hexDigest(bytes))])
            try Data(m.serialized()).write(to: meta.appendingPathComponent(StoredFiles.manifestName))
            return file
        }
        let a = try store("v1", middle: 1), b = try store("v2", middle: 2)
        func key(_ file: URL) -> String {
            RuntimeSelfTestCache.key(device: device, model: "voz", revision: "v1", entry: "vulkan.exact",
                                     graphs: RuntimeSelfTestCache.Graph.key([.init(file: "ant/encoder.antk", url: file)]))
        }
        #expect(RuntimeSelfTestCache.fingerprint(of: a) == "sha256:" + SHA256.hexDigest(try Data(contentsOf: a)))
        var c = RuntimeSelfTestCache(url: url, sdk: "6.0.1")
        c.record(key(a), passed: true)
        #expect(c.result(key(a)) == true)
        #expect(c.result(key(b)) == nil)
        // A directory holding the file is named by the recorded shas too.
        #expect(RuntimeSelfTestCache.fingerprint(of: a.deletingLastPathComponent())
                != RuntimeSelfTestCache.fingerprint(of: b.deletingLastPathComponent()))
        // Loaded by path, outside the store: only the head and tail are read.
        let la = dir.appendingPathComponent("loose-a/encoder.antk"), lb = dir.appendingPathComponent("loose-b/encoder.antk")
        for (from, to) in [(a, la), (b, lb)] {
            try FileManager.default.createDirectory(at: to.deletingLastPathComponent(), withIntermediateDirectories: true)
            try FileManager.default.copyItem(at: from, to: to)
        }
        #expect(!RuntimeSelfTestCache.fingerprint(of: la).hasPrefix("sha256:"))
        #expect(RuntimeSelfTestCache.fingerprint(of: la) == RuntimeSelfTestCache.fingerprint(of: lb))
        // Replaced after the manifest was written: the recorded sha no longer speaks for it.
        try FileManager.default.setAttributes([.modificationDate: Date().addingTimeInterval(3600)], ofItemAtPath: a.path)
        #expect(!RuntimeSelfTestCache.fingerprint(of: a).hasPrefix("sha256:"))
    }

    /// F19: an approximate output just under its floor keeps an entry whose last kept result is a pass, at its recheck,
    /// and fails one with none: the choice doesn't flip on a recheck that lands a hair under the floor.
    @Test func aRecheckJustUnderTheFloorKeepsAKeptPass() throws {
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: dir) }
        let floor = 0.98, a = [Float(1), 0], near = [Float(1), 0.21], far = [Float(1), 0.3]
        #expect(RuntimePolicy.Numerics.approximate.check(a, a, tolerance: floor) == .passed)
        if case .nearFloor = RuntimePolicy.Numerics.approximate.check(near, a, tolerance: floor) {} else { Issue.record("near") }
        if case .mismatch = RuntimePolicy.Numerics.approximate.check(far, a, tolerance: floor) {} else { Issue.record("far") }
        if case .mismatch = RuntimePolicy.Numerics.exact.check(near, a, tolerance: floor) {} else { Issue.record("exact") }

        let device = RuntimeDevice(backend: "vulkan", vendor: 0x10de, device: 1, name: "g", driverName: "d", driverVersion: 1,
                                   uuid: Array(repeating: 1, count: 16))
        let gpu = RuntimePolicy.Entry(id: "g", backend: .init("vulkan"), numerics: .approximate, tolerance: floor, evidence: "e.md")
        let policy = RuntimePolicy(preferences: [.init(deviceClass: .init(id: "c", vendor: 0x10de), entries: [gpu, .antCPU])])
        let setup = RuntimeSelectionSetup(model: "m", revision: "v1", sdk: "6.0.1", directory: dir)
        func load(_ verdict: RuntimeCheck) -> String? {
            let s = RuntimeSelect.run(setup, policy: policy, device: device, faults: .init(), open: { $0.id },
                                      check: { e, _ in e.id == "g" ? verdict : .passed }, close: { _ in })
            if case .selected(let e, _, _) = s { return e.id }
            return nil
        }
        // Never passed: just under the floor is a mismatch.
        #expect(load(.nearFloor("x")) == "ant-cpu")
        try FileManager.default.removeItem(at: dir.appendingPathComponent("selftest.json"))
        // Passed, served until the recheck, then rechecked just under the floor: the pass stands.
        #expect(load(.passed) == "g")
        for _ in 0..<RuntimeSelfTestCache.recheckEvery { #expect(load(.mismatch("not run")) == "g") }
        #expect(load(.nearFloor("x")) == "g")
        // Well under it, a recheck fails the entry.
        for _ in 0..<RuntimeSelfTestCache.recheckEvery { _ = load(.passed) }
        #expect(load(.mismatch("x")) == "ant-cpu")
    }
}
#endif
