#if !os(WASI)
import Foundation
import Testing
@testable import Inference

/// cuda.q was called cuda.exact. Everything written under the old name (a forced policy, a signed overlay, a kept
/// self-test result, an outcome row) reads as cuda.q, so a cache from before the rename keeps its results.
struct RenamedEntryTests {
    @Test func aPolicyEntryUnderTheOldNameReadsAsCudaQ() throws {
        let json = #"""
        {"preferences":[{"deviceClass":{"id":"nvidia-rtx5090","vendor":4318,"nameContains":"RTX 5090"},
          "entries":[{"id":"cuda.exact","backend":{"id":"cuda","options":{"numerics":"lin=q"}},"numerics":"approximate",
                      "tolerance":0.98,"layout":{"batch":8,"cpuSlots":0,"streams":2},"state":"on","evidence":"test"},
                     {"id":"ant-cpu","backend":{"id":"ant-cpu","options":{}},"numerics":"exact","layout":{},"state":"on"}]}]}
        """#
        let p = try JSONDecoder().decode(RuntimePolicy.self, from: Data(json.utf8))
        #expect(p.preferences[0].entries.map(\.id) == ["cuda.q", "ant-cpu"])
        // Written back, it carries the new name only.
        let again = try JSONDecoder().decode(RuntimePolicy.self, from: try JSONEncoder().encode(p))
        #expect(again == p)
        #expect(!String(decoding: try JSONEncoder().encode(p), as: UTF8.self).contains("cuda.exact"))
    }

    @Test func anOverlayUnderTheOldNameReadsAsCudaQ() throws {
        let payload = Array(#"{"sdkVersion":"6.0.1","revision":"v0.7.0","expires":4102444800,"disable":["cuda.exact"],"enable":["cuda.exact","vulkan.exact"],"block":[]}"#.utf8)
        let o = try #require(RuntimeOverlay.verified(payload: payload, signature: [], verify: { _, _ in true }))
        #expect(o.disable == ["cuda.q"] && o.enable == ["cuda.q", "vulkan.exact"])
    }

    @Test func anOutcomeRowUnderTheOldNameReadsAsCudaQ() throws {
        let row = try JSONDecoder().decode(RuntimeOutcomeLog.Row.self, from: Data(
            #"{"model":"voz","deviceClass":"nvidia-rtx5090","entry":"cuda.exact","result":"passed","count":3,"last":1}"#.utf8))
        #expect(row.entry == "cuda.q" && row.count == 3)
    }

    @Test func aSelfTestResultKeptUnderTheOldNameIsCudaQs() throws {
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent("renamed-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: dir) }
        let device = RuntimeDevice(backend: "cuda", vendor: 0x10de, device: 0x2b85, name: "NVIDIA GeForce RTX 5090", driverName: "NVIDIA",
                                   driverVersion: 7, driverBuild: "595.91", uuid: Array(0..<16))
        let old = RuntimeSelfTestCache.key(device: device, model: "voz", revision: "v0.7.0", entry: "cuda.exact", graphs: "")
        let new = RuntimeSelfTestCache.key(device: device, model: "voz", revision: "v0.7.0", entry: "cuda.q", graphs: "")
        let lut = RuntimeSelfTestCache.key(device: device, model: "voz", revision: "v0.7.0", entry: "cuda.lut", graphs: "")
        let url = dir.appendingPathComponent("selftest.json")
        let file: [String: Any] = ["format": RuntimeSelfTestCache.format, "sdk": "6.0.1",
                                   "entries": [old: ["passed": true, "loads": 2], lut: ["passed": false, "loads": 1]]]
        try JSONSerialization.data(withJSONObject: file).write(to: url)
        var cache = RuntimeSelfTestCache(url: url, sdk: "6.0.1")
        #expect(cache.lastPassed(new) && !cache.lastPassed(old))
        #expect(cache.result(lut) == false)
        // A result under the new name wins over one kept under the old.
        let both: [String: Any] = ["format": RuntimeSelfTestCache.format, "sdk": "6.0.1",
                                   "entries": [old: ["passed": true, "loads": 2], new: ["passed": false, "loads": 1]]]
        try JSONSerialization.data(withJSONObject: both).write(to: url)
        #expect(!RuntimeSelfTestCache(url: url, sdk: "6.0.1").lastPassed(new))
    }
}
#endif
