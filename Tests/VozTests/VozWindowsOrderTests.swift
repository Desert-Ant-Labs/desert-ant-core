import DesertAnt
import Foundation
import Testing
import TestSupport
@testable import Inference
@testable import Voz

/// Voz's Windows orders with the compiled policy: a gated Ant Kernels GPU first, then the CPU kernels, which is all Voz
/// runs on Windows.
@Suite(.isolatedSelection) struct VozWindowsOrderTests {
    @Test func theCompiledDefaultIsTheCPUKernels() {
        #expect(VozModel.runtimePolicy.defaultEntry == .antCPU)
    }

    #if os(Windows)
    static let arc140v = RuntimeDevice(backend: "vulkan", vendor: 0x8086, device: 0x64a0, name: "Intel(R) Arc(TM) 140V GPU (16GB)",
                                       driverName: "Intel Corporation", driverVersion: 7, uuid: Array(repeating: 4, count: 16))
    static let r820m = RuntimeDevice(backend: "vulkan", vendor: 0x1002, device: 0x1114, name: "AMD Radeon(TM) 820M Graphics",
                                     driverName: "AMD proprietary driver", driverVersion: 7, uuid: Array(repeating: 5, count: 16))
    static let root = URL(fileURLWithPath: #filePath).deletingLastPathComponent().deletingLastPathComponent().deletingLastPathComponent()

    /// The Arc 140V and the Radeon 820M run vulkan.exact with their own layouts, then the CPU kernels; each entry names
    /// committed evidence. A Windows GPU with no class runs the CPU kernels alone.
    @Test func theArc140VAndThe820MRunVulkanThenTheCPUKernels() throws {
        let p = VozModel.runtimePolicy
        for (d, id, layout, evidence) in [(Self.arc140v, "intel-arc-140v", VozModel.arc140VLayout, "docs/notes/voz-gpu-gate/vulkan-arc140v.md"),
                                          (Self.r820m, "amd-radeon-820m", VozModel.radeon820MLayout, "docs/notes/voz-gpu-gate/vulkan-radeon820m.md")] {
            let plan = p.plan(for: d)
            #expect(plan.deviceClass == id && plan.entries.map(\.id) == ["vulkan.exact", "ant-cpu"], "\(id)")
            let e = try #require(plan.entries.first)
            #expect(e.state == .on && e.layout == layout && e.evidence == evidence, "\(id)")
            // The gate notes aren't published, so a checkout without them has nothing to check.
            if FileManager.default.fileExists(atPath: Self.root.appendingPathComponent("docs/notes/voz-gpu-gate").path) {
                #expect(FileManager.default.fileExists(atPath: Self.root.appendingPathComponent(evidence).path), "\(id)")
            }
        }
        var other = Self.arc140v; other.name = "Intel(R) Arc(TM) B580 Graphics"
        #expect(p.plan(for: other).entries.map(\.id) == ["ant-cpu"])
        #expect(Set(p.runnableVendors(backend: "vulkan")) == [0x10de, 0x8086, 0x1002])
    }

    /// Where vulkan.exact fails on the Arc 140V or the Radeon 820M, its open or self-test throwing, its self-test giving
    /// wrong output or hanging past its deadline, selection lands on the CPU kernels, and nothing else is opened.
    @Test(arguments: ["openThrows", "checkThrows", "mismatch", "hang"])
    func aFailedVulkanEntryLandsOnTheCPUKernels(how: String) throws {
        for d in [Self.arc140v, Self.r820m] {
            let dir = FileManager.default.temporaryDirectory.appendingPathComponent("voz-winorder-\(UUID().uuidString)")
            defer { try? FileManager.default.removeItem(at: dir) }
            final class Opened: @unchecked Sendable { let lock = NSLock(); var ids: [String] = [] }
            let opened = Opened(), release = DispatchSemaphore(value: 0)
            defer { release.signal() }
            let s = RuntimeSelect.run(.init(model: VozModel.id, revision: "test", sdk: "test", directory: dir, checkSeconds: 0.2),
                                      policy: VozModel.runtimePolicy, device: d, faults: .init(),
                                      open: { e in
                                          opened.lock.withLock { opened.ids.append(e.id) }
                                          if e.id == "vulkan.exact", how == "openThrows" { throw RuntimeInjectedFault() }
                                          return e.id
                                      },
                                      check: { e, _ in
                                          guard e.id == "vulkan.exact" else { return .passed }
                                          switch how {
                                          case "checkThrows": throw RuntimeInjectedFault()
                                          case "mismatch": return .mismatch("canary")
                                          case "hang": _ = release.wait(timeout: .now() + 3); return .passed
                                          default: return .passed
                                          }
                                      },
                                      close: { _ in })
            switch s {
            case .selected(let e, _, _), .keptDefault(let e, _, _): #expect(e.id == "ant-cpu", "\(d.name) \(how)")
            default: Issue.record("\(d.name) \(how): \(s)")
            }
            #expect(opened.lock.withLock { opened.ids } == ["vulkan.exact", "ant-cpu"], "\(d.name) \(how)")
        }
    }
    #endif
}
