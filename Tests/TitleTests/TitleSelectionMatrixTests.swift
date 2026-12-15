import Foundation
import Testing
import TestSupport
@testable import Inference
@testable import Title

/// Title's selection as a matrix: compute units by device class, and the gates on the Metal, CUDA and Vulkan entries.
/// A test whose name starts with a finding id fails at b0372933 and proves that finding of the selection audit; every
/// other test pins a rule that holds today. The rules are listed in Tests/InferenceTests/SelectionMatrixTests.swift.
@Suite(.isolatedSelection) struct TitleSelectionMatrixTests {
    static func metal(family: UInt32, os: UInt32) -> RuntimeDevice {
        RuntimeDevice(backend: "metal", vendor: 0x106b, device: family, name: "Apple GPU \(family)", driverName: "Metal",
                      driverVersion: os, uuid: Array(repeating: 1, count: 16))
    }

    /// Rule 2: .cpuOnly is the one value that keeps every GPU off; .cpuAndNPU has no NPU path and loads as .all.
    @Test func cpuOnlyIsTheOnlyValueThatKeepsTheGPUOff() {
        let cpuOnly: [ComputeUnits: Bool] = [.all: false, .cpuOnly: true, .cpuAndGPU: false, .cpuAndNPU: false]
        for (u, off) in cpuOnly { #expect((u.withoutNPUPath(model: TitleModel.id) == .cpuOnly) == off, "\(u)") }
        #expect(RuntimePolicy.defaultOnly.runsOnlyDefault)
        #expect(!TitleModel.runtimePolicy.runsOnlyDefault)
    }

    /// The measured Apple families run metal.q4 on an OS the gate ran: Apple7 (M1) to Apple11 (M6).
    @Test(arguments: [UInt32(1007), 1008, 1009, 1010, 1011])
    func everyMeasuredAppleFamilyRunsMetal(family: UInt32) {
        let p = RuntimePolicy(preferences: [.init(deviceClass: TitleModel.appleGPUs, entries: [TitleModel.metalQ4, .antCPU])], fallback: .antCPU)
        #expect(p.plan(for: Self.metal(family: family, os: 2602)).entries.map(\.id) == ["metal.q4", "ant-cpu"])
        #expect(p.plan(for: Self.metal(family: 1006, os: 2602)).entries.map(\.id) == ["ant-cpu"])
    }

    // Runtime selection isn't built for wasm (Sources/Inference/RuntimeSelect.swift).
    #if !os(WASI)
    /// F13, as ruled: the Apple class names the lowest family and no ceiling, family or OS: a family released after the
    /// gate (Apple12 and on) and any later OS get metal.q4, with the load-time self-test as their only gate: the entry
    /// runs where it passes and the CPU kernels where it gives wrong output.
    @Test func F13_anAppleFamilyOrOSNoGateMeasuredRunsMetalOnlyWhereItsSelfTestPasses() {
        let p = RuntimePolicy(preferences: [.init(deviceClass: TitleModel.appleGPUs, entries: [TitleModel.metalQ4, .antCPU])], fallback: .antCPU)
        #expect(TitleModel.appleGPUs.maxDriverVersion == nil)
        for d in [Self.metal(family: 1012, os: 2602), Self.metal(family: 1011, os: 3100)] {
            #expect(p.plan(for: d).entries.map(\.id) == ["metal.q4", "ant-cpu"], "\(d.device ?? 0) \(d.driverVersion)")
            for passes in [true, false] {
                var checked: [String] = []
                let s = RuntimeSelect.run(RuntimeSelectionSetup(model: TitleModel.id, revision: "test", sdk: "test", directory: nil),
                                          policy: p, device: d, faults: .init(), open: { $0.id },
                                          check: { e, _ in checked.append(e.id); return e.id == "metal.q4" && !passes ? .mismatch("x") : .passed },
                                          close: { _ in })
                guard case .selected(let e, _, _) = s else { Issue.record("\(s)"); continue }
                #expect(checked.first == "metal.q4")
                #expect(e.id == (passes ? "metal.q4" : "ant-cpu"), "self-test passes: \(passes)")
            }
        }
    }
    #endif

    /// F13, as ruled, for every class Title's compiled policy turns a GPU on for (the Apple families on Apple platforms,
    /// the CUDA and Vulkan classes elsewhere): none bounds the driver, so a later driver gets the class's entries and the
    /// load-time self-test decides, as it does for a later family.
    @Test func F13_noTitleClassBoundsTheDriver() {
        for pref in TitleModel.runtimePolicy.preferences where pref.entries.contains(where: { !$0.backend.isCPU && $0.state == .on }) {
            #expect(pref.deviceClass.maxDriverVersion == nil, "\(pref.deviceClass.id)")
        }
    }

    #if !canImport(Metal)
    /// F4: the RTX 5090 class matches by a piece of the name, so the RTX 5090 Laptop GPU and the RTX 5090 D get cuda.q4,
    /// which only the desktop RTX 5090 was gated on (docs/notes/title-cuda/rtx5090.md).
    @Test func F4_aPartNoGateMeasuredGetsOnlyTheCPUKernels() {
        for name in ["NVIDIA GeForce RTX 5090 Laptop GPU", "NVIDIA GeForce RTX 5090 D"] {
            let d = RuntimeDevice(backend: "cuda", vendor: 0x10de, computeCapability: [12, 0], name: name, driverName: "NVIDIA",
                                  driverVersion: 12090, uuid: Array(repeating: 1, count: 16))
            #expect(TitleModel.runtimePolicy.plan(for: d).entries.map(\.id) == ["ant-cpu"], "\(name)")
        }
    }
    #endif
}

#if canImport(CAntCUDAFake) && !os(Android)
import CAntCUDAFake

// In TitleCUDATests' own suite, which is serialized: the fake's mode is process-wide.
extension TitleCUDATests {
    /// F9: Title's CUDA selection runs outside RuntimeSelect: no kept result (the self-test runs on every load), no
    /// deadline on the open or the self-test, no outcome row.
    @Test func F9_aCUDASelfTestThatPassedIsKeptForTheNextLoad() throws {
        let root = FileManager.default.temporaryDirectory.appendingPathComponent("title-sel-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: root) }
        let path = root.appendingPathComponent(TitleModel.antKernels).path
        var references = 0
        for _ in 0..<2 {
            let g = TitleCUDA.select(policy: Self.on(), path: path, context: 0, selfTestPrompt: Self.prompt,
                                     reference: { references += 1; return Self.reference() },
                                     library: { try Self.fake(Int32(ACS_FAKE_OK)) })
            #expect(g != nil)
            g?.close()
        }
        #expect(references == 1, "the self-test ran on \(references) loads")
        let dir = try #require(RuntimeSelect.directory(cacheRoot: root))
        #expect(FileManager.default.fileExists(atPath: dir.appendingPathComponent("selftest.json").path))
    }

    #if !canImport(Darwin)
    /// F9: cuda.q4's open and self-test run with no crash marker in place, so a driver that takes the process down there
    /// does so on every launch; Voz's entries and Title's Vulkan entry are guarded (guardEntries).
    @Test func F9_aCUDAOpenAndSelfTestRunUnderTheCrashGuard() throws {
        let root = FileManager.default.temporaryDirectory.appendingPathComponent("title-guard-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: root) }
        let dir = try #require(RuntimeSelect.directory(cacheRoot: root))
        var markers: [String] = []
        let g = TitleCUDA.select(policy: Self.on(), path: root.appendingPathComponent(TitleModel.antKernels).path, context: 0,
                                 selfTestPrompt: Self.prompt,
                                 reference: {
                                     markers = ((try? FileManager.default.contentsOfDirectory(atPath: dir.path)) ?? [])
                                         .filter { $0.hasPrefix("opening-") }
                                     return Self.reference()
                                 },
                                 library: { try Self.fake(Int32(ACS_FAKE_OK)) })
        g?.close()
        #expect(!markers.isEmpty, "no crash marker during cuda.q4's self-test")
    }
    #endif
}
#endif
