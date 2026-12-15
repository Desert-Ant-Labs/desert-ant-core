import DesertAnt
import Foundation
import Testing
import TestSupport
@testable import Inference
@testable import Voz

/// Voz's selection as a matrix: compute units by device class by platform, the Windows classes, and
/// the policy's gates. A test whose name starts with a finding id (F1, F4, ...) fails at b0372933 and proves that
/// finding of the selection audit; every other test pins a rule that holds today. The rules are listed in
/// Tests/InferenceTests/SelectionMatrixTests.swift.
@Suite(.isolatedSelection) struct VozSelectionMatrixTests {
    static let byDefault = "ant-cpu"
    static let units: [ComputeUnits] = [.all, .cpuOnly, .cpuAndGPU, .cpuAndNPU]

    static func cuda(_ name: String, _ cc: [Int], uuid: UInt8 = 1) -> RuntimeDevice {
        RuntimeDevice(backend: "cuda", vendor: 0x10de, computeCapability: cc, name: name, driverName: "NVIDIA", driverVersion: 12090,
                      uuid: Array(repeating: uuid, count: 16))
    }
    static func vulkan(_ vendor: UInt32, _ device: UInt32, _ name: String) -> RuntimeDevice {
        RuntimeDevice(backend: "vulkan", vendor: vendor, device: device, name: name, driverName: "driver", driverVersion: 7,
                      uuid: Array(repeating: 2, count: 16))
    }

    /// Each device class the compiled policy names, one unknown GPU, and what each gets under .all.
    static let classes: [(RuntimeDevice, [String])] = [
        (cuda("NVIDIA GeForce RTX 5090", [12, 0]), ["cuda.lut", byDefault]),
        (vulkan(0x10de, 0x2b85, "NVIDIA GeForce RTX 5090"), ["vulkan.exact", byDefault]),
        (cuda("NVIDIA H200", [9, 0]), ["cuda.lut", byDefault]),
        (cuda("NVIDIA A100-SXM4-80GB", [8, 0]), ["cuda.lut", byDefault]),
        (cuda("NVIDIA A40", [8, 6]), ["cuda.lut", byDefault]),
        (cuda("NVIDIA L4", [8, 9]), ["cuda.lut", byDefault]),
        (vulkan(0x1002, 0x15bf, "AMD Radeon 780M Graphics (RADV PHOENIX)"), [byDefault]),
        (vulkan(0x144d, 0x1, "Samsung Xclipse 960"), [byDefault]),
        (cuda("NVIDIA H100 80GB HBM3", [9, 0]), [byDefault]),
        (vulkan(0x13b5, 0x1, "Mali-G715"), [byDefault]),
    ] + windowsClasses
    #if os(Windows)
    static let windowsClasses: [(RuntimeDevice, [String])] = [
        (vulkan(0x8086, 0x64a0, "Intel(R) Arc(TM) 140V GPU (16GB)"), ["vulkan.exact", byDefault]),
        (vulkan(0x1002, 0x1114, "AMD Radeon(TM) 820M Graphics"), ["vulkan.exact", byDefault]),
    ]
    #else
    static let windowsClasses: [(RuntimeDevice, [String])] = []
    #endif

    /// Rules 1, 2 and 6 for every value of the compute units on every device class: .cpuOnly runs the CPU kernels alone
    /// everywhere; .all and both preferences run the class's gated entries first, then the default; an unknown GPU and
    /// a class whose entries ship off run the default alone.
    @Test(arguments: units)
    func eachComputeUnitsValueOnEachDeviceClass(units: ComputeUnits) {
        let p = VozModel.$runtimePolicyOverride.withValue(nil) {
            VozModel.withComputeUnits(units.onThisPlatform(model: VozModel.id)) { VozModel.activeRuntimePolicy }
        }
        for (d, want) in Self.classes {
            #expect(p.plan(for: d).entries.map(\.id) == (units == .cpuOnly ? ["ant-cpu"] : want), "\(units) \(d.name)")
        }
        #expect(units != .cpuOnly || p.runsOnlyDefault)
    }

    /// F4: classes match by a piece of the name, so parts no gate measured get the gated entries and their layouts: the
    /// RTX 5090 Laptop GPU and the RTX 5090 D through "RTX 5090", the GH200 (Grace Hopper, arm64 Linux) through "H200"
    /// at compute capability 9.0, and a MIG slice of an A100 or an H200 through the whole card's class.
    @Test func F4_aPartNoGateMeasuredGetsOnlyTheDefault() {
        let p = VozModel.runtimePolicy
        for d in [Self.cuda("NVIDIA GeForce RTX 5090 Laptop GPU", [12, 0]), Self.vulkan(0x10de, 0x2c58, "NVIDIA GeForce RTX 5090 Laptop GPU"),
                  Self.cuda("NVIDIA GeForce RTX 5090 D", [12, 0]), Self.cuda("NVIDIA GH200 480GB", [9, 0]),
                  Self.cuda("NVIDIA A100-SXM4-40GB MIG 1g.5gb", [8, 0]), Self.cuda("NVIDIA H200 MIG 1g.18gb", [9, 0])] {
            #expect(p.plan(for: d).entries.map(\.id) == [Self.byDefault], "\(d.name)")
        }
    }

    /// The package's root, for evidence paths.
    static let root = URL(fileURLWithPath: #filePath).deletingLastPathComponent().deletingLastPathComponent().deletingLastPathComponent()

    // A wasm run can't read the evidence files from the repo.
    #if !os(WASI)
    /// F12: an entry is on when its `evidence` string is non-nil; nothing checks the file. Voz's evidence paths
    /// (results/v2/gpu-gate/...) are not in this repository; in voz-training they exist only on the unmerged
    /// feature/gpu-gate branch. Title's (docs/notes/...) resolve.
    @Test func F12_everyEntryThatIsOnHasItsEvidenceCommitted() {
        // The gate notes aren't published, so a checkout without them has nothing to check.
        guard FileManager.default.fileExists(atPath: Self.root.appendingPathComponent("docs/notes/voz-gpu-gate").path) else { return }
        for pref in VozModel.runtimePolicy.preferences {
            for e in pref.entries where !e.backend.isCPU && e.state == .on && e.numerics == .approximate {
                let path = e.evidence ?? "(none)"
                #expect(FileManager.default.fileExists(atPath: Self.root.appendingPathComponent(path).path),
                        "\(pref.deviceClass.id) \(e.id): \(path)")
            }
        }
    }
    #endif

    // Runtime selection isn't built for wasm (Sources/Inference/RuntimeSelect.swift).
    #if !os(WASI)
    /// F13, as ruled: a gated class bounds no driver, so a driver released after the gate gets the class's entries and
    /// the load-time self-test is its only gate: the entry runs where the self-test passes and the default where it
    /// gives wrong output, on that driver as on the measured one.
    @Test func F13_aDriverNoGateMeasuredRunsTheEntryOnlyWhereItsSelfTestPasses() {
        let p = VozModel.runtimePolicy
        for pref in p.preferences where pref.entries.contains(where: { !$0.backend.isCPU && $0.state == .on }) {
            #expect(pref.deviceClass.maxDriverVersion == nil, "\(pref.deviceClass.id)")
        }
        let later = RuntimeDevice(backend: "cuda", vendor: 0x10de, computeCapability: [12, 0], name: "NVIDIA GeForce RTX 5090",
                                  driverName: "NVIDIA", driverVersion: 99_000, uuid: Array(repeating: 5, count: 16))
        #expect(p.plan(for: later).entries.map(\.id) == ["cuda.lut", Self.byDefault])
        for passes in [true, false] {
            var checked: [String] = []
            let s = RuntimeSelect.run(RuntimeSelectionSetup(model: VozModel.id, revision: "test", sdk: "test", directory: nil),
                                      policy: p, device: later, faults: .init(), open: { $0.id },
                                      check: { e, _ in checked.append(e.id); return e.id == "cuda.lut" && !passes ? .mismatch("x") : .passed },
                                      close: { _ in })
            guard case .selected(let e, _, _) = s else { Issue.record("\(s)"); continue }
            #expect(checked.first == "cuda.lut")
            #expect(e.id == (passes ? "cuda.lut" : Self.byDefault), "self-test passes: \(passes)")
        }
    }
    #endif

    // Runtime selection isn't built for wasm or Apple platforms (Sources/Inference/RuntimeSelect.swift).
    #if !canImport(Darwin) && !os(WASI)
    /// F15: with two gated GPUs, selection takes the first one listed, not the faster: an L4 at CUDA ordinal 0 beside an
    /// H200 runs Voz on the L4.
    @Test func F15_twoGatedGPUsPickTheFaster() {
        let setup = RuntimeSelectionSetup(model: VozModel.id, revision: "test", sdk: "test", directory: nil)
        let l4 = Self.cuda("NVIDIA L4", [8, 9], uuid: 3), h200 = Self.cuda("NVIDIA H200", [9, 0], uuid: 4)
        let first = RuntimeSelect.devices(backends: [], policy: VozModel.runtimePolicy, setup: setup, faults: .init(devices: [l4, h200])).first
        #expect(first?.name == "NVIDIA H200", "\(first?.name ?? "none")")
    }
    #endif

    #if canImport(CAntGPU) && canImport(AntKernels) && (os(Linux) || os(Android) || os(Windows)) && (arch(arm64) || arch(x86_64))
    /// F5: the GPU opens in the background while the CPU kernels encode ("cpu-opening"), and takes windows once its
    /// self-test passes. Where the chosen entry is approximate (cuda.lut, vulkan.exact), the same audio on the same
    /// device gives one transcript right after load and another later, by how long the open took. Nothing waits for
    /// the open unless VOZ_GPU_WAIT_SECONDS is set.
    @Test func F5_anApproximateGPUEntryNeverSharesATranscriptWithTheOpeningCPU() {
        let approximate = VozModel.runtimePolicy.preferences.flatMap(\.entries)
            .filter { !$0.backend.isCPU && $0.state == .on && $0.numerics == .approximate }.map(\.id)
        #expect(approximate.isEmpty || GPUOpen.waitSeconds > 0, "\(Set(approximate).sorted()) on, waitSeconds \(GPUOpen.waitSeconds)")
    }
    #endif

}
