import DesertAnt
import Foundation
import Testing
import TestSupport
@testable import Inference
@testable import Voz

/// The app's compute units and the compiled policy: .cpuOnly binds a policy that runs only the CPU kernels, and the
/// compiled policy runs vulkan.exact only on the RTX 5090, the one class with gate evidence, judged by a cosine floor.
/// Past the GPU entries every platform runs the CPU kernels, Windows included.
@Suite(.isolatedSelection) struct VozRuntimePolicyTests {
    static let byDefault = "ant-cpu"

    static let units: [ComputeUnits] = [.all, .cpuOnly, .cpuAndGPU, .cpuAndNPU]

    /// .cpuOnly binds a policy that runs only the CPU kernels, whatever policy was bound before. Every other value keeps
    /// the bound or active policy, which already runs a GPU first where one passes off Apple platforms.
    @Test func cpuOnlyRunsOnlyTheCPUKernelsAndEveryOtherValueThePolicy() {
        let p = VozModel.runtimePolicy(computeUnits: .cpuOnly)
        #expect(p == .defaultOnly)
        #expect(p?.runsOnlyDefault == true)
        #expect(p?.defaultEntry == .antCPU)
        for u in Self.units where u != .cpuOnly { #expect(VozModel.runtimePolicy(computeUnits: u) == nil, "\(u)") }
        let bound = VozModel.runtimePolicy
        VozModel.$runtimePolicyOverride.withValue(bound) {
            #expect(VozModel.withComputeUnits(.cpuOnly) { VozModel.activeRuntimePolicy } == .defaultOnly)
            for u in Self.units where u != .cpuOnly {
                #expect(VozModel.withComputeUnits(u) { VozModel.activeRuntimePolicy } == bound, "\(u)")
            }
        }
    }

    /// The deprecated useGPU maps exactly: true to .all, false to .cpuOnly.
    @available(*, deprecated)
    @Test func useGPUMapsToAllAndCPUOnly() {
        #expect(VozModel.runtimePolicy(useGPU: false) == VozModel.runtimePolicy(computeUnits: .cpuOnly))
        #expect(VozModel.runtimePolicy(useGPU: true) == VozModel.runtimePolicy(computeUnits: .all))
        VozModel.$runtimePolicyOverride.withValue(VozModel.runtimePolicy) {
            #expect(VozModel.runtimePolicy(useGPU: true) == VozModel.runtimePolicy)
            #expect(VozModel.runtimePolicy(useGPU: false) == .defaultOnly)
        }
    }

    #if canImport(CoreML)
    /// On Apple platforms .all and .cpuAndNPU load the encoder on Voz's own Core ML order, the Neural Engine first. The
    /// GPU preference tries the GPU first, then that same order. .cpuOnly opens the CPU alone.
    @Test func eachValuePicksItsCoreMLOrder() {
        let model = VozModel.coreMLPolicy
        #expect(CoreMLPolicy.policy(.all, model: model) == model)
        #expect(CoreMLPolicy.policy(.cpuAndNPU, model: model) == model)
        #expect(CoreMLPolicy.policy(.cpuAndGPU, model: model).preferences[0].entries.map(\.id)
                == ["coreml-cpuAndGPU", "coreml-cpuAndNeuralEngine", "coreml-cpuOnly"])
        #expect(CoreMLPolicy.policy(.cpuAndGPU, model: model).defaultEntry == model.defaultEntry)
        #expect(CoreMLPolicy.policy(.cpuOnly, model: model).preferences[0].entries.map(\.id) == ["coreml-cpuOnly"])
    }
    #endif

    /// With no NPU path off Apple platforms, .cpuAndNPU loads as .all; Apple platforms keep the Neural Engine.
    @Test func anNPUPreferenceWithNoPathLoadsAsAll() {
        #if canImport(CoreML)
        #expect(ComputeUnits.cpuAndNPU.onThisPlatform(model: VozModel.id) == .cpuAndNPU)
        #else
        #expect(ComputeUnits.cpuAndNPU.onThisPlatform(model: VozModel.id) == .all)
        #endif
    }

    // Runtime selection isn't built for wasm (Sources/Inference/RuntimeSelect.swift).
    #if !canImport(Darwin) && !os(WASI)
    /// A backend that lists the RTX 5090 and counts its listings.
    enum Listing5090: AntGPUBackend {
        static let id = "vulkan"
        nonisolated(unsafe) static var listed = 0
        static func devices() -> Result<[AntGPUDeviceInfo], Error> { listed += 1; return .success([VozRuntimePolicyTests.rtx5090]) }
        static func open(device: AntGPUDeviceInfo, entry: RuntimePolicy.Entry, files: AntModelFiles) throws -> AntGPUOpened {
            throw AntGPUError.deviceLost(processWide: false)
        }
    }

    /// .cpuOnly never lists a device, even under a policy that runs the GPU. The GPU and NPU preferences and .all list
    /// it and pick the RTX 5090, and Voz's GPU plan has no GPU under .cpuOnly.
    @Test func cpuOnlyNeverListsADevice() {
        let setup = RuntimeSelectionSetup(model: VozModel.id, revision: "test", sdk: "test", directory: nil)
        VozModel.$runtimePolicyOverride.withValue(VozModel.runtimePolicy) {
            Listing5090.listed = 0
            let cpu = VozModel.withComputeUnits(.cpuOnly) { VozModel.activeRuntimePolicy }
            #expect(RuntimeSelect.devices(backends: [Listing5090.self], policy: cpu, setup: setup, drivers: { _ in true }).isEmpty)
            #expect(Listing5090.listed == 0)
            for u in Self.units where u != .cpuOnly {
                let p = VozModel.withComputeUnits(u) { VozModel.activeRuntimePolicy }
                #expect(RuntimeSelect.device(backends: [Listing5090.self], policy: p, setup: setup, drivers: { _ in true })?.name
                        == Self.rtx5090.name, "\(u)")
            }
            #expect(Listing5090.listed == 3)
        }
        #if canImport(CAntGPU) && canImport(AntKernels) && (arch(arm64) || arch(x86_64))
        #expect(VozModel.withComputeUnits(.cpuOnly) { AntEncoders.gpuPlan(directory: URL(fileURLWithPath: "/models/voz")) } == nil)
        #endif
    }
    #endif

    static let rtx5090 = RuntimeDevice(backend: "vulkan", vendor: 0x10de, device: 0x2b85, name: "NVIDIA GeForce RTX 5090",
                                       driverName: "NVIDIA", driverVersion: 7, uuid: Array(repeating: 0, count: 16))
    static let arc = RuntimeDevice(backend: "vulkan", vendor: 0x8086, device: 0xe20b, name: "Intel(R) Arc(TM) B580 Graphics",
                                   driverName: "Intel open-source Mesa driver", driverVersion: 7, uuid: Array(repeating: 0, count: 16))
    static let r780m = RuntimeDevice(backend: "vulkan", vendor: 0x1002, device: 0x15bf, name: "AMD Radeon 780M Graphics (RADV PHOENIX)",
                                     driverName: "radv", driverVersion: 7, uuid: Array(repeating: 0, count: 16))

    @Test func theCompiledPolicyRunsVulkanOnlyOnTheRTX5090() throws {
        let p = VozModel.runtimePolicy
        #expect(!p.runsOnlyDefault)
        #expect(p.defaultEntry.id == Self.byDefault)
        let plan = p.plan(for: Self.rtx5090)
        #expect(plan.entries.map(\.id) == ["vulkan.exact", Self.byDefault])
        let e = try #require(plan.entries.first)
        #expect(e.numerics == .approximate && e.tolerance == VozModel.vulkanCosine)
        #expect(e.evidence == "docs/notes/voz-gpu-gate/vulkan-rtx5090.md")
        // Every other Vulkan entry ships off with no evidence, so the 780M, the Xclipse and an uncataloged GPU get the CPU.
        for pref in p.preferences where !["nvidia-rtx5090", "nvidia-h200", "nvidia-a100", "nvidia-a40", "nvidia-l4",
                                          "intel-arc-140v", "amd-radeon-820m"].contains(pref.deviceClass.id) {
            #expect(pref.entries.allSatisfy { $0 == p.defaultEntry || ($0.state == .off && $0.evidence == nil && $0.numerics == .approximate) })
        }
        #expect(p.plan(for: Self.r780m).entries.map(\.id) == [Self.byDefault])
        #expect(p.plan(for: Self.arc).entries.map(\.id) == [Self.byDefault])
        // Devices are listed only where a gated class's driver is installed: NVIDIA's, and on Windows Intel's and AMD's
        // for the Arc 140V and the Radeon 820M.
        #if os(Windows)
        #expect(Set(p.runnableVendors(backend: "vulkan")) == [0x10de, 0x8086, 0x1002])
        #else
        #expect(p.runnableVendors(backend: "vulkan") == [0x10de])
        #endif
        #expect(p.runnableVendors(backend: "cuda") == [0x10de])
        #if !os(Linux) && !os(Windows)
        #expect(RuntimeDrivers.present(vendor: 0x10de) == false)
        #endif
    }

    static func cuda(_ name: String, _ cc: [Int]) -> RuntimeDevice {
        RuntimeDevice(backend: "cuda", vendor: 0x10de, computeCapability: cc, name: name, driverName: "NVIDIA", driverVersion: 12090,
                      uuid: Array(repeating: 1, count: 16))
    }

    /// cuda.lut runs on the H200, the RTX 5090, the A100, the A40 and the L4, approximate at its canary's floor with their
    /// gate results; an H100 and the other Ampere and Ada parts get the CPU kernels, and the H200's Vulkan device matches
    /// no class.
    @Test func theCompiledPolicyRunsCUDAOnTheGatedClasses() throws {
        let p = VozModel.runtimePolicy
        let plan = p.plan(for: Self.cuda("NVIDIA H200", [9, 0]))
        #expect(plan.deviceClass == "nvidia-h200" && plan.entries.map(\.id) == ["cuda.lut", Self.byDefault])
        let e = try #require(plan.entries.first)
        #expect(e.backend.id == "cuda" && e.backend.options.isEmpty)
        #expect(e.numerics == .approximate && e.tolerance == VozModel.cudaCosine)
        #expect(e.evidence == "docs/notes/voz-gpu-gate/cuda-lut-h200.md")
        let rtx = p.plan(for: Self.cuda("NVIDIA GeForce RTX 5090", [12, 0])).entries
        #expect(rtx.map(\.id) == ["cuda.lut", Self.byDefault] && rtx[0].evidence == "docs/notes/voz-gpu-gate/cuda-lut-rtx5090.md")
        #expect(p.plan(for: Self.cuda("NVIDIA H100 80GB HBM3", [9, 0])).entries.map(\.id) == [Self.byDefault])
        // The names CUDA gives each A100 SKU.
        for name in ["NVIDIA A100-SXM4-40GB", "NVIDIA A100-SXM4-80GB", "NVIDIA A100-PCIE-40GB", "NVIDIA A100 80GB PCIe"] {
            let a100 = p.plan(for: Self.cuda(name, [8, 0]))
            #expect(a100.deviceClass == "nvidia-a100" && a100.entries.map(\.id) == ["cuda.lut", Self.byDefault], "\(name)")
            #expect(a100.entries.first?.evidence == "docs/notes/voz-gpu-gate/cuda-lut-a100.md")
        }
        for (name, cc, id) in [("NVIDIA A40", [8, 6], "a40"), ("NVIDIA L4", [8, 9], "l4")] {
            let plan = p.plan(for: Self.cuda(name, cc))
            #expect(plan.deviceClass == "nvidia-\(id)" && plan.entries.map(\.id) == ["cuda.lut", Self.byDefault], "\(name)")
            #expect(plan.entries.first?.evidence == "docs/notes/voz-gpu-gate/cuda-lut-\(id).md")
        }
        // No capability-wide class: the other compute capability 8.x parts, among them the ones whose names hold the A40's
        // or the L4's, and a gated name with the wrong capability.
        for (name, cc) in [("NVIDIA A30", [8, 0]), ("NVIDIA A800-SXM4-80GB", [8, 0]), ("NVIDIA A10", [8, 6]), ("NVIDIA RTX A4000", [8, 6]),
                           ("NVIDIA RTX A400", [8, 6]), ("NVIDIA L40", [8, 9]), ("NVIDIA L40S", [8, 9]), ("NVIDIA L20", [8, 9]),
                           ("NVIDIA GeForce RTX 4090", [8, 9]), ("NVIDIA A100 80GB PCIe", [8, 6]), ("NVIDIA A40", [8, 9]),
                           ("NVIDIA L4", [8, 6])] {
            #expect(p.plan(for: Self.cuda(name, cc)).entries.map(\.id) == [Self.byDefault], "\(name)")
        }
        var vulkanH200 = Self.rtx5090; vulkanH200.name = "NVIDIA H200"
        #expect(p.plan(for: vulkanH200).deviceClass == nil)
    }

    // Selection is not built for wasm, which never selects a runtime.
    #if !os(WASI)
    /// Selection with the compiled policy and a canary judged as the GPU encoder judges it, by the entry's numerics.
    func select(_ device: RuntimeDevice, gpu: [Float]) -> (String?, [String]) {
        final class Opened: @unchecked Sendable { var ids: [String] = [] }
        let reference = Self.canary, opened = Opened()
        let r = RuntimeSelect.run(.init(model: "voz", revision: "test", sdk: "test", directory: nil),
                                  policy: VozModel.runtimePolicy, device: device, faults: .init(),
                                  open: { e in opened.ids.append(e.id); return e.id },
                                  check: { e, _ in
                                      if e == VozModel.runtimePolicy.defaultEntry { return .passed }
                                      return e.numerics.mismatch(gpu, reference, tolerance: e.tolerance ?? 1).map { .mismatch($0) } ?? .passed
                                  },
                                  close: { _ in })
        switch r {
        case .selected(let e, _, _), .keptDefault(let e, _, _): return (e.id, opened.ids)
        default: return (nil, opened.ids)
        }
    }

    static let canary: [Float] = (0..<4096).map { Float(sin(Double($0) * 0.37)) }

    @Test func anUncatalogedDeviceWithAByteIdenticalCanaryStaysOnTheCPU() {
        #expect(select(Self.arc, gpu: Self.canary) == (Self.byDefault, [Self.byDefault]))
        #expect(select(Self.r780m, gpu: Self.canary) == (Self.byDefault, [Self.byDefault]))
    }

    @Test func theRTX5090WithACanaryInsideToleranceRunsVulkan() {
        // Not the CPU's bits, but a cosine well over the floor: approximate numerics pass it.
        let near = Self.canary.enumerated().map { $1 + ($0 % 7 == 0 ? 1e-4 : 0) }
        #expect(near != Self.canary)
        #expect(select(Self.rtx5090, gpu: near) == ("vulkan.exact", ["vulkan.exact"]))
    }

    @Test func theRTX5090WithACanaryOutsideToleranceFallsBack() {
        let far = Self.canary.enumerated().map { $1 + Float(cos(Double($0) * 1.9)) }
        #expect(RuntimePolicy.Numerics.cosine(far, Self.canary) < VozModel.vulkanCosine)
        #expect(select(Self.rtx5090, gpu: far) == (Self.byDefault, ["vulkan.exact", Self.byDefault]))
        let nan = Self.canary.map { _ in Float.nan }
        #expect(select(Self.rtx5090, gpu: nan) == (Self.byDefault, ["vulkan.exact", Self.byDefault]))
    }
    #endif

    /// VOZ_GPU_POLICY can't turn a GPU entry on in a release build (the 780M stays on the CPU kernels); debug and bench
    /// builds take it whole.
    @Test func anEnvironmentPolicyTurnsNothingOnInARelease() {
        var everyOn = VozModel.runtimePolicy
        for i in everyOn.preferences.indices {
            for j in everyOn.preferences[i].entries.indices { everyOn.preferences[i].entries[j].state = .on }
        }
        let p = VozModel.policy(compiled: VozModel.runtimePolicy, environment: everyOn)
        #if DEBUG || DESERTANT_BENCH
        #expect(p == everyOn)
        #else
        #expect(p == VozModel.runtimePolicy)
        #expect(p.plan(for: Self.r780m).entries.map(\.id) == [Self.byDefault])
        #endif
    }

    #if os(Windows)
    static let arc140v = RuntimeDevice(backend: "vulkan", vendor: 0x8086, device: 0x64a0, name: "Intel(R) Arc(TM) 140V GPU (16GB)",
                                       driverName: "Intel Corporation", driverVersion: 7, uuid: Array(repeating: 4, count: 16))
    static let r820m = RuntimeDevice(backend: "vulkan", vendor: 0x1002, device: 0x1114, name: "AMD Radeon(TM) 820M Graphics",
                                     driverName: "AMD proprietary driver", driverVersion: 7, uuid: Array(repeating: 5, count: 16))

    /// The Arc 140V and the Radeon 820M run vulkan.exact with their layouts first, then the CPU kernels, the default on
    /// Windows as everywhere.
    @Test func windowsRunsTheArc140VAndThe820MOnVulkanThenTheCPUKernels() throws {
        let p = VozModel.runtimePolicy
        #expect(p.defaultEntry == .antCPU)
        for (d, id, batch, gpuSlots, cpuSlots) in [(Self.arc140v, "intel-arc-140v", 8, nil, nil), (Self.r820m, "amd-radeon-820m", 2, 4, 3)] {
            let gated = p.plan(for: d).entries
            #expect(gated.map(\.id) == ["vulkan.exact", "ant-cpu"], "\(id)")
            #expect(gated.first?.layout.batch == batch && gated.first?.layout.gpuSlots == gpuSlots && gated.first?.layout.cpuSlots == cpuSlots,
                    "\(id)")
            #expect(gated.first?.layout.product == (id == "intel-arc-140v" ? "e9" : nil), "\(id)")
        }
    }
    #endif

    /// The move once the planned GPU's open settled without a GPU: the CPU kernels rebuilt with their own layout (not
    /// left in the failed GPU's), nothing fetched, logged, and the entry named for selection's outcomes. Nothing moves
    /// while the GPU may still open, the move is tried once, and a rebuild that fails leaves the CPU kernels encoding.
    @Test func aFailedGPUMovesToTheCPUKernels() {
        final class State: @unchecked Sendable { var failed = false, rebuilds = 0, breaks = false }
        final class Lines: @unchecked Sendable { let lock = NSLock(); var lines: [String] = [], moved: [String] = [] }
        struct Broken: Error, CustomStringConvertible { var description: String { "broken" } }
        let lines = Lines()
        func move(_ state: State) -> GPUFallThrough<Int> {
            .after(gpuFailed: { state.failed },
                   cpuKernels: { state.rebuilds += 1; if state.breaks { throw Broken() }; return 3 },
                   say: { line in lines.lock.withLock { lines.lines.append(line) } },
                   moved: { entry in lines.lock.withLock { lines.moved.append(entry.id) } })
        }
        let gpu = State()
        var g = move(gpu)
        #expect(g.take() == nil && gpu.rebuilds == 0)
        gpu.failed = true
        #expect(g.take() == 3 && g.take() == nil && gpu.rebuilds == 1)

        let broken = State()
        broken.failed = true; broken.breaks = true
        var b = move(broken)
        #expect(b.take() == nil && b.take() == nil && broken.rebuilds == 1)

        let head = "The GPU the policy picked didn't open, so the CPU kernels run Voz from now on"
        #expect(lines.lock.withLock { lines.lines } == [head + ".", head + "; they keep the GPU's layout, since rebuilding them failed (broken)."])
        #expect(lines.lock.withLock { lines.moved } == ["ant-cpu", "ant-cpu"])
    }

    #if !os(WASI)
    /// Selection keeps its files somewhere on every platform, not only where the app passed a cache directory. Run
    /// with DAL_SELECTION_DIR unset for this test alone, whatever the process's environment holds.
    @Test func theSelectionDirectoryFallsBackToTheModelStoresCache() throws {
        let d = try RuntimeSelect.$selectionDirectoryOverride.withValue("") {
            try #require(VozModel.selectionDirectory(modelDirectory: URL(fileURLWithPath: "/models/voz")))
        }
        #expect(d.path.hasSuffix("desertant/selection"))
    }
    #endif

    /// A VOZ_GPU_POLICY that doesn't parse leaves the compiled policy and says why in a warning, so a typo is never
    /// silent; one without a blocklist parses.
    @Test func aPolicyOverrideThatDoesNotParseIsIgnoredWithAWarning() throws {
        final class Seen: @unchecked Sendable { let lock = NSLock(); var lines: [String] = [] }
        let seen = Seen()
        Log.handler = { level, source, message in
            guard level == .warning, message.hasPrefix("VOZ_GPU_POLICY") else { return }
            seen.lock.withLock { seen.lines.append(source + ": " + message) }
        }
        defer { Log.handler = nil }
        #expect(VozModel.environmentPolicy(#"{"preferences":[]}"#) == RuntimePolicy())
        #expect(seen.lock.withLock { seen.lines }.isEmpty)
        #expect(VozModel.environmentPolicy(#"{"preferences": 1}"#) == nil)
        #if os(WASI)
        // No file read on WASI, whose runtime refuses blocking IO.
        let expected = 1
        #else
        #expect(VozModel.environmentPolicy("/no/such/policy.json") == nil)
        let expected = 2
        #endif
        let lines = seen.lock.withLock { seen.lines }
        #expect(lines.count == expected && lines.allSatisfy { $0.hasPrefix("voz: VOZ_GPU_POLICY is ignored, so the compiled policy runs: ") },
                "\(lines)")
    }
}
