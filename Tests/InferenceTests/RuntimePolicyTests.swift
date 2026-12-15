import Foundation
import Testing
@testable import Inference

/// The policy's plan for a device and its merge with an overlay: an unknown device gets the CPU kernels only, the
/// blocklist beats every GPU entry, an approximate entry runs only with evidence, and an overlay can restrict, turn on an
/// entry that has evidence, add blocks, and nothing else.
@Suite struct RuntimePolicyTests {
    let rtx5090 = RuntimeDevice(backend: "vulkan", vendor: 0x10de, device: 0x2b85, name: "NVIDIA GeForce RTX 5090",
                                driverName: "NVIDIA", driverVersion: 2_496_380_928, uuid: Array(repeating: 1, count: 16))
    let adreno = RuntimeDevice(backend: "vulkan", vendor: 0x5143, device: 0x44050001, name: "Adreno (TM) 810",
                               driverName: "Qualcomm Technologies Inc. Adreno Vulkan Driver", driverVersion: 2_149_502_976,
                               uuid: Array(repeating: 2, count: 16))
    let unknown = RuntimeDevice(backend: "vulkan", vendor: 0xffff, device: 1, name: "Something new", driverName: "new",
                                driverVersion: 1, uuid: Array(repeating: 3, count: 16))

    var nvidia: RuntimePolicy.DeviceClass { .init(id: "nvidia", vendor: 0x10de) }
    var exact: RuntimePolicy.Entry { .init(id: "vulkan.exact", backend: .init("vulkan"), layout: .init(batch: 8, cpuSlots: 0)) }
    var fast: RuntimePolicy.Entry {
        .init(id: "vulkan.fast", backend: .init("vulkan"), numerics: .approximate, tolerance: 0.99, state: .offWithEvidence,
              evidence: "results/v2/gpu-gate/vulkan-fast-5090.md")
    }
    var policy: RuntimePolicy {
        RuntimePolicy(
            preferences: [.init(deviceClass: nvidia, entries: [fast, exact, .antCPU])],
            blocklist: [.init(id: "adreno810", deviceClass: .init(id: "adreno810", vendor: 0x5143, nameContains: "Adreno (TM) 810"),
                              maxDriverVersion: 2_149_502_976, reason: "fails its self-test")])
    }

    /// A policy from the environment in a release build narrows the compiled one: it turns entries off and adds blocks,
    /// and never turns an entry on, adds one, adds a class or lifts a compiled block.
    /// A policy's JSON may leave the blocklist out, as a hand-written VOZ_GPU_POLICY does: no blocks.
    @Test func aPolicyWithoutABlocklistParses() throws {
        let p = try JSONDecoder().decode(RuntimePolicy.self, from: Data(#"{"preferences":[]}"#.utf8))
        #expect(p.preferences.isEmpty && p.blocklist.isEmpty && p.gate == nil && p.fallback == nil)
    }

    @Test func aRestrictingPolicyOnlyNarrows() {
        var on = policy
        on.preferences[0].entries[1].state = .on  // vulkan.exact
        var wide = on
        wide.preferences[0].entries[0].state = .on  // vulkan.fast, off with evidence in the compiled policy
        wide.preferences.append(.init(deviceClass: .init(id: "adreno", vendor: 0x5143), entries: [exact]))
        wide.blocklist = [.init(id: "nvidia-old", deviceClass: nvidia, maxDriverVersion: 1, reason: "test")]
        let r = on.restricted(by: wide)
        #expect(r.preferences.count == 1)
        #expect(r.preferences[0].entries.map(\.state) == [.offWithEvidence, .on, .on])  // fast stays off, exact stays on
        #expect(r.blocklist.map(\.id) == ["adreno810", "nvidia-old"])
        #expect(r.plan(for: adreno).entries == [.antCPU])
        // An entry the environment leaves out, or lists off, goes off.
        var off = wide
        off.preferences[0].entries[1].state = .off
        #expect(on.restricted(by: off).plan(for: rtx5090).entries == [.antCPU])
        #expect(on.restricted(by: RuntimePolicy()).runsOnlyDefault)
        // A compiled policy with every GPU entry off stays off.
        var allOff = on
        allOff.preferences[0].entries[1].state = .off
        #expect(allOff.restricted(by: wide).runsOnlyDefault)
    }

    @Test func aDeviceNoClassNamesGetsOnlyTheCPUKernels() {
        #expect(policy.plan(for: unknown).entries == [.antCPU])
        #expect(policy.plan(for: unknown).deviceClass == nil)
    }

    @Test func aModelWhoseDefaultIsNotTheCPUKernelsKeepsItForUnknownDevicesAndOverlays() {
        let coreML = RuntimePolicy.Entry(id: "coreml.ane", backend: .init("coreml", options: ["computeUnits": "cpuAndNeuralEngine"]))
        var p = policy
        p.fallback = coreML
        #expect(p.plan(for: unknown).entries == [coreML])
        #expect(p.plan(for: adreno).entries == [coreML])
        #expect(p.plan(for: rtx5090).entries.map(\.id) == ["vulkan.exact", "ant-cpu", "coreml.ane"])
        let o = overlay(disable: ["coreml.ane", "vulkan.exact"])
        #expect(p.merged(with: o, sdkVersion: "6.0.1", revision: "v0.7.0").plan(for: rtx5090).entries.map(\.id) == ["ant-cpu", "coreml.ane"])
    }

    /// A new default takes the old one's place in each class that lists it and for devices no class names, and the old
    /// default can come back the same way.
    @Test func defaultingReplacesTheDefaultEverywhereItIsListed() {
        let p = policy.defaulting(to: .directML)
        #expect(p.defaultEntry == .directML)
        #expect(p.plan(for: unknown).entries == [.directML])
        #expect(p.plan(for: rtx5090).entries.map(\.id) == ["vulkan.exact", "directml"])
        #expect(!p.preferences.contains { $0.entries.contains(.antCPU) })
        #expect(p.runsOnlyDefault == policy.runsOnlyDefault)
        #expect(p.runnableVendors(backend: "vulkan") == policy.runnableVendors(backend: "vulkan"))
        #expect(p.defaulting(to: .antCPU) == policy.defaulting(to: .antCPU))
        #expect(p.defaulting(to: .antCPU).plan(for: rtx5090).entries.map(\.id) == ["vulkan.exact", "ant-cpu"])
        #expect(RuntimePolicy.defaultOnly.defaulting(to: .antCPU).plan(for: rtx5090).entries == [.antCPU])
    }

    @Test func aListedDeviceTriesItsEntriesInOrderWithTheCPUKernelsLast() {
        let plan = policy.plan(for: rtx5090)
        #expect(plan.entries.map(\.id) == ["vulkan.exact", "ant-cpu"])
        #expect(plan.deviceClass == "nvidia")
    }

    @Test func theCPUKernelsComeLastEvenWhenAnEntryListLeavesThemOut() {
        let p = RuntimePolicy(preferences: [.init(deviceClass: nvidia, entries: [exact])])
        #expect(p.plan(for: rtx5090).entries.map(\.id) == ["vulkan.exact", "ant-cpu"])
    }

    @Test func anEntryForAnotherBackendIsSkipped() {
        var cuda = rtx5090
        cuda.backend = "cuda"
        #expect(policy.plan(for: cuda).entries == [.antCPU])
    }

    @Test func anApproximateEntryNeedsEvidenceToRun() {
        var noEvidence = fast
        noEvidence.state = .on
        noEvidence.evidence = nil
        let p = RuntimePolicy(preferences: [.init(deviceClass: nvidia, entries: [noEvidence])])
        #expect(p.plan(for: rtx5090).entries == [.antCPU])
    }

    @Test func theBlocklistBeatsEveryEntry() {
        let p = RuntimePolicy(preferences: [.init(deviceClass: .init(id: "qualcomm", vendor: 0x5143), entries: [exact])],
                              blocklist: policy.blocklist)
        let plan = p.plan(for: adreno)
        #expect(plan.entries == [.antCPU])
        #expect(plan.blocked?.id == "adreno810")
        // A newer driver than the block names runs its entries.
        var newer = adreno
        newer.driverVersion += 1
        #expect(p.plan(for: newer).entries.map(\.id) == ["vulkan.exact", "ant-cpu"])
    }

    @Test func deviceClassesMatchOnEveryFieldTheyGive() {
        #expect(RuntimePolicy.DeviceClass(id: "a", vendor: 0x10de, devices: [0x2b85]).matches(rtx5090))
        #expect(!RuntimePolicy.DeviceClass(id: "a", vendor: 0x10de, devices: [0x2b86]).matches(rtx5090))
        #expect(!RuntimePolicy.DeviceClass(id: "a", vendor: 0x10de, computeCapability: [12, 0]).matches(rtx5090))
        #expect(RuntimePolicy.DeviceClass(id: "a", vendor: 0x10de, nameContains: "rtx 5090").matches(rtx5090))
        #expect(!RuntimePolicy.DeviceClass(id: "a", vendor: 0x10de, driverContains: "radv").matches(rtx5090))
        // The whole name, case ignored: a name that only contains it doesn't match.
        #expect(RuntimePolicy.DeviceClass(id: "a", vendor: 0x10de, nameEquals: rtx5090.name.uppercased()).matches(rtx5090))
        #expect(!RuntimePolicy.DeviceClass(id: "a", vendor: 0x10de, nameEquals: "NVIDIA GeForce RTX 509").matches(rtx5090))
        #expect(!RuntimePolicy.DeviceClass(id: "a", vendor: 0x10de, minDriverVersion: .max).matches(rtx5090))
        #expect(!RuntimePolicy.DeviceClass(id: "a", vendor: 0x10de, maxDriverVersion: rtx5090.driverVersion - 1).matches(rtx5090))
        #expect(RuntimePolicy.DeviceClass(id: "a", vendor: 0x10de, maxDriverVersion: rtx5090.driverVersion).matches(rtx5090))
        // A class naming device ids doesn't match a backend that reports none (CUDA).
        var cuda = rtx5090
        cuda.device = nil
        #expect(!RuntimePolicy.DeviceClass(id: "a", vendor: 0x10de, devices: [0x2b85]).matches(cuda))
        // A lowest device id matches it and every id above, never a device that reports none.
        #expect(RuntimePolicy.DeviceClass(id: "a", vendor: 0x10de, minDevice: 0x2b85).matches(rtx5090))
        #expect(RuntimePolicy.DeviceClass(id: "a", vendor: 0x10de, minDevice: 0x2b00).matches(rtx5090))
        #expect(!RuntimePolicy.DeviceClass(id: "a", vendor: 0x10de, minDevice: 0x2b86).matches(rtx5090))
        #expect(!RuntimePolicy.DeviceClass(id: "a", vendor: 0x10de, minDevice: 0).matches(cuda))
    }

    // MARK: overlays

    func overlay(sdk: String = "6.0.1", revision: String = "v0.7.0", expires: Date = Date(timeIntervalSinceNow: 3600),
                 disable: [String] = [], enable: [String] = [], block: [RuntimePolicy.Block] = []) -> RuntimeOverlay {
        RuntimeOverlay(sdkVersion: sdk, revision: revision, expires: expires, disable: disable, enable: enable, block: block)
    }

    func merged(_ o: RuntimeOverlay?) -> RuntimePolicy { policy.merged(with: o, sdkVersion: "6.0.1", revision: "v0.7.0") }

    @Test func anOverlayTurnsAnEntryOff() {
        #expect(merged(overlay(disable: ["vulkan.exact"])).plan(for: rtx5090).entries == [.antCPU])
    }

    @Test func anOverlayTurnsOnOnlyAnEntryWithEvidence() {
        #expect(merged(overlay(enable: ["vulkan.fast"])).plan(for: rtx5090).entries.map(\.id) == ["vulkan.fast", "vulkan.exact", "ant-cpu"])
        var p = policy
        p.preferences[0].entries[0].evidence = nil
        let m = p.merged(with: overlay(enable: ["vulkan.fast"]), sdkVersion: "6.0.1", revision: "v0.7.0")
        #expect(m.plan(for: rtx5090).entries.map(\.id) == ["vulkan.exact", "ant-cpu"])
    }

    @Test func anOverlayAddsBlocksButCannotLiftACompiledOne() {
        let block = RuntimePolicy.Block(id: "nvidia-all", deviceClass: nvidia, reason: "test")
        #expect(merged(overlay(block: [block])).plan(for: rtx5090).entries == [.antCPU])
        // Naming the compiled block's id changes nothing: it stays, with its own range.
        let lift = RuntimePolicy.Block(id: "adreno810", deviceClass: .init(id: "none", vendor: 0), reason: "lift")
        let m = merged(overlay(block: [lift]))
        #expect(m.blocklist.filter { $0.id == "adreno810" } == policy.blocklist)
        #expect(m.plan(for: adreno).blocked?.id == "adreno810")
    }

    @Test func anOverlayCannotChangeNumericsOrLayout() {
        let m = merged(overlay(disable: [], enable: ["vulkan.exact", "vulkan.fast"]))
        for (a, b) in zip(m.preferences[0].entries, policy.preferences[0].entries) {
            #expect(a.numerics == b.numerics && a.layout == b.layout && a.tolerance == b.tolerance && a.backend == b.backend)
        }
    }

    @Test func anOverlayForAnotherBuildOrPastItsExpiryIsIgnored() {
        #expect(merged(overlay(sdk: "6.0.0", disable: ["vulkan.exact"])) == policy)
        #expect(merged(overlay(revision: "v0.6.0", disable: ["vulkan.exact"])) == policy)
        #expect(merged(overlay(expires: Date(timeIntervalSinceNow: -1), disable: ["vulkan.exact"])) == policy)
        #expect(merged(nil) == policy)
    }

    @Test func anOverlayIsReadOnlyWhenItsSignatureVerifies() throws {
        let payload = Array(#"{"sdkVersion":"6.0.1","revision":"v0.7.0","expires":4102444800,"disable":["vulkan.exact"],"enable":[],"block":[]}"#.utf8)
        let good = RuntimeOverlay.verified(payload: payload, signature: [1]) { sig, msg in sig == [1] && msg == payload }
        #expect(good?.disable == ["vulkan.exact"])
        #expect(RuntimeOverlay.verified(payload: payload, signature: [2]) { sig, _ in sig == [1] } == nil)
        #expect(RuntimeOverlay.verified(payload: Array("not json".utf8), signature: [1]) { _, _ in true } == nil)
    }

    /// A self-test's verdict: exact compares every bit, approximate holds the cosine to the floor, and NaN never passes.
    @Test func numericsJudgeASelfTestByBitsOrByCosine() {
        let ref: [Float] = (0..<256).map { Float($0 % 13) - 6 }
        var oneULP = ref; oneULP[5] = oneULP[5].nextUp
        #expect(RuntimePolicy.Numerics.exact.mismatch(ref, ref, tolerance: 0.99) == nil)
        #expect(RuntimePolicy.Numerics.exact.mismatch(oneULP, ref, tolerance: 0.99) == "1 of 256 values differ")
        #expect(RuntimePolicy.Numerics.approximate.mismatch(oneULP, ref, tolerance: 0.99) == nil)
        #expect(RuntimePolicy.Numerics.approximate.mismatch(ref.map { -$0 }, ref, tolerance: 0.99)?.hasPrefix("cosine -1") == true)
        #expect(RuntimePolicy.Numerics.approximate.mismatch(ref.map { _ in .nan }, ref, tolerance: 0.99) != nil)
        #expect(RuntimePolicy.Numerics.approximate.mismatch([1], ref, tolerance: 0.99) == "1 values against the reference's 256")
    }
}
