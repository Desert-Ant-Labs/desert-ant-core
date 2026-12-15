#if os(Android) || os(Linux) || os(Windows)
import Foundation
import Testing
import Inference
@testable import Eye

/// The release guards on Eye's GPU entries: one that is on, or off with evidence an overlay could turn on, names a gate
/// evidence file committed in this repository; and no phone class's Vulkan entry may run without a long warm run-to-run
/// identity result (a file whose name says `warm-identity`), as Title's.
@Suite struct EyeRuntimePolicyTests {
    static let root = URL(fileURLWithPath: #filePath).deletingLastPathComponent().deletingLastPathComponent().deletingLastPathComponent()
    /// GPU vendors of phones: Qualcomm (Adreno), Samsung (Xclipse), ARM (Mali), Imagination (PowerVR).
    static let phoneVendors: Set<UInt32> = [0x5143, 0x144d, 0x13b5, 0x1010]

    @Test func everyEntryThatCanRunHasItsEvidenceCommitted() {
        for e in EyeModel.antRuntimePolicy.preferences.flatMap(\.entries) where !e.backend.isCPU && e.state != .off {
            let path = e.evidence ?? "(none)"
            #expect(FileManager.default.fileExists(atPath: Self.root.appendingPathComponent(path).path), "\(e.id): \(path)")
        }
    }

    @Test func phoneGPUEntriesNeedAWarmIdentityResult() {
        for pref in EyeModel.antRuntimePolicy.preferences where Self.phoneVendors.contains(pref.deviceClass.vendor) {
            for e in pref.entries where !e.backend.isCPU {
                #expect(e.state == .off || e.evidence?.contains("warm-identity") == true, "\(pref.deviceClass.id): \(e.id)")
            }
        }
    }

    @Test func everyGPUEntryIsApproximateWithTheSelfTestFloor() {
        for e in EyeModel.antRuntimePolicy.preferences.flatMap(\.entries) where !e.backend.isCPU {
            #expect(e.numerics == .approximate && e.tolerance == EyeModel.vulkanCosine, "\(e.id)")
        }
        #expect(EyeModel.antRuntimePolicy.preferences.allSatisfy { $0.entries.last?.backend.isCPU == true })
    }
}
#endif
