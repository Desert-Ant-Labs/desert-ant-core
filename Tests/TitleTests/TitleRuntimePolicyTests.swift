#if (os(Android) || os(Linux) || os(Windows)) && canImport(CAntGPU)
#if os(Android)
import FoundationEssentials
#else
import Foundation
#endif
import Testing
import Inference
@testable import Title

/// The release guard on Title's phone GPU entries. A warm Xclipse 960 gave two unexplained run-to-run differences in
/// long sweeps, so no phone class's Vulkan entry may be on, or off with
/// evidence an overlay could turn on, unless its evidence is a long warm run-to-run identity result: a file whose name
/// says `warm-identity`, from the same prompts run back to back on a warm phone with every run's tokens and last
/// logits identical.
@Suite struct TitleRuntimePolicyTests {
    /// GPU vendors of phones: Qualcomm (Adreno), Samsung (Xclipse), ARM (Mali), Imagination (PowerVR).
    static let phoneVendors: Set<UInt32> = [0x5143, 0x144d, 0x13b5, 0x1010]

    /// Vulkan selection keys a kept result by the model file it checked: another title.antk at the same path, same
    /// revision and SDK, tests again.
    @Test func vulkanSelectionIsKeyedByTheModelFile() throws {
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent("title-gpu-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: dir) }
        let file = dir.appendingPathComponent("title/ant/title.antk")
        try FileManager.default.createDirectory(at: file.deletingLastPathComponent(), withIntermediateDirectories: true)
        try Data(repeating: 1, count: 4096).write(to: file)
        let setup = TitleGPU.setup(path: file.path)
        #expect(setup.graphs == [.init(file: TitleModel.antKernels, url: file)])
        let before = RuntimeSelfTestCache.Graph.key(setup.graphs)
        try Data(repeating: 2, count: 4096).write(to: file)
        #expect(RuntimeSelfTestCache.Graph.key(TitleGPU.setup(path: file.path).graphs) != before)
    }

    @Test func phoneGPUEntriesNeedAWarmIdentityResult() {
        let p = TitleModel.runtimePolicy
        let phones = p.preferences.filter { Self.phoneVendors.contains($0.deviceClass.vendor) }
        #expect(!phones.isEmpty)
        for pref in phones {
            for e in pref.entries where !e.backend.isCPU {
                let warm = e.evidence?.contains("warm-identity") == true
                #expect(e.state == .off || warm, "\(pref.deviceClass.id): \(e.id) is \(e.state) without a warm identity result")
            }
        }
    }
}
#endif
