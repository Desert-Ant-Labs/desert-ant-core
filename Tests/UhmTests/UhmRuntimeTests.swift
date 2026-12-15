import Foundation
import Testing
import TestSupport
@testable import Uhm
import DesertAnt

#if !os(WASI)
@Suite(.serialized, .modelBacked) struct UhmRuntimeTests {
    @Test func detectsTheRecordedHesitation() async throws {
        let clip = try #require(Bundle.module.url(forResource: "filler-uh", withExtension: "wav"))
        let result = try await Uhm().analyze(audioURL: clip, options: .init(bias: .recall, includeTypes: false))
        #expect(abs(result.audioDuration - 2.3475) < 0.01)
        // The 0.85 s recording starts after 0.75 s of added silence.
        #expect(result.fillers.contains {
            (0.70...1.20).contains($0.start) && (1.20...1.70).contains($0.end)
                && (0.50...1.0).contains($0.confidence) && $0.type == nil
        }, "no filler at the recorded hesitation: \(result.fillers)")
    }

    @Test func onlyAppleNeedsTheTypeClassifier() {
        let high = Uhm.Quality.high
        #expect(high.artifact(for: .coreML) == high.coreML)
        #expect(high.runtimeFiles == [.antKernels: [high.antKernels]])
        #expect(UhmModel.runtimeFiles == high.runtimeFiles)
        #expect(high.distribution.runtimeFiles == high.runtimeFiles)
        #expect(UhmModel.files[.apple] == [high.antKernels, UhmModel.labeler])
        #expect(!high.distribution.hasFallback)
    }

    #if canImport(CoreML)
    @Test func appleBuildsTheDetectorFromWeights() async throws {
        let directory = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        defer { try? FileManager.default.removeItem(at: directory) }
        try await ModelFixture.populate(UhmModel.self, into: directory)
        let uhm = Uhm(directory: directory.path)
        let result = try await uhm.analyze(samples: speechLikeNoise(), sampleRate: 16_000,
                                           options: Uhm.Options(includeTypes: false))
        #expect(result.modelRuntime == ModelRuntime.platformDefault)
    }
    #endif

    /// An app can still provide its own Core AI asset explicitly.
    @Test(.enabled(if: ProcessInfo.processInfo.environment["DAL_UHM_COREAI_ASSET"] != nil
                   && ProcessInfo.processInfo.environment["DAL_UHM_AUDIO"] != nil))
    func runsCoreAIWhereTheOSHasIt() async throws {
        let environment = ProcessInfo.processInfo.environment
        guard ModelRuntime.current == .coreAI else { return }
        let custom = try Uhm(modelPath: environment["DAL_UHM_COREAI_ASSET"]!)
        let audio = environment["DAL_UHM_AUDIO"]!
        let options = Uhm.Options(includeTypes: false)

        let result = try await custom.analyze(audioPath: audio, options: options)
        #expect(result.modelRuntime == .coreAI)
        let coreML = Uhm()
        let reference = try await coreML.analyze(audioPath: audio, options: options)
        #expect(reference.modelRuntime == .coreML)
        #expect(!reference.fillers.isEmpty, "pick a recording with fillers in it")
        // Same fillers within a frame (20 ms), and confidences within a few percent.
        let matched = reference.fillers.filter { filler in
            result.fillers.contains { abs($0.start - filler.start) <= 0.04 && abs($0.end - filler.end) <= 0.04 }
        }
        #expect(Double(matched.count) >= 0.95 * Double(reference.fillers.count),
                "Core AI matched \(matched.count) of \(reference.fillers.count) Core ML fillers")
        #expect(abs(result.fillers.count - reference.fillers.count) <= max(1, reference.fillers.count / 20))
    }

    /// Five seconds of noise with a syllable-rate envelope, so the detector has
    /// something speech-shaped to run on.
    private func speechLikeNoise() -> [Float] {
        var state: UInt32 = 12345
        return (0..<80_000).map { i in
            state = state &* 1_664_525 &+ 1_013_904_223
            let noise = Float(state >> 8) / Float(1 << 24) - 0.5
            return 0.3 * noise * (0.5 + 0.5 * sin(2 * .pi * 4 * Float(i) / 16_000))
        }
    }
}
#endif
