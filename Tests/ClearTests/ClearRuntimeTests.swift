import Foundation
import Testing
import TestSupport
@testable import Clear
import DesertAnt

#if !os(WASI)
@Suite(.serialized, .modelBacked) struct ClearRuntimeTests {
    @Test func eachVariantDownloadsOnlyItsOwnWeights() {
        for variant in ModelVariant.allCases {
            #expect(variant.files == [.apple: [variant.antKernels]])
            #expect(variant.runtimeFiles == [.antKernels: [variant.antKernels]])
            #expect(variant.artifact(for: .coreML) == variant.coreML)
            #expect(!variant.distribution.hasFallback)
        }
    }

    #if canImport(CoreML)
    @Test func appleBuildsFromWeightsEvenWithOldProgramsBesideThem() async throws {
        let directory = try await populated()
        defer { try? FileManager.default.removeItem(at: directory) }
        for file in [ClearModel.coreAI, ClearModel.coreML] {
            try FileManager.default.createDirectory(at: directory.appendingPathComponent(file), withIntermediateDirectories: true)
        }
        let clear = Clear(directory: directory.path)
        #expect(clear.isDownloaded())
        let result = try await clear.enhance(samples: noisyTone(), sampleRate: 48_000)
        #expect(result.modelRuntime == ModelRuntime.platformDefault)
        #expect(result.modelVariant == .clearStudio)
    }
    #endif

    /// An app can still provide its own Core AI asset explicitly.
    @Test(.enabled(if: ProcessInfo.processInfo.environment["DAL_CLEAR_COREAI_ASSET"] != nil))
    func runsCoreAIWhereTheOSHasIt() async throws {
        let asset = ProcessInfo.processInfo.environment["DAL_CLEAR_COREAI_ASSET"]!
        guard ModelRuntime.current == .coreAI else { return }
        let input = ParityFixture.input()
        let result = try await Clear(modelPath: asset).enhance(samples: input, sampleRate: 48_000)
        #expect(result.modelRuntime == .coreAI)

        let files = try await ModelFixture.preparedFiles(ClearModel.self)
        let coreML = try Clear(modelPath: files.path(ClearModel.artifact))
        let reference = try await coreML.enhance(samples: input, sampleRate: 48_000)
        #expect(reference.modelRuntime == .coreML)
        let snr = snrDB(reference: reference.samples, actual: result.samples)
        #expect(snr > 20, "Core AI output is \(snr) dB from Core ML's")
    }

    /// Concurrent runs on one Core AI model can return all zeros. 40 s fills
    /// four batches at once, and the pause before each call is when it happens.
    /// Needs a local asset: `DAL_CLEAR_COREAI_ASSET=/path/to/clear-studio.aimodel`.
    @Test(.enabled(if: ProcessInfo.processInfo.environment["DAL_CLEAR_COREAI_ASSET"] != nil))
    func coreAIRunsInParallelWithoutSilence() async throws {
        let asset = ProcessInfo.processInfo.environment["DAL_CLEAR_COREAI_ASSET"]!
        guard ModelRuntime.current == .coreAI else { return }
        let clear = try Clear(modelPath: asset)
        let input = noisyTone(seconds: 40)
        let options = Clear.Options(mastering: .bypass)

        for call in 0..<10 {
            try await Task.sleep(for: .milliseconds(300))
            let result = try await clear.enhance(samples: input, sampleRate: 48_000, options: options)
            #expect(result.modelRuntime == .coreAI)
            // The model's first frames are zero by construction, so skip a second.
            var run = 0, longest = 0
            for sample in result.samples.dropFirst(48_000) {
                run = sample == 0 ? run + 1 : 0
                longest = max(longest, run)
            }
            #expect(longest < 12_000, "call \(call) has \(Double(longest) / 48_000) s of digital silence")
        }
    }

    private func populated() async throws -> URL {
        let directory = FileManager.default.temporaryDirectory
            .appendingPathComponent("clear-runtime-\(UUID().uuidString)")
        try await ModelFixture.populate(ClearModel.self, into: directory)
        return directory
    }

    private func noisyTone(seconds: Double = 3) -> [Float] {
        var state: UInt32 = 12345
        return (0..<Int(48_000 * seconds)).map { i in
            state = state &* 1_664_525 &+ 1_013_904_223
            let noise = Float(state >> 8) / Float(1 << 24) - 0.5
            return 0.3 * sin(2 * .pi * 220 * Float(i) / 48_000) + 0.05 * noise
        }
    }

    private func snrDB(reference: [Float], actual: [Float]) -> Double {
        var signal = 0.0, noise = 0.0
        for (r, a) in zip(reference, actual) {
            signal += Double(r) * Double(r)
            noise += Double(r - a) * Double(r - a)
        }
        return noise == 0 ? .infinity : 10 * log10(signal / noise)
    }
}
#endif
