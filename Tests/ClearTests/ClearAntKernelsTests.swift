import Foundation
import Testing
import DesertAnt
import TestSupport
@testable import Inference
@_spi(ClearBindings) @testable import Clear

/// Clear's runtimes by platform: Core ML on Apple, the Ant Kernels' file alone on Android, Linux and Windows, and
/// nothing in the browser until it runs the Ant Kernels.
@Suite struct ClearCatalogTests {
    @Test func eachPlatformOpensOneFile() {
        #expect(ClearModel.artifact(for: .apple) == ClearModel.coreML)
        #expect(!ClearModel.supports(.web))
        for platform in [ModelPlatform.android, .linux, .windows] {
            #expect(ClearModel.artifact(for: platform) == ClearModel.antKernels, "\(platform)")
            #expect(ClearModel.files[platform] == nil, "\(platform) has a platform default to fall back to")
            for variant in ModelVariant.allCases {
                #expect(variant.artifact(for: platform) == variant.antKernels, "\(variant) on \(platform)")
                #expect(variant.distribution.files[platform] == nil, "\(variant) on \(platform)")
            }
        }
    }

    @Test func theAntKernelsDownloadTheirFileOnly() {
        for variant in ModelVariant.allCases {
            #expect(variant.runtimeFiles[.antKernels] == [variant.antKernels], "\(variant)")
            for target in [AntKernelsTargets.linuxArm64, .linuxX86_64, .androidArm64, .androidX86_64, .windowsX86_64,
                           .windowsArm64] {
                #expect(variant.distribution.preferredRuntime(on: target) == .antKernels, "\(variant) on \(target)")
            }
        }
    }

    /// The pinned revision has `ant/clear-studio.antk` and `ant/clear-natural.antk`, and the SDK opens only
    /// the bytes it published, each variant its own.
    @Test func theRevisionHasTheAntKernelsFiles() {
        #expect(ClearModel.revision == "v0.4.1")
        #expect(ModelVariant.clearStudio.distribution.sha256
                == ["ant/clear-studio.antk": "14dc205f5c1c1b82d278f6c63aafe76db1ce2676cc80302db9078a5ce1e8cdab"])
        #expect(ModelVariant.clearNatural.distribution.sha256
                == ["ant/clear-natural.antk": "6284cd9ffc4037ac34e9bb364ded9bfa3e2bcf95d2de8076f2b59f5e9b785405"])
        #expect(ClearModel.distribution.sha256 == ModelVariant.clearStudio.distribution.sha256)
    }

    @Test func aPinMismatchIsUnsupported() {
        guard case ClearError.unsupported(let why) = ClearModel.refusal("x has sha256 a, not the pinned b") else {
            Issue.record("expected ClearError.unsupported"); return
        }
        #expect(why == "x has sha256 a, not the pinned b")
    }
}

#if (os(Linux) || os(Android) || os(Windows)) && canImport(AntKernels)
/// Clear through its public API on the pinned revision's files: the Ant Kernels' session runs every chunk, and a file
/// they can't open is ``ClearError/unsupported(_:)``, with no other runtime to stand in.
@Suite(.serialized, .modelBacked)
struct ClearAntKernelsTests {
    private func populated() async throws -> URL {
        let directory = FileManager.default.temporaryDirectory.appendingPathComponent("clear-ant-\(UUID().uuidString)")
        try await ModelFixture.populate(ClearModel.self, into: directory)
        return directory
    }

    /// 5s of a tone under noise: three 200-frame chunks, so the batch path and its short tail chunk both run.
    private func noisy() -> [Float] {
        var seed: UInt32 = 7
        return (0..<240_000).map { i in
            seed = seed &* 1_664_525 &+ 1_013_904_223
            let noise = Float(Int32(bitPattern: seed)) / Float(Int32.max)
            return 0.2 * sin(2 * .pi * 220 * Float(i) / 48_000) + 0.05 * noise
        }
    }

    @Test func enhancementRunsOnTheAntKernels() async throws {
        let directory = try await populated()
        defer { try? FileManager.default.removeItem(at: directory) }
        #expect(!FileManager.default.fileExists(atPath: directory.appendingPathComponent("clear-studio.tflite").path))
        let clear = Clear(directory: directory.path)
        let recorder = RunRecorder()
        let x = noisy()
        let result = try await InferenceContext.$runRecorder.withValue(recorder) {
            try await clear.enhance(samples: x, sampleRate: 48_000, options: .init(mastering: .applePodcasts))
        }
        #expect(result.modelRuntime == .antKernels)
        #expect(result.modelVariant == .clearStudio)
        #expect(abs(result.samples.count - x.count) <= 480)
        #expect(result.samples.allSatisfy { $0.isFinite })
        #expect(result.measuredLUFS != nil)
        #expect(!recorder.recorded.isEmpty)
        #expect(recorder.recorded.allSatisfy { [$0].ranOnAntKernels("clear-studio.antk") }, "\(recorder.recorded)")
    }

    /// A truncated file is not the pinned bytes, so it's refused before the Ant Kernels open it.
    @Test func aFileWithOtherBytesIsUnsupported() async throws {
        let directory = try await populated()
        defer { try? FileManager.default.removeItem(at: directory) }
        let file = directory.appendingPathComponent(ClearModel.antKernels)
        var bytes = try Data(contentsOf: file)
        bytes.removeLast(40)
        try bytes.write(to: file)
        await #expect {
            _ = try await Clear(directory: directory.path).enhance(samples: noisy(), sampleRate: 48_000)
        } throws: { error in
            guard case ClearError.unsupported(let why) = error else { return false }
            return why.contains("not the pinned \(ClearModel.sha256[ClearModel.antKernels]!)")
        }
    }

    /// A file that isn't Clear's network, here a LiteRT export named by path, never opens on another runtime.
    @Test func aLiteRTFileIsUnsupported() throws {
        let path = FileManager.default.temporaryDirectory.appendingPathComponent("clear-studio.tflite").path
        #expect {
            _ = try Clear(modelPath: path)
        } throws: { error in
            guard case ClearError.unsupported = error else { return false }
            return true
        }
    }
}
#endif
