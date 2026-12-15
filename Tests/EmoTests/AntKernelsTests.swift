import Foundation
import Testing
import DesertAnt
import TestSupport
@testable import Inference
@_spi(EmoBindings) @testable import Emo

/// Emo's runtimes by platform: Core ML on Apple, the Ant Kernels' file alone on Android, Linux and Windows, and nothing
/// in the browser until it runs the Ant Kernels.
@Suite struct EmoCatalogTests {
    @Test func eachPlatformOpensOneFile() {
        #expect(EmoModel.artifact(for: .apple) == EmoModel.coreML)
        #expect(!EmoModel.supports(.web))
        for platform in [ModelPlatform.android, .linux, .windows] {
            #expect(EmoModel.artifact(for: platform) == EmoModel.antKernels, "\(platform)")
            #expect(EmoModel.files[platform] == nil, "\(platform) has a platform default to fall back to")
        }
    }

    @Test func theAntKernelsDownloadTheirFileAndTheSidecarsOnly() {
        #expect(EmoModel.runtimeFiles[.antKernels] == [EmoModel.antKernels, EmoModel.meta, EmoModel.tokenizer])
        #expect(EmoModel.files[.apple]?.first == EmoModel.antKernels)
        for target in [AntKernelsTargets.linuxArm64, .linuxX86_64, .androidArm64, .androidX86_64, .windowsX86_64, .windowsArm64] {
            #expect(EmoModel.distribution.preferredRuntime(on: target) == .antKernels, "\(target)")
        }
    }

    /// v0.8.0 is the first revision with `ant/emo.antk`, and the SDK opens only the bytes it published.
    @Test func theRevisionHasTheAntKernelsFile() {
        #expect(EmoModel.revision == "v0.8.0")
        #expect(EmoModel.distribution.sha256 == ["ant/emo.antk": "80018fcb9e891c8e00213975550cbef377a5323d7259f5db8dbc15a57cd0666b"])
    }
}

#if (os(Linux) || os(Android) || os(Windows)) && canImport(AntKernels)
@testable import AntKernels

/// Emo through its public API on the pinned revision's files: the Ant Kernels' session runs every suggestion, and a
/// file they can't load is ``EmoError/unsupported(_:)``, with no other runtime to stand in.
@Suite(.serialized, .modelBacked)
struct EmoAntKernelsTests {
    private func populated() async throws -> URL {
        let directory = FileManager.default.temporaryDirectory.appendingPathComponent("emo-ant-\(UUID().uuidString)")
        try await ModelFixture.populate(EmoModel.self, into: directory)
        return directory
    }

    @Test func suggestionsRunOnTheAntKernels() async throws {
        let directory = try await populated()
        defer { try? FileManager.default.removeItem(at: directory) }
        #expect(!FileManager.default.fileExists(atPath: directory.appendingPathComponent("emo.tflite").path))
        let emo = Emo(directory: directory.path)
        let recorder = RunRecorder()
        let got = try await InferenceContext.$runRecorder.withValue(recorder) {
            try await emo.suggestions(for: "book a flight to Tokyo", limit: 3)
        }
        #expect(got.count == 3)
        #expect(got.contains { $0.emoji == "✈️" }, "got \(got.map(\.emoji))")
        #expect(recorder.recorded.ranOnAntKernels("emo.antk"), "\(recorder.recorded)")
    }

    @Test func theSessionIsLicensedOnOneThread() async throws {
        let directory = try await populated()
        defer { try? FileManager.default.removeItem(at: directory) }
        let session = try ModelAssets.antKernelsSession(files: try EmoModel.distribution.load(from: directory.path))
        let licensed = try #require(session as? LicensedSession)
        let ant = try #require(licensed.base as? AntSession)
        let pool = try #require((ant.runner as? Inference.TextRunner)?.model.backend.pool)
        #expect(pool.threads == 1 && pool.narrow == 1)
    }

    /// A truncated file is not the pinned v0.8.0 bytes, so it's refused before the Ant Kernels open it.
    @Test func aFileWithOtherBytesIsUnsupported() async throws {
        let directory = try await populated()
        defer { try? FileManager.default.removeItem(at: directory) }
        let file = directory.appendingPathComponent(EmoModel.antKernels)
        var bytes = try Data(contentsOf: file)
        bytes.removeLast(40)
        try bytes.write(to: file)
        await #expect {
            _ = try await Emo(directory: directory.path).suggestions(for: "walk the dog")
        } throws: { error in
            guard case EmoError.unsupported(let why) = error else { return false }
            return why.contains("not the pinned \(EmoModel.sha256[EmoModel.antKernels]!)")
        }
    }
}
#endif
