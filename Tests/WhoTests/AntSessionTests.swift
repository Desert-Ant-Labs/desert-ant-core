#if canImport(AntKernels) && (arch(arm64) || arch(x86_64)) && (os(Linux) || os(Android) || os(Windows))
import AntKernels
import CAntKernels
import DesertAnt
import Foundation
import PlatformSupport
import Testing
@testable import Inference
@testable import ModelStore
@_spi(WhoBindings) @testable import Who

/// Who's only runtime on Linux, Android and x86-64 Windows is the Ant Kernels: the public API loads the diarizer file
/// and runs on it, and a file they can't read is `WhoError.unsupported`, with no LiteRT file to stand in.
@Suite(.serialized) struct AntSessionTests {
    static let fixtures = URL(fileURLWithPath: #filePath).deletingLastPathComponent().deletingLastPathComponent()
        .appendingPathComponent("Fixtures/ant")

    /// ml-core's tiny diarizer (5 mels, width 32, 4 queries, up to 64 frames) under the int8 layout, with a meta of two
    /// windows (16 and 64 frames, the longer one's masks in two chunks) and no voice graph.
    static func directory(diarizer: [UInt8]? = nil) throws -> URL {
        let root = FileManager.default.temporaryDirectory.appendingPathComponent("who-ant-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: root.appendingPathComponent("ant"), withIntermediateDirectories: true)
        let tiny = try Data(contentsOf: fixtures.appendingPathComponent("tiny_diarizer.antk"))
        try (diarizer.map { Data($0) } ?? tiny).write(to: root.appendingPathComponent(WhoModel.antKernels))
        try Data([0]).write(to: root.appendingPathComponent(WhoModel.antKernelsVoice))
        try Data(AntGraphsTests.meta.utf8).write(to: root.appendingPathComponent(WhoModel.meta))
        func le(_ v: UInt32) -> [UInt8] { withUnsafeBytes(of: v.littleEndian) { Array($0) } }
        let (mels, bins) = (5, 257)
        let banks = (0..<mels).flatMap { m in (0..<bins).map { b in Float(b / 50 == m ? 1 : 0) } }
        try Data(le(UInt32(mels)) + le(UInt32(bins)) + banks.flatMap { le($0.bitPattern) }).write(to: root.appendingPathComponent(WhoModel.melBanks))
        try Data([0]).write(to: root.appendingPathComponent(WhoModel.voiceBanks))
        try Data([0]).write(to: root.appendingPathComponent(WhoModel.embedding))
        return root
    }

    static func tiny() throws -> [UInt8] { [UInt8](try Data(contentsOf: fixtures.appendingPathComponent("tiny_diarizer.antk"))) }

    static func unsupported(_ error: any Error, containing text: String) -> Bool {
        guard case WhoError.unsupported(let m) = error else { return false }
        return text.isEmpty || m.contains(text)
    }

    /// Through `Who` itself: 3 s of audio is five pieces of the 64-frame window, each one encoder and one query run, and
    /// every run is the Ant Kernels'.
    @Test func thePublicAPIRunsOnTheAntKernels() async throws {
        let root = try Self.directory()
        let d = ModelVariant.int8.distribution
        let who = Who(distribution: ModelDistribution(repo: d.repo, revision: d.revision, files: d.files, runtimeFiles: d.runtimeFiles,
                                                      antKernelsTargets: d.antKernelsTargets, sha256: [:]),
                      directory: root.path, cacheRoot: nil, variant: .int8, computeUnits: nil)
        let samples = (0..<48_000).map { Float(sin(Double($0) * 0.05)) * 0.3 }
        let recorder = RunRecorder()
        let result = try await InferenceContext.$runRecorder.withValue(recorder) {
            try await who.diarize(samples: samples, sampleRate: 16_000)
        }
        #expect(result.turns.allSatisfy { $0.start >= 0 && $0.end <= 3.01 && $0.start < $0.end })
        let backend = "CPU, \(CPUProfile.current.kind.rawValue)"
        #expect(!recorder.recorded.isEmpty)
        #expect(recorder.recorded.allSatisfy { $0 == .antKernels(graph: "who.antk", backend: backend) })
        let assets = try await ModelAssets.antKernels(files: StoredModel.platformLocal(rootPath: root.path))
        #expect(assets.sessions.values.allSatisfy { ($0 as? RenamedSession)?.inner is LicensedSession })
    }

    /// The query graph's masks come back one chunk an output, in the meta's order, and equal the whole run's.
    @Test func theMasksSplitByTheMetasChunks() async throws {
        let assets = try await ModelAssets.antKernels(files: StoredModel.platformLocal(rootPath: try Self.directory().path))
        let mel = (0..<(64 * 5)).map { Float(sin(Double($0) * 0.3)) }
        let encoded = try await assets.sessions["encoder_64"]!.run(inputs: ["args_0": Tensor(float32: mel, shape: [1, 64, 5])],
                                                                 outputs: ["output_0", "output_1"], deviceId: nil)
        #expect(encoded.map(\.shape) == [[1, 16, 32], [1, 64, 32]])
        let frames = try #require(encoded[1].float32Values)
        let out = try await assets.sessions["queries_64"]!.run(
            inputs: ["args_0": encoded[0], "args_1": Tensor(float32: Array(frames[0..<(32 * 32)]), shape: [1, 32, 32]),
                     "args_2": Tensor(float32: Array(frames[(32 * 32)...]), shape: [1, 32, 32])],
            outputs: ["output_0", "output_1", "output_2", "output_3"], deviceId: nil)
        #expect(out.map(\.shape) == [[1, 4], [1, 4, 32], [1, 4, 32], [1, 4, 32]])
        let whole = try AntSession(modelPath: try Self.directory().path + "/" + WhoModel.antKernels).runSync(
            inputs: ["memory": encoded[0], "frames_0": encoded[1]], outputs: ["masks_0"])
        let masks = try #require(whole[0].float32Values)
        let (a, b) = (try #require(out[2].float32Values), try #require(out[3].float32Values))
        for q in 0..<4 {
            #expect(Array(masks[(q * 64)..<(q * 64 + 32)]) == Array(a[(q * 32)..<(q * 32 + 32)]))
            #expect(Array(masks[(q * 64 + 32)..<(q * 64 + 64)]) == Array(b[(q * 32)..<(q * 32 + 32)]))
        }
    }

    @Test func aCorruptFileIsUnsupported() async throws {
        var bytes = try Self.tiny()
        bytes.removeLast(40)
        let files = try StoredModel.platformLocal(rootPath: try Self.directory(diarizer: bytes).path)
        await #expect { _ = try await ModelAssets.antKernels(files: files) } throws: { Self.unsupported($0, containing: "") }
    }

    @Test func aFailedSelfTestIsUnsupported() async throws {
        var broken = ant_kernels_for(ant_cpu_isa())!.pointee
        broken.silu = { _, _ in }
        try await SelfTestKernels.with(broken) {
            #expect(kernelSelfTest()?.contains("silu") == true)
            let files = try StoredModel.platformLocal(rootPath: try Self.directory().path)
            await #expect { _ = try await ModelAssets.antKernels(files: files) } throws: { Self.unsupported($0, containing: "self-test failed") }
        }
    }

    /// A file one container version newer needs a newer SDK, which the bindings report as an invalid model.
    @Test func aNewerFileNeedsANewerSDK() async throws {
        func le(_ v: UInt32) -> [UInt8] { withUnsafeBytes(of: v.littleEndian) { Array($0) } }
        var newer = try Self.tiny()
        newer.replaceSubrange(4..<8, with: le(AntContainer.versions.upperBound + 1))
        let files = try StoredModel.platformLocal(rootPath: try Self.directory(diarizer: newer).path)
        await #expect { _ = try await ModelAssets.antKernels(files: files) } throws: { error in
            guard case WhoError.needsNewerSDK(let shown) = error else { return false }
            return shown.contains("Who") && shown.contains(WhoModel.antKernels)
        }
        let bound = WhoBound(cacheRoot: nil, directory: nil)
        #expect(bound.failure(for: WhoError.needsNewerSDK("m")) == ModelFailure(.invalidModel, "m"))
        #expect(bound.failure(for: WhoError.unsupported("x")) == ModelFailure(.unsupported, "Who can't run on this device: x."))
    }

    @Test func noFileIsAMissingModel() async throws {
        for file in [WhoModel.antKernels, WhoModel.meta] {
            let root = try Self.directory()
            try FileManager.default.removeItem(at: root.appendingPathComponent(file))
            await #expect { _ = try await ModelAssets.antKernels(files: StoredModel.platformLocal(rootPath: root.path)) } throws: { error in
                guard case WhoError.modelNotFound = error else { return false }
                return true
            }
        }
    }

    /// Who pins its Ant files through the store's shared pin: a placed file with other bytes is ``WhoError/unsupported(_:)``
    /// before any session opens, and the pinned bytes run.
    @Test func aPinnedFileWithOtherBytesIsRefused() async throws {
        let root = try Self.directory()
        let good = SHA256.hexDigest(try Self.tiny())
        let samples = (0..<16_000).map { Float(sin(Double($0) * 0.05)) * 0.3 }
        func who(pinned: String) -> Who {
            let d = ModelVariant.int8.distribution
            let pins = [WhoModel.antKernels: pinned]
            return Who(distribution: ModelDistribution(repo: d.repo, revision: d.revision, files: d.files, runtimeFiles: d.runtimeFiles,
                                                       antKernelsTargets: d.antKernelsTargets, sha256: pins),
                       directory: root.path, cacheRoot: nil, variant: .int8, computeUnits: nil)
        }
        let recorder = RunRecorder()
        await #expect {
            try await InferenceContext.$runRecorder.withValue(recorder) {
                _ = try await who(pinned: String(repeating: "0", count: 64)).diarize(samples: samples, sampleRate: 16_000)
            }
        } throws: { Self.unsupported($0, containing: "\(WhoModel.antKernels) has sha256 \(good), not the pinned") }
        #expect(recorder.recorded.isEmpty)
        _ = try await who(pinned: good).diarize(samples: samples, sampleRate: 16_000)
    }

    /// Both Ant files are pinned once they publish, with the revision that holds them.
    @Test func everyAntFileIsPinned() {
        #expect(ModelVariant.int8.distribution.sha256 == WhoModel.sha256)
        for file in [WhoModel.antKernels, WhoModel.antKernelsVoice] {
            let pin = WhoModel.sha256[file]
            #expect(pin?.count == 64 && pin?.allSatisfy(\.isHexDigit) == true)
        }
    }

    /// The Ant Kernels' files are the only ones Who downloads here.
    @Test func theAntKernelsFilesHaveNoFallback() {
        #expect(WhoModel.files[.linux] == nil && WhoModel.files[.android] == nil)
        #expect(ModelVariant.int8.distribution.currentFiles == ModelVariant.int8.runtimeFiles[.antKernels])
        #expect(!ModelVariant.int8.distribution.hasFallback)
        #expect(ModelVariant.int8.distribution.currentRuntime == .antKernels)
    }
}
#endif
