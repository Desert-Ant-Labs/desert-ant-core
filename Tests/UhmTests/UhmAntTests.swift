// Uhm on the Ant Kernels: the catalog sends Android, Linux and Windows x86_64 to `ant/uhm.antk` with nothing standing
// in, the loader opens it through AntSession, and a device it can't run on gets a typed error.
import Foundation
import Testing
import TestSupport
import PlatformSupport
@_spi(UhmBindings) @testable import Uhm
@testable import ModelStore
import DesertAnt

struct UhmAntCatalogTests {
    /// sha256 of `ant/uhm.antk` as exported by uhm-training's `configs/antkernels.yaml`: `conv_layers.0` in f32,
    /// every other matrix int8 with one fp16 scale per row and 32 columns.
    static let antSHA256 = "3441714ceede0a4c4ec4f3192fb84880f3838f0315df6c333190ff2ed9e5055a"

    @Test func everyPlatformOffAppleTakesTheAntFile() {
        let high = Uhm.Quality.high
        #expect(high.antKernels == "ant/uhm.antk")
        #expect(UhmModel.antKernels == high.antKernels)
        for platform in [ModelPlatform.android, .linux, .windows, .web] {
            #expect(high.artifact(for: platform) == "ant/uhm.antk", "\(platform)")
            #expect(UhmModel.artifact(for: platform) == "ant/uhm.antk", "\(platform)")
        }
        #expect(high.artifact(for: .apple) == high.coreML)
        #expect(high.artifact(for: ModelRuntime.antKernels) == "ant/uhm.antk")
    }

    /// No LiteRT file is declared anywhere off Apple, so none is downloaded and none can stand in. The browser has
    /// no Ant runtime for Uhm yet, so it has nothing to download at all.
    @Test func theAntFileHasNoFallback() {
        let high = Uhm.Quality.high
        #expect(Set(high.files.keys) == [.apple])
        #expect(!high.files.values.joined().contains { $0.hasSuffix(".tflite") })
        #expect(!UhmModel.supports(.web))
        #expect(high.runtimeFiles[.antKernels] == ["ant/uhm.antk"])
        #expect(high.distribution.antKernelsTargets == UhmModel.antKernelsTargets)
        #expect(UhmModel.distribution.antKernelsTargets == UhmModel.antKernelsTargets)
    }

    @Test func theAntKernelsTargetEveryAndroidLinuxAndWindowsCPU() {
        #expect(UhmModel.antKernelsTargets == [.linuxAndAndroid, .windowsX86_64, .windowsArm64])
        let distribution = Uhm.Quality.high.distribution
        for t: AntKernelsTargets in [.linuxArm64, .linuxX86_64, .androidArm64, .androidX86_64, .windowsX86_64, .windowsArm64] {
            #expect(distribution.preferredRuntime(on: t) == .antKernels, "\(t)")
        }
        for platform in [ModelPlatform.android, .linux, .windows] {
            #expect(UhmModel.supports(platform), "\(platform)")
        }
        #if os(Linux) || os(Android)
        #expect(distribution.currentRuntime == .antKernels)
        #expect(distribution.currentFiles == ["ant/uhm.antk"])
        #expect(!distribution.hasFallback)
        #endif
    }

    @Test func unsupportedSaysSo() {
        #expect(UhmError.unsupported("the self-test failed").message == "Uhm can't run on this device: the self-test failed")
        #expect(UhmError.unsupported(UhmModel.webUnsupported).message
                == "Uhm can't run on this device: the browser build has no Ant Kernels yet")
    }
}

#if canImport(AntKernels) && (os(Linux) || os(Android))
import AntKernels
import CAntKernels
@testable import Inference

/// The loader on ml-core's tiny audio file, put where `ant/uhm.antk` goes: no download, no model weights.
@Suite(.serialized) struct UhmAntLoaderTests {
    static let tiny = URL(fileURLWithPath: #filePath).deletingLastPathComponent().deletingLastPathComponent()
        .appendingPathComponent("Fixtures/ant/tiny_audio.antk")

    static func directory(_ bytes: [UInt8]? = nil) throws -> StoredModel {
        let root = FileManager.default.temporaryDirectory.appendingPathComponent("uhm-ant-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: root.appendingPathComponent("ant"), withIntermediateDirectories: true)
        let file = try bytes.map { Data($0) } ?? Data(contentsOf: tiny)
        try file.write(to: root.appendingPathComponent(UhmModel.antKernels))
        return try StoredModel.platformLocal(rootPath: root.path)
    }

    static func load(_ files: StoredModel) async throws -> ModelAssets {
        try await ModelAssets.uhm(files: files, quality: .high, runtime: .platformDefault, computeUnits: .cpuAndNeuralEngine)
    }

    static func unsupported(_ error: any Error, containing text: String) -> Bool {
        guard case UhmError.unsupported(let m) = error else { return false }
        return text.isEmpty || m.contains(text)
    }

    /// Asked for the platform default, the loader still opens the Ant file: it is the only runtime here.
    @Test func theAntSessionRunsAndIsRecorded() async throws {
        let assets = try await Self.load(try Self.directory())
        #expect(assets.runtime == .antKernels)
        #expect(assets.labelerModelPath == nil)
        #expect(assets.session is LicensedSession)
        #expect(assets.session.inputWidth("audio") == 400)
        let recorder = RunRecorder()
        let probs = try await InferenceContext.$runRecorder.withValue(recorder) {
            try await assets.session.run(inputs: ["audio": Tensor(float32: (0..<400).map { sin(Float($0) / 7) }, shape: [1, 400])],
                                         outputs: ["probs"], deviceId: nil)
        }
        #expect(probs.first?.shape.first == 1 && probs.first?.shape.last == 6)
        #expect(recorder.recorded == [.antKernels(graph: "uhm.antk", backend: "CPU, \(CPUProfile.current.kind.rawValue)")])
    }

    @Test func noFileIsAMissingModel() async throws {
        let files = try Self.directory()
        try FileManager.default.removeItem(atPath: files.path(UhmModel.antKernels))
        await #expect { _ = try await Self.load(files) } throws: {
            guard case UhmError.modelMissing(let name) = $0 else { return false }
            return name == "ant/uhm.antk"
        }
    }

    @Test func aCorruptFileIsUnsupported() async throws {
        var bytes = [UInt8](try Data(contentsOf: Self.tiny))
        bytes.removeLast(40)
        await #expect { _ = try await Self.load(try Self.directory(bytes)) } throws: { Self.unsupported($0, containing: "") }
    }

    @Test func aFileThatIsNotAnAntFileIsUnsupported() async throws {
        await #expect { _ = try await Self.load(try Self.directory([UInt8](repeating: 7, count: 4096))) } throws: {
            Self.unsupported($0, containing: "")
        }
    }

    @Test func aFailedSelfTestIsUnsupported() async throws {
        var broken = ant_kernels_for(ant_cpu_isa())!.pointee
        broken.silu = { _, _ in }
        try await SelfTestKernels.with(broken) {
            let files = try Self.directory()
            await #expect { _ = try await Self.load(files) } throws: { Self.unsupported($0, containing: "self-test failed") }
        }
    }
}

/// The published file through the public API: `Uhm(directory:)` over a folder holding `ant/uhm.antk`, on the recorded
/// hesitation. Set `DAL_UHM_ANTK` to the file (`release/ant/uhm.antk`, sha256 above).
@Suite(.serialized) struct UhmAntPublicAPITests {
    @Test(.enabled(if: ProcessInfo.processInfo.environment["DAL_UHM_ANTK"] != nil))
    func theAntSessionFindsTheRecordedHesitation() async throws {
        let source = ProcessInfo.processInfo.environment["DAL_UHM_ANTK"]!
        let bytes = try Data(contentsOf: URL(fileURLWithPath: source))
        #expect(SHA256.hexDigest([UInt8](bytes)) == UhmAntCatalogTests.antSHA256)
        let root = FileManager.default.temporaryDirectory.appendingPathComponent("uhm-ant-api-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: root.appendingPathComponent("ant"), withIntermediateDirectories: true)
        try bytes.write(to: root.appendingPathComponent(UhmModel.antKernels))
        let clip = try #require(Bundle.module.url(forResource: "filler-uh", withExtension: "wav"))

        let recorder = RunRecorder()
        let result = try await InferenceContext.$runRecorder.withValue(recorder) {
            try await Uhm(directory: root.path).analyze(audioURL: clip, options: .init(bias: .recall, includeTypes: false))
        }
        #expect(result.modelRuntime == .antKernels)
        #expect(!recorder.recorded.isEmpty && recorder.recorded.allSatisfy { $0 == .antKernels(graph: "uhm.antk") })
        #expect(result.fillers.contains {
            (0.70...1.20).contains($0.start) && (1.20...1.70).contains($0.end) && (0.50...1.0).contains($0.confidence)
        }, "no filler at the recorded hesitation: \(result.fillers)")
    }
}
#endif
