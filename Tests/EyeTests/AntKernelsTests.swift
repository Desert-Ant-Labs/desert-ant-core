import Foundation
import Testing
import DesertAnt
@testable import Inference
import TestSupport
@_spi(EyeBindings) @testable import Eye
@testable import ModelStore
import NativeBindings

/// Off Apple platforms Eye runs on the Ant Kernels' file and nothing else: the catalog downloads it in
/// place of LiteRT's, the loader opens only the file whose SHA-256 the SDK pins, and every function runs on it.
@Suite(.isolatedSelection) struct EyeAntKernelsTests {
    /// Android, Linux and Windows read `ant/eye.antk`; no platform downloads `eye.tflite`, and the web, where every
    /// load throws, lists the sidecar alone.
    @Test func theCatalogPointsOffApplePlatformsAtTheAntFile() {
        for platform in [ModelPlatform.android, .linux, .windows] {
            #expect(EyeModel.artifact(for: platform) == EyeModel.antKernels)
            #expect(EyeModel.files[platform] == [EyeModel.meta])
        }
        #expect(EyeModel.artifact(for: .apple) == EyeModel.coreML)
        #expect(EyeModel.files[.web] == [EyeModel.meta] && EyeModel.artifact(for: .web) == EyeModel.meta)
        #expect(EyeModel.runtimeFiles == [.antKernels: [EyeModel.antKernels, EyeModel.meta]])
        let distribution = EyeModel.distribution
        for target: AntKernelsTargets in [.linuxArm64, .linuxX86_64, .androidArm64, .androidX86_64, .windowsX86_64, .windowsArm64] {
            #expect(distribution.preferredRuntime(on: target) == .antKernels, "\(target)")
        }
        #expect(EyeModel.antKernelsSHA256.count == 64 && EyeModel.antKernelsSHA256.allSatisfy { "0123456789abcdef".contains($0) })
    }

    /// Off Apple platforms no LiteRT file is reachable: not Eye's, and not Face's detector or embedder, which Eye
    /// downloads from Face's repo. Every target the Ant Kernels run Eye on must be one where they run Face's graphs
    /// too, so Eye's targets follow Face's (x86_64 included); the web lists no LiteRT file at all.
    @Test func noLiteRTFileIsReachableOffApplePlatforms() {
        let liteRT = { (files: [String]?) in (files ?? []).filter { $0.hasSuffix(".tflite") } }
        let targets: [(AntKernelsTargets, ModelPlatform)] = [
            (.linuxArm64, .linux), (.linuxX86_64, .linux), (.androidArm64, .android), (.androidX86_64, .android),
            (.windowsX86_64, .windows), (.windowsArm64, .windows),
        ]
        let faces = [("detector", FaceModel.detectorFiles), ("embedder", FaceModel.embedderFiles)]
        for (target, platform) in targets {
            let eye = EyeModel.distribution
            #expect(liteRT(eye.files[platform]).isEmpty, "\(target)")
            guard eye.preferredRuntime(on: target) == .antKernels else { continue }
            #expect(liteRT(eye.runtimeFiles[.antKernels]).isEmpty, "\(target)")
            for (graph, face) in faces {
                #expect(face.preferredRuntime(on: target) == .antKernels, "Face's \(graph) on \(target)")
                #if arch(arm64) || arch(x86_64)                                 // Face lists Ant files only on these
                #expect(face.runtimeFiles[.antKernels].map { liteRT($0).isEmpty } == true, "Face's \(graph) on \(target)")
                #endif
            }
        }
        #expect(liteRT(EyeModel.files[.web]).isEmpty)
    }

    @Test func unsupportedIsAnUnsupportedFailureInTheBindings() {
        let eye = Eye(directory: NSTemporaryDirectory())
        #expect(eye.failure(for: EyeError.unsupported("x")) == ModelFailure(.unsupported, "x"))
        #expect(eye.failure(for: EyeError.invalidImage) == ModelFailure(.invalidInput, EyeError.invalidImage.message))
    }

#if canImport(AntKernels) && (os(Linux) || os(Android) || os(Windows)) && (arch(arm64) || arch(x86_64))
    /// A file other than the pinned one is refused before the Ant Kernels read a byte of it, through the public API too.
    @Test func aFileOtherThanThePinnedOneIsUnsupported() async throws {
        let dir = try Self.folder(ant: Array("ANTK not Eye's".utf8))
        let files = try StoredModel.platformLocal(rootPath: dir.path)
        #expect { _ = try ModelAssets.antSessions(files: files, cacheRoot: nil) } throws: { Self.unsupported($0, containing: "SHA-256") }
        await #expect {
            _ = try await Eye(directory: dir.path).analyze(EyeTests.synthetic(width: 64, height: 48))
        } throws: { Self.unsupported($0, containing: EyeModel.antKernelsSHA256) }
    }

    @Test func noFileIsUnsupported() throws {
        let dir = try Self.folder(ant: nil)
        let files = try StoredModel.platformLocal(rootPath: dir.path)
        #expect { _ = try ModelAssets.antSessions(files: files, cacheRoot: nil) } throws: { Self.unsupported($0, containing: "not in the model's folder") }
    }

    /// The first function's session owns the model; the others share it, so the file is read and repacked once.
    /// The first function's session owns the model and selects its GPU from Eye's policy, at Eye's revision and SDK;
    /// the others share the model, so the file is read and repacked once and every function runs where it chose.
    @Test func theFirstFunctionOwnsTheModelAndSelectsItsGPU() throws {
        let options = ModelAssets.antOptions(function: "photo_peak", sharing: nil, cacheRoot: "/tmp/eye-root")
        #expect(options.function == "photo_peak" && options.sharing == nil)
        let gpu = try #require(options.gpu, "the owning session must carry Eye's GPU selection")
        #expect(gpu.policy == EyeModel.antRuntimePolicy)
        #expect(gpu.model == EyeModel.id && gpu.revision == EyeModel.revision && gpu.sdk == EyeModel.sdkVersion)
        #expect(gpu.cacheRoot?.path == "/tmp/eye-root")
    }

    #if canImport(CAntGPU)
    /// A GPU whose class Eye's policy turns on reaches selection through the options the loader builds, and selection
    /// picks the Vulkan entry once its self-test passes; a GPU no class names stays on the CPU kernels.
    @Test func aPolicyNamingTheDevicesClassReachesSelection() throws {
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent("eye-selection-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: dir) }
        let file = dir.appendingPathComponent("models/eye/ant/eye.antk")
        try FileManager.default.createDirectory(at: file.deletingLastPathComponent(), withIntermediateDirectories: true)
        try Data(repeating: 1, count: 64).write(to: file)
        let gpu = try #require(ModelAssets.antOptions(function: "photo_peak", sharing: nil, cacheRoot: dir.path).gpu)
        func selected(_ device: RuntimeDevice) -> String? {
            let s = RuntimeSelect.run(ViTGPU.setup(path: file.path, selection: gpu), policy: gpu.policy, device: device,
                                      faults: .init(), open: { $0.id }, check: { _, _ in .passed }, close: { _ in })
            if case .selected(let e, _, _) = s { return e.id }
            return nil
        }
        let rtx = RuntimeDevice(backend: "vulkan", vendor: 0x10de, device: 0x2b85, name: "NVIDIA GeForce RTX 5090",
                                driverName: "nvidia", driverVersion: 1, uuid: Array(repeating: 5, count: 16))
        let other = RuntimeDevice(backend: "vulkan", vendor: 0x10de, device: 0x2684, name: "NVIDIA GeForce RTX 4090",
                                  driverName: "nvidia", driverVersion: 1, uuid: Array(repeating: 6, count: 16))
        #expect(selected(rtx) == "vulkan.float")
        #expect(selected(other) == RuntimePolicy.Entry.antCPU.id)
    }
    #endif

    /// Eye through its public API on the pinned file: every function's session is the Ant Kernels', on the CPU, and
    /// LiteRT never runs. The weights come from `EYE_MODEL_DIR`, or the Hub at the pinned revision.
    @Test(.modelBacked) func thePublicAPIRunsOnTheAntKernels() async throws {
        let dir = ProcessInfo.processInfo.environment["EYE_MODEL_DIR"]
        let eye = dir.map { Eye(directory: $0) } ?? Eye()
        let recorder = RunRecorder()
        let analysis = try await InferenceContext.$runRecorder.withValue(recorder) {
            try await eye.analyze(EyeTests.synthetic(width: 640, height: 480))
        }
        #expect(analysis.details?.photo != nil && analysis.details?.layout != nil && analysis.details?.sharpness != nil)
        let eyes = recorder.recorded.filter { $0.graph.hasPrefix("eye.") }
        #expect(!eyes.isEmpty)
        for placement in eyes {
            #expect(placement.graph == "eye.antk", "\(placement.graph)")
            #expect(placement.backend?.hasPrefix("CPU") == true, "\(placement.backend ?? "no backend")")
        }
    }

    static func folder(ant: [UInt8]?) throws -> URL {
        let root = FileManager.default.temporaryDirectory.appendingPathComponent("eye-ant-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: root.appendingPathComponent("ant"), withIntermediateDirectories: true)
        if let ant { try Data(ant).write(to: root.appendingPathComponent(EyeModel.antKernels)) }
        try Data("{}".utf8).write(to: root.appendingPathComponent(EyeModel.meta))
        // Face's detector beside it, as the public API resolves both before Eye's loader runs.
        for file in FaceModel.detectorFiles.currentFiles ?? [] {
            let url = root.appendingPathComponent(file)
            try FileManager.default.createDirectory(at: url.deletingLastPathComponent(), withIntermediateDirectories: true)
            try Data("not a detector".utf8).write(to: url)
        }
        return root
    }
#endif

    static func unsupported(_ error: any Error, containing text: String) -> Bool {
        guard case EyeError.unsupported(let message) = error else { return false }
        return message.contains(text)
    }
}
