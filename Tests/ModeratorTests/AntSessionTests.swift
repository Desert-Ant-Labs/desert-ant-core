#if canImport(AntKernels) && (arch(arm64) || arch(x86_64)) && (os(Linux) || os(Android) || os(Windows))
import AntKernels
import CAntKernels
import DesertAnt
import Foundation
import Testing
@testable import Inference
@testable import ModelStore
@_spi(ModeratorBindings) @testable import Moderator

/// The Ant Kernels' session, which the session factory picks for the file, is licensed and recorded like a LiteRT one,
/// and is Moderator's only runtime on Linux, Android and Windows: a file they can't read is `ModeratorError.unsupported`.
@Suite(.serialized) struct AntSessionTests {
    @Test func theSessionIsLicensedAndRecordsItsRuns() async throws {
        let files = try Self.directory(file: Self.classifier())
        let assets = try await ModelAssets.moderator(files: files)
        #expect(assets.session is LicensedSession)
        let recorder = RunRecorder()
        let scores = try await InferenceContext.$runRecorder.withValue(recorder) {
            try await assets.session.run(inputs: ["image": Tensor(float32: [Float](repeating: 128, count: 8 * 8 * 3), shape: [1, 8, 8, 3])],
                                         outputs: ["scores"], deviceId: nil)
        }
        #expect(scores.first?.shape == [1, 5])
        #expect(recorder.recorded.ranOnAntKernels("moderator.antk"), "\(recorder.recorded)")
    }

    /// With no thread count asked for, the image network takes the CPU profile's, not half the cores.
    @Test func theImageNetworkTakesTheProfilesThreads() throws {
        let files = try Self.directory(file: Self.classifier())
        let path = files.rootPath + "/" + ModeratorModel.antKernels
        let session = try AntSession(modelPath: path)
        #expect((session.runner as? VisionRunner)?.net.threads == CPUProfile.current.visionThreads)
        let asked = try AntSession(modelPath: path, options: AntOptions(threads: 3))
        #expect((asked.runner as? VisionRunner)?.net.threads == 3)
    }

    @Test func theSessionGivesTheOutputsAskedForInOrder() throws {
        let files = try Self.directory(file: Self.classifier())
        let session = try AntSession(modelPath: files.rootPath + "/" + ModeratorModel.antKernels)
        let image = ["image": Tensor(float32: [Float](repeating: 128, count: 8 * 8 * 3), shape: [1, 8, 8, 3])]
        let scores = try session.runSync(inputs: image, outputs: ["scores"])
        #expect(scores.map(\.shape) == [[1, 5]])
        #expect(try session.runSync(inputs: image, outputs: []).isEmpty)
        let twice = try session.runSync(inputs: image, outputs: ["scores", "scores"])
        #expect(twice.map(\.float32Values) == [scores[0].float32Values, scores[0].float32Values])
        for outputs in [["logits"], ["scores", "logits"]] {
            #expect("\(outputs)") {
                try session.runSync(inputs: image, outputs: outputs)
            } throws: { error in
                guard case InferenceError.invalidTensor = error else { return false }
                return true
            }
        }
    }

    static func unsupported(_ error: any Error, containing text: String) -> Bool {
        guard case ModeratorError.unsupported(let m) = error else { return false }
        return text.isEmpty || m.contains(text)
    }

    @Test func aCorruptFileIsUnsupported() async throws {
        var bytes = Self.classifier()
        bytes.removeLast(40)
        let files = try Self.directory(file: bytes)
        await #expect { _ = try await ModelAssets.moderator(files: files) } throws: { Self.unsupported($0, containing: "") }
    }

    @Test func aFailedSelfTestIsUnsupported() async throws {
        var broken = ant_kernels_for(ant_cpu_isa())!.pointee
        broken.silu = { _, _ in }
        try await SelfTestKernels.with(broken) {
            #expect(kernelSelfTest()?.contains("silu") == true)
            let files = try Self.directory(file: Self.classifier())
            await #expect { _ = try await ModelAssets.moderator(files: files) } throws: { Self.unsupported($0, containing: "self-test failed") }
        }
    }

    /// A file one container version newer, or one holding a model family this SDK doesn't run, needs a newer SDK.
    /// The model refuses to load with a message naming Moderator, the file and both versions, and the bindings report
    /// that message as an invalid model.
    @Test func aNewerFileNeedsANewerSDK() async throws {
        func le(_ v: UInt32) -> [UInt8] { withUnsafeBytes(of: v.littleEndian) { Array($0) } }
        var newer = Self.classifier()
        newer.replaceSubrange(4..<8, with: le(AntContainer.versions.upperBound + 1))
        // One past the highest family this SDK knows, so a family added later can't turn this into a real file.
        let unknown = AntFamily.newest + 1
        var family = Self.classifier()
        family.replaceSubrange(8..<12, with: le(unknown))
        for (bytes, refusal) in [(newer, AntKernelsError.newer(version: AntContainer.versions.upperBound + 1, family: 2)),
                                 (family, AntKernelsError.newer(version: AntContainer.versions.lowerBound, family: unknown))] {
            let files = try Self.directory(file: bytes)
            #expect(throws: refusal) { try AntSession(modelPath: files.rootPath + "/" + ModeratorModel.antKernels) }
            let message = try #require(refusal.needsNewerSDK(model: "Moderator", file: ModeratorModel.antKernels, sdk: ModeratorModel.sdkVersion))
            await #expect("\(refusal)") {
                _ = try await ModelAssets.moderator(files: files)
            } throws: { error in
                guard case ModeratorError.needsNewerSDK(let shown) = error else { return false }
                return shown == message
            }
            #expect(Moderator(directory: files.rootPath).failure(for: ModeratorError.needsNewerSDK(message)) == ModelFailure(.invalidModel, message))
            #expect(Moderator(directory: files.rootPath).failure(for: ModeratorError.unsupported("x"))
                    == ModelFailure(.unsupported, "Moderator can't run on this device: x"))
        }
    }

    @Test func noFileIsAMissingResource() async throws {
        let files = try Self.directory(file: Self.classifier())
        try FileManager.default.removeItem(atPath: files.path(ModeratorModel.antKernels))
        await #expect(throws: ModeratorError.resourceMissing) { _ = try await ModelAssets.moderator(files: files) }
    }

    /// The Ant Kernels' file is the only one Moderator downloads on arm64 Linux and Android.
    @Test func theAntKernelsFileHasNoFallback() {
        #expect(ModeratorModel.files[.linux] == nil && ModeratorModel.files[.android] == nil)
        #expect(ModeratorModel.distribution.currentFiles == [ModeratorModel.antKernels])
        #expect(!ModeratorModel.distribution.hasFallback)
    }

    /// A score that isn't finite from the Ant Kernels is unsupported, on every image: the pixels are 0-255.
    @Test func aNonFiniteScoreIsUnsupported() async throws {
        final class NaNRunner: AntRunner {
            let inner: any AntRunner
            init(_ inner: any AntRunner) { self.inner = inner }
            func run(inputs: [String: Tensor], outputs: [String]) throws -> [Tensor] {
                var out = try inner.run(inputs: inputs, outputs: outputs)
                var v = out[0].float32Values!
                v[2] = .infinity
                out[0] = Tensor(float32: v, shape: out[0].shape)
                return out
            }
            func inputWidth(_ name: String) -> Int? { inner.inputWidth(name) }
        }
        let files = try Self.directory(file: Self.classifier())
        let assets = try await AntSession.with(AntFamily.vision.rawValue, { NaNRunner(try VisionRunner(path: $0, options: $1)) }) {
            try await ModelAssets.moderator(files: files)
        }
        #expect(assets.antKernels)
        let rgb = [UInt8](repeating: 128, count: 8 * 8 * 3)
        for _ in 0..<2 {
            await #expect { _ = try await Model.score(rgb, side: 8, session: assets.session, antKernels: true) } throws: {
                Self.unsupported($0, containing: "the Ant Kernels computed a score that isn't finite")
            }
        }
    }

    static func directory(file: [UInt8]) throws -> StoredModel {
        let root = FileManager.default.temporaryDirectory.appendingPathComponent("moderator-ant-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: root.appendingPathComponent("ant"), withIntermediateDirectories: true)
        try Data(file).write(to: root.appendingPathComponent(ModeratorModel.antKernels))
        return try StoredModel.platformLocal(rootPath: root.path)
    }

    /// A vision file over an 8x8x3 image: a 1x1 convolution to 8 channels, the mean over pixels, and a 1x1 head to
    /// 8 rows (5 scores) with a sigmoid.
    static func classifier() -> [UInt8] {
        func le<T: FixedWidthInteger>(_ v: T) -> [UInt8] { withUnsafeBytes(of: v.littleEndian) { Array($0) } }
        func floats(_ v: [Float]) -> [UInt8] { v.flatMap { le($0.bitPattern) } }
        let ops: [[Int]] = [[1, 0, 1, -1, 1, 1, 1, 1, 0, 3, 8, 8, 8, 8, 8, 8], [3, 1, 2, -1, 0, 0, 0, 1, 0, 8, 8, 8, 8, 1, 1, 0],
                            [1, 2, 3, -1, 3, 1, 1, 1, 0, 8, 8, 1, 1, 1, 1, 8]]
        var entries: [(String, [UInt8])] = [("shape", [8, 8, 3, 5, 4].flatMap { le(UInt32($0)) }),
                                            ("input.mul", floats([1 / 255, 1 / 255, 1 / 255, 0])), ("input.add", floats([0, 0, 0, 0])),
                                            ("ops", ops.flatMap { ($0 + [Int](repeating: 0, count: 8)).flatMap { le(Int32($0)) } })]
        for (i, op) in ops.enumerated() where op[0] == 1 {
            entries += [("op\(i).w", [UInt8](repeating: 3, count: 64)), ("op\(i).scales", floats([Float](repeating: 0.01, count: 8))),
                        ("op\(i).b", floats([Float](repeating: 0, count: 8)))]
        }
        let tableEnd = 24 + entries.reduce(0) { $0 + 2 + $1.0.utf8.count + 16 }
        var at = (tableEnd + 63) / 64 * 64, offsets: [Int] = []
        for (_, b) in entries { offsets.append(at); at = (at + b.count + 63) / 64 * 64 }
        var out = [0x4B54_4E41, 3, 2, 64, entries.count, 0].flatMap { le(UInt32($0)) }
        for ((name, b), o) in zip(entries, offsets) { out += le(UInt16(name.utf8.count)) + Array(name.utf8) + le(UInt64(o)) + le(UInt64(b.count)) }
        out += [UInt8](repeating: 0, count: at - out.count)
        for ((_, b), o) in zip(entries, offsets) { out.replaceSubrange(o..<(o + b.count), with: b) }
        return out
    }
}
#endif
