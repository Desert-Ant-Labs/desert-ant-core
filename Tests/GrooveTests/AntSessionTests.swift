#if canImport(AntKernels) && (arch(arm64) || arch(x86_64)) && (os(Linux) || os(Android) || os(Windows))
import AntKernels
import CAntKernels
import DesertAnt
import Foundation
import Testing
@testable import Inference
@testable import ModelStore
@_spi(GrooveBindings) @testable import Groove

/// Groove on the Ant Kernels: on Linux, Android and Windows the session factory opens `ant/groove.antk` through
/// `AntSession`, and no other runtime stands in. The window goes in as an image, mels as rows, and the outputs come back
/// a channel per row, so the runner here is a stand-in that checks the layout and gives known values, behind the image
/// transformer family's real file header. `GrooveAntFileTests` runs the published file.
@Suite(.serialized) struct AntSessionTests {
    static let frames = 1500, mels = 128, heads = 7, classes = 8

    /// A runner that records the image it was given and returns `events` [1, 7, frames, 1] = h + frame/10^4 and
    /// `sections` [1, 8, frames, 1] = c + frame/10^4, as one family-5 file would.
    final class Stand: AntRunner {
        nonisolated(unsafe) static var images: [[Float]] = []
        var value: (Int, Int) -> Float = { c, f in Float(c) + Float(f) / 10_000 }
        func inputWidth(_ name: String) -> Int? { name == "image" ? AntSessionTests.frames : nil }
        func run(inputs: [String: Tensor], outputs: [String]) throws -> [Tensor] {
            guard let image = inputs["image"], image.shape == [1, 1, AntSessionTests.mels, AntSessionTests.frames],
                  let v = image.float32Values else { throw InferenceError.invalidTensor("image \(String(describing: inputs["image"]?.shape))") }
            Stand.images.append(v)
            return outputs.map { name in
                let c = name == "events" ? AntSessionTests.heads : AntSessionTests.classes
                let values = (0..<c).flatMap { ch in (0..<AntSessionTests.frames).map { value(ch, $0) } }
                return Tensor(float32: values, shape: [1, c, AntSessionTests.frames, 1])
            }
        }
    }

    /// A family-5 (image transformer) header and nothing else: the session reads the header, the stand-in the rest.
    static func header(version: UInt32 = 4, family: UInt32 = AntFamily.vit.rawValue) -> [UInt8] {
        [0x4B54_4E41, version, family, 64, 0, 0].flatMap { (v: UInt32) in withUnsafeBytes(of: v.littleEndian) { Array($0) } }
    }

    static func directory(file: [UInt8]?) throws -> StoredModel {
        let root = FileManager.default.temporaryDirectory.appendingPathComponent("groove-ant-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: root.appendingPathComponent("ant"), withIntermediateDirectories: true)
        if let file { try Data(file).write(to: root.appendingPathComponent(GrooveModel.antKernels)) }
        try GrooveFixtures.data("groove_meta", "json").write(to: root.appendingPathComponent(GrooveModel.meta))
        try GrooveFixtures.data("mel_filters", "f32").write(to: root.appendingPathComponent(GrooveModel.melFilters))
        return try StoredModel.platformLocal(rootPath: root.path)
    }

    static func withStand<T>(_ stand: @escaping @Sendable () -> Stand = { Stand() }, _ body: () async throws -> T) async rethrows -> T {
        try await AntSession.with(AntFamily.vit.rawValue, { _, _ in stand() }, body)
    }

    @Test func theSessionIsTheAntKernelsLicensedAndRecorded() async throws {
        let files = try Self.directory(file: Self.header())
        try await Self.withStand {
            let assets = try await ModelAssets.groove(files: files, computeUnits: .all)
            #expect(assets.antKernels)
            #expect(assets.session is LicensedSession)
            let model = try Model(assets: assets)
            let recorder = RunRecorder()
            _ = try await InferenceContext.$runRecorder.withValue(recorder) {
                try await model.run(logmel: [Float](repeating: 0, count: 10 * Self.mels), count: 10)
            }
            #expect(recorder.recorded == [.antKernels(graph: "groove.antk", backend: "CPU, \(CPUProfile.current.kind.rawValue)")])
        }
    }

    /// Frame f, mel m of the log-mel is the image's row m, column f; output row h, column f is frame f's head h. Over
    /// two windows and a short one, so the padding and the stitch run too.
    @Test func theWindowIsAnImageAndTheOutputsComeBackByFrame() async throws {
        let files = try Self.directory(file: Self.header())
        for t in [10, 1500, 2900] {
            Stand.images = []
            let frames = try await Self.withStand {
                try await Model(assets: try await ModelAssets.groove(files: files, computeUnits: .all))
                    .run(logmel: (0..<(t * Self.mels)).map { Float($0 % 9973) }, count: t)
            }
            let first = try #require(Stand.images.first)
            for (f, m) in [(0, 0), (0, 127), (5, 3), (min(t, 1500) - 1, 64)] {
                #expect(first[m * Self.frames + f] == Float((f * Self.mels + m) % 9973), "frame \(f) mel \(m)")
            }
            if t < Self.frames { #expect(first[3 * Self.frames + t] == 0, "padding after the song") }
            #expect(frames.count == t)
            // Windows start every 1200 frames, the last one flush with the end; each keeps its frames up to 150 before
            // its end, the last one all of them.
            var starts = Array(stride(from: 0, through: max(t - Self.frames, 0), by: 1200))
            if starts.last! + Self.frames < t { starts.append(t - Self.frames) }
            #expect(Stand.images.count == starts.count)
            func start(of f: Int) -> Int {
                starts.enumerated().first { k, s in f < min(t, s + Self.frames - (k < starts.count - 1 ? 150 : 0)) }!.element
            }
            for f in Set([0, 1, t / 2, 1349, 1350, 2549, 2550, t - 1].filter { $0 < t }) {
                let s = start(of: f)
                for h in 0..<Self.heads { #expect(frames.events[f * Self.heads + h] == Float(h) + Float(f - s) / 10_000, "t \(t) f \(f) h \(h)") }
                for c in 0..<Self.classes { #expect(frames.sections[f * Self.classes + c] == Float(c) + Float(f - s) / 10_000) }
            }
        }
    }

    @Test func anOutputThatIsNotFiniteIsUnsupported() async throws {
        let files = try Self.directory(file: Self.header())
        for bad in [Float.nan, .infinity, -.infinity] {
            await #expect {
                try await Self.withStand({ let s = Stand(); s.value = { c, f in c == 3 && f == 700 ? bad : 0 }; return s }) {
                    _ = try await Model(assets: try await ModelAssets.groove(files: files, computeUnits: .all))
                        .run(logmel: [Float](repeating: 1, count: 1500 * Self.mels), count: 1500)
                }
            } throws: { ($0 as? GrooveError) == .unsupported("the Ant Kernels computed an output that isn't finite") }
        }
    }

    @Test func aCorruptFileIsUnsupported() async throws {
        for bytes in [[UInt8](repeating: 7, count: 64), Array(Self.header().prefix(20))] {
            let files = try Self.directory(file: bytes)
            await #expect { _ = try await ModelAssets.groove(files: files, computeUnits: .all) } throws: {
                guard case GrooveError.unsupported(let why) = $0 else { return false }
                return why.contains("not an Ant Kernels file")
            }
        }
    }

    /// The real image transformer runner on a file whose ops don't parse: unsupported, not a trap.
    @Test func aFileTheRunnerRefusesIsUnsupported() async throws {
        let files = try Self.directory(file: Self.header() + [UInt8](repeating: 0, count: 40))
        await #expect { _ = try await ModelAssets.groove(files: files, computeUnits: .all) } throws: {
            guard case GrooveError.unsupported = $0 else { return false }
            return true
        }
    }

    @Test func aFailedSelfTestIsUnsupported() async throws {
        var broken = ant_kernels_for(ant_cpu_isa())!.pointee
        broken.silu = { _, _ in }
        try await SelfTestKernels.with(broken) {
            let files = try Self.directory(file: Self.header())
            await #expect { _ = try await ModelAssets.groove(files: files, computeUnits: .all) } throws: {
                guard case GrooveError.unsupported(let why) = $0 else { return false }
                return why.contains("self-test failed")
            }
        }
    }

    /// A newer container, or a family this SDK doesn't run, needs a newer SDK, and the bindings say so as an invalid
    /// model; an unsupported device is the bindings' unsupported.
    @Test func aNewerFileNeedsANewerSDK() async throws {
        let newest = AntContainer.versions.upperBound
        for (bytes, refusal) in [(Self.header(version: newest + 1), AntKernelsError.newer(version: newest + 1, family: AntFamily.vit.rawValue)),
                                 (Self.header(family: 99), AntKernelsError.newer(version: 4, family: 99))] {
            let files = try Self.directory(file: bytes)
            let message = try #require(refusal.needsNewerSDK(model: "Groove", file: GrooveModel.antKernels, sdk: GrooveModel.sdkVersion))
            await #expect { _ = try await ModelAssets.groove(files: files, computeUnits: .all) } throws: {
                ($0 as? GrooveError) == .needsNewerSDK(message)
            }
            let groove = Groove(directory: files.rootPath)
            #expect(groove.failure(for: GrooveError.needsNewerSDK(message)) == ModelFailure(.invalidModel, message))
            #expect(groove.failure(for: GrooveError.unsupported("x")) == ModelFailure(.unsupported, "Groove can't run on this device: x"))
        }
    }

    @Test func noFileIsAMissingModel() async throws {
        let files = try Self.directory(file: nil)
        await #expect(throws: GrooveError.modelNotFound) { _ = try await ModelAssets.groove(files: files, computeUnits: .all) }
    }

    /// The Ant file and the sidecars are all Groove downloads here: no LiteRT export is listed to stand in.
    @Test func theAntKernelsFileHasNoFallback() {
        #expect(GrooveModel.files[.linux] == nil && GrooveModel.files[.android] == nil)
        #expect(GrooveModel.distribution.currentFiles == [GrooveModel.antKernels, GrooveModel.meta, GrooveModel.melFilters])
        #expect(!GrooveModel.distribution.hasFallback)
        #expect(GrooveModel.artifact(for: .current) == GrooveModel.antKernels)
    }
}

/// The published `groove.antk` through Groove's public API (set GROOVE_MODEL_DIR to a folder holding it with the
/// sidecars, and GROOVE_AUDIO to a song): the Ant session runs every window, and the song has a tempo and beats.
@Suite(.enabled(if: GrooveFixtures.modelDirectory != nil && GrooveFixtures.pipelineAudio != nil, "set GROOVE_MODEL_DIR and GROOVE_AUDIO"))
struct GrooveAntFileTests {
    @Test func grooveRunsTheAntFileThroughItsPublicAPI() async throws {
        let recorder = RunRecorder()
        let song = try await InferenceContext.$runRecorder.withValue(recorder) {
            try await Groove(directory: GrooveFixtures.modelDirectory).analyze(path: try #require(GrooveFixtures.pipelineAudio))
        }
        #expect(recorder.recorded == [.antKernels(graph: "groove.antk", backend: "CPU, \(CPUProfile.current.kind.rawValue)")])
        #expect(song.tempo > 30 && song.tempo < 300 && !song.beats.isEmpty)
    }
}
#endif
