#if canImport(AntKernels) && (os(Linux) || os(Android) || os(Windows))
import AntKernels
import Foundation
import Testing
import TestSupport
@testable import Inference
@testable import ModelStore
@_spi(AlignBindings) @testable import Align

/// Align's stages on the Ant Kernels: the session over an audiocnn file gives each stage's logits by its name, refuses
/// ids outside their tables, and a file Align can't run is `AlignError.unsupported`, with no other runtime to stand in.
@Suite(.serialized) struct AlignAntTests {
    static let fixtures = URL(fileURLWithPath: #filePath).deletingLastPathComponent().deletingLastPathComponent()
        .appendingPathComponent("Fixtures/ant")
    static let tiny = fixtures.appendingPathComponent("tiny_audiocnn.antk").path

    struct Case: Decodable {
        let mel: [Float]; let text_bytes: [Int32]; let language_id: [Int32]; let boundary_kind: [Int32]
        let batch: Int; let frames: Int; let logits: [Float]
    }
    struct Golden: Decodable { let mels: Int; let text_len: Int; let stages: [String: Case] }

    static func inputs(_ g: Golden, _ c: Case) -> [String: Tensor] {
        ["mel": Tensor(float32: c.mel, shape: [c.batch, 1, g.mels, c.frames]),
         "text_bytes": Tensor(int32: c.text_bytes, shape: [c.batch, g.text_len]),
         "language_id": Tensor(int32: c.language_id, shape: [c.batch]),
         "boundary_kind": Tensor(int32: c.boundary_kind, shape: [c.batch])]
    }

    @Test func theSessionGivesEachStageByName() throws {
        let g = try JSONDecoder().decode(Golden.self, from: Data(contentsOf: Self.fixtures.appendingPathComponent("tiny_audiocnn.json")))
        let session = try AntSession(modelPath: Self.tiny)
        #expect(session.family == AntFamily.audiocnn.rawValue)
        #expect(session.inputWidth("mel") == g.mels && session.inputWidth("text_bytes") == g.text_len)
        #expect(session.dimensions["frames.coarse"] == 9 && session.dimensions["frames.fine"] == 5)
        for (name, c) in g.stages {
            let out = try session.runSync(inputs: Self.inputs(g, c), outputs: [name])
            #expect(out.map(\.shape) == [[c.batch, c.frames]])
            let worst = zip(out[0].float32Values!, c.logits).map { abs($0 - $1) }.max()!
            #expect(worst <= 1e-5 * max(1, c.logits.map(abs).max()!), "\(name): \(worst) from torch")
        }
        let coarse = g.stages["coarse"]!
        for outputs in [["logits"], ["coarse", "fine"], []] {
            #expect("\(outputs)") { try session.runSync(inputs: Self.inputs(g, coarse), outputs: outputs) } throws: { error in
                guard case InferenceError.invalidTensor = error else { return false }
                return true
            }
        }
        // The fine stage's 5 frames don't fit the coarse crop of 9.
        #expect(throws: InferenceError.self) { try session.runSync(inputs: Self.inputs(g, coarse), outputs: ["fine"]) }
        var bad = Self.inputs(g, coarse)
        bad["text_bytes"] = Tensor(int32: coarse.text_bytes.map { _ in 300 }, shape: [coarse.batch, g.text_len])
        #expect { try session.runSync(inputs: bad, outputs: ["coarse"]) } throws: { error in
            guard case InferenceError.invalidTensor(let why) = error else { return false }
            return why == "text byte 300 lies outside 0-256"
        }
    }

    static func directory(file: [UInt8]) throws -> StoredModel {
        let root = FileManager.default.temporaryDirectory.appendingPathComponent("align-ant-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: root.appendingPathComponent("ant"), withIntermediateDirectories: true)
        try Data(file).write(to: root.appendingPathComponent(AlignModel.antKernels))
        return try StoredModel.platformLocal(rootPath: root.path)
    }

    static func unsupported(_ error: any Error, containing text: String) -> Bool {
        guard case AlignError.unsupported(let m) = error else { return false }
        return m.contains(text)
    }

    @Test func aFileOverOtherInputsIsUnsupported() async throws {
        let files = try Self.directory(file: [UInt8](try Data(contentsOf: URL(fileURLWithPath: Self.tiny))))
        await #expect { _ = try await ModelAssets.align(files: files, computeUnits: .cpuOnly, revision: nil) } throws: {
            Self.unsupported($0, containing: "is not an audiocnn file over 40 mels and 32 text bytes")
        }
    }

    @Test func noFileIsUnsupported() async throws {
        let files = try Self.directory(file: [UInt8](try Data(contentsOf: URL(fileURLWithPath: Self.tiny))))
        try FileManager.default.removeItem(atPath: files.path(AlignModel.antKernels))
        await #expect { _ = try await ModelAssets.align(files: files, computeUnits: .cpuOnly, revision: nil) } throws: {
            Self.unsupported($0, containing: "ant/align.antk is not in the model directory")
        }
    }

    /// Through the public API, from the pinned weights: a refiner over a directory holding this device's files runs
    /// both stages on the Ant Kernels' file and nothing else, and the LiteRT export isn't among the files.
    @Test(.modelBacked) func thePublicAPIRunsBothStagesOnTheAntKernels() async throws {
        #expect(AlignModel.distribution.currentFiles == [AlignModel.antKernels] + AlignModel.sidecars)
        let directory = FileManager.default.temporaryDirectory.appendingPathComponent("align-public-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: directory) }
        try await populate(directory)
        let refiner = Align(directory: directory.path)
        #expect(refiner.isDownloaded())
        let sr = 16_000
        let audio = (0..<(sr * 3)).map { i in 0.3 * Float(sin(2 * Double.pi * 200 * Double(i) / Double(sr))) }
        let words = [WordTiming(text: "hello", start: 0.4, end: 0.71), WordTiming(text: "world", start: 0.8, end: 1.3)]
        let recorder = RunRecorder()
        let out = try await InferenceContext.$runRecorder.withValue(recorder) {
            try await refiner.refine(words, audio: audio, sampleRate: Double(sr), languageCode: "en")
        }
        #expect(out.count == 2)
        #expect(recorder.recorded.ranOnAntKernels("align.antk"), "\(recorder.recorded)")
    }

    /// Through the public API: a directory whose Ant Kernels' file isn't the pinned v1.2.0 bytes is refused before the
    /// file opens.
    @Test(.modelBacked) func aFileWithOtherBytesIsUnsupportedThroughThePublicAPI() async throws {
        let directory = FileManager.default.temporaryDirectory.appendingPathComponent("align-pin-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: directory) }
        try await populate(directory)
        let antk = directory.appendingPathComponent(AlignModel.antKernels)
        try FileManager.default.removeItem(at: antk)
        try FileManager.default.copyItem(at: URL(fileURLWithPath: Self.tiny), to: antk)
        let refiner = Align(directory: directory.path)
        await #expect {
            _ = try await refiner.refine([WordTiming(text: "hello", start: 0.4, end: 0.7)], audio: [Float](repeating: 0, count: 16_000),
                                         sampleRate: 16_000, languageCode: "en")
        } throws: { Self.unsupported($0, containing: "not the pinned \(AlignModel.sha256[AlignModel.antKernels]!)") }
    }

    @Test func aCorruptFileIsUnsupported() async throws {
        var bytes = [UInt8](try Data(contentsOf: URL(fileURLWithPath: Self.tiny)))
        bytes.removeLast(64)
        let files = try Self.directory(file: bytes)
        await #expect { _ = try await ModelAssets.align(files: files, computeUnits: .cpuOnly, revision: nil) } throws: {
            Self.unsupported($0, containing: "lies outside the file")
        }
    }
}
#endif
