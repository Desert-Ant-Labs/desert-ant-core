#if canImport(AntKernels) && (os(Linux) || os(Android) || os(Windows))
import AntKernels
import Foundation
import Testing
@testable import Inference

/// The diarizer file (family 7) through `AntSession`, the way Who calls it: the encoder's two outputs, the query graph
/// over the frames in pieces with its masks in the same pieces, ml-core's golden outputs within the runner's tolerance,
/// the refusals as `InferenceError.invalidTensor`, and every run recorded as the Ant Kernels'.
@Suite struct AntDiarizerSessionTests {
    static let fixtures = URL(fileURLWithPath: #filePath).deletingLastPathComponent().deletingLastPathComponent()
        .appendingPathComponent("Fixtures/ant")
    static let tiny = fixtures.appendingPathComponent("tiny_diarizer.antk").path

    struct Case: Decodable {
        let mel: [Float], memory: [Float], frames: [Float], presence: [Float], queries: [Float], masks: [Float]
        let frames_count: Int
    }
    struct Golden: Decodable { let cases: [Case] }
    static func golden() throws -> [Case] {
        try JSONDecoder().decode(Golden.self, from: Data(contentsOf: fixtures.appendingPathComponent("tiny_diarizer.json"))).cases
    }

    /// The largest gap over the largest magnitude of the reference; DiarizerTests' tolerance.
    static func gap(_ got: [Float]?, _ want: [Float]) -> Float {
        guard let got, got.count == want.count else { return .infinity }
        let scale = want.map { abs($0) }.max() ?? 1
        return zip(got, want).map { abs($0 - $1) }.max()! / max(scale, 1e-6)
    }
    static let tolerance: Float = 0.04

    @Test func theSessionComputesTheGoldenInPieces() throws {
        let session = try AntSession(modelPath: Self.tiny)
        #expect(session.inputWidth("mel") == 5 && session.inputWidth("memory") == 32 && session.inputWidth("frames_3") == 32)
        #expect(session.inputWidth("image") == nil)
        for c in try Self.golden() {
            let T = c.frames_count, W = 32, N = 4
            let encoded = try session.runSync(inputs: ["mel": Tensor(float32: c.mel, shape: [1, T, 5])], outputs: ["frames", "memory"])
            #expect(encoded.map(\.shape) == [[1, T, W], [1, T / 4, W]])
            #expect(Self.gap(encoded[0].float32Values, c.frames) <= Self.tolerance)
            #expect(Self.gap(encoded[1].float32Values, c.memory) <= Self.tolerance)
            // The reference's own memory and frames, in two pieces when the window holds more than one step.
            let cut = T >= 8 ? T / 2 / 4 * 4 : T
            var inputs = ["memory": Tensor(float32: c.memory, shape: [1, T / 4, W]),
                          "frames_0": Tensor(float32: Array(c.frames[0..<(cut * W)]), shape: [1, cut, W])]
            var outputs = ["presence", "queries", "masks_0"]
            if cut < T {
                inputs["frames_1"] = Tensor(float32: Array(c.frames[(cut * W)...]), shape: [1, T - cut, W])
                outputs.append("masks_1")
            }
            let out = try session.runSync(inputs: inputs, outputs: outputs)
            #expect(out[0].shape == [1, N] && out[1].shape == [1, N, W] && out[2].shape == [1, N, cut])
            #expect(Self.gap(out[0].float32Values, c.presence) <= Self.tolerance)
            #expect(Self.gap(out[1].float32Values, c.queries) <= Self.tolerance)
            var masks = [Float]()
            for q in 0..<N {
                masks += out[2].float32Values![(q * cut)..<((q + 1) * cut)]
                if cut < T { masks += out[3].float32Values![(q * (T - cut))..<((q + 1) * (T - cut))] }
            }
            #expect(Self.gap(masks, c.masks) <= Self.tolerance, "masks at \(T) frames")
        }
    }

    @Test func badTensorsAreInvalid() throws {
        let session = try AntSession(modelPath: Self.tiny)
        let mel = Tensor(float32: [Float](repeating: 0, count: 8 * 5), shape: [1, 8, 5])
        let memory = Tensor(float32: [Float](repeating: 0, count: 2 * 32), shape: [1, 2, 32])
        let frames = Tensor(float32: [Float](repeating: 0, count: 8 * 32), shape: [1, 8, 32])
        let cases: [([String: Tensor], [String])] = [
            (["mel": Tensor(float32: [Float](repeating: 0, count: 8 * 4), shape: [1, 8, 4])], ["memory"]),   // 4 mels, not 5
            (["mel": mel], ["presence"]),                                                                   // the encoder gives no presence
            (["memory": memory], ["presence"]),                                                             // no frames
            (["memory": memory, "frames_0": frames], ["masks_1"]),                                          // no second piece
            ([:], ["memory"]),
        ]
        for (inputs, outputs) in cases {
            #expect("\(inputs.keys.sorted()) -> \(outputs)") {
                _ = try session.runSync(inputs: inputs, outputs: outputs)
            } throws: { error in
                guard case InferenceError.invalidTensor = error else { return false }
                return true
            }
        }
    }

    @Test func everyRunIsRecordedAsTheAntKernels() async throws {
        let session = try AntSession(modelPath: Self.tiny)
        let recorder = RunRecorder()
        let mel = Tensor(float32: (0..<(16 * 5)).map { Float(sin(Double($0))) }, shape: [1, 16, 5])
        _ = try await InferenceContext.$runRecorder.withValue(recorder) {
            try await session.run(inputs: ["mel": mel], outputs: ["memory", "frames"], deviceId: nil)
        }
        #expect(recorder.recorded.ranOnAntKernels("tiny_diarizer.antk"), "\(recorder.recorded)")
    }
}
#endif
