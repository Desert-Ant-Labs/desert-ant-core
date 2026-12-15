// Uhm's frame probabilities through the SDK's session, windowed as FillerDetector windows, for the accuracy bar
// between runtimes.
#if !os(WASI)
import DesertAnt
import Foundation
import Testing

/// One model file (`UHM_EVAL_MODEL`: uhm.tflite, or ant/uhm.antk where the Ant Kernels run) over every `<name>.f32` of
/// `UHM_EVAL_AUDIO` (16kHz mono float32 samples): 30s windows on a 25s hop, each normalized to zero mean and unit
/// standard deviation over its samples and zero-padded, as `FillerDetector` does. Every window's `probs` [1499][6] go
/// to `<name>.probs` in `UHM_EVAL_OUT`, and each item's milliseconds per window to `<name>.ms`. Items already written are
/// skipped, so a run can stop and go on; `UHM_EVAL_SECONDS` stops it after that long. Skipped without them.
@Suite struct UhmEvalTests {
    static let env = ProcessInfo.processInfo.environment
    static let samples = 480_000, hop = 400_000

    static func windows(_ audio: [Float]) -> [[Float]] {
        var out: [[Float]] = [], start = 0
        repeat {
            let end = min(audio.count, start + samples), n = end - start
            var mean: Float = 0
            for i in start..<end { mean += audio[i] }
            mean /= Float(n)
            var squares: Float = 0
            for i in start..<end { squares += (audio[i] - mean) * (audio[i] - mean) }
            let inv = 1 / ((squares / Float(max(1, n - 1))).squareRoot() + 1e-7)
            var w = [Float](repeating: 0, count: samples)
            for k in 0..<n { w[k] = (audio[start + k] - mean) * inv }
            out.append(w)
            if end == audio.count { break }
            start += hop
        } while true
        return out
    }

    @Test(.enabled(if: env["UHM_EVAL_MODEL"] != nil)) func probsForEveryItem() async throws {
        let e = Self.env
        let audio = URL(fileURLWithPath: e["UHM_EVAL_AUDIO"]!), out = URL(fileURLWithPath: e["UHM_EVAL_OUT"]!)
        let budget = Double(e["UHM_EVAL_SECONDS"] ?? "") ?? .infinity
        try FileManager.default.createDirectory(at: out, withIntermediateDirectories: true)
        let session = try inferenceSession(modelPath: e["UHM_EVAL_MODEL"]!)
        let names = try FileManager.default.contentsOfDirectory(atPath: audio.path).filter { $0.hasSuffix(".f32") }.sorted()
        let clock = ContinuousClock(), began = clock.now
        for name in names {
            let stem = String(name.dropLast(4)), probsURL = out.appendingPathComponent(stem + ".probs")
            if FileManager.default.fileExists(atPath: probsURL.path) { continue }
            if (clock.now - began) > .seconds(budget) { break }
            let data = try Data(contentsOf: audio.appendingPathComponent(name))
            let samples = data.withUnsafeBytes { Array($0.bindMemory(to: Float.self)) }
            guard !samples.isEmpty else { continue }
            var probs: [Float] = [], ms: [Double] = []
            for w in Self.windows(samples) {
                let input = Tensor(float32: w, shape: [1, Self.samples])
                var got: [Tensor] = []
                let d = try await clock.measure { got = try await session.run(inputs: ["audio": input], outputs: ["probs"], deviceId: nil) }
                let values = try #require(got.first?.float32Values)
                try #require(values.count == 1499 * 6, "\(name): probs \(got.first?.shape ?? [])")
                probs += values
                ms.append(Double(d.components.seconds) * 1000 + Double(d.components.attoseconds) / 1e15)
            }
            try JSONEncoder().encode(ms).write(to: out.appendingPathComponent(stem + ".ms"))
            try probs.withUnsafeBytes { try Data($0).write(to: probsURL) }
        }
    }
}
#endif
