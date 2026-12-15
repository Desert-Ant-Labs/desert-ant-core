#if !os(WASI)
import DesertAnt
import Foundation
import Testing
@_spi(EmoBindings) import Emo

/// Emo's suggestions on a phrase list, for the accuracy bar between runtimes. `EMO_EVAL_DIR` holds the model as the SDK
/// lays it out (the sidecars, and `ant/emo.antk` where the Ant Kernels run), and `Emo(directory:)` loads it as an app
/// would. With `EMO_EVAL_MODEL` set to a `.tflite`, that file runs through LiteRT with the same sidecars instead. Every
/// phrase of `EMO_EVAL_PHRASES` (a JSON array of strings) gets its top 3 and the time it took written to
/// `EMO_EVAL_OUT`. Skipped without `EMO_EVAL_DIR`.
@Suite struct EmoEvalTests {
    static let env = ProcessInfo.processInfo.environment

    struct Row: Encodable { let top: [String]; let confidence: [Double]; let micros: Int }

    @Test(.enabled(if: env["EMO_EVAL_DIR"] != nil)) func suggestEveryPhrase() async throws {
        let e = Self.env
        let dir = URL(fileURLWithPath: e["EMO_EVAL_DIR"]!)
        let phrases = try JSONDecoder().decode([String].self, from: Data(contentsOf: URL(fileURLWithPath: e["EMO_EVAL_PHRASES"]!)))
        let emo: Emo
        if let model = e["EMO_EVAL_MODEL"] {
            emo = Emo(assets: ModelAssets(metaJSON: try String(contentsOf: dir.appendingPathComponent(EmoModel.meta), encoding: .utf8),
                                          tokenizer: [UInt8](try Data(contentsOf: dir.appendingPathComponent(EmoModel.tokenizer))),
                                          session: try inferenceSession(modelPath: model)))
        } else {
            emo = Emo(directory: dir.path)
        }
        _ = try await emo.suggestions(for: "warm up", limit: 3)
        var rows: [Row] = []
        let clock = ContinuousClock()
        for p in phrases {
            var got: [EmoSuggestion] = []
            let d = try await clock.measure { got = try await emo.suggestions(for: p, limit: 3) }
            rows.append(Row(top: got.map(\.emoji), confidence: got.map(\.confidence),
                            micros: Int(d.components.seconds * 1_000_000 + d.components.attoseconds / 1_000_000_000_000)))
        }
        try JSONEncoder().encode(rows).write(to: URL(fileURLWithPath: e["EMO_EVAL_OUT"]!))
        #expect(rows.count == phrases.count)
    }
}
#endif
