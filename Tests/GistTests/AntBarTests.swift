import Foundation
import Testing
import DesertAnt
@_spi(GistBindings) @testable import Gist

#if os(Linux) || os(Android) || os(Windows)
/// The Ant bar on one lane: Gist's own pipeline (tokenizer, n-grams, `Model.scores`) over a text set, once on the Ant
/// Kernels' file and once on the released LiteRT head where this lane has LiteRT. Each line is one text: the Ant
/// session as the SDK opens it, the same again, the same at one thread, then LiteRT (or nothing), each 36
/// probabilities as float32 bit patterns in the config's slug order. Runs only when `GIST_BAR_TEXTS` names a JSON
/// list of `{"text": ...}`, `GIST_BAR_DIR` a Gist release holding `ant/gist.antk` (and `gist.tflite`, the embedding
/// and the sidecars), and `GIST_BAR_OUT` where to write.
struct AntBarTests {
    struct T: Decodable { let text: String }

    @Test(.enabled(if: ProcessInfo.processInfo.environment["GIST_BAR_TEXTS"] != nil))
    func scoreTheLane() async throws {
        let env = ProcessInfo.processInfo.environment
        let dir = URL(fileURLWithPath: env["GIST_BAR_DIR"]!)
        func bytes(_ f: String) throws -> [UInt8] { [UInt8](try Data(contentsOf: dir.appendingPathComponent(f))) }
        func string(_ f: String) throws -> String { String(decoding: try bytes(f), as: UTF8.self) }
        let antPath = dir.appendingPathComponent("ant/gist.antk").path
        func ant(_ session: any InferenceSession) throws -> Model {
            try Model(assets: ModelAssets(tokenizer: try bytes("gist_tokenizer.bin"), configJSON: try string("gist_config.json"),
                                          taxonomyJSON: try string("taxonomy.json"), antKernels: session))
        }
        let sdk = try ant(try inferenceSession(modelPath: antPath))
        let one = try ant(try AntSession(modelPath: antPath, options: AntOptions(threads: 1)))
        let texts = try JSONDecoder().decode([T].self, from: Data(contentsOf: URL(fileURLWithPath: env["GIST_BAR_TEXTS"]!)))
        func hex(_ m: Model, _ text: String) async throws -> String {
            let s = try await m.scores(text)
            return m.slugs.map { String(Float(s[$0]!).bitPattern, radix: 16) }.joined(separator: " ")
        }
        var lines: [String] = []
        for t in texts {
            let row = [try await hex(sdk, t.text), try await hex(sdk, t.text), try await hex(one, t.text), ""]
            lines.append(row.joined(separator: " | "))
        }
        try lines.joined(separator: "\n").write(toFile: env["GIST_BAR_OUT"]!, atomically: true, encoding: .utf8)
    }
}
#endif
