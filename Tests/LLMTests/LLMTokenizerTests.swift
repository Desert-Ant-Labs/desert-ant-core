#if canImport(AntKernels)
import Foundation
@testable import LLM
import Testing

@Suite struct LLMTokenizerTests {
    /// `Tests/Fixtures/llm-tokenizer-parity.json`: DiffusionGemma's tokenizer.json (Metaspace) and Qwen3.5's
    /// (ByteLevel), each cut to a few thousand of its lowest-ranked merges, and the ids the rescanning merge loop gave
    /// for each case before merging moved to a heap. Languages, emoji, code, chat markup and whitespace runs.
    static let parity = URL(fileURLWithPath: #filePath).deletingLastPathComponent().deletingLastPathComponent()
        .appendingPathComponent("Fixtures/llm-tokenizer-parity.json")

    @Test func idsMatchTheFixture() throws {
        let root = try #require(JSONSerialization.jsonObject(with: Data(contentsOf: Self.parity)) as? [String: Any])
        let cases = try #require(root["cases"] as? [String])
        let tokenizers = try #require(root["tokenizers"] as? [[String: Any]])
        #expect(tokenizers.count == 2)
        for entry in tokenizers {
            let name = try #require(entry["name"] as? String)
            let json = try JSONSerialization.data(withJSONObject: try #require(entry["tokenizer"]))
            let tokenizer = try LLMTokenizer(data: json)
            let expected = try #require(entry["ids"] as? [[Int]])
            #expect(expected.count == cases.count)
            for (i, (text, ids)) in zip(cases, expected).enumerated() {
                #expect(tokenizer.encode(text) == ids, "\(name) case \(i)")
            }
        }
    }

    /// A Metaspace tokenizer with no pre-tokenizer split, as Gemma's is: every word of the input is one BPE sequence.
    static func wordsTokenizer(_ words: [String]) throws -> LLMTokenizer {
        var vocab: [String: Int] = ["\u{2581}": 0]
        var merges: [[String]] = []
        func id(_ token: String) {
            if vocab[token] == nil { vocab[token] = vocab.count }
        }
        for word in words {
            var prefix = "\u{2581}"
            for ch in word {
                id(String(ch))
                id(prefix + String(ch))
                merges.append([prefix, String(ch)])
                prefix += String(ch)
            }
        }
        let root: [String: Any] = [
            "decoder": ["type": "Metaspace", "replacement": "\u{2581}"],
            "model": ["type": "BPE", "vocab": vocab, "merges": merges],
        ]
        return try LLMTokenizer(data: JSONSerialization.data(withJSONObject: root))
    }

    /// 160KB as one merge sequence: the loop that rescanned the whole sequence for every merge took 67s on this on an
    /// Apple M6, the heap 24ms.
    @Test func longInputEncodesInLinearishTime() throws {
        let words = ["the", "quick", "brown", "fox", "jumps", "over", "lazy", "dog", "tokenizer", "diffusion"]
        let tokenizer = try Self.wordsTokenizer(words)
        var text = ""
        var count = 0
        while text.utf8.count < 160_000 {
            text += " " + words[count % words.count]
            count += 1
        }
        let clock = ContinuousClock()
        var ids: [Int] = []
        let took = clock.measure { ids = tokenizer.encode(text) }
        #expect(ids.count == count, "every word merges into one token")
        #expect(took < .seconds(2), "encoding \(text.utf8.count) bytes took \(took)")
    }
}
#endif
