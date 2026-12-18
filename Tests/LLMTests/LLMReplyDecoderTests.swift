#if canImport(AntKernels)
import Foundation
@testable import LLM
import Testing

@Suite struct LLMReplyDecoderTests {
    /// Inkling's channel markers and stop token at their real ids, special as in its tokenizer.json, and a few words.
    static let tokenizer: LLMTokenizer = {
        let words = ["Ducks", "\u{2581}lay", "\u{2581}16.", "Check", "\u{2581}again.", "####", "\u{2581}18", "\u{2581}30"]
        var vocab: [String: Int] = [:]
        for w in words { vocab[w] = vocab.count }
        let added = [
            ("<|message_user|>", 200000), ("<|message_model|>", 200001), ("<|content_text|>", 200004),
            ("<|content_model_end_sampling|>", 200006), ("<|content_thinking|>", 200008), ("<|end_message|>", 200010),
        ].map { ["id": $0.1, "content": $0.0, "special": true] as [String: Any] }
        let root: [String: Any] = ["model": ["type": "BPE", "vocab": vocab, "merges": []], "added_tokens": added]
        return try! LLMTokenizer(data: JSONSerialization.data(withJSONObject: root))
    }()

    static func ids(_ pieces: [String]) -> [Int] { pieces.map { tokenizer.tokenID(for: $0)! } }

    /// A whole reply, as the model writes it after the SDK's prompt: it opens its own turn and thinks first.
    static let reply = ids([
        "<|message_model|>", "<|content_thinking|>", "Ducks", "\u{2581}lay", "\u{2581}16.", "<|end_message|>",
        "<|message_model|>", "<|content_text|>", "####", "\u{2581}18", "<|end_message|>",
    ])

    static func decode(_ tokens: [Int], thinking: Bool?, format: LLMChatFormat = .inkling) -> (LLMReplyDecoder, [String]) {
        var d = LLMReplyDecoder(tokenizer: tokenizer, format: format, thinking: thinking)
        var pieces = tokens.map { d.push($0) }
        pieces.append(d.finish())
        return (d, pieces.filter { !$0.isEmpty })
    }

    @Test func thinkingOffGivesTheAnswerAlone() {
        let (d, pieces) = Self.decode(Self.reply, thinking: false)
        #expect(d.text == "#### 18")
        #expect(pieces == ["####", " 18"])
        #expect(d.answer == "#### 18")
        #expect(d.thought == "Ducks lay 16.")
        // What the SDK returned before: the reasoning glued to the answer.
        #expect(Self.tokenizer.decode(Self.reply) == "Ducks lay 16.#### 18")
    }

    @Test func thinkingOnKeepsTheReasoningForTheParser() {
        for thinking in [true, nil] as [Bool?] {
            let (d, pieces) = Self.decode(Self.reply, thinking: thinking)
            #expect(d.text == "<|content_thinking|>Ducks lay 16.<|end_message|>#### 18")
            #expect(pieces.joined() == d.text)
            #expect(d.answer == "#### 18")
            let parsed = LLMThinkingParser.split(d.text)
            #expect(parsed.thought == "Ducks lay 16.")
            #expect(parsed.answer == "#### 18")
        }
    }

    /// A reply cut by the token limit while it still reasons has no answer.
    @Test func aReplyCutWhileThinkingHasNoAnswer() {
        let cut = Array(Self.reply.prefix(5))
        let (off, offPieces) = Self.decode(cut, thinking: false)
        #expect(off.text.isEmpty)
        #expect(offPieces.isEmpty)
        #expect(off.answer.isEmpty)
        #expect(off.thought == "Ducks lay 16.")
        let (on, _) = Self.decode(cut, thinking: true)
        #expect(LLMThinkingParser.split(on.text) == LLMThinkingOutput(thought: "Ducks lay 16.", answer: ""))
        #expect(on.answer.isEmpty)
    }

    /// A model that answers and then opens a second reasoning block: only the answer channel reaches the caller.
    @Test func reasoningAfterTheAnswerStaysOut() {
        let tokens = Self.ids([
            "<|message_model|>", "<|content_text|>", "####", "\u{2581}30", "<|end_message|>",
            "<|message_model|>", "<|content_thinking|>", "Check", "\u{2581}again.", "<|end_message|>",
            "<|content_model_end_sampling|>",
        ])
        let (d, _) = Self.decode(tokens, thinking: false)
        #expect(d.text == "#### 30")
        #expect(d.thought == "Check again.")
    }

    @Test func maxTokensKnowsWhetherTheCallerSetIt() {
        #expect(!LLMOptions().maxTokensIsSet)
        #expect(LLMOptions().maxTokens == 256)
        #expect(!LLMOptions(temperature: 0.6).maxTokensIsSet)
        #expect(LLMOptions(maxTokens: 256).maxTokensIsSet)
        #expect(LLMOptions(maxTokens: 64, temperature: 0.6).maxTokensIsSet)
        var options = LLMOptions()
        options.maxTokens = 256
        #expect(options.maxTokensIsSet)
    }

    /// Other formats decode exactly as `LLMTokenizer.decode` does, with special tokens dropped.
    @Test func otherFormatsDecodeAsBefore() {
        for format in [LLMChatFormat.chatML, .gemma4, .qwen4, .mistral, .harmony] {
            for thinking in [true, false, nil] as [Bool?] {
                let (d, pieces) = Self.decode(Self.reply, thinking: thinking, format: format)
                #expect(d.text == Self.tokenizer.decode(Self.reply))
                #expect(pieces.joined() == d.text)
                #expect(d.answer == d.text)
            }
        }
    }
}
#endif
