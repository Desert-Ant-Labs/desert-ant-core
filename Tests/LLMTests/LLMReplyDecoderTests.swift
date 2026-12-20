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

    /// Muse Glimmer channel markers marked `special: true` (matching `tokenizer.json`) plus ordinary tokens.
    static let museGlimmerTokenizer: LLMTokenizer = {
        let words = [
            "to", "\u{2581}to", "=self", "=self:", "=commentary", "=user", "=tool", "assistant",
            "Check", "\u{2581}2+2=4.", "Plan.", "Checking.", "Done.", "4",
            "Still", "\u{2581}thinking.", "Hello.", "a", "\u{2581}here", "redirect_to=/home",
            "Secret.", "\u{2581}world",
        ]
        var vocab: [String: Int] = [:]
        for w in words { vocab[w] = vocab.count }
        let added = [
            ("<|begin_of_text|>", 200000), ("<|eot|>", 200001), ("<|start|>", 200002),
            ("<|message|>", 200003), ("<|eom|>", 200004), ("<|end_of_text|>", 200005),
        ].map { ["id": $0.1, "content": $0.0, "special": true] as [String: Any] }
        let root: [String: Any] = ["model": ["type": "BPE", "vocab": vocab, "merges": []], "added_tokens": added]
        return try! LLMTokenizer(data: JSONSerialization.data(withJSONObject: root))
    }()

    static func mgIDs(_ pieces: [String]) -> [Int] { pieces.map { museGlimmerTokenizer.tokenID(for: $0)! } }

    static func decodeMG(_ tokens: [Int], thinking: Bool?) -> (LLMReplyDecoder, [String]) {
        var d = LLMReplyDecoder(tokenizer: museGlimmerTokenizer, format: .museGlimmer, thinking: thinking)
        var pieces = tokens.map { d.push($0) }
        pieces.append(d.finish())
        return (d, pieces.filter { !$0.isEmpty })
    }

    @Test func museGlimmerThinkingOffRoutesChannelsAndHidesPrivateReasoning() {
        let tokens = Self.mgIDs([
            "\u{2581}to", "=self", "<|message|>", "Check", "\u{2581}2+2=4.", "<|eom|>",
            "<|start|>", "assistant", "\u{2581}to", "=user", "<|message|>", "4", "<|eot|>",
        ])
        let (d, pieces) = Self.decodeMG(tokens, thinking: false)
        #expect(d.text == "4")
        #expect(pieces == ["4"])
        #expect(d.answer == "4")
        #expect(d.thought == "Check 2+2=4.")
        // Plain decode drops special tokens and glues recipient headers and reasoning to the answer.
        #expect(Self.museGlimmerTokenizer.decode(tokens) == " to=selfCheck 2+2=4.assistant to=user4")
    }

    @Test func museGlimmerThinkingOnKeepsReasoningInlineAndAnswerClean() {
        let tokens = Self.mgIDs([
            "\u{2581}to", "=self", "<|message|>", "Check", "\u{2581}2+2=4.", "<|eom|>",
            "<|start|>", "assistant", "\u{2581}to", "=user", "<|message|>", "4", "<|eot|>",
        ])
        for thinking in [true, nil] as [Bool?] {
            let (d, pieces) = Self.decodeMG(tokens, thinking: thinking)
            #expect(d.text == "<|start|>assistant to=self<|message|>Check 2+2=4.<|eom|>4")
            #expect(pieces.joined() == d.text)
            #expect(d.answer == "4")
            #expect(d.thought == "Check 2+2=4.")
            let parsed = LLMThinkingParser.split(d.text)
            #expect(parsed.thought == "Check 2+2=4.")
            #expect(parsed.answer == "4")
        }
    }

    @Test func museGlimmerCommentarySeparatesFromUserWithBlankLine() {
        let tokens = Self.mgIDs([
            "\u{2581}to", "=self", "<|message|>", "Plan.", "<|eom|>",
            "<|start|>", "assistant", "\u{2581}to", "=commentary", "<|message|>", "Checking.", "<|eom|>",
            "<|start|>", "assistant", "\u{2581}to", "=user", "<|message|>", "Done.", "<|eot|>",
        ])
        let (off, offPieces) = Self.decodeMG(tokens, thinking: false)
        #expect(off.text == "Checking.\n\nDone.")
        #expect(offPieces == ["Checking.", "\n\nDone."])
        #expect(off.answer == "Checking.\n\nDone.")
        #expect(off.thought == "Plan.")

        let (on, onPieces) = Self.decodeMG(tokens, thinking: true)
        #expect(on.text == "<|start|>assistant to=self<|message|>Plan.<|eom|>Checking.\n\nDone.")
        #expect(onPieces.joined() == on.text)
        #expect(on.answer == "Checking.\n\nDone.")
        #expect(on.thought == "Plan.")
        #expect(LLMThinkingParser.split(on.text) == LLMThinkingOutput(thought: "Plan.", answer: "Checking.\n\nDone."))
    }

    @Test func museGlimmerUnclosedSelfEndingInEotOrCut() {
        let endingInEot = Self.mgIDs([
            "\u{2581}to", "=self", "<|message|>", "Still", "\u{2581}thinking.", "<|eot|>",
        ])
        let cutMidThought = Self.mgIDs([
            "\u{2581}to", "=self", "<|message|>", "Still", "\u{2581}thinking.",
        ])
        for tokens in [endingInEot, cutMidThought] {
            let (off, offPieces) = Self.decodeMG(tokens, thinking: false)
            #expect(off.text.isEmpty)
            #expect(offPieces.isEmpty)
            #expect(off.answer.isEmpty)
            #expect(off.thought == "Still thinking.")

            let (on, onPieces) = Self.decodeMG(tokens, thinking: true)
            #expect(on.text == "<|start|>assistant to=self<|message|>Still thinking.")
            #expect(onPieces.joined() == on.text)
            #expect(on.answer.isEmpty)
            #expect(on.thought == "Still thinking.")
            #expect(LLMThinkingParser.split(on.text) == LLMThinkingOutput(thought: "Still thinking.", answer: ""))
        }
    }

    @Test func museGlimmerDirectUserReplyHasNoThought() {
        let tokens = Self.mgIDs(["\u{2581}to", "=user", "<|message|>", "Hello.", "<|eot|>"])
        for thinking in [false, true, nil] as [Bool?] {
            let (d, pieces) = Self.decodeMG(tokens, thinking: thinking)
            #expect(d.text == "Hello.")
            #expect(pieces == ["Hello."])
            #expect(d.answer == "Hello.")
            #expect(d.thought == nil)
        }
    }

    @Test func museGlimmerCommentaryThenSelfThenUserPreservesBlankLineInParser() {
        let tokens = Self.mgIDs([
            "\u{2581}to", "=commentary", "<|message|>", "Checking.", "<|eom|>",
            "<|start|>", "assistant", "\u{2581}to", "=self", "<|message|>", "Plan.", "<|eom|>",
            "<|start|>", "assistant", "\u{2581}to", "=user", "<|message|>", "Done.", "<|eot|>",
        ])
        let (off, offPieces) = Self.decodeMG(tokens, thinking: false)
        #expect(off.text == "Checking.\n\nDone.")
        #expect(offPieces == ["Checking.", "\n\nDone."])
        #expect(off.answer == "Checking.\n\nDone.")
        #expect(off.thought == "Plan.")

        let (on, onPieces) = Self.decodeMG(tokens, thinking: true)
        #expect(on.text == "Checking.<|start|>assistant to=self<|message|>Plan.<|eom|>\n\nDone.")
        #expect(onPieces.joined() == on.text)
        #expect(on.answer == "Checking.\n\nDone.")
        #expect(on.thought == "Plan.")
        #expect(LLMThinkingParser.split(on.text) == LLMThinkingOutput(thought: "Plan.", answer: "Checking.\n\nDone."))
    }

    @Test func museGlimmerUnframedRepliesStreamWithoutBeingDropped() {
        // Single-token prefix of "assistant" ("a") is preserved with or without <|eot|>.
        for suffix in [[], ["<|eot|>"]] {
            let tokens = Self.mgIDs(["a"] + suffix)
            let (d, pieces) = Self.decodeMG(tokens, thinking: false)
            #expect(d.text == "a")
            #expect(pieces == ["a"])
            #expect(d.answer == "a")
            #expect(d.thought == nil)
        }

        // "assistant here" switches to streaming body as soon as " here" rules out a header.
        let assistantHere = Self.mgIDs(["assistant", "\u{2581}here", "<|eot|>"])
        var dAH = LLMReplyDecoder(tokenizer: Self.museGlimmerTokenizer, format: .museGlimmer, thinking: false)
        #expect(dAH.push(assistantHere[0]) == "")
        #expect(dAH.push(assistantHere[1]) == "assistant here")
        #expect(dAH.push(assistantHere[2]) == "")
        #expect(dAH.finish() == "")
        #expect(dAH.text == "assistant here")
        #expect(dAH.answer == "assistant here")

        // "redirect_to=/home" never matches a header prefix and streams on token 0.
        let redirect = Self.mgIDs(["redirect_to=/home", "\u{2581}world", "<|eot|>"])
        var dRedir = LLMReplyDecoder(tokenizer: Self.museGlimmerTokenizer, format: .museGlimmer, thinking: false)
        #expect(dRedir.push(redirect[0]) == "redirect_to=/home")
        #expect(dRedir.push(redirect[1]) == " world")
        #expect(dRedir.push(redirect[2]) == "")
        #expect(dRedir.finish() == "")
        #expect(dRedir.text == "redirect_to=/home world")
        #expect(dRedir.answer == "redirect_to=/home world")

        // Unframed text followed by <|eot|> with no <|message|> is preserved.
        let plainEot = Self.mgIDs(["Hello.", "<|eot|>"])
        let (dPlain, plainPieces) = Self.decodeMG(plainEot, thinking: false)
        #expect(dPlain.text == "Hello.")
        #expect(plainPieces == ["Hello."])
        #expect(dPlain.answer == "Hello.")
    }

    @Test func museGlimmerMalformedOrUnknownFramedRecipientsNeverLeakToVisibleOutput() {
        let malformedSelf = Self.mgIDs([
            "\u{2581}to", "=self:", "<|message|>", "Secret.", "<|eom|>",
            "<|start|>", "assistant", "\u{2581}to", "=user", "<|message|>", "Done.", "<|eot|>",
        ])
        let unknownTool = Self.mgIDs([
            "<|start|>", "assistant", "\u{2581}to", "=tool", "<|message|>", "Secret.", "<|eom|>",
            "<|start|>", "assistant", "\u{2581}to", "=user", "<|message|>", "Done.", "<|eot|>",
        ])
        for tokens in [malformedSelf, unknownTool] {
            for thinking in [false, true] {
                let (d, _) = Self.decodeMG(tokens, thinking: thinking)
                #expect(d.text == "Done.")
                #expect(d.answer == "Done.")
                #expect(d.thought == nil)
            }
        }
    }
}
#endif
