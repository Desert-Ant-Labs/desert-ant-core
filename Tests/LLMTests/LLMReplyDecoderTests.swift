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
            "to", "\u{2581}to", "=self", "=self:", "=commentary", "=user", "=tool", "=bash",
            "=fs.read_file", "=very_long_namespace_prefix_for_testing_over_sixty_four_characters.tool_action_name",
            "=bad:tool", "assistant",
            "Check", "\u{2581}2+2=4.", "Plan.", "Checking.", "Done.", "4",
            "Still", "\u{2581}thinking.", "Hello.", "a", "\u{2581}here", "redirect_to=/home",
            "Secret.", "\u{2581}world", "\n", "\u{2581}",
            "<atem:", "function_calls>", "other>", "\n<atem:invoke", "\u{2581}name=\"bash\">\n</atem:invoke>\n</atem:function_calls>",
            "\u{2581}name=\"ls\">\n</atem:invoke>\n</atem:function_calls>",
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

    static func decodeMG(_ tokens: [Int], thinking: Bool?, allowToolCalls: Bool = false) -> (LLMReplyDecoder, [String]) {
        var d = LLMReplyDecoder(
            tokenizer: museGlimmerTokenizer,
            format: .museGlimmer,
            thinking: thinking,
            allowToolCalls: allowToolCalls
        )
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

    @Test func museGlimmerNativeToolCallRecipientPassesAtemBlockThroughWhenEnabled() {
        let tokens = Self.mgIDs([
            "\u{2581}to", "=self", "<|message|>", "Plan.", "<|eom|>",
            "<|start|>", "assistant", "\u{2581}to", "=bash", "<|message|>",
            "<atem:", "function_calls>", "\n<atem:invoke", "\u{2581}name=\"bash\">\n</atem:invoke>\n</atem:function_calls>",
            "<|eot|>",
        ])
        let expected = "<atem:function_calls>\n<atem:invoke name=\"bash\">\n</atem:invoke>\n</atem:function_calls>"

        // When tools are active (allowToolCalls: true), valid tool-call <atem:function_calls> blocks pass through.
        let (dOff, piecesOff) = Self.decodeMG(tokens, thinking: false, allowToolCalls: true)
        #expect(dOff.thought == "Plan.")
        #expect(dOff.answer == expected)
        #expect(dOff.text == expected)
        #expect(piecesOff.joined() == expected)

        let (dOn, piecesOn) = Self.decodeMG(tokens, thinking: true, allowToolCalls: true)
        let expectedOnText = "<|start|>assistant to=self<|message|>Plan.<|eom|>" + expected
        #expect(dOn.thought == "Plan.")
        #expect(dOn.answer == expected)
        #expect(dOn.text == expectedOnText)
        #expect(piecesOn.joined() == expectedOnText)
        #expect(LLMThinkingParser.split(dOn.text).thought == "Plan.")
        #expect(LLMThinkingParser.split(dOn.text).answer == expected)

        // Without tools declared (default allowToolCalls: false), hallucinated tool calls stay suppressed.
        let (dSuppressed, _) = Self.decodeMG(tokens, thinking: false)
        #expect(dSuppressed.thought == "Plan.")
        #expect(dSuppressed.answer.isEmpty)
        #expect(dSuppressed.text.isEmpty)
    }

    @Test func museGlimmerDirectUnframedToolCallHandlesLongAndNamespacedRecipients() {
        let expected = "<atem:function_calls>\n<atem:invoke name=\"bash\">\n</atem:invoke>\n</atem:function_calls>"
        let longRecipientTokens = Self.mgIDs([
            "\u{2581}to", "=very_long_namespace_prefix_for_testing_over_sixty_four_characters.tool_action_name",
            "<|message|>",
            "<atem:", "function_calls>", "\n<atem:invoke", "\u{2581}name=\"bash\">\n</atem:invoke>\n</atem:function_calls>",
            "<|eot|>",
        ])
        let namespacedTokens = Self.mgIDs([
            "to", "=fs.read_file", "<|message|>",
            "<atem:", "function_calls>", "\n<atem:invoke", "\u{2581}name=\"bash\">\n</atem:invoke>\n</atem:function_calls>",
            "<|eot|>",
        ])
        for tokens in [longRecipientTokens, namespacedTokens] {
            let (d, pieces) = Self.decodeMG(tokens, thinking: false, allowToolCalls: true)
            #expect(d.text == expected)
            #expect(d.answer == expected)
            #expect(pieces.joined() == expected)
            #expect(!d.text.contains("to="))
        }
    }

    @Test func museGlimmerParallelToolCallsAndCommentaryKeepCleanSeparators() {
        let call1 = "<atem:function_calls>\n<atem:invoke name=\"bash\">\n</atem:invoke>\n</atem:function_calls>"
        let call2 = "<atem:function_calls>\n<atem:invoke name=\"ls\">\n</atem:invoke>\n</atem:function_calls>"

        // Parallel tool calls separated by <|eom|>.
        let parallelTokens = Self.mgIDs([
            "\u{2581}to", "=bash", "<|message|>",
            "<atem:", "function_calls>", "\n<atem:invoke", "\u{2581}name=\"bash\">\n</atem:invoke>\n</atem:function_calls>",
            "<|eom|>",
            "<|start|>", "assistant", "\u{2581}to", "=fs.read_file", "<|message|>", "\n",
            "<atem:", "function_calls>", "\n<atem:invoke", "\u{2581}name=\"ls\">\n</atem:invoke>\n</atem:function_calls>",
            "<|eot|>",
        ])
        let (dPar, parPieces) = Self.decodeMG(parallelTokens, thinking: false, allowToolCalls: true)
        #expect(dPar.text == "\(call1)\n\n\(call2)")
        #expect(dPar.answer == "\(call1)\n\n\(call2)")
        #expect(parPieces.joined() == dPar.text)

        // Commentary followed by a tool call.
        let commentaryTokens = Self.mgIDs([
            "\u{2581}to", "=commentary", "<|message|>", "Checking.", "<|eom|>",
            "<|start|>", "assistant", "\u{2581}to", "=bash", "<|message|>", "\u{2581}",
            "<atem:", "function_calls>", "\n<atem:invoke", "\u{2581}name=\"bash\">\n</atem:invoke>\n</atem:function_calls>",
            "<|eot|>",
        ])
        let (dCom, comPieces) = Self.decodeMG(commentaryTokens, thinking: false, allowToolCalls: true)
        #expect(dCom.text == "Checking.\n\n\(call1)")
        #expect(dCom.answer == "Checking.\n\n\(call1)")
        #expect(comPieces.joined() == dCom.text)
    }

    @Test func museGlimmerDivergingTruncatedAndMalformedToolCallsStaySuppressed() {
        // Partial <atem: prefix that diverges (<atem:other>) must stay suppressed.
        let diverging = Self.mgIDs([
            "<|start|>", "assistant", "\u{2581}to", "=bash", "<|message|>", "<atem:", "other>", "<|eom|>",
            "<|start|>", "assistant", "\u{2581}to", "=user", "<|message|>", "Done.", "<|eot|>",
        ])
        let (dDiv, _) = Self.decodeMG(diverging, thinking: false, allowToolCalls: true)
        #expect(dDiv.text == "Done.")
        #expect(dDiv.answer == "Done.")

        // Truncated partial <atem: at <|eom|> or finish() must stay suppressed.
        let truncatedEom = Self.mgIDs([
            "<|start|>", "assistant", "\u{2581}to", "=bash", "<|message|>", "<atem:", "<|eom|>",
            "<|start|>", "assistant", "\u{2581}to", "=user", "<|message|>", "Done.", "<|eot|>",
        ])
        let (dTruncEom, _) = Self.decodeMG(truncatedEom, thinking: false, allowToolCalls: true)
        #expect(dTruncEom.text == "Done.")
        #expect(dTruncEom.answer == "Done.")

        let truncatedEOF = Self.mgIDs([
            "<|start|>", "assistant", "\u{2581}to", "=bash", "<|message|>", "<atem:",
        ])
        let (dTruncEOF, _) = Self.decodeMG(truncatedEOF, thinking: false, allowToolCalls: true)
        #expect(dTruncEOF.text.isEmpty)
        #expect(dTruncEOF.answer.isEmpty)

        // Malformed recipient whose body starts with <atem:function_calls> must stay suppressed.
        for tokens in [
            Self.mgIDs([
                "<|start|>", "assistant", "\u{2581}to", "=bad:tool", "<|message|>",
                "<atem:", "function_calls>", "\n<atem:invoke", "\u{2581}name=\"bash\">\n</atem:invoke>\n</atem:function_calls>",
                "<|eom|>",
                "<|start|>", "assistant", "\u{2581}to", "=user", "<|message|>", "Done.", "<|eot|>",
            ]),
            Self.mgIDs([
                "\u{2581}to", "=bad:tool", "<|message|>",
                "<atem:", "function_calls>", "\n<atem:invoke", "\u{2581}name=\"bash\">\n</atem:invoke>\n</atem:function_calls>",
                "<|eom|>",
                "<|start|>", "assistant", "\u{2581}to", "=user", "<|message|>", "Done.", "<|eot|>",
            ]),
        ] {
            let (dMal, _) = Self.decodeMG(tokens, thinking: false, allowToolCalls: true)
            #expect(dMal.text == "Done.")
            #expect(dMal.answer == "Done.")
        }
    }

    @Test func museGlimmerSuppressedMaybeToolCallResetsPartialUTF8State() throws {
        // ByteLevel tokenizer where "x\u{00F0}" produces ASCII 'x' (forcing divergence from `<atem:function_calls>`)
        // followed by a dangling leading UTF-8 byte 0xF0 left pending inside `answerDecoder`.
        let vocab: [String: Int] = [
            "to": 0, "=bash": 1, "assistant": 2, "\u{0120}to": 3, "=user": 4,
            "x\u{00F0}": 5, "Done.": 6,
        ]
        let added = [
            ("<|begin_of_text|>", 200000), ("<|eot|>", 200001), ("<|start|>", 200002),
            ("<|message|>", 200003), ("<|eom|>", 200004), ("<|end_of_text|>", 200005),
        ].map { ["id": $0.1, "content": $0.0, "special": true] as [String: Any] }
        let root: [String: Any] = [
            "model": ["type": "BPE", "vocab": vocab, "merges": []],
            "added_tokens": added,
            "decoder": ["type": "ByteLevel"],
        ]
        let tok = try LLMTokenizer(data: JSONSerialization.data(withJSONObject: root))
        let seq = [
            "<|start|>", "assistant", "\u{0120}to", "=bash", "<|message|>", "x\u{00F0}", "<|eom|>",
            "<|start|>", "assistant", "\u{0120}to", "=user", "<|message|>", "Done.", "<|eot|>",
        ].map { tok.tokenID(for: $0)! }

        var d = LLMReplyDecoder(tokenizer: tok, format: .museGlimmer, thinking: false, allowToolCalls: true)
        var pieces = seq.map { d.push($0) }
        pieces.append(d.finish())
        #expect(d.text == "Done.")
        #expect(d.answer == "Done.")
        #expect(pieces.joined() == "Done.")
    }

    @Test func museGlimmerUnframedHeaderWithTrailingSpaceKeepsPrivateReasoningHidden() {
        let tokens = Self.mgIDs([
            "\u{2581}to", "=self", "\u{2581}", "<|message|>", "Secret.", "<|eom|>",
            "<|start|>", "assistant", "\u{2581}to", "=user", "<|message|>", "Done.", "<|eot|>",
        ])
        let (d, pieces) = Self.decodeMG(tokens, thinking: false)
        #expect(d.thought == "Secret.")
        #expect(d.answer == "Done.")
        #expect(d.text == "Done.")
        #expect(pieces.joined() == "Done.")
    }

    @Test func diffusionCanvasTextStripsLeadingGemmaThoughtChannelAndKeepsLaterCanvases() throws {
        // Gemma 4 / DiffusionGemma emits `<|channel>` (special), `"thought"`, `"\n"`, `<channel|>` (special)
        // at the start of canvas 0. Special tokens decode to empty strings, so raw decode leaks `"thought\n"`.
        let vocab: [String: Int] = [
            "thought": 0, "\n": 1, "|": 2, "A": 3, "plan": 4,
        ]
        let added = [
            ("<|channel>", 100), ("<channel|>", 101),
            ("<think>", 102), ("</think>", 103),
        ].map { ["id": $0.1, "content": $0.0, "special": true] as [String: Any] }
        let root: [String: Any] = [
            "model": ["type": "BPE", "vocab": vocab, "merges": []],
            "added_tokens": added,
        ]
        let tok = try LLMTokenizer(data: JSONSerialization.data(withJSONObject: root))

        // Empty thought block before visible table on canvas 0.
        let emptyThoughtAndTable = [100, 0, 1, 101, 2, 3]
        #expect(LLMDiffusionEvent.decodeVisibleText(emptyThoughtAndTable, tokenizer: tok, canvasIndex: 0) == "|A")

        // Non-empty thought block before visible answer on canvas 0.
        let thoughtAndAnswer = [100, 0, 1, 4, 101, 1, 2, 3]
        #expect(LLMDiffusionEvent.decodeVisibleText(thoughtAndAnswer, tokenizer: tok, canvasIndex: 0) == "|A")

        // Still inside unclosed thought channel on early steps: hide until visible tokens arrive.
        let partialThought = [100, 0, 1]
        #expect(LLMDiffusionEvent.decodeVisibleText(partialThought, tokenizer: tok, canvasIndex: 0) == "")

        // Real answer starting with ordinary word "thought\n" on canvas 0 (no opener token) is preserved.
        let answerStartingWithThought = [0, 1, 2, 3]
        #expect(LLMDiffusionEvent.decodeVisibleText(answerStartingWithThought, tokenizer: tok, canvasIndex: 0) == "thought\n|A")

        // Real answer starting with "thought\n" immediately after a real `<|channel>thought\n<channel|>` block is preserved.
        let thoughtThenThoughtAnswer = [100, 0, 1, 101, 0, 1, 2, 3]
        #expect(LLMDiffusionEvent.decodeVisibleText(thoughtThenThoughtAnswer, tokenizer: tok, canvasIndex: 0) == "thought\n|A")

        // Unmatched closing token on canvas 0 when the prompt did NOT prefill an opener is preserved (not stripped).
        let unmatchedCloseNoPrefill = [4, 101, 1, 2, 3]
        #expect(LLMDiffusionEvent.decodeVisibleText(unmatchedCloseNoPrefill, tokenizer: tok, canvasIndex: 0) == "plan\n|A")

        // Prompt-prefilled `<|channel>thought\n`: hidden BEFORE `<channel|>` arrives, visible AFTER, and works across canvases.
        let prefilledPrompt = [2, 100, 0, 1]
        let prefillFilter = LLMDiffusionCanvasFilter(tokenizer: tok, promptTokens: prefilledPrompt)
        let prefillBeforeClose = prefillFilter.decode(
            committedTokens: [4],
            draftTokens: [4, 4],
            canvasIndex: 0,
            isFinalStep: false
        )
        #expect(prefillBeforeClose.committedText == "")
        #expect(prefillBeforeClose.draftText == "")
        let prefillC0Final = prefillFilter.decode(
            committedTokens: [4, 4],
            draftTokens: [4, 4],
            canvasIndex: 0,
            isFinalStep: true
        )
        #expect(prefillC0Final.committedText == "")
        #expect(prefillC0Final.draftText == "")
        let prefillC1Close = prefillFilter.decode(
            committedTokens: [4, 101, 1, 2, 3],
            draftTokens: [4, 101, 1, 2, 3],
            canvasIndex: 1,
            isFinalStep: true
        )
        #expect(prefillC1Close.committedText == "|A")
        #expect(prefillC1Close.draftText == "|A")

        // Prompt whose earlier `<|channel>...<channel|>` was already closed does NOT start canvas 0 inside reasoning.
        let closedHistoryPrompt = [100, 0, 1, 101, 2, 3]
        #expect(LLMDiffusionEvent.decodeVisibleText([4, 2, 3], tokenizer: tok, canvasIndex: 0, promptTokens: closedHistoryPrompt) == "plan|A")

        // User prompt containing a literal `<think>` earlier in the message (not at the trailing generation
        // prefix) must NOT falsely suppress a normal reply.
        let userMentionsThinkPrompt = [2, 102, 4, 2, 3]
        #expect(LLMDiffusionEvent.decodeVisibleText([4, 2, 3], tokenizer: tok, canvasIndex: 0, promptTokens: userMentionsThinkPrompt) == "plan|A")

        // `<think>...</think>` pair on canvas 0.
        let thinkTagged = [102, 4, 103, 1, 2, 3]
        #expect(LLMDiffusionEvent.decodeVisibleText(thinkTagged, tokenizer: tok, canvasIndex: 0) == "|A")

        // Later canvases (canvasIndex > 0) keep literal "thought\n" untouched.
        let laterCanvas = [0, 1, 2, 3]
        #expect(LLMDiffusionEvent.decodeVisibleText(laterCanvas, tokenizer: tok, canvasIndex: 1) == "thought\n|A")

        // Multi-canvas reasoning: thought opens on canvas 0, spans all of canvas 1, and closes on canvas 2.
        let multiCanvasFilter = LLMDiffusionCanvasFilter(tokenizer: tok)
        let c0Step = multiCanvasFilter.decode(
            committedTokens: [100, 0, 1],
            draftTokens: [100, 0, 1, 4],
            canvasIndex: 0,
            isFinalStep: false
        )
        #expect(c0Step.committedText == "")
        #expect(c0Step.draftText == "")
        let c0Final = multiCanvasFilter.decode(
            committedTokens: [100, 0, 1, 4],
            draftTokens: [100, 0, 1, 4],
            canvasIndex: 0,
            isFinalStep: true
        )
        #expect(c0Final.committedText == "")
        #expect(c0Final.draftText == "")
        let c1Final = multiCanvasFilter.decode(
            committedTokens: [4, 4],
            draftTokens: [4, 4],
            canvasIndex: 1,
            isFinalStep: true
        )
        #expect(c1Final.committedText == "")
        #expect(c1Final.draftText == "")
        let c2Mid = multiCanvasFilter.decode(
            committedTokens: [4],
            draftTokens: [4, 101, 1, 2, 3],
            canvasIndex: 2,
            isFinalStep: false
        )
        #expect(c2Mid.committedText == "")
        #expect(c2Mid.draftText == "|A")
        let c2Final = multiCanvasFilter.decode(
            committedTokens: [4, 101, 1, 2, 3],
            draftTokens: [4, 101, 1, 2, 3],
            canvasIndex: 2,
            isFinalStep: true
        )
        #expect(c2Final.committedText == "|A")
        #expect(c2Final.draftText == "|A")
        let c3After = multiCanvasFilter.decode(
            committedTokens: [0, 1, 2, 3],
            draftTokens: [0, 1, 2, 3],
            canvasIndex: 3,
            isFinalStep: true
        )
        #expect(c3After.committedText == "thought\n|A")
        #expect(c3After.draftText == "thought\n|A")

        // A transient opener in draftTokens that never commits does not poison canvas 1.
        let transientDraftFilter = LLMDiffusionCanvasFilter(tokenizer: tok)
        let td0 = transientDraftFilter.decode(
            committedTokens: [2, 3],
            draftTokens: [100, 0, 1],
            canvasIndex: 0,
            isFinalStep: true
        )
        #expect(td0.committedText == "|A")
        #expect(td0.draftText == "")
        let td1 = transientDraftFilter.decode(
            committedTokens: [2, 3],
            draftTokens: [2, 3],
            canvasIndex: 1,
            isFinalStep: true
        )
        #expect(td1.committedText == "|A")

        // Literal `<think>` at the start or middle of a normal answer (tokenized as ordinary BPE pieces,
        // not special opener/closer token IDs) is never deleted or truncated.
        let literalVocab: [String: Int] = [
            "<": 0, "think": 1, ">": 2, " tags": 3, "Use ": 4, "</": 5,
        ]
        let literalRoot: [String: Any] = [
            "model": ["type": "BPE", "vocab": literalVocab, "merges": []],
            "added_tokens": [],
        ]
        let literalTok = try LLMTokenizer(data: JSONSerialization.data(withJSONObject: literalRoot))
        let literalFilter = LLMDiffusionCanvasFilter(tokenizer: literalTok)
        let litC0Start = literalFilter.decode(
            committedTokens: [0, 1, 2, 3],
            draftTokens: [0, 1, 2, 3],
            canvasIndex: 0,
            isFinalStep: true
        )
        #expect(litC0Start.committedText == "<think> tags")
        #expect(litC0Start.draftText == "<think> tags")
        let litC1Mid = literalFilter.decode(
            committedTokens: [4, 0, 1, 2, 3, 5, 1, 2],
            draftTokens: [4, 0, 1, 2, 3, 5, 1, 2],
            canvasIndex: 1,
            isFinalStep: true
        )
        #expect(litC1Mid.committedText == "Use <think> tags</think>")
        #expect(litC1Mid.draftText == "Use <think> tags</think>")

        // Same check when `<think>` and `</think>` are special token IDs appearing mid-answer on canvas 0.
        let specialMidFilter = LLMDiffusionCanvasFilter(tokenizer: tok)
        let specialMid = specialMidFilter.decode(
            committedTokens: [2, 102, 4, 103, 3],
            draftTokens: [2, 102, 4, 103, 3],
            canvasIndex: 0,
            isFinalStep: true
        )
        #expect(specialMid.committedText == "|planA")
    }
}
#endif
