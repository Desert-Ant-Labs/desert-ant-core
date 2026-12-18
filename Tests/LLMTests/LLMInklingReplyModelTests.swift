#if canImport(AntKernels)
import Foundation
@testable import LLM
import Testing

/// A real Inkling 2 Mini file: with thinking off, `respond` and `stream` give the answer channel alone, the reasoning
/// is in `lastThought`, and the history keeps only the answer. With thinking on, `LLMThinkingParser.split` separates
/// the two. The expected text comes from the same greedy reply decoded with its channel markers kept.
///
///     DAL_LLM_INKLING=/path/inkling-2-mini-silver.antk [DAL_LLM_INKLING_TOKENIZER=/path/tokenizer.json] swift test \
///         --filter LLMInklingReplyModelTests
@Suite(.serialized, .enabled(if: ProcessInfo.processInfo.environment["DAL_LLM_INKLING"] != nil))
struct LLMInklingReplyModelTests {
    static let question = "Janet's ducks lay 16 eggs per day. She eats three for breakfast every morning and bakes "
        + "muffins for her friends every day with four. She sells the remainder at the farmers' market daily for $2 "
        + "per fresh duck egg. How much in dollars does she make every day at the farmers' market?"

    static func load() throws -> LLM {
        let env = ProcessInfo.processInfo.environment
        return try LLM.load(path: env["DAL_LLM_INKLING"]!, tokenizerPath: env["DAL_LLM_INKLING_TOKENIZER"], context: 4096)
    }

    /// The reply split by its markers, from the raw tokens of the same greedy turn.
    static func expected(_ llm: LLM, thinking: Bool, options: LLMOptions) throws -> LLMThinkingOutput {
        let tokenizer = try #require(llm.tokenizer)
        let prompt = try llm.formatPrompt(messages: [.user(question)], addGenerationPrompt: true, thinking: thinking)
        var raw = options
        raw.stopTokens = Set(LLMChatFormat.inkling.stopTokenStrings().compactMap { tokenizer.tokenID(for: $0) })
        let gen = try llm.session().generate(prompt: tokenizer.encode(prompt), options: raw)
        #expect(gen.stopped, "the reply needs room to finish")
        let parsed = LLMThinkingParser.split(tokenizer.decode(gen.tokens, skipSpecialTokens: false))
        #expect(parsed.thought != nil, "Inkling reasons even at effort 0")
        #expect(!parsed.answer.isEmpty)
        return parsed
    }

    @Test func thinkingOffRespondsWithTheAnswerAlone() async throws {
        let llm = try Self.load()
        let options = LLMOptions(maxTokens: 2048, thinking: false, speculative: false)
        let want = try Self.expected(llm, thinking: false, options: options)

        let session = try llm.session()
        let reply = try await session.respond(to: Self.question, options: options)
        #expect(reply == want.answer)
        #expect(session.lastThought == want.thought)
        #expect(session.turnMessages.last == .assistant(want.answer))

        let streamed = try llm.session()
        var text = ""
        for try await piece in streamed.stream(Self.question, options: options) { text += piece }
        #expect(text == want.answer)
        #expect(streamed.lastThought == want.thought)
        #expect(streamed.turnMessages.last == .assistant(want.answer))

        let messages = try llm.session()
        let fromMessages = try await messages.respond(to: [.user(Self.question)], options: options)
        #expect(fromMessages == want.answer)
        #expect(messages.turnMessages.last == .assistant(want.answer))
    }

    /// With `maxTokens` left unset, an Inkling reply that reasons past 256 tokens still gets to its answer (45).
    @Test func theDefaultLimitLeavesRoomForTheAnswer() async throws {
        let question = "John drives for 3 hours at a speed of 60 mph and then turns around because he realizes he "
            + "forgot something very important at home.  He tries to get home in 4 hours but spends the first 2 hours "
            + "in standstill traffic.  He spends the next half-hour driving at a speed of 30mph, before being able to "
            + "drive the remaining time of the 4 hours going at 80 mph.  How far is he from home at the end of those 4 "
            + "hours?"
        let llm = try Self.load()
        let session = try llm.session()
        let reply = try await session.respond(to: question, options: LLMOptions(thinking: false, speculative: false))
        let stats = try #require(session.lastGenerationStats)
        #expect(stats.generatedTokens > 256)
        #expect(reply.contains("45"))
        #expect(session.lastThought != nil)
    }

    @Test func thinkingOnSplitsWithTheParser() async throws {
        let llm = try Self.load()
        let options = LLMOptions(maxTokens: 2048, thinking: true, speculative: false)
        let want = try Self.expected(llm, thinking: true, options: options)

        let session = try llm.session()
        let reply = try await session.respond(to: Self.question, options: options)
        #expect(LLMThinkingParser.split(reply) == want)
        #expect(session.lastThought == want.thought)
        #expect(session.turnMessages.last == .assistant(want.answer))
    }
}
#endif
