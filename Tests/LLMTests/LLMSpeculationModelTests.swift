#if canImport(AntKernels)
import Foundation
import LLM
import Testing

/// Real model files: speculation runs by default and reports it, stays off with `speculative: false`, and greedy text
/// matches with it on and off, on fresh, follow-up and streamed turns, greedy and sampled at the chat default.
///
///     DAL_LLM_SPECULATION_MODELS=/path/a.antk:/path/b.antk [DAL_LLM_SPECULATION_BACKEND=metal] swift test \
///         --filter LLMSpeculationModelTests
///
/// Each model needs a draft (its own MTP head, or an EAGLE-3 or assistant file it finds next to it) and a
/// tokenizer.json beside it. The suite prints one line per turn with the draft acceptance and the decode speed.
@Suite(.serialized, .enabled(if: ProcessInfo.processInfo.environment["DAL_LLM_SPECULATION_MODELS"] != nil))
struct LLMSpeculationModelTests {
    static var models: [String] {
        (ProcessInfo.processInfo.environment["DAL_LLM_SPECULATION_MODELS"] ?? "")
            .split(separator: ":").map(String.init).filter { !$0.isEmpty }
    }

    static var backend: LLMBackendPreference {
        ProcessInfo.processInfo.environment["DAL_LLM_SPECULATION_BACKEND"].flatMap(LLMBackendPreference.init) ?? .auto
    }

    static let first = "Write a Swift function that returns the n-th Fibonacci number, then explain its complexity."
    static let followUp = "Now make it iterative and say why that is faster."

    struct Turn {
        let text: String
        let stats: LLMGenerationStats
    }

    static func describe(_ model: String, _ label: String, _ s: LLMGenerationStats, backend: LLMBackend) -> String {
        let name = URL(fileURLWithPath: model).deletingPathExtension().lastPathComponent
        let acceptance = s.draftAcceptance.map { String(format: "%.0f%%", $0 * 100) } ?? "n/a"
        return "\(name) \(backend.displayName) \(label): speculation \(s.speculativeMethod?.rawValue ?? s.usedSpeculation.map { $0 ? "on" : "off" } ?? "unknown"), "
            + "\(s.verifySteps) rounds, \(s.acceptedDraftTokens)/\(s.draftedTokens) drafts accepted (\(acceptance)), "
            + "\(s.generatedTokens) tokens at \(String(format: "%.1f", s.tokensPerSecond)) tok/s"
    }

    /// A fresh turn, a follow-up turn and a streamed fresh turn on one session.
    static func run(_ llm: LLM, _ options: LLMOptions) async throws -> [Turn] {
        let session = try llm.session(context: 2048)
        var turns: [Turn] = []
        let a = try await session.respond(to: first, options: options)
        turns.append(Turn(text: a, stats: try #require(session.lastGenerationStats)))
        let b = try await session.respond(to: followUp, options: options)
        turns.append(Turn(text: b, stats: try #require(session.lastGenerationStats)))
        session.reset()
        var streamed = ""
        for try await piece in session.stream(first, options: options) { streamed += piece }
        turns.append(Turn(text: streamed, stats: try #require(session.lastGenerationStats)))
        return turns
    }

    @Test(arguments: models)
    func speculationRunsByDefaultAndStopsWhenTurnedOff(_ model: String) async throws {
        let llm = try LLM.load(path: model, context: 2048, backend: Self.backend)
        let labels = ["fresh", "follow-up", "streamed"]
        let greedy = LLMOptions(maxTokens: 256)
        let sampled = LLMOptions(maxTokens: 256, temperature: 0.6, topP: 0.95, topK: 40, seed: 7)
        for (name, options) in [("greedy", greedy), ("sampled", sampled)] {
            var off = options
            off.speculative = false
            let withDrafts = try await Self.run(llm, options)
            let without = try await Self.run(llm, off)
            for (i, label) in labels.enumerated() {
                let on = withDrafts[i], plain = without[i]
                print(Self.describe(model, "\(name) \(label) on", on.stats, backend: llm.info.backend))
                print(Self.describe(model, "\(name) \(label) off", plain.stats, backend: llm.info.backend))
                #expect(on.stats.usedSpeculation == true, "\(name) \(label): no speculation with it on")
                #expect(plain.stats.usedSpeculation == false, "\(name) \(label): speculation with it off")
                #expect(on.stats.speculativeMethod != nil || llm.info.family == .gemma4,
                        "\(name) \(label): speculation ran without naming its draft")
                if name == "greedy" {
                    #expect(on.text == plain.text, "\(name) \(label): greedy text differs with speculation on and off")
                } else if on.text != plain.text {
                    print("note: \(name) \(label) text differs with speculation on and off for seed 7")
                }
            }
        }
    }
}
#endif
