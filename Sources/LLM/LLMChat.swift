#if canImport(AntKernels)
import AntKernels
#if canImport(AntKernelsLLM)
import AntKernelsLLM
#endif
#if os(Android)
// Not Foundation on Android: it links ICU into the library. The tokenizer and chat templates use the host's regex
// and JSON there instead.
import FoundationEssentials
#else
import Foundation
#endif

public struct LLMMessage: Sendable, Equatable {
    public enum Role: String, Sendable, Equatable {
        case system
        case user
        case assistant
    }

    public let role: Role
    public let content: String

    public init(role: Role, content: String) {
        self.role = role
        self.content = content
    }

    public static func system(_ content: String) -> LLMMessage { .init(role: .system, content: content) }
    public static func user(_ content: String) -> LLMMessage { .init(role: .user, content: content) }
    public static func assistant(_ content: String) -> LLMMessage { .init(role: .assistant, content: content) }
}

public enum LLMChatFormat: String, Sendable, Equatable {
    case gemma4
    case chatML
    case qwen4
    case inkling
    case mistral
    case phi4
    case harmony
    case plain

    public static func defaultFormat(for family: AntLLMFamily) -> LLMChatFormat {
        switch family {
        case .gemma4: return .gemma4
        #if ANTKERNELS_HAS_DIFFUSION_GEMMA
        case .diffusionGemma: return .gemma4
        #endif
        case .qwen35: return .chatML
        case .hybrid: return .qwen4
        case .inkling: return .inkling
        case .dense: return .mistral
        case .gptoss: return .harmony
        @unknown default: return .plain
        }
    }

    public static func defaultFormat(forFamilyID familyID: UInt32) -> LLMChatFormat {
        if familyID == diffusionGemmaFamilyID { return .gemma4 }
        if let family = AntLLMFamily(rawValue: familyID) {
            return defaultFormat(for: family)
        }
        return .plain
    }

    public var bosTokenString: String? {
        switch self {
        case .gemma4: return "<bos>"
        case .mistral: return "<s>"
        case .harmony: return "<|startoftext|>"
        case .chatML, .qwen4, .inkling, .phi4, .plain: return nil
        }
    }

    public var eosTokenString: String? {
        switch self {
        case .gemma4: return "<eos>"
        case .chatML, .qwen4: return "<|im_end|>"
        case .inkling: return "<|content_model_end_sampling|>"
        case .mistral: return "</s>"
        case .phi4: return "<|end|>"
        case .harmony: return "<|return|>"
        case .plain: return nil
        }
    }

    public func stopTokenStrings() -> [String] {
        switch self {
        case .gemma4: return ["<eos>", "<turn|>"]
        case .chatML: return ["<|im_end|>", "<|endoftext|>"]
        case .qwen4: return ["<|im_end|>", "<|endoftext|>"]
        case .inkling: return ["<|content_model_end_sampling|>"]
        case .mistral: return ["</s>"]
        case .phi4: return ["<|end|>", "<|endoftext|>"]
        case .harmony: return ["<|return|>"]
        case .plain: return []
        }
    }

    public func format(messages: [LLMMessage], addGenerationPrompt: Bool = true, thinking: Bool? = nil) -> String {
        switch self {
        case .gemma4:
            var out = "<bos>"
            let enableThink = thinking == true
            var loopMessages = messages
            let hasLeadingSystem = messages.first?.role == .system
            if enableThink || hasLeadingSystem {
                out += "<|turn>system\n"
                if enableThink {
                    out += "<|think|>\n"
                }
                if hasLeadingSystem {
                    let trimmed = messages[0].content.trimmingCharacters(in: .whitespacesAndNewlines)
                    let body = (enableThink && trimmed.hasPrefix("<|think|>"))
                        ? String(trimmed.dropFirst("<|think|>".count)).trimmingCharacters(in: .whitespacesAndNewlines)
                        : trimmed
                    out += body
                    loopMessages = Array(messages.dropFirst())
                }
                out += "<turn|>\n"
            }
            for m in loopMessages {
                let role = (m.role == .assistant) ? "model" : m.role.rawValue
                let body = m.content.trimmingCharacters(in: .whitespacesAndNewlines)
                out += "<|turn>\(role)\n\(body)<turn|>\n"
            }
            if addGenerationPrompt { out += "<|turn>model\n" }
            return out

        case .chatML:
            var out = ""
            for m in messages {
                let body = m.content.trimmingCharacters(in: .whitespacesAndNewlines)
                out += "<|im_start|>\(m.role.rawValue)\n\(body)<|im_end|>\n"
            }
            if addGenerationPrompt {
                out += "<|im_start|>assistant\n"
                if thinking == false {
                    out += "<think>\n\n</think>\n\n"
                } else {
                    out += "<think>\n"
                }
            }
            return out

        case .qwen4:
            let effort = (thinking == false) ? "off" : "high"
            var out = "<|im_start|>system\nReasoning effort is set to \(effort).<|im_end|>\n"
            for m in messages {
                switch m.role {
                case .system, .user:
                    out += "<|im_start|>\(m.role.rawValue)\n\(m.content)<|im_end|>\n"
                case .assistant:
                    let body = m.content.trimmingCharacters(in: .whitespacesAndNewlines)
                    out += "<|im_start|>assistant\n<think></think>\(body)<|im_end|>\n"
                }
            }
            if addGenerationPrompt {
                out += "<|im_start|>assistant\n<think>"
                if thinking == false {
                    out += "</think>"
                }
            }
            return out

        case .inkling:
            let effortText = (thinking == false) ? "0" : "0.9"
            let effortMsg = "<|message_system|><|content_text|>Thinking effort level: \(effortText)<|end_message|>"
            var out = ""
            var emittedEffort = false
            for m in messages {
                if !emittedEffort && m.role != .system {
                    out += effortMsg
                    emittedEffort = true
                }
                switch m.role {
                case .system:
                    out += "<|message_system|><|content_text|>\(m.content)<|end_message|>"
                case .user:
                    out += "<|message_user|><|content_text|>\(m.content)<|end_message|>"
                case .assistant:
                    out += "<|message_model|><|content_text|>\(m.content)<|end_message|><|content_model_end_sampling|>"
                }
            }
            if !emittedEffort {
                out += effortMsg
            }
            return out

        case .mistral:
            var out = "<s>"
            for m in messages {
                switch m.role {
                case .system: out += "[SYSTEM_PROMPT]\(m.content)[/SYSTEM_PROMPT]"
                case .user: out += "[INST]\(m.content)[/INST]"
                case .assistant: out += "\(m.content)</s>"
                }
            }
            return out

        case .phi4:
            var out = ""
            for m in messages {
                out += "<|\(m.role.rawValue)|>\(m.content)<|end|>"
            }
            if addGenerationPrompt { out += "<|assistant|>" }
            return out

        case .harmony:
            if let bundled = LLMChatTemplate.bundled(for: .harmony),
               let rendered = try? bundled.render(messages: messages, addGenerationPrompt: addGenerationPrompt, thinking: thinking) {
                return rendered
            }
            var out = "<|start|>system<|message|>You are ChatGPT, a large language model trained by OpenAI.\nKnowledge cutoff: 2024-06\n\nReasoning: medium\n\n# Valid channels: analysis, commentary, final. Channel must be included for every message.<|end|>"
            var loopMessages = messages
            if let first = messages.first, first.role == .system {
                if !first.content.isEmpty {
                    out += "<|start|>developer<|message|># Instructions\n\n\(first.content)\n\n<|end|>"
                }
                loopMessages = Array(messages.dropFirst())
            }
            for (idx, m) in loopMessages.enumerated() {
                switch m.role {
                case .system:
                    out += "<|start|>developer<|message|># Instructions\n\n\(m.content)\n\n<|end|>"
                case .user:
                    out += "<|start|>user<|message|>\(m.content)<|end|>"
                case .assistant:
                    let endTok = (idx == loopMessages.count - 1 && !addGenerationPrompt) ? "<|return|>" : "<|end|>"
                    out += "<|start|>assistant<|channel|>final<|message|>\(m.content)\(endTok)"
                }
            }
            if addGenerationPrompt { out += "<|start|>assistant" }
            return out

        case .plain:
            return messages.map(\.content).joined(separator: "\n")
        }
    }

    public func formatTurn(user: String, instructions: String?, isFirstTurn: Bool, thinking: Bool? = nil) -> String {
        if isFirstTurn {
            var msgs: [LLMMessage] = []
            if let instructions, !instructions.isEmpty {
                msgs.append(.system(instructions))
            }
            msgs.append(.user(user))
            return format(messages: msgs, addGenerationPrompt: true, thinking: thinking)
        }
        switch self {
        case .gemma4:
            let body = user.trimmingCharacters(in: .whitespacesAndNewlines)
            return "<turn|>\n<|turn>user\n\(body)<turn|>\n<|turn>model\n"
        case .chatML:
            let body = user.trimmingCharacters(in: .whitespacesAndNewlines)
            var out = "<|im_end|>\n<|im_start|>user\n\(body)<|im_end|>\n<|im_start|>assistant\n"
            if thinking == false {
                out += "<think>\n\n</think>\n\n"
            } else {
                out += "<think>\n"
            }
            return out
        case .qwen4:
            var out = "<|im_end|>\n<|im_start|>user\n\(user)<|im_end|>\n<|im_start|>assistant\n<think>"
            if thinking == false {
                out += "</think>"
            }
            return out
        case .inkling:
            return "<|content_model_end_sampling|><|message_user|><|content_text|>\(user)<|end_message|>"
        case .mistral:
            return "</s>[INST]\(user)[/INST]"
        case .phi4:
            return "<|end|><|user|>\(user)<|end|><|assistant|>"
        case .harmony:
            return "<|end|><|start|>user<|message|>\(user)<|end|><|start|>assistant"
        case .plain:
            return "\n\(user)"
        }
    }
}

/// A compiled Hugging Face Jinja2 chat template paired with optional BOS/EOS token strings.
public struct LLMChatTemplate: Sendable {
    public let jinja: LLMJinjaTemplate
    public let bosToken: String?
    public let eosToken: String?
    public let format: LLMChatFormat?

    public init(
        template: String,
        bosToken: String? = nil,
        eosToken: String? = nil,
        format: LLMChatFormat? = nil
    ) throws {
        self.jinja = try LLMJinjaTemplate(template: template)
        self.bosToken = bosToken ?? format?.bosTokenString
        self.eosToken = eosToken ?? format?.eosTokenString
        self.format = format
    }

    public init(
        jinja: LLMJinjaTemplate,
        bosToken: String? = nil,
        eosToken: String? = nil,
        format: LLMChatFormat? = nil
    ) {
        self.jinja = jinja
        self.bosToken = bosToken ?? format?.bosTokenString
        self.eosToken = eosToken ?? format?.eosTokenString
        self.format = format
    }

    public func render(
        messages: [LLMMessage],
        addGenerationPrompt: Bool = true,
        thinking: Bool? = nil,
        reasoningEffort: String? = nil,
        extraVariables: [String: LLMJinjaValue] = [:],
        now: Date? = nil,
        timeZone: TimeZone = .current
    ) throws -> String {
        let jinjaMessages: [LLMJinjaValue] = messages.map { m in
            .object([
                ("role", .string(m.role.rawValue)),
                ("content", .string(m.content)),
            ])
        }
        var effectiveEffort = reasoningEffort
        if effectiveEffort == nil, format == .inkling, let thinking {
            effectiveEffort = thinking ? "high" : "none"
        }
        return try jinja.renderChat(
            messages: jinjaMessages,
            addGenerationPrompt: addGenerationPrompt,
            bosToken: bosToken,
            eosToken: eosToken,
            enableThinking: thinking,
            reasoningEffort: effectiveEffort,
            extraVariables: extraVariables,
            now: now,
            timeZone: timeZone
        )
    }

    // Pre-parsed canonical upstream templates (parsed once on first access).
    private static let cachedGemma4: LLMChatTemplate? = try? LLMChatTemplate(
        template: LLMBundledTemplates.gemma4,
        bosToken: "<bos>",
        eosToken: "<eos>",
        format: .gemma4
    )
    private static let cachedQwen35: LLMChatTemplate? = try? LLMChatTemplate(
        template: LLMBundledTemplates.qwen35,
        bosToken: nil,
        eosToken: "<|im_end|>",
        format: .chatML
    )
    private static let cachedQwen4: LLMChatTemplate? = try? LLMChatTemplate(
        template: LLMBundledTemplates.qwen4,
        bosToken: nil,
        eosToken: "<|im_end|>",
        format: .qwen4
    )
    private static let cachedMistral: LLMChatTemplate? = try? LLMChatTemplate(
        template: LLMBundledTemplates.mistral,
        bosToken: "<s>",
        eosToken: "</s>",
        format: .mistral
    )
    private static let cachedHarmony: LLMChatTemplate? = try? LLMChatTemplate(
        template: LLMBundledTemplates.harmony,
        bosToken: "<|startoftext|>",
        eosToken: "<|return|>",
        format: .harmony
    )
    private static let cachedInkling: LLMChatTemplate? = try? LLMChatTemplate(
        template: LLMBundledTemplates.inkling,
        bosToken: nil,
        eosToken: "<|content_model_end_sampling|>",
        format: .inkling
    )

    /// Returns the audited upstream Hugging Face Jinja2 template for a known chat format, if bundled.
    public static func bundled(for format: LLMChatFormat) -> LLMChatTemplate? {
        switch format {
        case .gemma4: return cachedGemma4
        case .chatML: return cachedQwen35
        case .qwen4: return cachedQwen4
        case .mistral: return cachedMistral
        case .harmony: return cachedHarmony
        case .inkling: return cachedInkling
        case .phi4, .plain: return nil
        }
    }
}

/// Parsed reasoning and final answer text extracted from model output.
public struct LLMThinkingOutput: Sendable, Equatable {
    public let thought: String?
    public let answer: String

    public init(thought: String?, answer: String) {
        self.thought = thought
        self.answer = answer
    }
}

/// Splits reasoning blocks from model output across Qwen (`<think>...</think>`),
/// Gemma 4 / DiffusionGemma (`<|channel>thought...<channel|>`),
/// Inkling (`<|content_thinking|>...<|end_message|>`), and
/// Harmony / GPT-OSS (`<|channel|>analysis<|message|>...<|end|>`).
public enum LLMThinkingParser {
    private static let tagPairs: [(open: String, close: String)] = [
        ("<|channel>thought", "<channel|>"),
        ("<|start|>assistant<|channel|>analysis<|message|>", "<|end|>"),
        ("<|channel|>analysis<|message|>", "<|end|>"),
        ("<|message_model|><|content_thinking|>", "<|end_message|>"),
        ("<|content_thinking|>", "<|end_message|>"),
        ("<think>", "</think>"),
    ]

    private static let framingTokens: [String] = [
        "<|start|>assistant<|channel|>final<|message|>",
        "<|channel|>final<|message|>",
        "<|return|>",
        "<|message_model|><|content_text|>",
        "<|content_text|>",
        "<|end_message|>",
        "<|content_model_end_sampling|>",
    ]

    public static func split(_ text: String) -> LLMThinkingOutput {
        var remaining = text
        var thoughts: [String] = []
        var answerParts: [String] = []

        // Handle prompt-prefilled `<think>` where model output begins with reasoning and ends with `</think>`.
        if let closeRange = remaining.range(of: "</think>") {
            let hasEarlierOpen = remaining.range(of: "<think>").map { $0.lowerBound < closeRange.lowerBound } ?? false
            if !hasEarlierOpen {
                let rawThought = String(remaining[..<closeRange.lowerBound])
                    .trimmingCharacters(in: .whitespacesAndNewlines)
                if !rawThought.isEmpty {
                    thoughts.append(rawThought)
                }
                let tail = remaining[closeRange.upperBound...]
                remaining = String(tail.drop(while: { $0 == "\n" || $0 == "\r" }))
            }
        }

        while !remaining.isEmpty {
            var earliest: (range: Range<String.Index>, close: String)? = nil
            for pair in tagPairs {
                if let r = remaining.range(of: pair.open) {
                    if earliest == nil || r.lowerBound < earliest!.range.lowerBound {
                        earliest = (r, pair.close)
                    }
                }
            }
            guard let found = earliest else {
                answerParts.append(remaining)
                break
            }
            let before = String(remaining[..<found.range.lowerBound])
            if !before.isEmpty {
                answerParts.append(before)
            }
            let afterOpen = remaining[found.range.upperBound...]
            if let closeRange = afterOpen.range(of: found.close) {
                let rawThought = String(afterOpen[..<closeRange.lowerBound])
                    .trimmingCharacters(in: .whitespacesAndNewlines)
                if !rawThought.isEmpty {
                    thoughts.append(rawThought)
                }
                let tail = afterOpen[closeRange.upperBound...]
                remaining = String(tail.drop(while: { $0 == "\n" || $0 == "\r" }))
            } else {
                let rawThought = String(afterOpen).trimmingCharacters(in: .whitespacesAndNewlines)
                if !rawThought.isEmpty {
                    thoughts.append(rawThought)
                }
                break
            }
        }

        let joinedThought = thoughts.isEmpty ? nil : thoughts.joined(separator: "\n\n")
        var joinedAnswer = answerParts.joined()
        for token in framingTokens where joinedAnswer.contains(token) {
            joinedAnswer = joinedAnswer.replacingOccurrences(of: token, with: "")
        }
        return LLMThinkingOutput(thought: joinedThought, answer: joinedAnswer)
    }
}

/// Turns a chat reply's tokens into the text `respond` and `stream` hand back, one token at a time.
///
/// Inkling marks its channels with special tokens: `<|content_thinking|>` reasoning `<|end_message|>`, then
/// `<|message_model|><|content_text|>` answer `<|end_message|>`. It reasons even at effort 0, so decoding without
/// special tokens glues the reasoning to the front of the answer. For Inkling with thinking off the caller gets the
/// answer only, and the reasoning is kept for `LLMSession.lastThought`. With thinking on, the reasoning stays inline
/// as `<|content_thinking|>...<|end_message|>`, which `LLMThinkingParser.split` separates, as for the other families.
/// Any other format decodes as it always has.
struct LLMReplyDecoder {
    static let thinkingOpen = "<|content_thinking|>"
    static let thinkingClose = "<|end_message|>"

    private let channels: (thinking: Int, end: Int, model: Int, text: Int)?
    private let inlineThought: Bool
    private var answerDecoder: LLMTokenizer.StreamDecoder
    private var thoughtDecoder: LLMTokenizer.StreamDecoder
    private var inThought = false
    private var thoughts: [String] = []
    private var currentThought = ""
    /// Everything `push` and `finish` returned so far.
    private(set) var text = ""
    /// What a conversation's history keeps: Inkling's answer channel alone, or the whole text for other formats.
    private(set) var answer = ""

    init(tokenizer: LLMTokenizer, format: LLMChatFormat, thinking: Bool?) {
        if format == .inkling,
           let thinking = tokenizer.tokenID(for: Self.thinkingOpen),
           let end = tokenizer.tokenID(for: Self.thinkingClose),
           let model = tokenizer.tokenID(for: "<|message_model|>"),
           let text = tokenizer.tokenID(for: "<|content_text|>") {
            channels = (thinking, end, model, text)
        } else {
            channels = nil
        }
        inlineThought = thinking != false
        answerDecoder = tokenizer.makeStreamDecoder()
        thoughtDecoder = tokenizer.makeStreamDecoder()
    }

    /// The reasoning so far, blocks joined by a blank line, or `nil` when there is none.
    var thought: String? {
        guard channels != nil else { return LLMThinkingParser.split(text).thought }
        let blocks = (thoughts + (inThought ? [currentThought] : []))
            .map { $0.trimmingCharacters(in: .whitespacesAndNewlines) }
            .filter { !$0.isEmpty }
        return blocks.isEmpty ? nil : blocks.joined(separator: "\n\n")
    }

    /// The text to show for one more reply token.
    mutating func push(_ id: Int) -> String {
        let piece = route(id)
        text += piece
        return piece
    }

    /// Any text the decoder still holds once the reply has ended.
    mutating func finish() -> String {
        var piece = ""
        if inThought {
            let tail = thoughtDecoder.flush()
            currentThought += tail
            if inlineThought { piece = tail }
        } else {
            piece = answerDecoder.flush()
            answer += piece
        }
        text += piece
        return piece
    }

    private mutating func route(_ id: Int) -> String {
        guard let ch = channels else {
            let piece = answerDecoder.push(id)
            answer += piece
            return piece
        }
        switch id {
        case ch.thinking:
            guard !inThought else { return "" }
            let tail = answerDecoder.flush()
            answer += tail
            inThought = true
            return tail + (inlineThought ? Self.thinkingOpen : "")
        case ch.end:
            guard inThought else { return "" }
            let tail = thoughtDecoder.flush()
            thoughts.append(currentThought + tail)
            currentThought = ""
            inThought = false
            return inlineThought ? tail + Self.thinkingClose : ""
        case ch.model, ch.text:
            return ""
        default:
            if inThought {
                let piece = thoughtDecoder.push(id)
                currentThought += piece
                return inlineThought ? piece : ""
            }
            let piece = answerDecoder.push(id)
            answer += piece
            return piece
        }
    }
}
#endif
