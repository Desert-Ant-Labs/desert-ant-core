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
    /// Structured multimodal content parts. Empty for plain text messages (where `content` holds the text).
    public let parts: [LLMContentPart]

    public init(role: Role, content: String) {
        self.role = role
        self.content = content
        self.parts = []
    }

    public init(role: Role, parts: [LLMContentPart]) {
        self.role = role
        self.parts = parts
        self.content = parts.compactMap {
            if case .text(let t) = $0 { return t }
            return nil
        }.joined()
    }

    public var images: [LLMImage] {
        parts.compactMap {
            if case .image(let img) = $0 { return img }
            return nil
        }
    }

    public var hasMultimodalParts: Bool {
        parts.contains {
            if case .text = $0 { return false }
            return true
        }
    }

    public static func system(_ content: String) -> LLMMessage { .init(role: .system, content: content) }
    public static func user(_ content: String) -> LLMMessage { .init(role: .user, content: content) }
    public static func user(parts: [LLMContentPart]) -> LLMMessage { .init(role: .user, parts: parts) }
    public static func user(_ text: String, images: [LLMImage]) -> LLMMessage {
        var p: [LLMContentPart] = images.map { .image($0) }
        if !text.isEmpty { p.append(.text(text)) }
        return .init(role: .user, parts: p)
    }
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
    case museGlimmer
    case plain

    public static func defaultFormat(for family: AntLLMFamily) -> LLMChatFormat {
        switch family {
        case .gemma4: return .gemma4
        #if ANTKERNELS_HAS_DIFFUSION_GEMMA
        case .diffusionGemma: return .gemma4
        #endif
        #if ANTKERNELS_HAS_MUSE_GLIMMER
        case .museGlimmer: return .museGlimmer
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
        if familyID == museGlimmerFamilyID { return .museGlimmer }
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
        case .museGlimmer: return "<|begin_of_text|>"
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
        case .museGlimmer: return "<|eot|>"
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
        case .museGlimmer: return ["<|eot|>", "<|end_of_text|>"]
        case .plain: return []
        }
    }

    private func renderPartText(_ m: LLMMessage, imagePlaceholder: String) -> String {
        guard m.hasMultimodalParts else { return m.content }
        var s = ""
        for part in m.parts {
            switch part {
            case .text(let t): s += t
            case .image: s += imagePlaceholder
            }
        }
        return s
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
                let body = renderPartText(m, imagePlaceholder: "<|image|>").trimmingCharacters(in: .whitespacesAndNewlines)
                out += "<|turn>\(role)\n\(body)<turn|>\n"
            }
            if addGenerationPrompt { out += "<|turn>model\n" }
            return out

        case .chatML:
            var out = ""
            for m in messages {
                let body = renderPartText(m, imagePlaceholder: "<|vision_start|><|image_pad|><|vision_end|>").trimmingCharacters(in: .whitespacesAndNewlines)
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
                    let body = renderPartText(m, imagePlaceholder: "<|vision_start|><|image_pad|><|vision_end|>")
                    out += "<|im_start|>\(m.role.rawValue)\n\(body)<|im_end|>\n"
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
                    if m.hasMultimodalParts {
                        for part in m.parts {
                            switch part {
                            case .text(let t):
                                out += "<|message_user|><|content_text|>\(t)<|end_message|>"
                            case .image:
                                out += "<|message_user|><|content_image|><|unused_200054|><|end_message|>"
                            }
                        }
                    } else {
                        out += "<|message_user|><|content_text|>\(m.content)<|end_message|>"
                    }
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
                case .user:
                    let body = renderPartText(m, imagePlaceholder: "[IMG]")
                    out += "[INST]\(body)[/INST]"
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

        case .museGlimmer:
            let strength = (thinking == false) ? 8 : 32
            var sysParts: [String] = [
                "You are an open source large language model trained by Meta Superintelligence Labs",
                "Knowledge cutoff: 2026-02-28.",
            ]
            var instructions = ""
            var loopMessages = messages
            if let first = messages.first, first.role == .system {
                if !first.content.isEmpty {
                    instructions = Self.escapeMuseGlimmerContent(first.content)
                    sysParts.append(instructions)
                }
                loopMessages = Array(messages.dropFirst())
            }
            if !instructions.lowercased().contains("reasoning strength:") {
                sysParts.append("Reasoning strength: \(strength).")
            }
            sysParts.append("""
            Use the appropriate recipient for each message:

            - "self": private reasoning and tool planning.
            - "commentary": user-visible intermediate updates while the assistant will continue working, including messages sent to the user before or between tool calls.
            - "user": messages that end the assistant turn, such as a completed response or clarification question that waits for the user's reply; do not use for pre-tool updates or partial responses.

            # Valid recipients: "self", "commentary", "user".
            """)
            var out = "<|begin_of_text|><|start|>system<|message|>\(sysParts.joined(separator: "\n\n"))<|eot|>"
            for m in loopMessages {
                let body = Self.escapeMuseGlimmerContent(m.content)
                switch m.role {
                case .system:
                    out += "<|start|>system<|message|>\(body)<|eot|>"
                case .user:
                    out += "<|start|>user<|message|>\(body)<|eot|>"
                case .assistant:
                    out += "<|start|>assistant to=user<|message|>\(body)<|eot|>"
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
        case .museGlimmer:
            return "<|eot|><|start|>user<|message|>\(Self.escapeMuseGlimmerContent(user))<|eot|><|start|>assistant"
        case .plain:
            return "\n\(user)"
        }
    }

    private static func escapeMuseGlimmerContent(_ value: String) -> String {
        value
            .replacingOccurrences(of: "<|", with: "< |")
            .replacingOccurrences(of: "<image>", with: "< image>")
            .replacingOccurrences(of: "<video>", with: "< video>")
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
            if m.hasMultimodalParts {
                let arr: [LLMJinjaValue] = m.parts.map { part in
                    switch part {
                    case .text(let s):
                        return .object([("type", .string("text")), ("text", .string(s))])
                    case .image:
                        return .object([("type", .string("image"))])
                    }
                }
                return .object([
                    ("role", .string(m.role.rawValue)),
                    ("content", .array(arr)),
                ])
            }
            return .object([
                ("role", .string(m.role.rawValue)),
                ("content", .string(m.content)),
            ])
        }
        var effectiveEffort = reasoningEffort
        if effectiveEffort == nil, format == .inkling, let thinking {
            effectiveEffort = thinking ? "high" : "none"
        } else if effectiveEffort == nil, format == .museGlimmer {
            effectiveEffort = (thinking == false) ? "low" : "medium"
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
    private static let cachedMuseGlimmer: LLMChatTemplate? = try? LLMChatTemplate(
        template: LLMBundledTemplates.museGlimmer,
        bosToken: "<|begin_of_text|>",
        eosToken: "<|eot|>",
        format: .museGlimmer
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
        case .museGlimmer: return cachedMuseGlimmer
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
/// Inkling (`<|content_thinking|>...<|end_message|>`),
/// Muse Glimmer (`to=self<|message|>...<|eom|>`), and
/// Harmony / GPT-OSS (`<|channel|>analysis<|message|>...<|end|>`).
public enum LLMThinkingParser {
    private static let tagPairs: [(open: String, close: String)] = [
        ("<|channel>thought", "<channel|>"),
        ("<|start|>assistant<|channel|>analysis<|message|>", "<|end|>"),
        ("<|channel|>analysis<|message|>", "<|end|>"),
        ("<|start|>assistant to=self<|message|>", "<|eom|>"),
        (" to=self<|message|>", "<|eom|>"),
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

    private static let museGlimmerMarkers: [String] = [
        "<|start|>assistant to=self<|message|>",
        " to=self<|message|>",
        "<|start|>assistant to=commentary<|message|>",
        " to=commentary<|message|>",
        "<|start|>assistant to=user<|message|>",
        " to=user<|message|>",
    ]

    private static let museGlimmerSeparators: [String] = [
        "<|eom|><|start|>assistant to=user<|message|>",
        "<|eom|><|start|>assistant to=commentary<|message|>",
    ]

    private static let museGlimmerFramingTokens: [String] = [
        "<|start|>assistant to=user<|message|>",
        " to=user<|message|>",
        "<|start|>assistant to=commentary<|message|>",
        " to=commentary<|message|>",
        "<|eot|>",
        "<|eom|>",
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
                remaining = answerParts.isEmpty
                    ? String(tail.drop(while: { $0 == "\n" || $0 == "\r" }))
                    : String(tail)
            } else {
                var rawThought = String(afterOpen).trimmingCharacters(in: .whitespacesAndNewlines)
                if found.close == "<|eom|>" {
                    while true {
                        if rawThought.hasSuffix("<|eot|>") {
                            rawThought = String(rawThought.dropLast("<|eot|>".count))
                                .trimmingCharacters(in: .whitespacesAndNewlines)
                        } else if rawThought.hasSuffix("<|eom|>") {
                            rawThought = String(rawThought.dropLast("<|eom|>".count))
                                .trimmingCharacters(in: .whitespacesAndNewlines)
                        } else {
                            break
                        }
                    }
                }
                if !rawThought.isEmpty {
                    thoughts.append(rawThought)
                }
                break
            }
        }

        let hasMuseGlimmerFraming = museGlimmerMarkers.contains { text.contains($0) }
        let joinedThought = thoughts.isEmpty ? nil : thoughts.joined(separator: "\n\n")
        var joinedAnswer = answerParts.joined()
        if hasMuseGlimmerFraming {
            for sep in museGlimmerSeparators where joinedAnswer.contains(sep) {
                joinedAnswer = joinedAnswer.replacingOccurrences(of: sep, with: "\n\n")
            }
            for token in museGlimmerFramingTokens where joinedAnswer.contains(token) {
                joinedAnswer = joinedAnswer.replacingOccurrences(of: token, with: "")
            }
        }
        for token in framingTokens where joinedAnswer.contains(token) {
            joinedAnswer = joinedAnswer.replacingOccurrences(of: token, with: "")
        }
        return LLMThinkingOutput(thought: joinedThought, answer: joinedAnswer)
    }
}

/// Turns a chat reply's tokens into the text `respond` and `stream` hand back, one token at a time.
///
/// Inkling marks its channels with special tokens: `<|content_thinking|>` reasoning `<|end_message|>`, then
/// `<|message_model|><|content_text|>` answer `<|end_message|>`. Muse Glimmer marks its recipients with special
/// tokens: `to=self<|message|>` reasoning `<|eom|>`, `to=commentary<|message|>` updates `<|eom|>`, and
/// `to=user<|message|>` answer `<|eot|>`, separated by `<|start|>`. Both reason even at low effort, so decoding
/// without special tokens glues headers and reasoning to the answer. With thinking off the caller gets the visible
/// answer only, and the reasoning is kept for `LLMSession.lastThought`. With thinking on, the reasoning stays inline
/// in delimited blocks that `LLMThinkingParser.split` separates, while `answer` holds the visible reply for
/// conversation history. Any other format decodes as it always has.
struct LLMReplyDecoder {
    static let thinkingOpen = "<|content_thinking|>"
    static let thinkingClose = "<|end_message|>"
    static let museGlimmerThoughtOpen = "<|start|>assistant to=self<|message|>"
    static let museGlimmerThoughtClose = "<|eom|>"

    private enum Mode {
        case plain
        case inkling(thinking: Int, end: Int, model: Int, text: Int)
        case museGlimmer(start: Int, message: Int, eom: Int, eot: Int)
    }

    private static let museGlimmerToolOpen = "<atem:function_calls>"

    private enum MuseGlimmerChannel {
        case `self`
        case commentary
        case user
        case maybeToolCall
        case toolCall
        case suppressed
    }

    private enum MuseGlimmerState {
        case header
        case body(MuseGlimmerChannel)
        case between
    }

    private let tokenizer: LLMTokenizer
    private let mode: Mode
    private let inlineThought: Bool
    private let allowToolCalls: Bool
    private var answerDecoder: LLMTokenizer.StreamDecoder
    private var thoughtDecoder: LLMTokenizer.StreamDecoder
    private var mgHeaderDecoder: LLMTokenizer.StreamDecoder
    private var inThought = false
    private var thoughts: [String] = []
    private var currentThought = ""
    private var mgState: MuseGlimmerState = .header
    private var mgHeaderBuffer = ""
    private var mgToolBuffer = ""
    private var mgInFramedHeader = false
    private var mgHasVisibleOutput = false
    private var mgNeedsVisibleSeparator = false
    /// Everything `push` and `finish` returned so far.
    private(set) var text = ""
    /// What a conversation's history keeps: the visible answer channel alone for channel-routed formats, or the whole
    /// text for other formats.
    private(set) var answer = ""

    init(tokenizer: LLMTokenizer, format: LLMChatFormat, thinking: Bool?, allowToolCalls: Bool = false) {
        self.tokenizer = tokenizer
        self.allowToolCalls = allowToolCalls
        if format == .inkling,
           let thinking = tokenizer.tokenID(for: Self.thinkingOpen),
           let end = tokenizer.tokenID(for: Self.thinkingClose),
           let model = tokenizer.tokenID(for: "<|message_model|>"),
           let text = tokenizer.tokenID(for: "<|content_text|>") {
            mode = .inkling(thinking: thinking, end: end, model: model, text: text)
        } else if format == .museGlimmer,
                  let start = tokenizer.tokenID(for: "<|start|>"),
                  let message = tokenizer.tokenID(for: "<|message|>"),
                  let eom = tokenizer.tokenID(for: "<|eom|>"),
                  let eot = tokenizer.tokenID(for: "<|eot|>") {
            mode = .museGlimmer(start: start, message: message, eom: eom, eot: eot)
        } else {
            mode = .plain
        }
        inlineThought = thinking != false
        answerDecoder = tokenizer.makeStreamDecoder()
        thoughtDecoder = tokenizer.makeStreamDecoder()
        mgHeaderDecoder = tokenizer.makeStreamDecoder()
    }

    /// The reasoning so far, blocks joined by a blank line, or `nil` when there is none.
    var thought: String? {
        if case .plain = mode { return LLMThinkingParser.split(text).thought }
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
        switch mode {
        case .plain, .inkling:
            if inThought {
                let tail = thoughtDecoder.flush()
                currentThought += tail
                if inlineThought { piece = tail }
            } else {
                piece = answerDecoder.flush()
                answer += piece
            }
        case .museGlimmer:
            switch mgState {
            case .body(.self):
                let tail = thoughtDecoder.flush()
                currentThought += tail
                if inlineThought { piece = tail }
            case .body(.commentary), .body(.user), .body(.toolCall):
                piece = emitMuseGlimmerVisible(answerDecoder.flush())
            case .body(.maybeToolCall):
                mgToolBuffer += answerDecoder.flush()
                let trimmed = mgToolBuffer.drop { $0.isWhitespace }
                if trimmed.hasPrefix(Self.museGlimmerToolOpen) {
                    piece = emitMuseGlimmerVisible(String(trimmed))
                }
                mgToolBuffer = ""
            case .body(.suppressed):
                piece = ""
            case .header:
                mgHeaderBuffer += mgHeaderDecoder.flush()
                if !mgInFramedHeader && !Self.isPartialRecipientPrefix(mgHeaderBuffer) {
                    piece = emitMuseGlimmerVisible(mgHeaderBuffer)
                }
                mgHeaderBuffer = ""
            case .between:
                piece = ""
            }
        }
        text += piece
        return piece
    }

    private mutating func route(_ id: Int) -> String {
        switch mode {
        case .plain:
            let piece = answerDecoder.push(id)
            answer += piece
            return piece

        case .inkling(let thinking, let end, let model, let textToken):
            switch id {
            case thinking:
                guard !inThought else { return "" }
                let tail = answerDecoder.flush()
                answer += tail
                inThought = true
                return tail + (inlineThought ? Self.thinkingOpen : "")
            case end:
                guard inThought else { return "" }
                let tail = thoughtDecoder.flush()
                thoughts.append(currentThought + tail)
                currentThought = ""
                inThought = false
                return inlineThought ? tail + Self.thinkingClose : ""
            case model, textToken:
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

        case .museGlimmer(let start, let message, let eom, let eot):
            return routeMuseGlimmer(id, start: start, message: message, eom: eom, eot: eot)
        }
    }

    private mutating func emitMuseGlimmerVisible(_ piece: String) -> String {
        guard !piece.isEmpty else { return "" }
        let out: String
        if mgNeedsVisibleSeparator {
            out = "\n\n" + piece
            mgNeedsVisibleSeparator = false
        } else {
            out = piece
        }
        mgHasVisibleOutput = true
        answer += out
        return out
    }

    private mutating func resetMuseGlimmerHeader() {
        mgHeaderBuffer = ""
        mgHeaderDecoder = tokenizer.makeStreamDecoder()
    }

    private mutating func routeMuseGlimmer(_ id: Int, start: Int, message: Int, eom: Int, eot: Int) -> String {
        if id == start {
            switch mgState {
            case .body(.self):
                let tail = thoughtDecoder.flush()
                thoughts.append(currentThought + tail)
                currentThought = ""
                inThought = false
                mgState = .header
                mgInFramedHeader = true
                resetMuseGlimmerHeader()
                return inlineThought ? tail + Self.museGlimmerThoughtClose : ""
            case .body(.commentary), .body(.user), .body(.toolCall):
                let tail = emitMuseGlimmerVisible(answerDecoder.flush())
                if mgHasVisibleOutput { mgNeedsVisibleSeparator = true }
                mgState = .header
                mgInFramedHeader = true
                resetMuseGlimmerHeader()
                return tail
            case .body(.maybeToolCall):
                mgToolBuffer += answerDecoder.flush()
                let trimmed = mgToolBuffer.drop { $0.isWhitespace }
                let tail: String
                if trimmed.hasPrefix(Self.museGlimmerToolOpen) {
                    tail = emitMuseGlimmerVisible(String(trimmed))
                    if mgHasVisibleOutput { mgNeedsVisibleSeparator = true }
                } else {
                    tail = ""
                }
                mgToolBuffer = ""
                mgState = .header
                mgInFramedHeader = true
                resetMuseGlimmerHeader()
                return tail
            case .body(.suppressed):
                mgState = .header
                mgInFramedHeader = true
                resetMuseGlimmerHeader()
                return ""
            case .header:
                mgHeaderBuffer += mgHeaderDecoder.flush()
                let tail: String
                if !mgInFramedHeader && !Self.isPartialRecipientPrefix(mgHeaderBuffer) {
                    tail = emitMuseGlimmerVisible(mgHeaderBuffer)
                    if mgHasVisibleOutput { mgNeedsVisibleSeparator = true }
                } else {
                    tail = ""
                }
                mgState = .header
                mgInFramedHeader = true
                resetMuseGlimmerHeader()
                return tail
            case .between:
                mgState = .header
                mgInFramedHeader = true
                resetMuseGlimmerHeader()
                return ""
            }
        }

        if id == message {
            guard case .header = mgState else { return "" }
            mgHeaderBuffer += mgHeaderDecoder.flush()
            let channel = Self.parseMuseGlimmerChannel(mgHeaderBuffer, allowToolCalls: allowToolCalls)
            resetMuseGlimmerHeader()
            mgInFramedHeader = false
            mgState = .body(channel)
            mgToolBuffer = ""
            if channel == .self {
                inThought = true
                return inlineThought ? Self.museGlimmerThoughtOpen : ""
            }
            inThought = false
            return ""
        }

        if id == eom || id == eot {
            switch mgState {
            case .body(.self):
                let tail = thoughtDecoder.flush()
                thoughts.append(currentThought + tail)
                currentThought = ""
                inThought = false
                mgState = .between
                if id == eom {
                    return inlineThought ? tail + Self.museGlimmerThoughtClose : ""
                }
                return inlineThought ? tail : ""
            case .body(.commentary), .body(.user), .body(.toolCall):
                let tail = emitMuseGlimmerVisible(answerDecoder.flush())
                if mgHasVisibleOutput { mgNeedsVisibleSeparator = true }
                mgState = .between
                return tail
            case .body(.maybeToolCall):
                mgToolBuffer += answerDecoder.flush()
                let trimmed = mgToolBuffer.drop { $0.isWhitespace }
                let tail: String
                if trimmed.hasPrefix(Self.museGlimmerToolOpen) {
                    tail = emitMuseGlimmerVisible(String(trimmed))
                    if mgHasVisibleOutput { mgNeedsVisibleSeparator = true }
                } else {
                    tail = ""
                }
                mgToolBuffer = ""
                mgState = .between
                return tail
            case .body(.suppressed):
                mgState = .between
                return ""
            case .header:
                mgHeaderBuffer += mgHeaderDecoder.flush()
                let tail: String
                if !mgInFramedHeader && !Self.isPartialRecipientPrefix(mgHeaderBuffer) {
                    tail = emitMuseGlimmerVisible(mgHeaderBuffer)
                    if mgHasVisibleOutput { mgNeedsVisibleSeparator = true }
                } else {
                    tail = ""
                }
                resetMuseGlimmerHeader()
                mgInFramedHeader = false
                mgState = .between
                return tail
            case .between:
                return ""
            }
        }

        switch mgState {
        case .header:
            mgHeaderBuffer += mgHeaderDecoder.push(id)
            if !mgInFramedHeader && !Self.canBeInitialHeaderPrefix(mgHeaderBuffer) {
                let flushed = mgHeaderBuffer
                mgHeaderBuffer = ""
                answerDecoder = mgHeaderDecoder
                mgHeaderDecoder = tokenizer.makeStreamDecoder()
                mgState = .body(.user)
                return emitMuseGlimmerVisible(flushed)
            }
            return ""
        case .between:
            mgState = .header
            mgInFramedHeader = true
            resetMuseGlimmerHeader()
            mgHeaderBuffer = mgHeaderDecoder.push(id)
            return ""
        case .body(.self):
            let piece = thoughtDecoder.push(id)
            currentThought += piece
            return inlineThought ? piece : ""
        case .body(.commentary), .body(.user), .body(.toolCall):
            return emitMuseGlimmerVisible(answerDecoder.push(id))
        case .body(.maybeToolCall):
            mgToolBuffer += answerDecoder.push(id)
            let trimmed = mgToolBuffer.drop { $0.isWhitespace }
            if trimmed.isEmpty {
                return ""
            }
            if trimmed.hasPrefix(Self.museGlimmerToolOpen) {
                let flushed = String(trimmed)
                mgToolBuffer = ""
                mgState = .body(.toolCall)
                return emitMuseGlimmerVisible(flushed)
            }
            if Self.museGlimmerToolOpen.hasPrefix(trimmed) {
                return ""
            }
            mgToolBuffer = ""
            answerDecoder = tokenizer.makeStreamDecoder()
            mgState = .body(.suppressed)
            return ""
        case .body(.suppressed):
            return ""
        }
    }

    private static func isValidMuseGlimmerRecipientChar(_ c: Character) -> Bool {
        c.isLetter || c.isNumber || c == "_" || c == "-" || c == "."
    }

    private static func parseMuseGlimmerChannel(_ header: String, allowToolCalls: Bool) -> MuseGlimmerChannel {
        let trimmed = header.trimmingCharacters(in: .whitespacesAndNewlines)
        let rest: Substring
        if trimmed.hasPrefix("assistant") {
            let afterAssistant = trimmed.dropFirst("assistant".count)
            guard let first = afterAssistant.first, first.isWhitespace else { return .suppressed }
            rest = afterAssistant.drop { $0.isWhitespace }
        } else {
            rest = Substring(trimmed)
        }
        guard rest.hasPrefix("to=") else { return .suppressed }
        let recipient = rest.dropFirst("to=".count)
        switch recipient {
        case "self": return .self
        case "commentary": return .commentary
        case "user": return .user
        default:
            guard allowToolCalls,
                  !recipient.isEmpty,
                  recipient.allSatisfy(Self.isValidMuseGlimmerRecipientChar) else {
                return .suppressed
            }
            return .maybeToolCall
        }
    }

    /// True while an unframed initial buffer could still be a recipient header (`to=<recipient>` or
    /// `assistant to=<recipient>`) waiting for `<|message|>`. Non-header text (like `"Hello."`, `"assistant here"`, or
    /// `"redirect_to=/home"`) fails immediately so unframed replies stream without buffering until `finish()`.
    private static func canBeInitialHeaderPrefix(_ raw: String) -> Bool {
        let leadingTrimmed = raw.drop { $0 == " " || $0 == "\t" || $0 == "\n" || $0 == "\r" }
        if leadingTrimmed.isEmpty { return true }
        if leadingTrimmed.contains("\n") || leadingTrimmed.contains("\r") || leadingTrimmed.count > 256 {
            return false
        }
        let normalized: String
        if leadingTrimmed.hasPrefix("assistant") {
            let after = leadingTrimmed.dropFirst("assistant".count)
            if after.isEmpty {
                normalized = "assistant"
            } else if after.first == " " || after.first == "\t" {
                normalized = "assistant " + after.drop { $0 == " " || $0 == "\t" }
            } else {
                return false
            }
        } else {
            normalized = String(leadingTrimmed)
        }
        if "to=".hasPrefix(normalized) || "assistant to=".hasPrefix(normalized) {
            return true
        }
        let recipient: Substring
        if normalized.hasPrefix("to=") {
            recipient = normalized.dropFirst("to=".count)
        } else if normalized.hasPrefix("assistant to=") {
            recipient = normalized.dropFirst("assistant to=".count)
        } else {
            return false
        }
        var trimmedRecipient = recipient
        while trimmedRecipient.last?.isWhitespace == true {
            trimmedRecipient = trimmedRecipient.dropLast()
        }
        if trimmedRecipient.contains(where: { $0.isWhitespace }) {
            return false
        }
        if trimmedRecipient.allSatisfy(Self.isValidMuseGlimmerRecipientChar) {
            return true
        }
        // Short malformed recipients (e.g. `to=self:`) stay buffered until `<|message|>` so
        // `parseMuseGlimmerChannel` can suppress them rather than leaking their body.
        return trimmedRecipient.count <= 32
    }

    /// True only for an unambiguous partial recipient prefix (`to=...` or `assistant to=...`) cut before `<|message|>`.
    private static func isPartialRecipientPrefix(_ raw: String) -> Bool {
        let trimmed = raw.trimmingCharacters(in: .whitespacesAndNewlines)
        if trimmed.isEmpty { return true }
        if trimmed.hasPrefix("to=") { return true }
        if trimmed.hasPrefix("assistant") {
            let after = trimmed.dropFirst("assistant".count)
            if after.first?.isWhitespace == true {
                let rest = after.drop { $0.isWhitespace }
                if rest.hasPrefix("to=") { return true }
            }
        }
        return false
    }
}
#endif
