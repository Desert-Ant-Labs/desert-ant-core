#if os(Android)
// Not Foundation on Android: it links ICU into the library.
import Android
import FoundationEssentials
#else
import Foundation
#endif

public enum LLMJinjaError: Error, LocalizedError, Equatable, CustomStringConvertible, Sendable {
    case syntaxError(String)
    case runtimeError(String)
    case templateException(String)

    public var description: String {
        switch self {
        case .syntaxError(let msg): "Jinja syntax error: \(msg)"
        case .runtimeError(let msg): "Jinja runtime error: \(msg)"
        case .templateException(let msg): msg
        }
    }

    public var errorDescription: String? { description }
}

/// A JSON-compatible value passed into or returned from `LLMJinjaTemplate`.
public indirect enum LLMJinjaValue: Sendable, Equatable {
    case undefined
    case null
    case bool(Bool)
    case int(Int)
    case double(Double)
    case string(String)
    case array([LLMJinjaValue])
    case object([(String, LLMJinjaValue)])

    public static func == (lhs: LLMJinjaValue, rhs: LLMJinjaValue) -> Bool {
        switch (lhs, rhs) {
        case (.undefined, .undefined), (.null, .null):
            return true
        case (.bool(let a), .bool(let b)):
            return a == b
        case (.int(let a), .int(let b)):
            return a == b
        case (.double(let a), .double(let b)):
            return a == b
        case (.string(let a), .string(let b)):
            return a == b
        case (.array(let a), .array(let b)):
            return a == b
        case (.object(let a), .object(let b)):
            guard a.count == b.count else { return false }
            for i in 0..<a.count {
                if a[i].0 != b[i].0 || a[i].1 != b[i].1 { return false }
            }
            return true
        default:
            return false
        }
    }

    public static func dictionary(_ dict: [String: LLMJinjaValue]) -> LLMJinjaValue {
        .object(dict.sorted(by: { $0.key < $1.key }).map { ($0.key, $0.value) })
    }

    private enum DecodedJSONValue: Decodable {
        case null
        case bool(Bool)
        case int(Int)
        case double(Double)
        case string(String)
        case array([DecodedJSONValue])
        case object([String: DecodedJSONValue])

        init(from decoder: Decoder) throws {
            let c = try decoder.singleValueContainer()
            if c.decodeNil() {
                self = .null
            } else if let b = try? c.decode(Bool.self) {
                self = .bool(b)
            } else if let i = try? c.decode(Int.self) {
                self = .int(i)
            } else if let d = try? c.decode(Double.self) {
                self = .double(d)
            } else if let s = try? c.decode(String.self) {
                self = .string(s)
            } else if let arr = try? c.decode([DecodedJSONValue].self) {
                self = .array(arr)
            } else if let dict = try? c.decode([String: DecodedJSONValue].self) {
                self = .object(dict)
            } else {
                throw DecodingError.dataCorruptedError(in: c, debugDescription: "Unsupported JSON value")
            }
        }

        func toJinjaValue() -> LLMJinjaValue {
            switch self {
            case .null: return .null
            case .bool(let b): return .bool(b)
            case .int(let i): return .int(i)
            case .double(let d): return .double(d)
            case .string(let s): return .string(s)
            case .array(let arr): return .array(arr.map { $0.toJinjaValue() })
            case .object(let dict): return .object(dict.sorted(by: { $0.key < $1.key }).map { ($0.key, $0.value.toJinjaValue()) })
            }
        }
    }

    public static func fromJSON(_ data: Data) throws -> LLMJinjaValue {
        let decoded = try JSONDecoder().decode(DecodedJSONValue.self, from: data)
        return decoded.toJinjaValue()
    }

    public static func fromJSONObject(_ raw: Any) -> LLMJinjaValue {
        if LLMJSON.isNull(raw) { return .null }
        if let s = raw as? String { return .string(s) }
        #if canImport(Darwin)
        if let num = raw as? NSNumber {
            if CFGetTypeID(num) == CFBooleanGetTypeID() {
                return .bool(num.boolValue)
            }
            let d = num.doubleValue
            if d.isFinite, d >= Double(Int.min), d < Double(Int.max), d == Double(num.intValue), !num.stringValue.contains(".") {
                return .int(num.intValue)
            }
            return .double(d)
        }
        if type(of: raw) == Bool.self, let b = raw as? Bool { return .bool(b) }
        if let i = raw as? Int { return .int(i) }
        if let d = raw as? Double { return .double(d) }
        #else
        if type(of: raw) == Bool.self, let b = raw as? Bool { return .bool(b) }
        if type(of: raw) == Int.self, let i = raw as? Int { return .int(i) }
        if type(of: raw) == Int64.self, let i64 = raw as? Int64 { return .int(Int(i64)) }
        if type(of: raw) == Double.self, let d = raw as? Double { return .double(d) }
        #if !os(Android)
        if let num = raw as? NSNumber {
            let objCType = String(cString: num.objCType)
            if objCType == "c" || objCType == "B" {
                return .bool(num.boolValue)
            }
            let d = num.doubleValue
            if d.isFinite, d >= Double(Int.min), d < Double(Int.max), d == Double(num.intValue), !num.stringValue.contains(".") {
                return .int(num.intValue)
            }
            return .double(d)
        }
        #endif
        #endif
        if let arr = raw as? [Any] {
            return .array(arr.map(fromJSONObject))
        }
        if let dict = raw as? [String: Any] {
            return .object(dict.sorted(by: { $0.key < $1.key }).map { ($0.key, fromJSONObject($0.value)) })
        }
        return .string("\(raw)")
    }
}

extension LLMJinjaValue: ExpressibleByStringLiteral {
    public init(stringLiteral value: String) { self = .string(value) }
}

extension LLMJinjaValue: ExpressibleByIntegerLiteral {
    public init(integerLiteral value: Int) { self = .int(value) }
}

extension LLMJinjaValue: ExpressibleByFloatLiteral {
    public init(floatLiteral value: Double) { self = .double(value) }
}

extension LLMJinjaValue: ExpressibleByBooleanLiteral {
    public init(booleanLiteral value: Bool) { self = .bool(value) }
}

extension LLMJinjaValue: ExpressibleByNilLiteral {
    public init(nilLiteral: ()) { self = .null }
}

extension LLMJinjaValue: ExpressibleByArrayLiteral {
    public init(arrayLiteral elements: LLMJinjaValue...) { self = .array(elements) }
}

extension LLMJinjaValue: ExpressibleByDictionaryLiteral {
    public init(dictionaryLiteral elements: (String, LLMJinjaValue)...) {
        self = .object(elements)
    }
}

/// Zero-dependency pure-Swift Jinja2 engine compatible with Hugging Face `apply_chat_template`.
public struct LLMJinjaTemplate: Sendable {
    public let source: String
    private let nodes: [JinjaNode]

    public init(template: String) throws {
        self.source = template
        let chunks = try TemplateScanner.scan(template)
        var parser = TemplateParser(chunks: chunks)
        self.nodes = try parser.parseRoot()
    }

    public static func load(contentsOfFile path: String) throws -> LLMJinjaTemplate {
        let text = try String(contentsOfFile: path, encoding: .utf8)
        return try LLMJinjaTemplate(template: text)
    }

    public static func loadFromTokenizerConfig(data: Data) throws -> (template: LLMJinjaTemplate, bosToken: String?, eosToken: String?)? {
        guard let root = try LLMJSON.object(from: data) as? [String: Any] else {
            return nil
        }
        let templateString: String?
        if let direct = root["chat_template"] as? String, !direct.isEmpty {
            templateString = direct
        } else if let list = root["chat_template"] as? [[String: Any]] {
            let def = list.first(where: { ($0["name"] as? String) == "default" }) ?? list.first
            templateString = def?["template"] as? String
        } else {
            templateString = nil
        }
        guard let templateString, !templateString.isEmpty else { return nil }
        let bos = Self.extractTokenString(root["bos_token"])
        let eos = Self.extractTokenString(root["eos_token"])
        return (try LLMJinjaTemplate(template: templateString), bos, eos)
    }

    public static func loadFromTokenizerConfig(contentsOfFile path: String) throws -> (template: LLMJinjaTemplate, bosToken: String?, eosToken: String?)? {
        let data = try Data(contentsOf: URL(fileURLWithPath: path))
        return try loadFromTokenizerConfig(data: data)
    }

    internal static func extractTokenString(_ raw: Any?) -> String? {
        if let s = raw as? String { return s }
        if let d = raw as? [String: Any], let c = d["content"] as? String { return c }
        return nil
    }

    public func render(
        variables: [String: LLMJinjaValue],
        now: Date? = nil,
        timeZone: TimeZone = .current
    ) throws -> String {
        let evaluator = JinjaEvaluator(
            variables: variables,
            now: now ?? Date(),
            timeZone: timeZone
        )
        return try evaluator.render(nodes: nodes)
    }

    public func renderChat(
        messages: [LLMJinjaValue],
        addGenerationPrompt: Bool = true,
        bosToken: String? = nil,
        eosToken: String? = nil,
        enableThinking: Bool? = nil,
        reasoningEffort: String? = nil,
        tools: [LLMJinjaValue]? = nil,
        extraVariables: [String: LLMJinjaValue] = [:],
        now: Date? = nil,
        timeZone: TimeZone = .current
    ) throws -> String {
        var vars = extraVariables
        vars["messages"] = .array(messages)
        vars["add_generation_prompt"] = .bool(addGenerationPrompt)
        if let bosToken { vars["bos_token"] = .string(bosToken) }
        if let eosToken { vars["eos_token"] = .string(eosToken) }
        if let enableThinking { vars["enable_thinking"] = .bool(enableThinking) }
        if let reasoningEffort { vars["reasoning_effort"] = .string(reasoningEffort) }
        if let tools { vars["tools"] = .array(tools) }
        return try render(variables: vars, now: now, timeZone: timeZone)
    }

    package func _verifyRootScopeDeallocatesAfterRender(variables: [String: LLMJinjaValue]) throws -> (output: String, deallocated: Bool) {
        weak var weakRoot: Scope?
        let output: String = try {
            let evaluator = JinjaEvaluator(variables: variables, now: Date(), timeZone: .current)
            weakRoot = evaluator.rootScope
            return try evaluator.render(nodes: nodes)
        }()
        return (output, weakRoot == nil)
    }
}

// MARK: - Template Chunk Scanner

private enum TemplateChunk: Sendable {
    case text(String)
    case expr(String)
    case stmt(String)
}

private enum TemplateScanner {
    private enum RawChunk {
        case text(String)
        case expr(String, trimLeft: Bool, trimRight: Bool)
        case stmt(String, trimLeft: Bool, trimRight: Bool, keepLeft: Bool)
        case comment(trimLeft: Bool, trimRight: Bool, keepLeft: Bool)
    }

    static func scan(_ input: String) throws -> [TemplateChunk] {
        // Match Jinja2 default keep_trailing_newline=False: strip one trailing newline.
        // Operate on unicodeScalars because "\r\n" is a single Swift Character grapheme cluster.
        var src = input
        if src.unicodeScalars.last == "\n" {
            src.unicodeScalars.removeLast()
            if src.unicodeScalars.last == "\r" {
                src.unicodeScalars.removeLast()
            }
        }

        let chars = Array(src)
        let n = chars.count
        var i = 0
        var raw: [RawChunk] = []
        var textBuf: [Character] = []

        func flushText() {
            if !textBuf.isEmpty {
                raw.append(.text(String(textBuf)))
                textBuf.removeAll(keepingCapacity: true)
            }
        }

        while i < n {
            if chars[i] == "{", i + 1 < n {
                let next = chars[i + 1]
                if next == "{" || next == "%" || next == "#" {
                    flushText()
                    let closeChar: Character = (next == "{") ? "}" : next
                    var j = i + 2
                    var trimLeft = false
                    var keepLeft = false
                    if j < n && chars[j] == "-" {
                        trimLeft = true
                        j += 1
                    } else if j < n && chars[j] == "+" && next != "{" {
                        keepLeft = true
                        j += 1
                    }

                    let bodyStart = j
                    var foundClose = false
                    var trimRight = false
                    var bodyEnd = j

                    if next == "#" {
                        while j + 1 < n {
                            if chars[j] == "#" && chars[j + 1] == "}" {
                                if j > bodyStart && chars[j - 1] == "-" {
                                    trimRight = true
                                    bodyEnd = j - 1
                                } else {
                                    bodyEnd = j
                                }
                                j += 2
                                foundClose = true
                                break
                            }
                            j += 1
                        }
                    } else {
                        var inQuote: Character? = nil
                        var escaped = false
                        while j + 1 < n {
                            let c = chars[j]
                            if let q = inQuote {
                                if escaped {
                                    escaped = false
                                } else if c == "\\" {
                                    escaped = true
                                } else if c == q {
                                    inQuote = nil
                                }
                                j += 1
                                continue
                            }
                            if c == "'" || c == "\"" {
                                inQuote = c
                                j += 1
                                continue
                            }
                            if c == closeChar && chars[j + 1] == "}" {
                                if j > bodyStart && chars[j - 1] == "-" {
                                    trimRight = true
                                    bodyEnd = j - 1
                                } else {
                                    bodyEnd = j
                                }
                                j += 2
                                foundClose = true
                                break
                            }
                            j += 1
                        }
                    }

                    guard foundClose else {
                        throw LLMJinjaError.syntaxError("Unclosed Jinja tag starting with {\(next)")
                    }
                    let body = bodyEnd > bodyStart ? String(chars[bodyStart..<bodyEnd]) : ""
                    if next == "{" {
                        raw.append(.expr(body, trimLeft: trimLeft, trimRight: trimRight))
                    } else if next == "%" {
                        raw.append(.stmt(body, trimLeft: trimLeft, trimRight: trimRight, keepLeft: keepLeft))
                    } else {
                        raw.append(.comment(trimLeft: trimLeft, trimRight: trimRight, keepLeft: keepLeft))
                    }
                    i = j
                    continue
                }
            }
            textBuf.append(chars[i])
            i += 1
        }
        flushText()

        // Apply Jinja2 trim_blocks=True, lstrip_blocks=True, and explicit '-' whitespace trimming.
        var texts: [String?] = raw.map { chunk in
            if case .text(let s) = chunk { return s }
            return nil
        }

        // First pass: trimLeft and lstrip_blocks on preceding text, trimRight and trim_blocks on following text.
        // Track whether each text chunk begins at the start of a line (for lstrip_blocks).
        var textStartsAtLineStart = Array(repeating: false, count: raw.count)
        if !raw.isEmpty {
            textStartsAtLineStart[0] = true
        }

        for idx in 0..<raw.count {
            switch raw[idx] {
            case .text:
                break
            case .expr(_, let trimLeft, let trimRight):
                if trimLeft, idx > 0, var prev = texts[idx - 1] {
                    prev = trimTrailingAllWhitespace(prev)
                    texts[idx - 1] = prev
                }
                if trimRight, idx + 1 < raw.count, var next = texts[idx + 1] {
                    next = trimLeadingAllWhitespace(next)
                    texts[idx + 1] = next
                }
            case .stmt(_, let trimLeft, let trimRight, let keepLeft),
                 .comment(let trimLeft, let trimRight, let keepLeft):
                if trimLeft, idx > 0, var prev = texts[idx - 1] {
                    prev = trimTrailingAllWhitespace(prev)
                    texts[idx - 1] = prev
                } else if !keepLeft, idx > 0, let prev = texts[idx - 1] {
                    texts[idx - 1] = lstripTrailingLineIndent(prev, startsAtLineStart: textStartsAtLineStart[idx - 1])
                }
                if trimRight, idx + 1 < raw.count, var next = texts[idx + 1] {
                    next = trimLeadingAllWhitespace(next)
                    texts[idx + 1] = next
                    textStartsAtLineStart[idx + 1] = true
                } else if idx + 1 < raw.count, let next = texts[idx + 1] {
                    let (stripped, didTrimNewline) = stripSingleLeadingNewline(next)
                    texts[idx + 1] = stripped
                    if didTrimNewline {
                        textStartsAtLineStart[idx + 1] = true
                    }
                }
            }
        }

        var out: [TemplateChunk] = []
        out.reserveCapacity(raw.count)
        for idx in 0..<raw.count {
            switch raw[idx] {
            case .text:
                if let t = texts[idx], !t.isEmpty {
                    out.append(.text(t))
                }
            case .expr(let body, _, _):
                out.append(.expr(body))
            case .stmt(let body, _, _, _):
                out.append(.stmt(body))
            case .comment:
                break
            }
        }
        return out
    }

    private static func isWhitespace(_ c: Character) -> Bool {
        c == " " || c == "\t" || c == "\n" || c == "\r" || c == "\r\n" || c.isWhitespace
    }

    private static func trimTrailingAllWhitespace(_ s: String) -> String {
        var end = s.endIndex
        while end > s.startIndex {
            let prev = s.index(before: end)
            if isWhitespace(s[prev]) {
                end = prev
            } else {
                break
            }
        }
        return String(s[..<end])
    }

    private static func trimLeadingAllWhitespace(_ s: String) -> String {
        var start = s.startIndex
        while start < s.endIndex && isWhitespace(s[start]) {
            start = s.index(after: start)
        }
        return String(s[start...])
    }

    private static func stripSingleLeadingNewline(_ s: String) -> (String, Bool) {
        let scalars = s.unicodeScalars
        if let first = scalars.first {
            if first == "\r" {
                let secondIdx = scalars.index(after: scalars.startIndex)
                if secondIdx < scalars.endIndex, scalars[secondIdx] == "\n" {
                    return (String(scalars[scalars.index(after: secondIdx)...]), true)
                }
            } else if first == "\n" {
                return (String(scalars[scalars.index(after: scalars.startIndex)...]), true)
            }
        }
        return (s, false)
    }

    private static func lstripTrailingLineIndent(_ s: String, startsAtLineStart: Bool) -> String {
        var idx = s.endIndex
        while idx > s.startIndex {
            let prev = s.index(before: idx)
            let ch = s[prev]
            if ch == " " || ch == "\t" {
                idx = prev
            } else {
                break
            }
        }
        guard idx < s.endIndex else { return s }
        if idx == s.startIndex {
            return startsAtLineStart ? "" : s
        }
        let before = s[s.index(before: idx)]
        if before == "\n" || before == "\r" || before == "\r\n" {
            return String(s[..<idx])
        }
        return s
    }
}

// MARK: - Expression Lexer

private enum ExprToken: Equatable, Sendable {
    case ident(String)
    case string(String)
    case int(Int)
    case double(Double)
    case lparen, rparen, lbracket, rbracket, lbrace, rbrace
    case dot, comma, colon, pipe, tilde
    case plus, minus, star, doubleStar, slash, doubleSlash, percent
    case eq, ne, lt, le, gt, ge, assign
    case eof
}

private enum ExprLexer {
    static func tokenize(_ input: String) throws -> [ExprToken] {
        let chars = Array(input)
        let n = chars.count
        var i = 0
        var tokens: [ExprToken] = []

        while i < n {
            let c = chars[i]
            if c.isWhitespace {
                i += 1
                continue
            }

            if c == "'" || c == "\"" {
                let quote = c
                i += 1
                var out = ""
                var closed = false
                while i < n {
                    let ch = chars[i]
                    if ch == "\\" {
                        i += 1
                        guard i < n else {
                            throw LLMJinjaError.syntaxError("Unterminated escape in string literal")
                        }
                        let esc = chars[i]
                        i += 1
                        switch esc {
                        case "n": out.append("\n")
                        case "r": out.append("\r")
                        case "t": out.append("\t")
                        case "\\": out.append("\\")
                        case "'": out.append("'")
                        case "\"": out.append("\"")
                        case "b": out.append("\u{08}")
                        case "f": out.append("\u{0C}")
                        case "0": out.append("\0")
                        case "\n": break
                        case "\r":
                            if i < n && chars[i] == "\n" { i += 1 }
                        case "x":
                            if i + 2 <= n, let val = UInt32(String(chars[i..<(i + 2)]), radix: 16), let sc = Unicode.Scalar(val) {
                                out.append(Character(sc))
                                i += 2
                            } else {
                                out.append("\\x")
                            }
                        case "u":
                            if i + 4 <= n, let val = UInt32(String(chars[i..<(i + 4)]), radix: 16), let sc = Unicode.Scalar(val) {
                                out.append(Character(sc))
                                i += 4
                            } else {
                                out.append("\\u")
                            }
                        case "U":
                            if i + 8 <= n, let val = UInt32(String(chars[i..<(i + 8)]), radix: 16), let sc = Unicode.Scalar(val) {
                                out.append(Character(sc))
                                i += 8
                            } else {
                                out.append("\\U")
                            }
                        default:
                            out.append("\\")
                            out.append(esc)
                        }
                    } else if ch == quote {
                        i += 1
                        closed = true
                        break
                    } else {
                        out.append(ch)
                        i += 1
                    }
                }
                guard closed else {
                    throw LLMJinjaError.syntaxError("Unterminated string literal")
                }
                tokens.append(.string(out))
                continue
            }

            if c.isASCII && c.isNumber {
                let start = i
                var isFloat = false
                while i < n && chars[i].isASCII && chars[i].isNumber { i += 1 }
                if i < n && chars[i] == ".", i + 1 < n && chars[i + 1].isASCII && chars[i + 1].isNumber {
                    isFloat = true
                    i += 1
                    while i < n && chars[i].isASCII && chars[i].isNumber { i += 1 }
                }
                if i < n && (chars[i] == "e" || chars[i] == "E") {
                    isFloat = true
                    i += 1
                    if i < n && (chars[i] == "+" || chars[i] == "-") { i += 1 }
                    while i < n && chars[i].isASCII && chars[i].isNumber { i += 1 }
                }
                let text = String(chars[start..<i])
                if isFloat {
                    guard let d = Double(text) else {
                        throw LLMJinjaError.syntaxError("Invalid float literal: \(text)")
                    }
                    tokens.append(.double(d))
                } else {
                    guard let iv = Int(text) else {
                        throw LLMJinjaError.syntaxError("Invalid integer literal: \(text)")
                    }
                    tokens.append(.int(iv))
                }
                continue
            }

            if c == "_" || c.isLetter {
                let start = i
                while i < n && (chars[i] == "_" || chars[i].isLetter || chars[i].isNumber) {
                    i += 1
                }
                tokens.append(.ident(String(chars[start..<i])))
                continue
            }

            let next: Character? = (i + 1 < n) ? chars[i + 1] : nil
            switch c {
            case "(": tokens.append(.lparen); i += 1
            case ")": tokens.append(.rparen); i += 1
            case "[": tokens.append(.lbracket); i += 1
            case "]": tokens.append(.rbracket); i += 1
            case "{": tokens.append(.lbrace); i += 1
            case "}": tokens.append(.rbrace); i += 1
            case ".": tokens.append(.dot); i += 1
            case ",": tokens.append(.comma); i += 1
            case ":": tokens.append(.colon); i += 1
            case "|": tokens.append(.pipe); i += 1
            case "~": tokens.append(.tilde); i += 1
            case "+": tokens.append(.plus); i += 1
            case "-": tokens.append(.minus); i += 1
            case "%": tokens.append(.percent); i += 1
            case "*":
                if next == "*" { tokens.append(.doubleStar); i += 2 }
                else { tokens.append(.star); i += 1 }
            case "/":
                if next == "/" { tokens.append(.doubleSlash); i += 2 }
                else { tokens.append(.slash); i += 1 }
            case "=":
                if next == "=" { tokens.append(.eq); i += 2 }
                else { tokens.append(.assign); i += 1 }
            case "!":
                if next == "=" { tokens.append(.ne); i += 2 }
                else { throw LLMJinjaError.syntaxError("Unexpected '!' in expression") }
            case "<":
                if next == "=" { tokens.append(.le); i += 2 }
                else { tokens.append(.lt); i += 1 }
            case ">":
                if next == "=" { tokens.append(.ge); i += 2 }
                else { tokens.append(.gt); i += 1 }
            default:
                throw LLMJinjaError.syntaxError("Unexpected character '\(c)' in expression")
            }
        }
        tokens.append(.eof)
        return tokens
    }
}

// MARK: - AST

private enum UnaryOp: Sendable {
    case plus, minus, not
}

private enum BinaryOp: Sendable {
    case add, sub, mul, div, floorDiv, mod, pow, concat
    case eq, ne, lt, le, gt, ge
    case `in`, notIn
    case and, or
}

private struct CallArg: Sendable {
    let keyword: String?
    let expr: JinjaExpr
}

private indirect enum JinjaExpr: Sendable {
    case literal(LLMJinjaValue)
    case ident(String)
    case list([JinjaExpr])
    case dict([(JinjaExpr, JinjaExpr)])
    case attr(JinjaExpr, String)
    case subscriptAccess(JinjaExpr, JinjaExpr)
    case slice(JinjaExpr, start: JinjaExpr?, stop: JinjaExpr?, step: JinjaExpr?)
    case call(JinjaExpr, [CallArg])
    case filter(JinjaExpr, name: String, args: [CallArg])
    case unary(UnaryOp, JinjaExpr)
    case binary(BinaryOp, JinjaExpr, JinjaExpr)
    case test(JinjaExpr, name: String, negated: Bool, args: [CallArg])
    case ternary(thenExpr: JinjaExpr, condition: JinjaExpr, elseExpr: JinjaExpr?)
}

private struct MacroParam: Sendable {
    let name: String
    let defaultExpr: JinjaExpr?
}

private indirect enum JinjaNode: Sendable {
    case text(String)
    case output(JinjaExpr)
    case ifBlock(branches: [(JinjaExpr, [JinjaNode])], elseBody: [JinjaNode])
    case forBlock(targets: [String], iterable: JinjaExpr, filter: JinjaExpr?, body: [JinjaNode], elseBody: [JinjaNode])
    case setVars(targets: [String], expr: JinjaExpr)
    case setAttr(object: String, attr: String, expr: JinjaExpr)
    case setBlock(name: String, body: [JinjaNode])
    case macro(name: String, params: [MacroParam], body: [JinjaNode])
    case callBlock(callee: JinjaExpr, callArgs: [CallArg], callerParams: [String], body: [JinjaNode])
    case generation(body: [JinjaNode])
    case breakStmt
    case continueStmt
}

// MARK: - Expression Parser

private struct ExprParser {
    let tokens: [ExprToken]
    var pos: Int = 0

    var current: ExprToken { pos < tokens.count ? tokens[pos] : .eof }
    func peek(_ offset: Int = 1) -> ExprToken {
        let idx = pos + offset
        return idx < tokens.count ? tokens[idx] : .eof
    }

    mutating func advance() -> ExprToken {
        let t = current
        if pos < tokens.count { pos += 1 }
        return t
    }

    mutating func matchIdent(_ name: String) -> Bool {
        if case .ident(let s) = current, s == name {
            pos += 1
            return true
        }
        return false
    }

    mutating func expect(_ token: ExprToken) throws {
        guard current == token else {
            throw LLMJinjaError.syntaxError("Expected \(token), got \(current)")
        }
        pos += 1
    }

    mutating func expectIdent() throws -> String {
        guard case .ident(let name) = current else {
            throw LLMJinjaError.syntaxError("Expected identifier, got \(current)")
        }
        pos += 1
        return name
    }

    mutating func parseExpression() throws -> JinjaExpr {
        try parseTernary()
    }

    private mutating func parseTernary() throws -> JinjaExpr {
        let expr = try parseOr()
        if matchIdent("if") {
            let cond = try parseOr()
            var elseExpr: JinjaExpr? = nil
            if matchIdent("else") {
                elseExpr = try parseTernary()
            }
            return .ternary(thenExpr: expr, condition: cond, elseExpr: elseExpr)
        }
        return expr
    }

    mutating func parseOr() throws -> JinjaExpr {
        var left = try parseAnd()
        while matchIdent("or") {
            let right = try parseAnd()
            left = .binary(.or, left, right)
        }
        return left
    }

    private mutating func parseAnd() throws -> JinjaExpr {
        var left = try parseNot()
        while matchIdent("and") {
            let right = try parseNot()
            left = .binary(.and, left, right)
        }
        return left
    }

    private mutating func parseNot() throws -> JinjaExpr {
        if matchIdent("not") {
            return .unary(.not, try parseNot())
        }
        return try parseComparison()
    }

    private mutating func parseComparison() throws -> JinjaExpr {
        var left = try parseAdditive()
        while true {
            switch current {
            case .eq:
                pos += 1
                left = .binary(.eq, left, try parseAdditive())
            case .ne:
                pos += 1
                left = .binary(.ne, left, try parseAdditive())
            case .lt:
                pos += 1
                left = .binary(.lt, left, try parseAdditive())
            case .le:
                pos += 1
                left = .binary(.le, left, try parseAdditive())
            case .gt:
                pos += 1
                left = .binary(.gt, left, try parseAdditive())
            case .ge:
                pos += 1
                left = .binary(.ge, left, try parseAdditive())
            case .ident("in"):
                pos += 1
                left = .binary(.in, left, try parseAdditive())
            case .ident("not"):
                if case .ident("in") = peek() {
                    pos += 2
                    left = .binary(.notIn, left, try parseAdditive())
                } else {
                    return left
                }
            case .ident("is"):
                pos += 1
                let negated = matchIdent("not")
                let testName = try expectIdent()
                var args: [CallArg] = []
                if current == .lparen {
                    args = try parseCallArgs()
                } else if canStartBareTestArg(current) {
                    args = [CallArg(keyword: nil, expr: try parsePostfix())]
                }
                left = .test(left, name: testName, negated: negated, args: args)
            default:
                return left
            }
        }
    }

    private func canStartBareTestArg(_ token: ExprToken) -> Bool {
        switch token {
        case .string, .int, .double, .lbracket, .lbrace:
            return true
        case .ident(let name):
            switch name {
            case "and", "or", "not", "is", "in", "if", "else", "elif", "endif", "for", "as":
                return false
            default:
                return true
            }
        default:
            return false
        }
    }

    private mutating func parseAdditive() throws -> JinjaExpr {
        var left = try parseMultiplicative()
        while true {
            switch current {
            case .plus:
                pos += 1
                left = .binary(.add, left, try parseMultiplicative())
            case .minus:
                pos += 1
                left = .binary(.sub, left, try parseMultiplicative())
            case .tilde:
                pos += 1
                left = .binary(.concat, left, try parseMultiplicative())
            default:
                return left
            }
        }
    }

    private mutating func parseMultiplicative() throws -> JinjaExpr {
        var left = try parseUnary()
        while true {
            switch current {
            case .star:
                pos += 1
                left = .binary(.mul, left, try parseUnary())
            case .slash:
                pos += 1
                left = .binary(.div, left, try parseUnary())
            case .doubleSlash:
                pos += 1
                left = .binary(.floorDiv, left, try parseUnary())
            case .percent:
                pos += 1
                left = .binary(.mod, left, try parseUnary())
            default:
                return left
            }
        }
    }

    private mutating func parseUnary() throws -> JinjaExpr {
        if current == .minus {
            pos += 1
            return .unary(.minus, try parseUnary())
        }
        if current == .plus {
            pos += 1
            return .unary(.plus, try parseUnary())
        }
        return try parsePower()
    }

    private mutating func parsePower() throws -> JinjaExpr {
        let base = try parseFilter()
        if current == .doubleStar {
            pos += 1
            let exp = try parseUnary()
            return .binary(.pow, base, exp)
        }
        return base
    }

    private mutating func parseFilter() throws -> JinjaExpr {
        var expr = try parsePostfix()
        while current == .pipe {
            pos += 1
            let name = try expectIdent()
            var args: [CallArg] = []
            if current == .lparen {
                args = try parseCallArgs()
            }
            expr = .filter(expr, name: name, args: args)
        }
        return expr
    }

    private mutating func parsePostfix() throws -> JinjaExpr {
        var expr = try parsePrimary()
        while true {
            if current == .dot {
                pos += 1
                let name = try expectIdent()
                expr = .attr(expr, name)
            } else if current == .lbracket {
                pos += 1
                expr = try parseSubscriptOrSlice(target: expr)
            } else if current == .lparen {
                let args = try parseCallArgs()
                expr = .call(expr, args)
            } else {
                break
            }
        }
        return expr
    }

    private mutating func parseSubscriptOrSlice(target: JinjaExpr) throws -> JinjaExpr {
        var start: JinjaExpr? = nil
        if current != .colon {
            start = try parseExpression()
            if current == .rbracket {
                pos += 1
                return .subscriptAccess(target, start!)
            }
        }
        try expect(.colon)
        var stop: JinjaExpr? = nil
        if current != .colon && current != .rbracket {
            stop = try parseExpression()
        }
        var step: JinjaExpr? = nil
        if current == .colon {
            pos += 1
            if current != .rbracket {
                step = try parseExpression()
            }
        }
        try expect(.rbracket)
        return .slice(target, start: start, stop: stop, step: step)
    }

    mutating func parseCallArgs() throws -> [CallArg] {
        try expect(.lparen)
        var args: [CallArg] = []
        while current != .rparen && current != .eof {
            if case .ident(let kw) = current, peek() == .assign {
                pos += 2
                let val = try parseExpression()
                args.append(CallArg(keyword: kw, expr: val))
            } else {
                let val = try parseExpression()
                args.append(CallArg(keyword: nil, expr: val))
            }
            if current == .comma {
                pos += 1
            } else {
                break
            }
        }
        try expect(.rparen)
        return args
    }

    private mutating func parsePrimary() throws -> JinjaExpr {
        switch current {
        case .string(var s):
            pos += 1
            // Python / Jinja2 implicit adjacent string concatenation.
            while case .string(let next) = current {
                s += next
                pos += 1
            }
            return .literal(.string(s))
        case .int(let v):
            pos += 1
            return .literal(.int(v))
        case .double(let v):
            pos += 1
            return .literal(.double(v))
        case .ident(let name):
            pos += 1
            switch name {
            case "true", "True": return .literal(.bool(true))
            case "false", "False": return .literal(.bool(false))
            case "none", "None": return .literal(.null)
            default: return .ident(name)
            }
        case .lparen:
            pos += 1
            if current == .rparen {
                pos += 1
                return .list([])
            }
            let first = try parseExpression()
            if current == .comma {
                var items = [first]
                while current == .comma {
                    pos += 1
                    if current == .rparen { break }
                    items.append(try parseExpression())
                }
                try expect(.rparen)
                return .list(items)
            }
            try expect(.rparen)
            return first
        case .lbracket:
            pos += 1
            var items: [JinjaExpr] = []
            while current != .rbracket && current != .eof {
                items.append(try parseExpression())
                if current == .comma { pos += 1 } else { break }
            }
            try expect(.rbracket)
            return .list(items)
        case .lbrace:
            pos += 1
            var pairs: [(JinjaExpr, JinjaExpr)] = []
            while current != .rbrace && current != .eof {
                let k = try parseExpression()
                try expect(.colon)
                let v = try parseExpression()
                pairs.append((k, v))
                if current == .comma { pos += 1 } else { break }
            }
            try expect(.rbrace)
            return .dict(pairs)
        default:
            throw LLMJinjaError.syntaxError("Unexpected token in expression: \(current)")
        }
    }
}

// MARK: - Template Parser

private struct TemplateParser {
    let chunks: [TemplateChunk]
    var index: Int = 0

    mutating func parseRoot() throws -> [JinjaNode] {
        let (nodes, stopTag) = try parseUntil(stopTags: [])
        if let stopTag {
            throw LLMJinjaError.syntaxError("Unexpected block tag '\(stopTag)'")
        }
        return nodes
    }

    private mutating func parseUntil(stopTags: Set<String>) throws -> ([JinjaNode], String?) {
        var nodes: [JinjaNode] = []
        while index < chunks.count {
            let chunk = chunks[index]
            switch chunk {
            case .text(let s):
                index += 1
                nodes.append(.text(s))
            case .expr(let raw):
                index += 1
                let toks = try ExprLexer.tokenize(raw)
                var ep = ExprParser(tokens: toks)
                let expr = try ep.parseExpression()
                if ep.current != .eof {
                    throw LLMJinjaError.syntaxError("Unexpected trailing token in expression: \(ep.current)")
                }
                nodes.append(.output(expr))
            case .stmt(let raw):
                let toks = try ExprLexer.tokenize(raw)
                var ep = ExprParser(tokens: toks)
                let kw = try ep.expectIdent()
                if stopTags.contains(kw) {
                    return (nodes, kw)
                }
                index += 1
                switch kw {
                case "if":
                    nodes.append(try parseIf(firstCondTokens: toks))
                case "for":
                    nodes.append(try parseFor(headerTokens: toks))
                case "set":
                    nodes.append(try parseSet(headerTokens: toks))
                case "macro":
                    nodes.append(try parseMacro(headerTokens: toks))
                case "call":
                    nodes.append(try parseCall(headerTokens: toks))
                case "generation":
                    let (body, endTag) = try parseUntil(stopTags: ["endgeneration"])
                    guard endTag == "endgeneration" else {
                        throw LLMJinjaError.syntaxError("Missing 'endgeneration'")
                    }
                    index += 1
                    nodes.append(.generation(body: body))
                case "break":
                    nodes.append(.breakStmt)
                case "continue":
                    nodes.append(.continueStmt)
                case "do":
                    let expr = try ep.parseExpression()
                    nodes.append(.setVars(targets: ["_"], expr: expr))
                default:
                    throw LLMJinjaError.syntaxError("Unsupported Jinja statement '\(kw)'")
                }
            }
        }
        return (nodes, nil)
    }

    private mutating func parseIf(firstCondTokens: [ExprToken]) throws -> JinjaNode {
        var ep = ExprParser(tokens: firstCondTokens)
        _ = try ep.expectIdent() // "if"
        let firstCond = try ep.parseExpression()
        var branches: [(JinjaExpr, [JinjaNode])] = []
        var elseBody: [JinjaNode] = []

        let (firstBody, firstStop) = try parseUntil(stopTags: ["elif", "else", "endif"])
        branches.append((firstCond, firstBody))

        var stop = firstStop
        while let tag = stop {
            guard case .stmt(let raw) = chunks[index] else {
                throw LLMJinjaError.syntaxError("Expected statement tag")
            }
            index += 1
            if tag == "elif" {
                let toks = try ExprLexer.tokenize(raw)
                var cep = ExprParser(tokens: toks)
                _ = try cep.expectIdent() // "elif"
                let cond = try cep.parseExpression()
                let (body, nextStop) = try parseUntil(stopTags: ["elif", "else", "endif"])
                branches.append((cond, body))
                stop = nextStop
            } else if tag == "else" {
                let (body, nextStop) = try parseUntil(stopTags: ["endif"])
                elseBody = body
                guard nextStop == "endif" else {
                    throw LLMJinjaError.syntaxError("Missing 'endif' after 'else'")
                }
                index += 1
                return .ifBlock(branches: branches, elseBody: elseBody)
            } else if tag == "endif" {
                return .ifBlock(branches: branches, elseBody: elseBody)
            }
        }
        throw LLMJinjaError.syntaxError("Missing 'endif'")
    }

    private mutating func parseFor(headerTokens: [ExprToken]) throws -> JinjaNode {
        var ep = ExprParser(tokens: headerTokens)
        _ = try ep.expectIdent() // "for"
        var targets: [String] = []
        targets.append(try ep.expectIdent())
        while ep.current == .comma {
            _ = ep.advance()
            targets.append(try ep.expectIdent())
        }
        guard ep.matchIdent("in") else {
            throw LLMJinjaError.syntaxError("Expected 'in' in 'for' loop")
        }
        let iterable = try ep.parseOr()
        var filterExpr: JinjaExpr? = nil
        if ep.matchIdent("if") {
            filterExpr = try ep.parseExpression()
        }
        let (body, stop) = try parseUntil(stopTags: ["else", "endfor"])
        var elseBody: [JinjaNode] = []
        if stop == "else" {
            index += 1
            let (eb, endStop) = try parseUntil(stopTags: ["endfor"])
            guard endStop == "endfor" else {
                throw LLMJinjaError.syntaxError("Missing 'endfor' after 'else'")
            }
            elseBody = eb
            index += 1
        } else if stop == "endfor" {
            index += 1
        } else {
            throw LLMJinjaError.syntaxError("Missing 'endfor'")
        }
        return .forBlock(targets: targets, iterable: iterable, filter: filterExpr, body: body, elseBody: elseBody)
    }

    private mutating func parseSet(headerTokens: [ExprToken]) throws -> JinjaNode {
        var ep = ExprParser(tokens: headerTokens)
        _ = try ep.expectIdent() // "set"
        let first = try ep.expectIdent()

        // Namespace attribute assignment: {% set ns.attr = expr %}
        if ep.current == .dot {
            _ = ep.advance()
            let attr = try ep.expectIdent()
            try ep.expect(.assign)
            let expr = try ep.parseExpression()
            guard ep.current == .eof else {
                throw LLMJinjaError.syntaxError("Unexpected trailing token \(ep.current) in 'set' statement")
            }
            return .setAttr(object: first, attr: attr, expr: expr)
        }

        // Block set: {% set name %}...{% endset %}
        if ep.current == .eof {
            let (body, stop) = try parseUntil(stopTags: ["endset"])
            guard stop == "endset" else {
                throw LLMJinjaError.syntaxError("Missing 'endset' for block set '\(first)'")
            }
            index += 1
            return .setBlock(name: first, body: body)
        }

        // Single or tuple assignment: {% set a = expr %} or {% set a, b = expr %}
        var targets = [first]
        while ep.current == .comma {
            _ = ep.advance()
            targets.append(try ep.expectIdent())
        }
        try ep.expect(.assign)
        let expr = try ep.parseExpression()
        guard ep.current == .eof else {
            throw LLMJinjaError.syntaxError("Unexpected trailing token \(ep.current) in 'set' statement")
        }
        return .setVars(targets: targets, expr: expr)
    }

    private mutating func parseMacro(headerTokens: [ExprToken]) throws -> JinjaNode {
        var ep = ExprParser(tokens: headerTokens)
        _ = try ep.expectIdent() // "macro"
        let name = try ep.expectIdent()
        try ep.expect(.lparen)
        var params: [MacroParam] = []
        while ep.current != .rparen && ep.current != .eof {
            let pname = try ep.expectIdent()
            var defExpr: JinjaExpr? = nil
            if ep.current == .assign {
                _ = ep.advance()
                defExpr = try ep.parseExpression()
            }
            params.append(MacroParam(name: pname, defaultExpr: defExpr))
            if ep.current == .comma {
                _ = ep.advance()
            } else {
                break
            }
        }
        try ep.expect(.rparen)
        let (body, stop) = try parseUntil(stopTags: ["endmacro"])
        guard stop == "endmacro" else {
            throw LLMJinjaError.syntaxError("Missing 'endmacro' for macro '\(name)'")
        }
        index += 1
        return .macro(name: name, params: params, body: body)
    }

    private mutating func parseCall(headerTokens: [ExprToken]) throws -> JinjaNode {
        var ep = ExprParser(tokens: headerTokens)
        _ = try ep.expectIdent() // "call"
        var callerParams: [String] = []
        if ep.current == .lparen {
            _ = ep.advance()
            while ep.current != .rparen && ep.current != .eof {
                callerParams.append(try ep.expectIdent())
                if ep.current == .comma { _ = ep.advance() } else { break }
            }
            try ep.expect(.rparen)
        }
        let callExpr = try ep.parseExpression()
        guard case .call(let callee, let callArgs) = callExpr else {
            throw LLMJinjaError.syntaxError("Expected macro call expression in 'call' block")
        }
        let (body, stop) = try parseUntil(stopTags: ["endcall"])
        guard stop == "endcall" else {
            throw LLMJinjaError.syntaxError("Missing 'endcall'")
        }
        index += 1
        return .callBlock(callee: callee, callArgs: callArgs, callerParams: callerParams, body: body)
    }
}

// MARK: - Evaluator

private final class JinjaNamespace {
    var fields: [(String, EvalValue)]

    init(_ fields: [(String, EvalValue)] = []) {
        self.fields = fields
    }

    func get(_ key: String) -> EvalValue {
        for (k, v) in fields where k == key { return v }
        return .undefined
    }

    func set(_ key: String, _ value: EvalValue) {
        for i in 0..<fields.count where fields[i].0 == key {
            fields[i].1 = value
            return
        }
        fields.append((key, value))
    }

    func contains(_ key: String) -> Bool {
        fields.contains(where: { $0.0 == key })
    }
}

private final class JinjaList {
    var elements: [EvalValue]
    init(_ elements: [EvalValue] = []) { self.elements = elements }
}

private final class JinjaDict {
    var entries: [(String, EvalValue)]
    init(_ entries: [(String, EvalValue)] = []) { self.entries = entries }

    func get(_ key: String) -> EvalValue? {
        for (k, v) in entries where k == key { return v }
        return nil
    }

    func set(_ key: String, _ value: EvalValue) {
        for i in 0..<entries.count where entries[i].0 == key {
            entries[i].1 = value
            return
        }
        entries.append((key, value))
    }

    func contains(_ key: String) -> Bool {
        entries.contains(where: { $0.0 == key })
    }
}

private struct MacroValue {
    let name: String
    let params: [MacroParam]
    let body: [JinjaNode]
    weak var closure: Scope?
}

private struct CallerValue {
    let params: [String]
    let body: [JinjaNode]
    weak var closure: Scope?
}

private indirect enum EvalValue {
    case undefined
    case null
    case bool(Bool)
    case int(Int)
    case double(Double)
    case string(String)
    case list(JinjaList)
    case dict(JinjaDict)
    case namespace(JinjaNamespace)
    case macro(MacroValue)
    case caller(CallerValue)
    case boundMethod(EvalValue, String)
    case builtinFunc(String)

    static func from(_ v: LLMJinjaValue) -> EvalValue {
        switch v {
        case .undefined: return .undefined
        case .null: return .null
        case .bool(let b): return .bool(b)
        case .int(let i): return .int(i)
        case .double(let d): return .double(d)
        case .string(let s): return .string(s)
        case .array(let arr): return .list(JinjaList(arr.map(from)))
        case .object(let pairs): return .dict(JinjaDict(pairs.map { ($0.0, from($0.1)) }))
        }
    }

    var isTruthy: Bool {
        switch self {
        case .undefined, .null: return false
        case .bool(let b): return b
        case .int(let i): return i != 0
        case .double(let d): return d != 0.0
        case .string(let s): return !s.isEmpty
        case .list(let l): return !l.elements.isEmpty
        case .dict(let d): return !d.entries.isEmpty
        case .namespace, .macro, .caller, .boundMethod, .builtinFunc: return true
        }
    }

    var isUndefined: Bool {
        if case .undefined = self { return true }
        return false
    }

    var isNull: Bool {
        if case .null = self { return true }
        return false
    }

    var asDouble: Double? {
        switch self {
        case .int(let i): return Double(i)
        case .double(let d): return d
        case .bool(let b): return b ? 1.0 : 0.0
        default: return nil
        }
    }

    func renderedString() -> String {
        switch self {
        case .undefined: return ""
        case .null: return "None"
        case .bool(let b): return b ? "True" : "False"
        case .int(let i): return String(i)
        case .double(let d): return formatPythonFloat(d)
        case .string(let s): return s
        case .list(let l):
            let inner = l.elements.map { $0.reprString() }.joined(separator: ", ")
            return "[\(inner)]"
        case .dict(let d):
            let inner = d.entries.map { "'\($0.0)': \($0.1.reprString())" }.joined(separator: ", ")
            return "{\(inner)}"
        case .namespace(let ns):
            let inner = ns.fields.map { "\($0.0)=\($0.1.reprString())" }.joined(separator: ", ")
            return "<Namespace {\(inner)}>"
        case .macro(let m):
            return "<Macro '\(m.name)'>"
        case .caller:
            return "<Caller>"
        case .boundMethod(_, let name):
            return "<Method '\(name)'>"
        case .builtinFunc(let name):
            return "<Builtin '\(name)'>"
        }
    }

    func reprString() -> String {
        if case .string(let s) = self {
            let escaped = s.replacingOccurrences(of: "\\", with: "\\\\")
                .replacingOccurrences(of: "'", with: "\\'")
                .replacingOccurrences(of: "\n", with: "\\n")
            return "'\(escaped)'"
        }
        return renderedString()
    }
}

private func formatPythonFloat(_ d: Double) -> String {
    if d.isNaN { return "nan" }
    if d.isInfinite { return d > 0 ? "inf" : "-inf" }
    if d == 0.0 { return d.sign == .minus ? "-0.0" : "0.0" }
    let s = String(d)
    return s
}

private final class Scope {
    let parent: Scope?
    var values: [String: EvalValue]

    init(parent: Scope? = nil, values: [String: EvalValue] = [:]) {
        self.parent = parent
        self.values = values
    }

    func lookup(_ name: String) -> EvalValue? {
        if let v = values[name] { return v }
        return parent?.lookup(name)
    }

    func setLocal(_ name: String, _ value: EvalValue) {
        values[name] = value
    }
}

private enum FlowControl: Error {
    case breakLoop
    case continueLoop
}

private final class JinjaEvaluator {
    let rootScope: Scope
    private var allocatedScopes: [Scope] = []
    let now: Date
    let timeZone: TimeZone
    private var callDepth = 0
    private let maxCallDepth = 128

    private static let builtins: Set<String> = [
        "namespace", "range", "len", "dict", "list", "int", "float", "str", "bool",
        "min", "max", "abs", "enumerate", "zip", "strftime_now", "raise_exception",
    ]

    init(variables: [String: LLMJinjaValue], now: Date, timeZone: TimeZone) {
        var initial: [String: EvalValue] = [:]
        for b in Self.builtins {
            initial[b] = .builtinFunc(b)
        }
        for (k, v) in variables {
            initial[k] = EvalValue.from(v)
        }
        self.rootScope = Scope(parent: nil, values: initial)
        self.now = now
        self.timeZone = timeZone
    }

    private func makeScope(parent: Scope?) -> Scope {
        let s = Scope(parent: parent)
        allocatedScopes.append(s)
        return s
    }

    func render(nodes: [JinjaNode]) throws -> String {
        defer {
            for s in allocatedScopes {
                s.values.removeAll(keepingCapacity: false)
            }
            allocatedScopes.removeAll(keepingCapacity: false)
            rootScope.values.removeAll(keepingCapacity: false)
        }
        var out = ""
        try exec(nodes: nodes, scope: rootScope, out: &out)
        return out
    }

    private func exec(nodes: [JinjaNode], scope: Scope, out: inout String) throws {
        for node in nodes {
            switch node {
            case .text(let s):
                out += s

            case .output(let expr):
                let v = try eval(expr, scope: scope)
                out += v.renderedString()

            case .ifBlock(let branches, let elseBody):
                var matched = false
                for (cond, body) in branches {
                    if try eval(cond, scope: scope).isTruthy {
                        try exec(nodes: body, scope: scope, out: &out)
                        matched = true
                        break
                    }
                }
                if !matched && !elseBody.isEmpty {
                    try exec(nodes: elseBody, scope: scope, out: &out)
                }

            case .forBlock(let targets, let iterExpr, let filterExpr, let body, let elseBody):
                let rawIter = try eval(iterExpr, scope: scope)
                let allItems = try iterateValues(rawIter)
                var filtered: [EvalValue] = []
                if let filterExpr {
                    for item in allItems {
                        let fScope = makeScope(parent: scope)
                        try bindTargets(targets, value: item, scope: fScope)
                        if try eval(filterExpr, scope: fScope).isTruthy {
                            filtered.append(item)
                        }
                    }
                } else {
                    filtered = allItems
                }
                if filtered.isEmpty {
                    try exec(nodes: elseBody, scope: scope, out: &out)
                    continue
                }
                let total = filtered.count
                for (idx, item) in filtered.enumerated() {
                    let loopScope = makeScope(parent: scope)
                    try bindTargets(targets, value: item, scope: loopScope)
                    let prevItem: EvalValue = idx > 0 ? filtered[idx - 1] : .undefined
                    let nextItem: EvalValue = idx + 1 < total ? filtered[idx + 1] : .undefined
                    let loopObj = JinjaDict([
                        ("index", .int(idx + 1)),
                        ("index0", .int(idx)),
                        ("revindex", .int(total - idx)),
                        ("revindex0", .int(total - 1 - idx)),
                        ("first", .bool(idx == 0)),
                        ("last", .bool(idx == total - 1)),
                        ("length", .int(total)),
                        ("previtem", prevItem),
                        ("nextitem", nextItem),
                    ])
                    loopScope.setLocal("loop", .dict(loopObj))
                    do {
                        try exec(nodes: body, scope: loopScope, out: &out)
                    } catch FlowControl.continueLoop {
                        continue
                    } catch FlowControl.breakLoop {
                        break
                    }
                }

            case .setVars(let targets, let expr):
                let val = try eval(expr, scope: scope)
                try bindTargets(targets, value: val, scope: scope)

            case .setAttr(let objName, let attr, let expr):
                let val = try eval(expr, scope: scope)
                guard let target = scope.lookup(objName) else {
                    throw LLMJinjaError.runtimeError("Cannot set attribute '\(attr)' on undefined '\(objName)'")
                }
                switch target {
                case .namespace(let ns):
                    ns.set(attr, val)
                case .dict(let d):
                    d.set(attr, val)
                default:
                    throw LLMJinjaError.runtimeError("Cannot set attribute '\(attr)' on \(objName)")
                }

            case .setBlock(let name, let body):
                var captured = ""
                try exec(nodes: body, scope: scope, out: &captured)
                scope.setLocal(name, .string(captured))

            case .macro(let name, let params, let body):
                let m = MacroValue(name: name, params: params, body: body, closure: scope)
                scope.setLocal(name, .macro(m))

            case .callBlock(let calleeExpr, let callArgs, let callerParams, let body):
                let callee = try eval(calleeExpr, scope: scope)
                let callerVal = CallerValue(params: callerParams, body: body, closure: scope)
                let (posArgs, kwArgs) = try evalCallArgs(callArgs, scope: scope)
                let rendered = try invokeValue(callee, posArgs: posArgs, kwArgs: kwArgs, caller: callerVal)
                out += rendered.renderedString()

            case .generation(let body):
                try exec(nodes: body, scope: scope, out: &out)

            case .breakStmt:
                throw FlowControl.breakLoop

            case .continueStmt:
                throw FlowControl.continueLoop
            }
        }
    }

    private func bindTargets(_ targets: [String], value: EvalValue, scope: Scope) throws {
        if targets.count == 1 {
            scope.setLocal(targets[0], value)
            return
        }
        let items = try iterateValues(value)
        guard items.count == targets.count else {
            throw LLMJinjaError.runtimeError("Cannot unpack \(items.count) values into \(targets.count) targets")
        }
        for (name, val) in zip(targets, items) {
            scope.setLocal(name, val)
        }
    }

    private func iterateValues(_ v: EvalValue) throws -> [EvalValue] {
        switch v {
        case .list(let l):
            return l.elements
        case .dict(let d):
            return d.entries.map { .string($0.0) }
        case .string(let s):
            return s.map { .string(String($0)) }
        case .undefined, .null:
            return []
        default:
            throw LLMJinjaError.runtimeError("Value is not iterable: \(v.renderedString())")
        }
    }

    private func evalCallArgs(_ args: [CallArg], scope: Scope) throws -> ([EvalValue], [(String, EvalValue)]) {
        var pos: [EvalValue] = []
        var kw: [(String, EvalValue)] = []
        for a in args {
            let val = try eval(a.expr, scope: scope)
            if let k = a.keyword {
                kw.append((k, val))
            } else {
                pos.append(val)
            }
        }
        return (pos, kw)
    }

    private func eval(_ expr: JinjaExpr, scope: Scope) throws -> EvalValue {
        switch expr {
        case .literal(let v):
            return EvalValue.from(v)

        case .ident(let name):
            return scope.lookup(name) ?? .undefined

        case .list(let items):
            return .list(JinjaList(try items.map { try eval($0, scope: scope) }))

        case .dict(let pairs):
            var entries: [(String, EvalValue)] = []
            entries.reserveCapacity(pairs.count)
            for (kExpr, vExpr) in pairs {
                let kVal = try eval(kExpr, scope: scope)
                let vVal = try eval(vExpr, scope: scope)
                let keyStr = kVal.renderedString()
                if let idx = entries.firstIndex(where: { $0.0 == keyStr }) {
                    entries[idx].1 = vVal
                } else {
                    entries.append((keyStr, vVal))
                }
            }
            return .dict(JinjaDict(entries))

        case .attr(let targetExpr, let name):
            let target = try eval(targetExpr, scope: scope)
            return evalAttribute(target, name: name)

        case .subscriptAccess(let targetExpr, let idxExpr):
            let target = try eval(targetExpr, scope: scope)
            let idxVal = try eval(idxExpr, scope: scope)
            return try evalSubscript(target, index: idxVal)

        case .slice(let targetExpr, let startExpr, let stopExpr, let stepExpr):
            let target = try eval(targetExpr, scope: scope)
            let startVal = try startExpr.map { try eval($0, scope: scope) }
            let stopVal = try stopExpr.map { try eval($0, scope: scope) }
            let stepVal = try stepExpr.map { try eval($0, scope: scope) }
            return try evalSlice(target, start: startVal, stop: stopVal, step: stepVal)

        case .call(let calleeExpr, let args):
            let callee = try eval(calleeExpr, scope: scope)
            let (posArgs, kwArgs) = try evalCallArgs(args, scope: scope)
            return try invokeValue(callee, posArgs: posArgs, kwArgs: kwArgs, caller: nil)

        case .filter(let targetExpr, let name, let args):
            let target = try eval(targetExpr, scope: scope)
            let (posArgs, kwArgs) = try evalCallArgs(args, scope: scope)
            return try applyFilter(name, target: target, posArgs: posArgs, kwArgs: kwArgs)

        case .unary(let op, let subExpr):
            let v = try eval(subExpr, scope: scope)
            switch op {
            case .not: return .bool(!v.isTruthy)
            case .minus:
                switch v {
                case .int(let i): return .int(-i)
                case .double(let d): return .double(-d)
                default: throw LLMJinjaError.runtimeError("Cannot negate \(v.renderedString())")
                }
            case .plus:
                switch v {
                case .int, .double: return v
                default: throw LLMJinjaError.runtimeError("Cannot apply unary '+' to \(v.renderedString())")
                }
            }

        case .binary(let op, let lhsExpr, let rhsExpr):
            if op == .and {
                let l = try eval(lhsExpr, scope: scope)
                return l.isTruthy ? try eval(rhsExpr, scope: scope) : l
            }
            if op == .or {
                let l = try eval(lhsExpr, scope: scope)
                return l.isTruthy ? l : try eval(rhsExpr, scope: scope)
            }
            let l = try eval(lhsExpr, scope: scope)
            let r = try eval(rhsExpr, scope: scope)
            return try evalBinary(op, l, r)

        case .test(let targetExpr, let name, let negated, let args):
            let target = try eval(targetExpr, scope: scope)
            let (posArgs, kwArgs) = try evalCallArgs(args, scope: scope)
            let result = try applyTest(name, target: target, posArgs: posArgs, kwArgs: kwArgs)
            return .bool(negated ? !result : result)

        case .ternary(let thenExpr, let condExpr, let elseExpr):
            if try eval(condExpr, scope: scope).isTruthy {
                return try eval(thenExpr, scope: scope)
            }
            if let elseExpr {
                return try eval(elseExpr, scope: scope)
            }
            return .undefined
        }
    }

    private func evalAttribute(_ target: EvalValue, name: String) -> EvalValue {
        switch target {
        case .undefined, .null:
            return .undefined
        case .namespace(let ns):
            return ns.get(name)
        case .dict(let d):
            if let v = d.get(name) { return v }
            if ["get", "items", "keys", "values", "copy", "pop", "update"].contains(name) {
                return .boundMethod(target, name)
            }
            return .undefined
        case .string:
            return .boundMethod(target, name)
        case .list:
            return .boundMethod(target, name)
        default:
            return .undefined
        }
    }

    private func evalSubscript(_ target: EvalValue, index: EvalValue) throws -> EvalValue {
        switch target {
        case .undefined, .null:
            return .undefined
        case .dict(let d):
            return d.get(index.renderedString()) ?? .undefined
        case .namespace(let ns):
            return ns.get(index.renderedString())
        case .list(let l):
            guard case .int(var i) = index else { return .undefined }
            if i < 0 { i += l.elements.count }
            guard i >= 0 && i < l.elements.count else { return .undefined }
            return l.elements[i]
        case .string(let s):
            guard case .int(var i) = index else { return .undefined }
            let chars = Array(s)
            if i < 0 { i += chars.count }
            guard i >= 0 && i < chars.count else { return .undefined }
            return .string(String(chars[i]))
        default:
            return .undefined
        }
    }

    private func evalSlice(_ target: EvalValue, start: EvalValue?, stop: EvalValue?, step: EvalValue?) throws -> EvalValue {
        let stepInt: Int
        if let step, !step.isNull && !step.isUndefined {
            guard case .int(let s) = step, s != 0 else {
                throw LLMJinjaError.runtimeError("Slice step must be a non-zero integer")
            }
            stepInt = s
        } else {
            stepInt = 1
        }

        func sliceIndices(count: Int) -> [Int] {
            let defaultStart = stepInt > 0 ? 0 : count - 1
            let defaultStop = stepInt > 0 ? count : -1

            var s: Int
            if let start, case .int(let sv) = start {
                s = sv < 0 ? count + sv : sv
            } else {
                s = defaultStart
            }

            var e: Int
            if let stop, case .int(let ev) = stop {
                e = ev < 0 ? count + ev : ev
            } else {
                e = defaultStop
            }

            if stepInt > 0 {
                s = max(0, min(count, s))
                e = max(0, min(count, e))
                var res: [Int] = []
                var cur = s
                while cur < e {
                    res.append(cur)
                    cur += stepInt
                }
                return res
            } else {
                s = max(-1, min(count - 1, s))
                e = max(-1, min(count - 1, e))
                var res: [Int] = []
                var cur = s
                while cur > e {
                    res.append(cur)
                    cur += stepInt
                }
                return res
            }
        }

        switch target {
        case .list(let l):
            let idxs = sliceIndices(count: l.elements.count)
            return .list(JinjaList(idxs.map { l.elements[$0] }))
        case .string(let s):
            let chars = Array(s)
            let idxs = sliceIndices(count: chars.count)
            return .string(String(idxs.map { chars[$0] }))
        case .undefined, .null:
            return .list(JinjaList([]))
        default:
            throw LLMJinjaError.runtimeError("Value does not support slicing")
        }
    }

    private func evalBinary(_ op: BinaryOp, _ l: EvalValue, _ r: EvalValue) throws -> EvalValue {
        switch op {
        case .concat:
            return .string(l.renderedString() + r.renderedString())
        case .add:
            switch (l, r) {
            case (.int(let a), .int(let b)): return .int(a + b)
            case (.double(let a), .double(let b)): return .double(a + b)
            case (.int(let a), .double(let b)): return .double(Double(a) + b)
            case (.double(let a), .int(let b)): return .double(a + Double(b))
            case (.string(let a), .string(let b)): return .string(a + b)
            case (.string(let a), .undefined): return .string(a)
            case (.undefined, .string(let b)): return .string(b)
            case (.list(let a), .list(let b)): return .list(JinjaList(a.elements + b.elements))
            default:
                throw LLMJinjaError.runtimeError("Unsupported '+' operands: \(l.renderedString()) and \(r.renderedString())")
            }
        case .sub:
            switch (l, r) {
            case (.int(let a), .int(let b)): return .int(a - b)
            case (.double(let a), .double(let b)): return .double(a - b)
            case (.int(let a), .double(let b)): return .double(Double(a) - b)
            case (.double(let a), .int(let b)): return .double(a - Double(b))
            default:
                throw LLMJinjaError.runtimeError("Unsupported '-' operands")
            }
        case .mul:
            switch (l, r) {
            case (.int(let a), .int(let b)): return .int(a * b)
            case (.double(let a), .double(let b)): return .double(a * b)
            case (.int(let a), .double(let b)): return .double(Double(a) * b)
            case (.double(let a), .int(let b)): return .double(a * Double(b))
            case (.string(let s), .int(let n)), (.int(let n), .string(let s)):
                return .string(n > 0 ? String(repeating: s, count: n) : "")
            case (.list(let a), .int(let n)), (.int(let n), .list(let a)):
                guard n > 0 else { return .list(JinjaList([])) }
                var res: [EvalValue] = []
                for _ in 0..<n { res.append(contentsOf: a.elements) }
                return .list(JinjaList(res))
            default:
                throw LLMJinjaError.runtimeError("Unsupported '*' operands")
            }
        case .div:
            guard let a = l.asDouble, let b = r.asDouble else {
                throw LLMJinjaError.runtimeError("Unsupported '/' operands")
            }
            guard b != 0 else { throw LLMJinjaError.runtimeError("Division by zero") }
            return .double(a / b)
        case .floorDiv:
            switch (l, r) {
            case (.int(let a), .int(let b)):
                guard b != 0 else { throw LLMJinjaError.runtimeError("Division by zero") }
                return .int(Int(floor(Double(a) / Double(b))))
            default:
                guard let a = l.asDouble, let b = r.asDouble, b != 0 else {
                    throw LLMJinjaError.runtimeError("Unsupported '//' operands")
                }
                return .double(floor(a / b))
            }
        case .mod:
            switch (l, r) {
            case (.int(let a), .int(let b)):
                guard b != 0 else { throw LLMJinjaError.runtimeError("Modulo by zero") }
                let rem = a % b
                return .int(rem < 0 && b > 0 ? rem + b : (rem > 0 && b < 0 ? rem + b : rem))
            default:
                guard let a = l.asDouble, let b = r.asDouble, b != 0 else {
                    throw LLMJinjaError.runtimeError("Unsupported '%' operands")
                }
                return .double(a.truncatingRemainder(dividingBy: b))
            }
        case .pow:
            guard let a = l.asDouble, let b = r.asDouble else {
                throw LLMJinjaError.runtimeError("Unsupported '**' operands")
            }
            return .double(LLMPlatform.pow(a, b))
        case .eq:
            return .bool(valuesEqual(l, r))
        case .ne:
            return .bool(!valuesEqual(l, r))
        case .lt:
            return .bool(try compareValues(l, r) < 0)
        case .le:
            return .bool(try compareValues(l, r) <= 0)
        case .gt:
            return .bool(try compareValues(l, r) > 0)
        case .ge:
            return .bool(try compareValues(l, r) >= 0)
        case .in:
            return .bool(valueContains(container: r, item: l))
        case .notIn:
            return .bool(!valueContains(container: r, item: l))
        case .and, .or:
            return .bool(false)
        }
    }

    private func valuesSameAs(_ a: EvalValue, _ b: EvalValue) -> Bool {
        switch (a, b) {
        case (.undefined, .undefined), (.null, .null):
            return true
        case (.bool(let x), .bool(let y)):
            return x == y
        case (.int(let x), .int(let y)):
            return x == y
        case (.double(let x), .double(let y)):
            return x == y
        case (.string(let x), .string(let y)):
            return x == y
        case (.list(let x), .list(let y)):
            return x === y
        case (.dict(let x), .dict(let y)):
            return x === y
        case (.namespace(let x), .namespace(let y)):
            return x === y
        default:
            return false
        }
    }

    private func valuesEqual(_ a: EvalValue, _ b: EvalValue) -> Bool {
        switch (a, b) {
        case (.undefined, .undefined), (.null, .null):
            return true
        case (.bool(let x), .bool(let y)):
            return x == y
        case (.int(let x), .int(let y)):
            return x == y
        case (.double(let x), .double(let y)):
            return x == y
        case (.int(let x), .double(let y)):
            return Double(x) == y
        case (.double(let x), .int(let y)):
            return x == Double(y)
        case (.string(let x), .string(let y)):
            return x == y
        case (.list(let x), .list(let y)):
            guard x.elements.count == y.elements.count else { return false }
            for i in 0..<x.elements.count {
                if !valuesEqual(x.elements[i], y.elements[i]) { return false }
            }
            return true
        case (.dict(let x), .dict(let y)):
            guard x.entries.count == y.entries.count else { return false }
            for (k, v) in x.entries {
                guard let yv = y.get(k), valuesEqual(v, yv) else { return false }
            }
            return true
        default:
            return false
        }
    }

    private func compareValues(_ a: EvalValue, _ b: EvalValue) throws -> Int {
        switch (a, b) {
        case (.int(let x), .int(let y)):
            return x < y ? -1 : (x > y ? 1 : 0)
        case (.double(let x), .double(let y)):
            return x < y ? -1 : (x > y ? 1 : 0)
        case (.int(let x), .double(let y)):
            let dx = Double(x)
            return dx < y ? -1 : (dx > y ? 1 : 0)
        case (.double(let x), .int(let y)):
            let dy = Double(y)
            return x < dy ? -1 : (x > dy ? 1 : 0)
        case (.string(let x), .string(let y)):
            return x < y ? -1 : (x > y ? 1 : 0)
        default:
            throw LLMJinjaError.runtimeError("Cannot compare \(a.renderedString()) and \(b.renderedString())")
        }
    }

    private func valueContains(container: EvalValue, item: EvalValue) -> Bool {
        switch container {
        case .string(let hay):
            guard case .string(let needle) = item else { return false }
            return hay.contains(needle)
        case .list(let l):
            return l.elements.contains(where: { valuesEqual($0, item) })
        case .dict(let d):
            guard case .string(let key) = item else { return false }
            return d.contains(key)
        case .namespace(let ns):
            guard case .string(let key) = item else { return false }
            return ns.contains(key)
        default:
            return false
        }
    }

    // MARK: - Tests (`is` / `is not`)

    private func applyTest(_ name: String, target: EvalValue, posArgs: [EvalValue], kwArgs: [(String, EvalValue)]) throws -> Bool {
        switch name {
        case "defined":
            return !target.isUndefined
        case "undefined":
            return target.isUndefined
        case "none":
            return target.isNull
        case "true":
            if case .bool(let b) = target { return b }
            return false
        case "false":
            if case .bool(let b) = target { return !b }
            return false
        case "boolean":
            if case .bool = target { return true }
            return false
        case "string":
            if case .string = target { return true }
            return false
        case "integer":
            if case .int = target { return true }
            return false
        case "float":
            if case .double = target { return true }
            return false
        case "number":
            switch target {
            case .int, .double: return true
            default: return false
            }
        case "mapping":
            if case .dict = target { return true }
            return false
        case "sequence":
            // In Python / Jinja2, both list and string are sequences.
            switch target {
            case .list, .string: return true
            default: return false
            }
        case "iterable":
            // In Python / Jinja2, list, string, and dict are iterable.
            switch target {
            case .list, .string, .dict: return true
            default: return false
            }
        case "odd":
            if case .int(let i) = target { return i % 2 != 0 }
            return false
        case "even":
            if case .int(let i) = target { return i % 2 == 0 }
            return false
        case "lower":
            if case .string(let s) = target { return s == s.lowercased() && s != s.uppercased() }
            return false
        case "upper":
            if case .string(let s) = target { return s == s.uppercased() && s != s.lowercased() }
            return false
        case "in":
            guard let container = posArgs.first else { return false }
            return valueContains(container: container, item: target)
        case "sameas":
            guard let rhs = posArgs.first else { return false }
            return valuesSameAs(target, rhs)
        case "eq", "equalto", "==":
            guard let rhs = posArgs.first else { return false }
            return valuesEqual(target, rhs)
        case "ne", "!=":
            guard let rhs = posArgs.first else { return false }
            return !valuesEqual(target, rhs)
        case "lt", "<":
            guard let rhs = posArgs.first else { return false }
            return try compareValues(target, rhs) < 0
        case "le", "<=":
            guard let rhs = posArgs.first else { return false }
            return try compareValues(target, rhs) <= 0
        case "gt", ">":
            guard let rhs = posArgs.first else { return false }
            return try compareValues(target, rhs) > 0
        case "ge", ">=":
            guard let rhs = posArgs.first else { return false }
            return try compareValues(target, rhs) >= 0
        default:
            throw LLMJinjaError.runtimeError("Unknown Jinja test '\(name)'")
        }
    }

    // MARK: - Filters

    private func kwArg(_ name: String, in kwArgs: [(String, EvalValue)]) -> EvalValue? {
        for (k, v) in kwArgs where k == name { return v }
        return nil
    }

    private func applyFilter(_ name: String, target: EvalValue, posArgs: [EvalValue], kwArgs: [(String, EvalValue)]) throws -> EvalValue {
        switch name {
        case "trim", "strip":
            let s = target.renderedString()
            if let charsVal = posArgs.first, case .string(let chars) = charsVal {
                return .string(trimCharacters(s, chars: Set(chars), left: true, right: true))
            }
            return .string(s.trimmingCharacters(in: .whitespacesAndNewlines))

        case "lstrip":
            let s = target.renderedString()
            if let charsVal = posArgs.first, case .string(let chars) = charsVal {
                return .string(trimCharacters(s, chars: Set(chars), left: true, right: false))
            }
            return .string(trimWhitespace(s, left: true, right: false))

        case "rstrip":
            let s = target.renderedString()
            if let charsVal = posArgs.first, case .string(let chars) = charsVal {
                return .string(trimCharacters(s, chars: Set(chars), left: false, right: true))
            }
            return .string(trimWhitespace(s, left: false, right: true))

        case "lower":
            return .string(target.renderedString().lowercased())

        case "upper":
            return .string(target.renderedString().uppercased())

        case "title":
            return .string(titleCase(target.renderedString()))

        case "capitalize":
            let s = target.renderedString()
            guard let first = s.first else { return .string("") }
            return .string(String(first).uppercased() + s.dropFirst().lowercased())

        case "replace":
            guard posArgs.count >= 2 else {
                throw LLMJinjaError.runtimeError("replace filter requires 2 arguments")
            }
            let s = target.renderedString()
            let old = posArgs[0].renderedString()
            let new = posArgs[1].renderedString()
            if posArgs.count >= 3, case .int(let count) = posArgs[2] {
                return .string(replaceLimited(s, old: old, new: new, limit: count))
            }
            return .string(s.replacingOccurrences(of: old, with: new))

        case "split":
            let s = target.renderedString()
            let sep = posArgs.first
            return splitString(s, sep: sep)

        case "length", "count":
            switch target {
            case .string(let s): return .int(s.count)
            case .list(let l): return .int(l.elements.count)
            case .dict(let d): return .int(d.entries.count)
            case .undefined, .null: return .int(0)
            default: return .int(0)
            }

        case "int":
            let def = (posArgs.first.flatMap { if case .int(let i) = $0 { return i }; return nil }) ?? 0
            switch target {
            case .int(let i): return .int(i)
            case .double(let d): return .int(Self.safeDoubleToInt(d) ?? def)
            case .bool(let b): return .int(b ? 1 : 0)
            case .string(let s):
                let trimmed = s.trimmingCharacters(in: .whitespacesAndNewlines)
                if let i = Int(trimmed) { return .int(i) }
                if let d = Double(trimmed), let i = Self.safeDoubleToInt(d) { return .int(i) }
                return .int(def)
            default:
                return .int(def)
            }

        case "float":
            let def = (posArgs.first?.asDouble) ?? 0.0
            switch target {
            case .double(let d): return .double(d)
            case .int(let i): return .double(Double(i))
            case .bool(let b): return .double(b ? 1.0 : 0.0)
            case .string(let s):
                if let d = Double(s.trimmingCharacters(in: .whitespacesAndNewlines)) { return .double(d) }
                return .double(def)
            default:
                return .double(def)
            }

        case "string":
            return .string(target.renderedString())

        case "bool":
            return .bool(target.isTruthy)

        case "list":
            return .list(JinjaList(try iterateValues(target)))

        case "safe", "escape", "e":
            return .string(target.renderedString())

        case "default", "d":
            let defaultVal = posArgs.first ?? .string("")
            let useBool = (posArgs.count > 1 ? posArgs[1].isTruthy : false)
                || (kwArg("boolean", in: kwArgs)?.isTruthy ?? false)
            if useBool {
                return target.isTruthy ? target : defaultVal
            } else {
                return target.isUndefined ? defaultVal : target
            }

        case "join":
            let sep = (posArgs.first ?? kwArg("d", in: kwArgs))?.renderedString() ?? ""
            let attr = kwArg("attribute", in: kwArgs)?.renderedString()
            let items = try iterateValues(target)
            let parts = items.map { item -> String in
                if let attr {
                    return evalAttribute(item, name: attr).renderedString()
                }
                return item.renderedString()
            }
            return .string(parts.joined(separator: sep))

        case "items":
            guard case .dict(let d) = target else { return .list(JinjaList([])) }
            return .list(JinjaList(d.entries.map { .list(JinjaList([.string($0.0), $0.1])) }))

        case "keys":
            guard case .dict(let d) = target else { return .list(JinjaList([])) }
            return .list(JinjaList(d.entries.map { .string($0.0) }))

        case "values":
            guard case .dict(let d) = target else { return .list(JinjaList([])) }
            return .list(JinjaList(d.entries.map { $0.1 }))

        case "dictsort":
            guard case .dict(let d) = target else { return .list(JinjaList([])) }
            let caseSensitive = (posArgs.first?.isTruthy) ?? (kwArg("case_sensitive", in: kwArgs)?.isTruthy ?? false)
            let by = (posArgs.count > 1 ? posArgs[1].renderedString() : nil) ?? kwArg("by", in: kwArgs)?.renderedString() ?? "key"
            let reverse = (posArgs.count > 2 ? posArgs[2].isTruthy : false) || (kwArg("reverse", in: kwArgs)?.isTruthy ?? false)
            var sorted = d.entries
            sorted.sort { a, b in
                let cmp: Bool
                if by == "value" {
                    let av = a.1.renderedString()
                    let bv = b.1.renderedString()
                    cmp = caseSensitive ? av < bv : av.lowercased() < bv.lowercased()
                } else {
                    cmp = caseSensitive ? a.0 < b.0 : a.0.lowercased() < b.0.lowercased()
                }
                return reverse ? !cmp : cmp
            }
            return .list(JinjaList(sorted.map { .list(JinjaList([.string($0.0), $0.1])) }))

        case "tojson":
            let sortKeys = kwArg("sort_keys", in: kwArgs)?.isTruthy ?? false
            let ensureAscii = kwArg("ensure_ascii", in: kwArgs)?.isTruthy ?? false
            let indentVal = kwArg("indent", in: kwArgs) ?? posArgs.first
            var indentStr: String? = nil
            if let indentVal, !indentVal.isNull && !indentVal.isUndefined {
                if case .int(let n) = indentVal {
                    indentStr = String(repeating: " ", count: max(0, n))
                } else if case .string(let s) = indentVal {
                    indentStr = s
                }
            }
            var itemSep = indentStr != nil ? "," : ", "
            var keySep = ": "
            if let seps = kwArg("separators", in: kwArgs), case .list(let sl) = seps, sl.elements.count == 2 {
                itemSep = sl.elements[0].renderedString()
                keySep = sl.elements[1].renderedString()
            }
            let json = encodeJSON(
                target,
                sortKeys: sortKeys,
                ensureAscii: ensureAscii,
                indent: indentStr,
                itemSep: itemSep,
                keySep: keySep,
                depth: 0
            )
            return .string(json)

        case "map":
            let items = try iterateValues(target)
            if let attr = kwArg("attribute", in: kwArgs)?.renderedString() {
                return .list(JinjaList(items.map { evalAttribute($0, name: attr) }))
            }
            guard let filterName = posArgs.first?.renderedString() else {
                throw LLMJinjaError.runtimeError("map filter requires a filter name or attribute")
            }
            let extraPos = Array(posArgs.dropFirst())
            let mapped = try items.map { item in
                try applyFilter(filterName, target: item, posArgs: extraPos, kwArgs: kwArgs)
            }
            return .list(JinjaList(mapped))

        case "selectattr", "rejectattr":
            let reject = (name == "rejectattr")
            let items = try iterateValues(target)
            guard let attr = posArgs.first?.renderedString() else {
                throw LLMJinjaError.runtimeError("\(name) requires an attribute name")
            }
            let testName = posArgs.count > 1 ? posArgs[1].renderedString() : nil
            let testArgs = posArgs.count > 2 ? Array(posArgs.dropFirst(2)) : []
            var res: [EvalValue] = []
            for item in items {
                let av = evalAttribute(item, name: attr)
                let matched: Bool
                if let testName {
                    matched = try applyTest(testName, target: av, posArgs: testArgs, kwArgs: kwArgs)
                } else {
                    matched = av.isTruthy
                }
                if reject ? !matched : matched {
                    res.append(item)
                }
            }
            return .list(JinjaList(res))

        case "select", "reject":
            let reject = (name == "reject")
            let items = try iterateValues(target)
            let testName = posArgs.first?.renderedString()
            let testArgs = posArgs.count > 1 ? Array(posArgs.dropFirst()) : []
            var res: [EvalValue] = []
            for item in items {
                let matched: Bool
                if let testName {
                    matched = try applyTest(testName, target: item, posArgs: testArgs, kwArgs: kwArgs)
                } else {
                    matched = item.isTruthy
                }
                if reject ? !matched : matched {
                    res.append(item)
                }
            }
            return .list(JinjaList(res))

        case "first":
            let items = try iterateValues(target)
            return items.first ?? .undefined

        case "last":
            let items = try iterateValues(target)
            return items.last ?? .undefined

        case "reverse":
            if case .string(let s) = target {
                return .string(String(s.reversed()))
            }
            let items = try iterateValues(target)
            return .list(JinjaList(items.reversed()))

        case "sort":
            let items = try iterateValues(target)
            let reverse = kwArg("reverse", in: kwArgs)?.isTruthy ?? false
            let caseSensitive = kwArg("case_sensitive", in: kwArgs)?.isTruthy ?? false
            let attr = kwArg("attribute", in: kwArgs)?.renderedString()
            func extractKey(_ v: EvalValue) -> EvalValue {
                guard let attr else { return v }
                var cur = v
                for part in attr.split(separator: ".") {
                    cur = evalAttribute(cur, name: String(part))
                }
                return cur
            }
            let indexed = items.enumerated().map { ($0.offset, $0.element, extractKey($0.element)) }
            let sorted = indexed.sorted { a, b in
                let ka = a.2
                let kb = b.2
                let order: Int
                if case .string(let sa) = ka, case .string(let sb) = kb, !caseSensitive {
                    let la = sa.lowercased()
                    let lb = sb.lowercased()
                    order = la < lb ? -1 : (la > lb ? 1 : 0)
                } else if let c = try? compareValues(ka, kb) {
                    order = c
                } else {
                    order = 0
                }
                if order == 0 { return a.0 < b.0 } // Python Timsort stability
                return reverse ? order > 0 : order < 0
            }
            return .list(JinjaList(sorted.map { $0.1 }))

        case "abs":
            switch target {
            case .int(let i): return .int(abs(i))
            case .double(let d): return .double(abs(d))
            default: return target
            }

        case "round":
            guard let d = target.asDouble else { return target }
            let precision = (posArgs.first.flatMap { if case .int(let i) = $0 { return i }; return nil }) ?? 0
            let scale = LLMPlatform.pow(10.0, Double(precision))
            return .double((d * scale).rounded() / scale)

        case "min":
            let items = try iterateValues(target)
            guard var best = items.first else { return .undefined }
            for x in items.dropFirst() {
                if try compareValues(x, best) < 0 { best = x }
            }
            return best

        case "max":
            let items = try iterateValues(target)
            guard var best = items.first else { return .undefined }
            for x in items.dropFirst() {
                if try compareValues(x, best) > 0 { best = x }
            }
            return best

        case "unique":
            let items = try iterateValues(target)
            var out: [EvalValue] = []
            for x in items {
                if !out.contains(where: { valuesEqual($0, x) }) {
                    out.append(x)
                }
            }
            return .list(JinjaList(out))

        case "startswith":
            guard let p = posArgs.first?.renderedString() else { return .bool(false) }
            return .bool(target.renderedString().hasPrefix(p))

        case "endswith":
            guard let s = posArgs.first?.renderedString() else { return .bool(false) }
            return .bool(target.renderedString().hasSuffix(s))

        default:
            throw LLMJinjaError.runtimeError("Unknown Jinja filter '\(name)'")
        }
    }

    // MARK: - Calls, Methods & Builtins

    private func invokeValue(
        _ callee: EvalValue,
        posArgs: [EvalValue],
        kwArgs: [(String, EvalValue)],
        caller: CallerValue?
    ) throws -> EvalValue {
        switch callee {
        case .macro(let m):
            guard callDepth < maxCallDepth else {
                throw LLMJinjaError.runtimeError("Maximum macro recursion depth exceeded")
            }
            callDepth += 1
            defer { callDepth -= 1 }

            let mScope = makeScope(parent: m.closure ?? rootScope)
            var kwMap: [String: EvalValue] = [:]
            for (k, v) in kwArgs { kwMap[k] = v }

            for (idx, param) in m.params.enumerated() {
                if idx < posArgs.count {
                    mScope.setLocal(param.name, posArgs[idx])
                } else if let v = kwMap[param.name] {
                    mScope.setLocal(param.name, v)
                } else if let defExpr = param.defaultExpr {
                    mScope.setLocal(param.name, try eval(defExpr, scope: m.closure ?? rootScope))
                } else {
                    mScope.setLocal(param.name, .undefined)
                }
            }
            if let caller {
                mScope.setLocal("caller", .caller(caller))
            }
            var captured = ""
            try exec(nodes: m.body, scope: mScope, out: &captured)
            return .string(captured)

        case .caller(let c):
            guard callDepth < maxCallDepth else {
                throw LLMJinjaError.runtimeError("Maximum caller recursion depth exceeded")
            }
            callDepth += 1
            defer { callDepth -= 1 }
            let cScope = makeScope(parent: c.closure ?? rootScope)
            for (idx, pname) in c.params.enumerated() {
                cScope.setLocal(pname, idx < posArgs.count ? posArgs[idx] : .undefined)
            }
            var captured = ""
            try exec(nodes: c.body, scope: cScope, out: &captured)
            return .string(captured)

        case .boundMethod(let receiver, let methodName):
            return try invokeMethod(receiver, name: methodName, posArgs: posArgs, kwArgs: kwArgs)

        case .builtinFunc(let name):
            return try invokeBuiltin(name, posArgs: posArgs, kwArgs: kwArgs)

        default:
            throw LLMJinjaError.runtimeError("Value is not callable: \(callee.renderedString())")
        }
    }

    private func invokeMethod(_ receiver: EvalValue, name: String, posArgs: [EvalValue], kwArgs: [(String, EvalValue)]) throws -> EvalValue {
        switch receiver {
        case .dict(let d):
            switch name {
            case "get":
                guard let key = posArgs.first?.renderedString() else { return .null }
                if let val = d.get(key) { return val }
                return posArgs.count > 1 ? posArgs[1] : .null
            case "items":
                return .list(JinjaList(d.entries.map { .list(JinjaList([.string($0.0), $0.1])) }))
            case "keys":
                return .list(JinjaList(d.entries.map { .string($0.0) }))
            case "values":
                return .list(JinjaList(d.entries.map { $0.1 }))
            case "copy":
                return .dict(JinjaDict(d.entries))
            case "pop":
                guard let key = posArgs.first?.renderedString() else { return .null }
                if let idx = d.entries.firstIndex(where: { $0.0 == key }) {
                    return d.entries.remove(at: idx).1
                }
                return posArgs.count > 1 ? posArgs[1] : .null
            case "update":
                if let other = posArgs.first, case .dict(let od) = other {
                    for (k, v) in od.entries { d.set(k, v) }
                }
                for (k, v) in kwArgs { d.set(k, v) }
                return .null
            default:
                throw LLMJinjaError.runtimeError("Unknown dict method '\(name)'")
            }

        case .list(let l):
            switch name {
            case "append":
                if let val = posArgs.first { l.elements.append(val) }
                return .null
            case "extend":
                if let val = posArgs.first {
                    l.elements.append(contentsOf: try iterateValues(val))
                }
                return .null
            case "pop":
                guard !l.elements.isEmpty else {
                    throw LLMJinjaError.runtimeError("pop from empty list")
                }
                if let idxVal = posArgs.first, case .int(var idx) = idxVal {
                    if idx < 0 { idx += l.elements.count }
                    guard idx >= 0 && idx < l.elements.count else {
                        throw LLMJinjaError.runtimeError("pop index out of range")
                    }
                    return l.elements.remove(at: idx)
                }
                return l.elements.removeLast()
            case "copy":
                return .list(JinjaList(l.elements))
            case "reverse":
                l.elements.reverse()
                return .null
            case "clear":
                l.elements.removeAll()
                return .null
            case "insert":
                if posArgs.count >= 2, case .int(var idx) = posArgs[0] {
                    if idx < 0 { idx = max(0, l.elements.count + idx) }
                    idx = min(idx, l.elements.count)
                    l.elements.insert(posArgs[1], at: idx)
                }
                return .null
            case "count":
                guard let target = posArgs.first else { return .int(0) }
                return .int(l.elements.filter { valuesEqual($0, target) }.count)
            default:
                throw LLMJinjaError.runtimeError("Unknown list method '\(name)'")
            }

        case .string(let s):
            switch name {
            case "strip":
                if let charsVal = posArgs.first, case .string(let chars) = charsVal {
                    return .string(trimCharacters(s, chars: Set(chars), left: true, right: true))
                }
                return .string(s.trimmingCharacters(in: .whitespacesAndNewlines))
            case "lstrip":
                if let charsVal = posArgs.first, case .string(let chars) = charsVal {
                    return .string(trimCharacters(s, chars: Set(chars), left: true, right: false))
                }
                return .string(trimWhitespace(s, left: true, right: false))
            case "rstrip":
                if let charsVal = posArgs.first, case .string(let chars) = charsVal {
                    return .string(trimCharacters(s, chars: Set(chars), left: false, right: true))
                }
                return .string(trimWhitespace(s, left: false, right: true))
            case "lower":
                return .string(s.lowercased())
            case "upper":
                return .string(s.uppercased())
            case "title":
                return .string(titleCase(s))
            case "capitalize":
                guard let first = s.first else { return .string("") }
                return .string(String(first).uppercased() + s.dropFirst().lowercased())
            case "startswith":
                guard let arg = posArgs.first else { return .bool(false) }
                if case .list(let prefixes) = arg {
                    return .bool(prefixes.elements.contains(where: { s.hasPrefix($0.renderedString()) }))
                }
                return .bool(s.hasPrefix(arg.renderedString()))
            case "endswith":
                guard let arg = posArgs.first else { return .bool(false) }
                if case .list(let suffixes) = arg {
                    return .bool(suffixes.elements.contains(where: { s.hasSuffix($0.renderedString()) }))
                }
                return .bool(s.hasSuffix(arg.renderedString()))
            case "split":
                let sep = posArgs.first
                let maxSplit = (posArgs.count > 1 ? posArgs[1] : nil).flatMap {
                    if case .int(let i) = $0 { return i }
                    return nil
                }
                return splitString(s, sep: sep, maxSplit: maxSplit)
            case "rsplit":
                let sep = posArgs.first
                let maxSplit = (posArgs.count > 1 ? posArgs[1] : nil).flatMap {
                    if case .int(let i) = $0 { return i }
                    return nil
                }
                return rsplitString(s, sep: sep, maxSplit: maxSplit)
            case "splitlines":
                if s.isEmpty { return .list(JinjaList([])) }
                let parts = s.split(omittingEmptySubsequences: false, whereSeparator: { $0 == "\n" || $0 == "\r\n" })
                var result = parts.map { EvalValue.string(String($0)) }
                if s.hasSuffix("\n") || s.hasSuffix("\r\n") { result.removeLast() }
                return .list(JinjaList(result))
            case "replace":
                guard posArgs.count >= 2 else { return .string(s) }
                let old = posArgs[0].renderedString()
                let new = posArgs[1].renderedString()
                if posArgs.count >= 3, case .int(let limit) = posArgs[2] {
                    return .string(replaceLimited(s, old: old, new: new, limit: limit))
                }
                return .string(s.replacingOccurrences(of: old, with: new))
            case "join":
                guard let iterVal = posArgs.first else { return .string("") }
                let items = try iterateValues(iterVal)
                return .string(items.map { $0.renderedString() }.joined(separator: s))
            case "find":
                guard let needle = posArgs.first?.renderedString() else { return .int(-1) }
                if let range = s.range(of: needle) {
                    return .int(s.distance(from: s.startIndex, to: range.lowerBound))
                }
                return .int(-1)
            case "count":
                guard let needle = posArgs.first?.renderedString(), !needle.isEmpty else { return .int(0) }
                var count = 0
                var start = s.startIndex
                while let r = s.range(of: needle, range: start..<s.endIndex) {
                    count += 1
                    start = r.upperBound
                }
                return .int(count)
            case "isdigit":
                return .bool(!s.isEmpty && s.allSatisfy(\.isNumber))
            case "isalpha":
                return .bool(!s.isEmpty && s.allSatisfy(\.isLetter))
            case "isalnum":
                return .bool(!s.isEmpty && s.allSatisfy { $0.isLetter || $0.isNumber })
            case "isspace":
                return .bool(!s.isEmpty && s.allSatisfy(\.isWhitespace))
            case "islower":
                return .bool(s == s.lowercased() && s != s.uppercased())
            case "isupper":
                return .bool(s == s.uppercased() && s != s.lowercased())
            default:
                throw LLMJinjaError.runtimeError("Unknown string method '\(name)'")
            }

        default:
            throw LLMJinjaError.runtimeError("Method '\(name)' not supported on value")
        }
    }

    private func invokeBuiltin(_ name: String, posArgs: [EvalValue], kwArgs: [(String, EvalValue)]) throws -> EvalValue {
        switch name {
        case "namespace":
            var fields: [(String, EvalValue)] = []
            if let first = posArgs.first, case .dict(let d) = first {
                fields.append(contentsOf: d.entries)
            }
            for (k, v) in kwArgs {
                if let idx = fields.firstIndex(where: { $0.0 == k }) {
                    fields[idx].1 = v
                } else {
                    fields.append((k, v))
                }
            }
            return .namespace(JinjaNamespace(fields))

        case "range":
            let start: Int
            let stop: Int
            let step: Int
            switch posArgs.count {
            case 1:
                guard case .int(let e) = posArgs[0] else {
                    throw LLMJinjaError.runtimeError("range() argument must be an integer")
                }
                start = 0; stop = e; step = 1
            case 2:
                guard case .int(let s) = posArgs[0], case .int(let e) = posArgs[1] else {
                    throw LLMJinjaError.runtimeError("range() arguments must be integers")
                }
                start = s; stop = e; step = 1
            case 3:
                guard case .int(let s) = posArgs[0], case .int(let e) = posArgs[1], case .int(let st) = posArgs[2], st != 0 else {
                    throw LLMJinjaError.runtimeError("range() arguments must be integers with non-zero step")
                }
                start = s; stop = e; step = st
            default:
                throw LLMJinjaError.runtimeError("range() expects 1 to 3 arguments")
            }
            var out: [EvalValue] = []
            var cur = start
            if step > 0 {
                while cur < stop {
                    out.append(.int(cur))
                    cur += step
                    if out.count > 1_000_000 { throw LLMJinjaError.runtimeError("range() exceeds maximum size") }
                }
            } else {
                while cur > stop {
                    out.append(.int(cur))
                    cur += step
                    if out.count > 1_000_000 { throw LLMJinjaError.runtimeError("range() exceeds maximum size") }
                }
            }
            return .list(JinjaList(out))

        case "len":
            guard let first = posArgs.first else { return .int(0) }
            return try applyFilter("length", target: first, posArgs: [], kwArgs: [])

        case "dict":
            var entries: [(String, EvalValue)] = []
            if let first = posArgs.first, case .dict(let d) = first {
                entries.append(contentsOf: d.entries)
            }
            for (k, v) in kwArgs {
                if let idx = entries.firstIndex(where: { $0.0 == k }) {
                    entries[idx].1 = v
                } else {
                    entries.append((k, v))
                }
            }
            return .dict(JinjaDict(entries))

        case "list":
            guard let first = posArgs.first else { return .list(JinjaList([])) }
            return .list(JinjaList(try iterateValues(first)))

        case "int":
            guard let first = posArgs.first else { return .int(0) }
            return try applyFilter("int", target: first, posArgs: Array(posArgs.dropFirst()), kwArgs: kwArgs)

        case "float":
            guard let first = posArgs.first else { return .double(0.0) }
            return try applyFilter("float", target: first, posArgs: Array(posArgs.dropFirst()), kwArgs: kwArgs)

        case "str":
            guard let first = posArgs.first else { return .string("") }
            return .string(first.renderedString())

        case "bool":
            guard let first = posArgs.first else { return .bool(false) }
            return .bool(first.isTruthy)

        case "abs":
            guard let first = posArgs.first else { return .int(0) }
            return try applyFilter("abs", target: first, posArgs: [], kwArgs: [])

        case "min":
            let items: [EvalValue] = posArgs.count == 1 ? (try iterateValues(posArgs[0])) : posArgs
            return try applyFilter("min", target: .list(JinjaList(items)), posArgs: [], kwArgs: [])

        case "max":
            let items: [EvalValue] = posArgs.count == 1 ? (try iterateValues(posArgs[0])) : posArgs
            return try applyFilter("max", target: .list(JinjaList(items)), posArgs: [], kwArgs: [])

        case "enumerate":
            guard let first = posArgs.first else { return .list(JinjaList([])) }
            let start = (posArgs.count > 1 ? posArgs[1] : nil).flatMap {
                if case .int(let i) = $0 { return i }
                return nil
            } ?? 0
            let items = try iterateValues(first)
            return .list(JinjaList(items.enumerated().map { .list(JinjaList([.int(start + $0.offset), $0.element])) }))

        case "zip":
            let lists = try posArgs.map { try iterateValues($0) }
            let minLen = lists.map(\.count).min() ?? 0
            var res: [EvalValue] = []
            for i in 0..<minLen {
                res.append(.list(JinjaList(lists.map { $0[i] })))
            }
            return .list(JinjaList(res))

        case "strftime_now":
            let fmt = posArgs.first?.renderedString() ?? "%Y-%m-%d"
            return .string(formatStrftime(fmt, date: now, timeZone: timeZone))

        case "raise_exception":
            let msg = posArgs.first?.renderedString() ?? "Template exception"
            throw LLMJinjaError.templateException(msg)

        default:
            throw LLMJinjaError.runtimeError("Unknown builtin '\(name)'")
        }
    }

    // MARK: - String, JSON & Date Helpers

    private func trimCharacters(_ s: String, chars: Set<Character>, left: Bool, right: Bool) -> String {
        var start = s.startIndex
        var end = s.endIndex
        if left {
            while start < end && chars.contains(s[start]) {
                start = s.index(after: start)
            }
        }
        if right {
            while end > start {
                let prev = s.index(before: end)
                if chars.contains(s[prev]) { end = prev } else { break }
            }
        }
        return String(s[start..<end])
    }

    private func trimWhitespace(_ s: String, left: Bool, right: Bool) -> String {
        var start = s.startIndex
        var end = s.endIndex
        if left {
            while start < end && s[start].isWhitespace {
                start = s.index(after: start)
            }
        }
        if right {
            while end > start {
                let prev = s.index(before: end)
                if s[prev].isWhitespace { end = prev } else { break }
            }
        }
        return String(s[start..<end])
    }

    private func titleCase(_ s: String) -> String {
        var out = ""
        var prevCased = false
        for ch in s {
            if ch.isLetter {
                if prevCased {
                    out += String(ch).lowercased()
                } else {
                    out += String(ch).uppercased()
                }
                prevCased = true
            } else {
                out.append(ch)
                prevCased = false
            }
        }
        return out
    }

    private func replaceLimited(_ s: String, old: String, new: String, limit: Int) -> String {
        if limit == 0 || old.isEmpty { return s }
        if limit < 0 { return s.replacingOccurrences(of: old, with: new) }
        var out = ""
        var start = s.startIndex
        var count = 0
        while count < limit, let range = s.range(of: old, range: start..<s.endIndex) {
            out += s[start..<range.lowerBound]
            out += new
            start = range.upperBound
            count += 1
        }
        out += s[start..<s.endIndex]
        return out
    }

    private func splitString(_ s: String, sep: EvalValue?, maxSplit: Int? = nil) -> EvalValue {
        let limit = maxSplit ?? -1
        if sep == nil || sep!.isNull || sep!.isUndefined {
            var parts: [String] = []
            var cur = ""
            var i = s.startIndex
            while i < s.endIndex {
                if s[i].isWhitespace {
                    if !cur.isEmpty {
                        parts.append(cur)
                        cur = ""
                    }
                    i = s.index(after: i)
                } else {
                    if limit >= 0 && parts.count >= limit {
                        parts.append(String(s[i...]))
                        cur = ""
                        break
                    }
                    cur.append(s[i])
                    i = s.index(after: i)
                }
            }
            if !cur.isEmpty { parts.append(cur) }
            return .list(JinjaList(parts.map { .string($0) }))
        }
        let sepStr = sep!.renderedString()
        guard !sepStr.isEmpty else { return .list(JinjaList([.string(s)])) }
        var parts: [String] = []
        var start = s.startIndex
        while (limit < 0 || parts.count < limit), let range = s.range(of: sepStr, range: start..<s.endIndex) {
            parts.append(String(s[start..<range.lowerBound]))
            start = range.upperBound
        }
        parts.append(String(s[start..<s.endIndex]))
        return .list(JinjaList(parts.map { .string($0) }))
    }

    private func rsplitString(_ s: String, sep: EvalValue?, maxSplit: Int? = nil) -> EvalValue {
        let limit = maxSplit ?? -1
        if limit < 0 { return splitString(s, sep: sep, maxSplit: nil) }
        if sep == nil || sep!.isNull || sep!.isUndefined {
            let all = splitString(s, sep: nil)
            if case .list(let l) = all, l.elements.count > limit {
                return splitString(s, sep: nil, maxSplit: maxSplit)
            }
            return all
        }
        let sepStr = sep!.renderedString()
        guard !sepStr.isEmpty else { return .list(JinjaList([.string(s)])) }
        var parts: [String] = []
        var end = s.endIndex
        while parts.count < limit, let range = s.range(of: sepStr, options: .backwards, range: s.startIndex..<end) {
            parts.append(String(s[range.upperBound..<end]))
            end = range.lowerBound
        }
        parts.append(String(s[s.startIndex..<end]))
        parts.reverse()
        return .list(JinjaList(parts.map { .string($0) }))
    }

    private func encodeJSON(
        _ value: EvalValue,
        sortKeys: Bool,
        ensureAscii: Bool,
        indent: String?,
        itemSep: String,
        keySep: String,
        depth: Int
    ) -> String {
        switch value {
        case .null, .undefined:
            return "null"
        case .bool(let b):
            return b ? "true" : "false"
        case .int(let i):
            return String(i)
        case .double(let d):
            return formatPythonFloat(d)
        case .string(let s):
            return encodeJSONString(s, ensureAscii: ensureAscii)
        case .list(let l):
            if l.elements.isEmpty { return "[]" }
            let nextIndent = indent.map { "\n" + String(repeating: $0, count: depth + 1) }
            let closeIndent = indent.map { "\n" + String(repeating: $0, count: depth) }
            let rendered = l.elements.map {
                encodeJSON($0, sortKeys: sortKeys, ensureAscii: ensureAscii, indent: indent, itemSep: itemSep, keySep: keySep, depth: depth + 1)
            }
            if let nextIndent, let closeIndent {
                return "[" + nextIndent + rendered.joined(separator: itemSep + nextIndent) + closeIndent + "]"
            }
            return "[" + rendered.joined(separator: itemSep) + "]"
        case .dict(let d):
            if d.entries.isEmpty { return "{}" }
            let entries = sortKeys ? d.entries.sorted(by: { $0.0 < $1.0 }) : d.entries
            let nextIndent = indent.map { "\n" + String(repeating: $0, count: depth + 1) }
            let closeIndent = indent.map { "\n" + String(repeating: $0, count: depth) }
            let rendered = entries.map { (k, v) in
                encodeJSONString(k, ensureAscii: ensureAscii) + keySep + encodeJSON(
                    v, sortKeys: sortKeys, ensureAscii: ensureAscii, indent: indent, itemSep: itemSep, keySep: keySep, depth: depth + 1
                )
            }
            if let nextIndent, let closeIndent {
                return "{" + nextIndent + rendered.joined(separator: itemSep + nextIndent) + closeIndent + "}"
            }
            return "{" + rendered.joined(separator: itemSep) + "}"
        case .namespace(let ns):
            return encodeJSON(.dict(JinjaDict(ns.fields)), sortKeys: sortKeys, ensureAscii: ensureAscii, indent: indent, itemSep: itemSep, keySep: keySep, depth: depth)
        default:
            return encodeJSONString(value.renderedString(), ensureAscii: ensureAscii)
        }
    }

    private func encodeJSONString(_ s: String, ensureAscii: Bool) -> String {
        var out = "\""
        for scalar in s.unicodeScalars {
            switch scalar.value {
            case 0x22: out += "\\\""
            case 0x5C: out += "\\\\"
            case 0x08: out += "\\b"
            case 0x0C: out += "\\f"
            case 0x0A: out += "\\n"
            case 0x0D: out += "\\r"
            case 0x09: out += "\\t"
            case 0x00..<0x20:
                out += String(format: "\\u%04x", scalar.value)
            default:
                if ensureAscii && scalar.value > 0x7F {
                    if scalar.value <= 0xFFFF {
                        out += String(format: "\\u%04x", scalar.value)
                    } else {
                        let cp = scalar.value - 0x10000
                        let hi = 0xD800 + (cp >> 10)
                        let lo = 0xDC00 + (cp & 0x3FF)
                        out += String(format: "\\u%04x\\u%04x", hi, lo)
                    }
                } else {
                    out.unicodeScalars.append(scalar)
                }
            }
        }
        out += "\""
        return out
    }

    private static func safeDoubleToInt(_ d: Double) -> Int? {
        guard d.isFinite else { return nil }
        let truncated = d.rounded(.towardZero)
        guard truncated >= Double(Int.min) && truncated < Double(Int.max) else { return nil }
        return Int(truncated)
    }

    private func formatStrftime(_ fmt: String, date: Date, timeZone: TimeZone) -> String {
        var cal = Calendar(identifier: .gregorian)
        cal.timeZone = timeZone
        let comps = cal.dateComponents([.year, .month, .day, .hour, .minute, .second, .weekday], from: date)
        let year = comps.year ?? 1970
        let month = comps.month ?? 1
        let day = comps.day ?? 1
        let hour = comps.hour ?? 0
        let minute = comps.minute ?? 0
        let second = comps.second ?? 0
        let weekday = comps.weekday ?? 1 // 1 = Sunday
        let dayOfYear = cal.ordinality(of: .day, in: .year, for: date) ?? 1

        let months = ["January", "February", "March", "April", "May", "June",
                      "July", "August", "September", "October", "November", "December"]
        let shortMonths = ["Jan", "Feb", "Mar", "Apr", "May", "Jun",
                           "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
        let weekdays = ["Sunday", "Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday"]
        let shortWeekdays = ["Sun", "Mon", "Tue", "Wed", "Thu", "Fri", "Sat"]

        let chars = Array(fmt)
        var out = ""
        var i = 0
        while i < chars.count {
            if chars[i] == "%", i + 1 < chars.count {
                let spec = chars[i + 1]
                i += 2
                switch spec {
                case "Y": out += String(format: "%04d", year)
                case "y": out += String(format: "%02d", year % 100)
                case "m": out += String(format: "%02d", month)
                case "d": out += String(format: "%02d", day)
                case "H": out += String(format: "%02d", hour)
                case "M": out += String(format: "%02d", minute)
                case "S": out += String(format: "%02d", second)
                case "B": out += months[max(0, min(11, month - 1))]
                case "b": out += shortMonths[max(0, min(11, month - 1))]
                case "A": out += weekdays[max(0, min(6, weekday - 1))]
                case "a": out += shortWeekdays[max(0, min(6, weekday - 1))]
                case "j": out += String(format: "%03d", dayOfYear)
                case "%": out += "%"
                default:
                    out.append("%")
                    out.append(spec)
                }
            } else {
                out.append(chars[i])
                i += 1
            }
        }
        return out
    }
}
