#if canImport(AntKernels)
#if os(Android)
// Not Foundation on Android: it links ICU into the library. The tokenizer and chat templates use the host's regex
// and JSON there instead.
import FoundationEssentials
import Regex
import TextNormalization
#else
import Foundation
#endif

public struct LLMTokenizer: Sendable {
    /// A tokenizer.json regex: Foundation's (ICU) where the platform has it, the host's java.util.regex on Android.
    private struct CompiledRegex: @unchecked Sendable {
        #if os(Android)
        let regex: Pattern

        init(pattern: String) throws {
            regex = try Pattern(pattern)
        }

        /// `text` split at every match, the matches kept as pieces of their own; empty matches add nothing.
        func split(_ text: String) -> [String] {
            let matches = regex.matches(in: text)
            if matches.isEmpty { return [text] }
            var out: [String] = []
            var cursor = text.startIndex
            for m in matches {
                let r = m.range
                if r.lowerBound > cursor { out.append(String(text[cursor..<r.lowerBound])) }
                if !r.isEmpty { out.append(String(text[r])) }
                cursor = r.upperBound
            }
            if cursor < text.endIndex { out.append(String(text[cursor...])) }
            return out
        }

        /// `text` with every match replaced by `replacement`, taken literally.
        func replace(in text: String, with replacement: String) -> String {
            var out = ""
            var cursor = text.startIndex
            for m in regex.matches(in: text) {
                out += text[cursor..<m.range.lowerBound]
                out += replacement
                cursor = m.range.upperBound
            }
            out += text[cursor...]
            return out
        }
        #else
        let regex: NSRegularExpression

        init(pattern: String) throws {
            regex = try NSRegularExpression(pattern: pattern, options: [])
        }

        func split(_ piece: String) -> [String] {
            let ns = piece as NSString
            let matches = regex.matches(in: piece, options: [], range: NSRange(location: 0, length: ns.length))
            if matches.isEmpty { return [piece] }
            var next: [String] = []
            var cursor = 0
            for m in matches {
                let r = m.range
                if r.location > cursor {
                    next.append(ns.substring(with: NSRange(location: cursor, length: r.location - cursor)))
                }
                if r.length > 0 {
                    next.append(ns.substring(with: r))
                }
                cursor = r.location + r.length
            }
            if cursor < ns.length {
                next.append(ns.substring(from: cursor))
            }
            return next
        }

        func replace(in text: String, with replacement: String) -> String {
            let ns = text as NSString
            let escaped = NSRegularExpression.escapedTemplate(for: replacement)
            return regex.stringByReplacingMatches(
                in: text,
                options: [],
                range: NSRange(location: 0, length: ns.length),
                withTemplate: escaped
            )
        }
        #endif
    }

    private enum PreTokenStep: Sendable {
        case splitRegex(CompiledRegex)
        case splitLiteral(String)
        case digits(individual: Bool)
        case byteLevel(addPrefixSpace: Bool, useRegex: Bool)
    }

    private enum NormalizerStep: Sendable {
        case nfc
        case nfkc
        case nfd
        case nfkd
        case lowercase
        case prepend(String)
        case replaceLiteral(String, String)
        case replaceRegex(CompiledRegex, String)
        case strip(left: Bool, right: Bool)
    }

    private struct AddedToken: Sendable {
        let scalars: [Unicode.Scalar]
        let id: Int
        let singleWord: Bool
        let lstrip: Bool
        let rstrip: Bool
    }

    private enum Mode: Sendable {
        case byteLevel(steps: [PreTokenStep])
        case metaspace(addPrefixSpace: Bool)
    }

    private let mode: Mode
    private let normalizerSteps: [NormalizerStep]
    private let ignoreMerges: Bool
    private let idToToken: [String]
    private let tokenToID: [String: Int]
    private let ranks: [UInt64: (rank: Int32, id: Int32)]
    private let byteID: [Int32]
    private let addedByFirst: [Unicode.Scalar: [AddedToken]]
    private let specialIDs: Set<Int>

    public var vocabSize: Int { idToToken.count }

    public init(contentsOfFile path: String) throws {
        let data = try Data(contentsOf: URL(fileURLWithPath: path))
        try self.init(data: data)
    }

    public init(data: Data) throws {
        guard let root = try LLMJSON.object(from: data) as? [String: Any],
              let model = root["model"] as? [String: Any],
              let vocab = model["vocab"] as? [String: Any] else {
            throw LLMError.loadFailed("invalid tokenizer.json: missing model.vocab")
        }

        var maxID = -1
        for (_, v) in vocab {
            if let id = LLMJSON.int(v), id > maxID { maxID = id }
        }
        let addedRaw = root["added_tokens"] as? [[String: Any]] ?? []
        for entry in addedRaw {
            if let id = LLMJSON.int(entry["id"]), id > maxID { maxID = id }
        }
        guard maxID >= 0 else {
            throw LLMError.loadFailed("invalid tokenizer.json: empty vocab")
        }

        var idToToken = [String](repeating: "", count: maxID + 1)
        var tokenToID: [String: Int] = [:]
        tokenToID.reserveCapacity(vocab.count + addedRaw.count)
        for (tok, v) in vocab {
            guard let id = LLMJSON.int(v), id >= 0 else { continue }
            idToToken[id] = tok
            tokenToID[tok] = id
        }

        var addedByFirst: [Unicode.Scalar: [AddedToken]] = [:]
        var specialIDs = Set<Int>()
        for entry in addedRaw {
            guard let content = entry["content"] as? String,
                  let id = LLMJSON.int(entry["id"]),
                  id >= 0 && id < idToToken.count else { continue }
            idToToken[id] = content
            tokenToID[content] = id
            if (entry["special"] as? Bool) == true { specialIDs.insert(id) }
            let singleWord = (entry["single_word"] as? Bool) ?? false
            let lstrip = (entry["lstrip"] as? Bool) ?? false
            let rstrip = (entry["rstrip"] as? Bool) ?? false
            let scalars = Array(content.unicodeScalars)
            if let first = scalars.first {
                addedByFirst[first, default: []].append(
                    AddedToken(scalars: scalars, id: id, singleWord: singleWord, lstrip: lstrip, rstrip: rstrip)
                )
            }
        }
        for key in addedByFirst.keys {
            addedByFirst[key]!.sort { $0.scalars.count > $1.scalars.count }
        }

        let detectedMode = try Self.detectMode(root: root, tokenToID: tokenToID)
        let isMetaspace: Bool
        if case .metaspace = detectedMode { isMetaspace = true } else { isMetaspace = false }
        let normalizerSteps = try Self.parseNormalizer(root["normalizer"], isMetaspace: isMetaspace)

        var ranks: [UInt64: (rank: Int32, id: Int32)] = [:]
        if let merges = model["merges"] as? [Any] {
            ranks.reserveCapacity(merges.count)
            for (idx, item) in merges.enumerated() {
                let left: String
                let right: String
                if let pair = item as? [String], pair.count == 2 {
                    left = pair[0]; right = pair[1]
                } else if let line = item as? String, let sp = line.firstIndex(of: " ") {
                    left = String(line[..<sp])
                    right = String(line[line.index(after: sp)...])
                } else {
                    continue
                }
                guard let lid = tokenToID[left], let rid = tokenToID[right],
                      let mid = tokenToID[left + right] else { continue }
                let key = (UInt64(UInt32(lid)) << 32) | UInt64(UInt32(rid))
                if ranks[key] == nil {
                    ranks[key] = (Int32(idx), Int32(mid))
                }
            }
        }

        var byteID = [Int32](repeating: -1, count: 256)
        switch detectedMode {
        case .byteLevel:
            for b in 0..<256 {
                let s = String(Self.gpt2ByteToScalar[b])
                if let id = tokenToID[s] { byteID[b] = Int32(id) }
            }
        case .metaspace:
            for b in 0..<256 {
                let hex = String(format: "<0x%02X>", b)
                if let id = tokenToID[hex] { byteID[b] = Int32(id) }
            }
        }

        self.mode = detectedMode
        self.normalizerSteps = normalizerSteps
        self.ignoreMerges = (model["ignore_merges"] as? Bool) ?? false
        self.idToToken = idToToken
        self.tokenToID = tokenToID
        self.ranks = ranks
        self.byteID = byteID
        self.addedByFirst = addedByFirst
        self.specialIDs = specialIDs
    }

    public func tokenID(for token: String) -> Int? {
        tokenToID[token]
    }

    private static func isWordScalar(_ sc: Unicode.Scalar) -> Bool {
        sc == "_" || sc.properties.isAlphabetic || sc.properties.numericType != nil
    }

    public func encode(_ text: String) -> [Int] {
        let scalars = Array(text.unicodeScalars)
        var out: [Int] = []
        var i = 0
        var plainStart = 0
        var isLeadingSegment = true

        while i < scalars.count {
            if let hit = addedByFirst[scalars[i]]?.first(where: { entry in
                let end = i + entry.scalars.count
                guard end <= scalars.count else { return false }
                guard zip(entry.scalars, scalars[i..<end]).allSatisfy(==) else { return false }
                if entry.singleWord {
                    if i > 0 && Self.isWordScalar(scalars[i - 1]) { return false }
                    if end < scalars.count && Self.isWordScalar(scalars[end]) { return false }
                }
                return true
            }) {
                var plainEnd = i
                if hit.lstrip {
                    while plainEnd > plainStart && scalars[plainEnd - 1].properties.isWhitespace {
                        plainEnd -= 1
                    }
                }
                if plainEnd > plainStart {
                    encodePlain(scalars[plainStart..<plainEnd], leading: isLeadingSegment, into: &out)
                }
                out.append(hit.id)
                i += hit.scalars.count
                if hit.rstrip {
                    while i < scalars.count && scalars[i].properties.isWhitespace {
                        i += 1
                    }
                }
                plainStart = i
                isLeadingSegment = true
            } else {
                i += 1
            }
        }
        if plainStart < scalars.count {
            encodePlain(scalars[plainStart..<scalars.count], leading: isLeadingSegment, into: &out)
        }
        return out
    }

    public func decode(_ ids: [Int], skipSpecialTokens: Bool = true) -> String {
        var bytes: [UInt8] = []
        bytes.reserveCapacity(ids.count * 4)
        for id in ids {
            appendBytes(for: id, skipSpecialTokens: skipSpecialTokens, into: &bytes)
        }
        return String(decoding: bytes, as: UTF8.self)
    }

    public struct StreamDecoder: Sendable {
        private let tokenizer: LLMTokenizer
        private let skipSpecialTokens: Bool
        private var pending: [UInt8] = []

        public init(tokenizer: LLMTokenizer, skipSpecialTokens: Bool = true) {
            self.tokenizer = tokenizer
            self.skipSpecialTokens = skipSpecialTokens
        }

        public mutating func push(_ id: Int) -> String {
            tokenizer.appendBytes(for: id, skipSpecialTokens: skipSpecialTokens, into: &pending)
            let validEnd = Self.utf8CompletePrefixLength(pending)
            guard validEnd > 0 else { return "" }
            let text = String(decoding: pending[..<validEnd], as: UTF8.self)
            pending.removeFirst(validEnd)
            return text
        }

        public mutating func flush() -> String {
            guard !pending.isEmpty else { return "" }
            let text = String(decoding: pending, as: UTF8.self)
            pending.removeAll(keepingCapacity: false)
            return text
        }

        private static func utf8CompletePrefixLength(_ bytes: [UInt8]) -> Int {
            let n = bytes.count
            if n == 0 { return 0 }
            var i = n - 1
            let floor = max(0, n - 4)
            while i >= floor && (bytes[i] & 0xC0) == 0x80 {
                i -= 1
            }
            if i < floor { return n }
            let lead = bytes[i]
            let expected: Int
            if lead < 0x80 { expected = 1 }
            else if (lead & 0xE0) == 0xC0 { expected = 2 }
            else if (lead & 0xF0) == 0xE0 { expected = 3 }
            else if (lead & 0xF8) == 0xF0 { expected = 4 }
            else { return n }
            return (n - i >= expected) ? n : i
        }
    }

    public func makeStreamDecoder(skipSpecialTokens: Bool = true) -> StreamDecoder {
        StreamDecoder(tokenizer: self, skipSpecialTokens: skipSpecialTokens)
    }

    private func encodePlain(_ rawSlice: ArraySlice<Unicode.Scalar>, leading: Bool, into out: inout [Int]) {
        guard !rawSlice.isEmpty else { return }
        let slice: ArraySlice<Unicode.Scalar>
        if normalizerSteps.isEmpty {
            slice = rawSlice
        } else {
            let normalizedText = Self.applyNormalizerSteps(normalizerSteps, to: String(String.UnicodeScalarView(rawSlice)), leading: leading)
            guard !normalizedText.isEmpty else { return }
            let arr = Array(normalizedText.unicodeScalars)
            slice = arr[...]
        }
        switch mode {
        case .byteLevel(let steps):
            let pieces = Self.applyByteLevelSteps(steps, to: slice, leading: leading)
            for piece in pieces {
                if ignoreMerges {
                    var mapped = String.UnicodeScalarView()
                    mapped.reserveCapacity(piece.utf8.count)
                    for b in piece.utf8 {
                        mapped.append(Self.gpt2ByteToScalar[Int(b)])
                    }
                    if let direct = tokenToID[String(mapped)], !specialIDs.contains(direct) {
                        out.append(direct)
                        continue
                    }
                }
                var ids: [Int32] = []
                ids.reserveCapacity(piece.utf8.count)
                for b in piece.utf8 {
                    let id = byteID[Int(b)]
                    if id >= 0 { ids.append(id) }
                }
                mergeBPE(&ids)
                for id in ids { out.append(Int(id)) }
            }
        case .metaspace(let addPrefixSpace):
            var normalized = ""
            if addPrefixSpace && leading && slice.first != " " {
                normalized.append("\u{2581}")
            }
            for sc in slice {
                if sc == " " { normalized.append("\u{2581}") }
                else { normalized.unicodeScalars.append(sc) }
            }
            if ignoreMerges, let direct = tokenToID[normalized], !specialIDs.contains(direct) {
                out.append(direct)
                return
            }
            var ids: [Int32] = []
            ids.reserveCapacity(normalized.unicodeScalars.count)
            for sc in normalized.unicodeScalars {
                let s = String(sc)
                if let id = tokenToID[s] {
                    ids.append(Int32(id))
                } else {
                    for b in s.utf8 {
                        let bid = byteID[Int(b)]
                        if bid >= 0 { ids.append(bid) }
                    }
                }
            }
            mergeBPE(&ids)
            for id in ids { out.append(Int(id)) }
        }
    }

    // Applies the lowest-ranked merge first, leftmost among equals, until none applies. A Metaspace tokenizer such as
    // Gemma's has no pre-tokenizer split, so one call can see a whole document: the pairs sit in a min-heap keyed by
    // (rank, position) over a linked list, which keeps a long prompt at O(n log n) instead of rescanning it per merge.
    private func mergeBPE(_ ids: inout [Int32]) {
        let n = ids.count
        guard n > 1 else { return }
        func rank(_ left: Int32, _ right: Int32) -> (rank: Int32, id: Int32)? {
            ranks[(UInt64(UInt32(left)) << 32) | UInt64(UInt32(right))]
        }
        // Each heap entry is (rank << 32 | left position): the smallest is the next merge, and a position that has
        // since merged or lost its right neighbor no longer holds that rank's pair, so it is skipped when popped.
        var heap: [UInt64] = []
        heap.reserveCapacity(n)
        func push(_ r: Int32, _ at: Int) {
            heap.append(UInt64(UInt32(r)) << 32 | UInt64(UInt32(at)))
            var c = heap.count - 1
            while c > 0 {
                let p = (c - 1) / 2
                if heap[p] <= heap[c] { break }
                heap.swapAt(p, c)
                c = p
            }
        }
        func pop() -> UInt64 {
            let top = heap[0]
            let last = heap.removeLast()
            if !heap.isEmpty {
                heap[0] = last
                var p = 0
                while true {
                    let l = 2 * p + 1, r = l + 1
                    var m = p
                    if l < heap.count && heap[l] < heap[m] { m = l }
                    if r < heap.count && heap[r] < heap[m] { m = r }
                    if m == p { break }
                    heap.swapAt(p, m)
                    p = m
                }
            }
            return top
        }
        var next = [Int](1...n)
        var prev = [Int](-1..<(n - 1))
        next[n - 1] = -1
        for k in 0..<(n - 1) {
            if let hit = rank(ids[k], ids[k + 1]) { push(hit.rank, k) }
        }
        while !heap.isEmpty {
            let entry = pop()
            let at = Int(UInt32(truncatingIfNeeded: entry))
            let r = next[at]
            guard ids[at] >= 0, r >= 0, let hit = rank(ids[at], ids[r]),
                  hit.rank == Int32(truncatingIfNeeded: entry >> 32) else { continue }
            ids[at] = hit.id
            ids[r] = -1
            let after = next[r]
            next[at] = after
            if after >= 0 { prev[after] = at }
            if prev[at] >= 0, let left = rank(ids[prev[at]], ids[at]) { push(left.rank, prev[at]) }
            if after >= 0, let right = rank(ids[at], ids[after]) { push(right.rank, at) }
        }
        var merged: [Int32] = []
        var k = 0
        while k >= 0 {
            merged.append(ids[k])
            k = next[k]
        }
        ids = merged
    }

    private func appendBytes(for id: Int, skipSpecialTokens: Bool, into bytes: inout [UInt8]) {
        guard id >= 0 && id < idToToken.count else { return }
        if skipSpecialTokens && specialIDs.contains(id) { return }
        let tok = idToToken[id]
        if tok.isEmpty { return }
        if specialIDs.contains(id) {
            bytes.append(contentsOf: tok.utf8)
            return
        }
        switch mode {
        case .byteLevel:
            for sc in tok.unicodeScalars {
                if let b = Self.gpt2ScalarToByte[sc] {
                    bytes.append(b)
                } else {
                    bytes.append(contentsOf: String(sc).utf8)
                }
            }
        case .metaspace:
            if tok.count == 6 && tok.hasPrefix("<0x") && tok.hasSuffix(">") {
                let hex = tok.dropFirst(3).dropLast(1)
                if let b = UInt8(hex, radix: 16) {
                    bytes.append(b)
                    return
                }
            }
            for sc in tok.unicodeScalars {
                if sc == "\u{2581}" {
                    bytes.append(0x20)
                } else {
                    bytes.append(contentsOf: String(sc).utf8)
                }
            }
        }
    }

    private static func hasType(_ obj: Any?, _ wanted: String) -> Bool {
        guard let dict = obj as? [String: Any] else { return false }
        if (dict["type"] as? String) == wanted { return true }
        for key in ["decoders", "pretokenizers", "normalizers"] {
            if let list = dict[key] as? [Any], list.contains(where: { hasType($0, wanted) }) {
                return true
            }
        }
        return false
    }

    private static func hasBoolFlag(_ obj: Any?, key: String, expected: Bool) -> Bool {
        guard let dict = obj as? [String: Any] else { return false }
        if (dict[key] as? Bool) == expected { return true }
        for listKey in ["decoders", "pretokenizers", "normalizers"] {
            if let list = dict[listKey] as? [Any], list.contains(where: { hasBoolFlag($0, key: key, expected: expected) }) {
                return true
            }
        }
        return false
    }

    private static func hasStringFlag(_ obj: Any?, key: String, expected: String) -> Bool {
        guard let dict = obj as? [String: Any] else { return false }
        if (dict[key] as? String) == expected { return true }
        for listKey in ["decoders", "pretokenizers", "normalizers"] {
            if let list = dict[listKey] as? [Any], list.contains(where: { hasStringFlag($0, key: key, expected: expected) }) {
                return true
            }
        }
        return false
    }

    private static func parseNormalizer(_ obj: Any?, isMetaspace: Bool) throws -> [NormalizerStep] {
        guard let obj, !LLMJSON.isNull(obj) else { return [] }
        guard let dict = obj as? [String: Any], let type = dict["type"] as? String else {
            throw LLMError.loadFailed("invalid tokenizer.json: malformed normalizer")
        }
        switch type {
        case "Sequence":
            guard let list = dict["normalizers"] as? [Any] else {
                throw LLMError.loadFailed("invalid tokenizer.json: Sequence normalizer missing normalizers")
            }
            var steps: [NormalizerStep] = []
            for item in list {
                steps.append(contentsOf: try parseNormalizer(item, isMetaspace: isMetaspace))
            }
            return steps
        case "NFC":
            return [.nfc]
        case "NFKC":
            return [.nfkc]
        #if os(Android)
        case "NFD", "NFKD":
            throw LLMError.loadFailed("\(type) normalization isn't available on Android")
        #else
        case "NFD":
            return [.nfd]
        case "NFKD":
            return [.nfkd]
        #endif
        case "Lowercase":
            return [.lowercase]
        case "Prepend":
            let prefix = (dict["prepend"] as? String) ?? ""
            if prefix.isEmpty || (isMetaspace && prefix == "\u{2581}") {
                return []
            }
            return [.prepend(prefix)]
        case "Replace":
            guard let pattern = dict["pattern"] as? [String: Any] else {
                throw LLMError.loadFailed("invalid Replace normalizer: missing pattern")
            }
            let content = (dict["content"] as? String) ?? ""
            if let lit = pattern["String"] as? String {
                if isMetaspace && lit == " " && content == "\u{2581}" {
                    return []
                }
                return lit.isEmpty ? [] : [.replaceLiteral(lit, content)]
            }
            if let regexStr = pattern["Regex"] as? String {
                let rx: CompiledRegex
                do {
                    rx = try CompiledRegex(pattern: regexStr)
                } catch {
                    throw LLMError.loadFailed("unsupported Replace normalizer regex: \(error)")
                }
                return [.replaceRegex(rx, content)]
            }
            throw LLMError.loadFailed("unsupported Replace normalizer pattern")
        case "Strip":
            let left = (dict["strip_left"] as? Bool) ?? true
            let right = (dict["strip_right"] as? Bool) ?? true
            return [.strip(left: left, right: right)]
        default:
            throw LLMError.loadFailed("unsupported normalizer type: \(type)")
        }
    }

    private static func applyNormalizerSteps(_ steps: [NormalizerStep], to text: String, leading: Bool) -> String {
        var current = text
        for step in steps {
            switch step {
            #if os(Android)
            // The host's java.text.Normalizer. Android has no NFD or NFKD here: parseNormalizer refuses them.
            case .nfc:
                current = current.nfc
            case .nfkc:
                current = current.nfkc
            case .nfd, .nfkd:
                break
            #else
            case .nfc:
                current = current.precomposedStringWithCanonicalMapping
            case .nfkc:
                current = current.precomposedStringWithCompatibilityMapping
            case .nfd:
                current = current.decomposedStringWithCanonicalMapping
            case .nfkd:
                current = current.decomposedStringWithCompatibilityMapping
            #endif
            case .lowercase:
                current = current.lowercased()
            case .prepend(let prefix):
                if leading && !current.isEmpty {
                    current = prefix + current
                }
            case .replaceLiteral(let target, let replacement):
                current = current.replacingOccurrences(of: target, with: replacement)
            case .replaceRegex(let compiled, let replacement):
                current = compiled.replace(in: current, with: replacement)
            case .strip(let left, let right):
                var scalars = current.unicodeScalars[...]
                if left {
                    while let first = scalars.first, first.properties.isWhitespace {
                        scalars = scalars.dropFirst()
                    }
                }
                if right {
                    while let last = scalars.last, last.properties.isWhitespace {
                        scalars = scalars.dropLast()
                    }
                }
                current = String(String.UnicodeScalarView(scalars))
            }
        }
        return current
    }

    private static func parseByteLevelPreTokenizer(_ obj: Any?) throws -> [PreTokenStep] {
        guard let obj, !LLMJSON.isNull(obj) else {
            return [.byteLevel(addPrefixSpace: false, useRegex: true)]
        }
        guard let dict = obj as? [String: Any], let type = dict["type"] as? String else {
            throw LLMError.loadFailed("invalid tokenizer.json: malformed pre_tokenizer")
        }
        switch type {
        case "Sequence":
            guard let list = dict["pretokenizers"] as? [Any] else {
                throw LLMError.loadFailed("invalid tokenizer.json: Sequence pre_tokenizer missing pretokenizers")
            }
            var steps: [PreTokenStep] = []
            for item in list {
                steps.append(contentsOf: try parseByteLevelPreTokenizer(item))
            }
            return steps
        case "ByteLevel":
            let addPrefixSpace = (dict["add_prefix_space"] as? Bool) ?? false
            let useRegex = (dict["use_regex"] as? Bool) ?? true
            return [.byteLevel(addPrefixSpace: addPrefixSpace, useRegex: useRegex)]
        case "Split":
            let behavior = (dict["behavior"] as? String) ?? "Isolated"
            let invert = (dict["invert"] as? Bool) ?? false
            guard behavior == "Isolated", !invert else {
                throw LLMError.loadFailed("unsupported Split pre_tokenizer (behavior=\(behavior), invert=\(invert))")
            }
            guard let pattern = dict["pattern"] as? [String: Any] else {
                throw LLMError.loadFailed("invalid Split pre_tokenizer: missing pattern")
            }
            if let regexStr = pattern["Regex"] as? String {
                let rx: CompiledRegex
                do {
                    rx = try CompiledRegex(pattern: regexStr)
                } catch {
                    throw LLMError.loadFailed("unsupported Split pre_tokenizer regex: \(error)")
                }
                return [.splitRegex(rx)]
            }
            if let lit = pattern["String"] as? String {
                return lit.isEmpty ? [] : [.splitLiteral(lit)]
            }
            throw LLMError.loadFailed("unsupported Split pre_tokenizer pattern")
        case "Digits":
            let individual = (dict["individual_digits"] as? Bool) ?? false
            return [.digits(individual: individual)]
        default:
            throw LLMError.loadFailed("unsupported ByteLevel pre_tokenizer type: \(type)")
        }
    }

    private static func applyByteLevelSteps(
        _ steps: [PreTokenStep],
        to slice: ArraySlice<Unicode.Scalar>,
        leading: Bool
    ) -> [String] {
        var pieces = [String(String.UnicodeScalarView(slice))]
        for step in steps {
            switch step {
            case .splitRegex(let compiled):
                var next: [String] = []
                for piece in pieces where !piece.isEmpty {
                    next.append(contentsOf: compiled.split(piece))
                }
                pieces = next
            case .splitLiteral(let lit):
                var next: [String] = []
                for piece in pieces where !piece.isEmpty {
                    var idx = piece.startIndex
                    while idx < piece.endIndex {
                        if let found = piece.range(of: lit, range: idx..<piece.endIndex) {
                            if found.lowerBound > idx {
                                next.append(String(piece[idx..<found.lowerBound]))
                            }
                            next.append(lit)
                            idx = found.upperBound
                        } else {
                            next.append(String(piece[idx...]))
                            break
                        }
                    }
                }
                pieces = next
            case .digits(let individual):
                var next: [String] = []
                for piece in pieces where !piece.isEmpty {
                    let scalars = Array(piece.unicodeScalars)
                    var i = 0
                    while i < scalars.count {
                        let isDigit = scalars[i].value >= 48 && scalars[i].value <= 57
                        if isDigit {
                            if individual {
                                next.append(String(scalars[i]))
                                i += 1
                            } else {
                                var j = i + 1
                                while j < scalars.count && scalars[j].value >= 48 && scalars[j].value <= 57 { j += 1 }
                                next.append(String(String.UnicodeScalarView(scalars[i..<j])))
                                i = j
                            }
                        } else {
                            var j = i + 1
                            while j < scalars.count && !(scalars[j].value >= 48 && scalars[j].value <= 57) { j += 1 }
                            next.append(String(String.UnicodeScalarView(scalars[i..<j])))
                            i = j
                        }
                    }
                }
                pieces = next
            case .byteLevel(let addPrefixSpace, let useRegex):
                if addPrefixSpace && leading, let first = pieces.first, !first.hasPrefix(" ") {
                    pieces[0] = " " + first
                }
                if useRegex {
                    var next: [String] = []
                    for piece in pieces where !piece.isEmpty {
                        let scalars = Array(piece.unicodeScalars)
                        for sub in Self.splitPreTokens(scalars[...]) {
                            next.append(String(String.UnicodeScalarView(sub)))
                        }
                    }
                    pieces = next
                }
            }
        }
        return pieces
    }

    private static func detectMode(root: [String: Any], tokenToID: [String: Int]) throws -> Mode {
        let dec = root["decoder"]
        if hasType(dec, "ByteLevel") {
            let steps = try parseByteLevelPreTokenizer(root["pre_tokenizer"])
            return .byteLevel(steps: steps)
        }
        if hasType(dec, "Metaspace") || hasType(dec, "ByteFallback") || hasType(root["normalizer"], "Replace") {
            let norm = root["normalizer"]
            let pre = root["pre_tokenizer"]
            let addPrefix = hasType(norm, "Prepend")
                || hasBoolFlag(pre, key: "add_prefix_space", expected: true)
                || hasStringFlag(pre, key: "prepend_scheme", expected: "always")
            return .metaspace(addPrefixSpace: addPrefix)
        }
        if tokenToID["\u{0120}"] != nil {
            let steps = try parseByteLevelPreTokenizer(root["pre_tokenizer"])
            return .byteLevel(steps: steps)
        }
        return .metaspace(addPrefixSpace: false)
    }

    private static func splitPreTokens(_ s: ArraySlice<Unicode.Scalar>) -> [ArraySlice<Unicode.Scalar>] {
        let a = Array(s)
        var out: [ArraySlice<Unicode.Scalar>] = []
        var i = 0
        let n = a.count

        func isLetter(_ c: Unicode.Scalar) -> Bool { c.properties.isAlphabetic }
        func isDigit(_ c: Unicode.Scalar) -> Bool { c.value >= 48 && c.value <= 57 }
        func isNewline(_ c: Unicode.Scalar) -> Bool { c == "\n" || c == "\r" }
        func isSpace(_ c: Unicode.Scalar) -> Bool { c.properties.isWhitespace }

        while i < n {
            let c = a[i]
            if c == "'" && i + 1 < n {
                let n1 = a[i + 1]
                let l1 = Unicode.Scalar(n1.value | 0x20)
                if l1 == "s" || l1 == "t" || l1 == "m" || l1 == "d" {
                    out.append(a[i..<(i + 2)]); i += 2; continue
                }
                if i + 2 < n {
                    let two = String(String.UnicodeScalarView([n1, a[i + 2]])).lowercased()
                    if two == "re" || two == "ve" || two == "ll" {
                        out.append(a[i..<(i + 3)]); i += 3; continue
                    }
                }
            }
            if isLetter(c) {
                var j = i + 1
                while j < n && isLetter(a[j]) { j += 1 }
                out.append(a[i..<j]); i = j; continue
            }
            if isDigit(c) {
                var j = i + 1
                while j < n && j - i < 3 && isDigit(a[j]) { j += 1 }
                out.append(a[i..<j]); i = j; continue
            }
            if isSpace(c) {
                if isNewline(c) {
                    var j = i + 1
                    while j < n && isNewline(a[j]) { j += 1 }
                    out.append(a[i..<j]); i = j; continue
                }
                if i + 1 < n && !isSpace(a[i + 1]) {
                    let next = a[i + 1]
                    if isLetter(next) {
                        var j = i + 2
                        while j < n && isLetter(a[j]) { j += 1 }
                        out.append(a[i..<j]); i = j; continue
                    }
                    if !isDigit(next) {
                        var j = i + 2
                        while j < n && !isSpace(a[j]) && !isLetter(a[j]) && !isDigit(a[j]) { j += 1 }
                        out.append(a[i..<j]); i = j; continue
                    }
                }
                var j = i + 1
                while j < n && isSpace(a[j]) && !isNewline(a[j]) { j += 1 }
                if j < n && isNewline(a[j]) {
                    while j < n && isNewline(a[j]) { j += 1 }
                }
                out.append(a[i..<j]); i = j; continue
            }
            var j = i + 1
            while j < n && !isSpace(a[j]) && !isLetter(a[j]) && !isDigit(a[j]) { j += 1 }
            out.append(a[i..<j]); i = j
        }
        return out
    }

    private static let gpt2ByteToScalar: [Unicode.Scalar] = {
        var direct = Set<Int>()
        for b in 33...126 { direct.insert(b) }
        for b in 161...172 { direct.insert(b) }
        for b in 174...255 { direct.insert(b) }
        var table = [Unicode.Scalar](repeating: " ", count: 256)
        var extra = 0
        for b in 0..<256 {
            if direct.contains(b) {
                table[b] = Unicode.Scalar(b)!
            } else {
                table[b] = Unicode.Scalar(256 + extra)!
                extra += 1
            }
        }
        return table
    }()

    private static let gpt2ScalarToByte: [Unicode.Scalar: UInt8] = {
        var map: [Unicode.Scalar: UInt8] = [:]
        map.reserveCapacity(256)
        for (b, sc) in gpt2ByteToScalar.enumerated() {
            map[sc] = UInt8(b)
        }
        return map
    }()
}
#endif
