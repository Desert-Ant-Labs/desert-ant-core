// A byte-level BPE tokenizer from a decoder file: added tokens matched as written (longest first at each position), the
// rest split as cl100k's pre-tokenizer splits it, each piece's UTF-8 bytes merged by rank. ml-core's writer checks a
// Hugging Face tokenizer.json is of this kind, and its Python twin (`ml_core.export.ant.decoder.Tokenizer`) matched
// Hugging Face's ids on 164,500 strings.
//
//   tok.bytes u8, tok.offsets u32 [vocab + 1]: each id's bytes (an added token's as UTF-8)
//   tok.merges u32 [m][3]: left, right, merged, by rank
//   tok.added u32 [a][2]: id, special (left out when decoding)

public struct BPETokenizer: Sendable {
    let blob: [UInt8], offsets: [Int]
    let ranks: [UInt64: (rank: Int32, id: Int32)]
    let byteID: [Int32]
    /// Added tokens by their first scalar, longest first.
    let added: [Unicode.Scalar: [(scalars: [Unicode.Scalar], id: Int)]]
    let special: Set<Int>

    init(_ t: WeightTable, vocab: Int) throws {
        guard let ob = t.size("tok.offsets"), ob == (vocab + 1) * 4, let mb = t.size("tok.merges"), mb % 12 == 0,
              let ab = t.size("tok.added"), ab % 8 == 0, let bb = t.size("tok.bytes") else {
            throw AntKernelsError.format("the tokenizer's entries")
        }
        let o = try t.raw("tok.offsets", bytes: ob, alignment: 4).assumingMemoryBound(to: UInt32.self)
        offsets = (0...vocab).map { Int(o[$0]) }
        guard offsets.first == 0, zip(offsets, offsets.dropFirst()).allSatisfy({ $0 <= $1 }), offsets[vocab] <= bb else {
            throw AntKernelsError.format("tok.offsets")
        }
        blob = Array(UnsafeRawBufferPointer(start: try t.raw("tok.bytes", bytes: bb, alignment: 1), count: bb))
        let m = try t.raw("tok.merges", bytes: mb, alignment: 4).assumingMemoryBound(to: UInt32.self)
        var ranks: [UInt64: (rank: Int32, id: Int32)] = [:]
        ranks.reserveCapacity(mb / 12)
        for r in 0..<(mb / 12) {
            let a = m[3 * r], b = m[3 * r + 1], c = m[3 * r + 2]
            guard a < vocab, b < vocab, c < vocab else { throw AntKernelsError.format("merge \(r) names a token past the vocabulary") }
            let key = UInt64(a) << 32 | UInt64(b)
            if ranks[key] == nil { ranks[key] = (Int32(r), Int32(c)) }
        }
        self.ranks = ranks
        let a = try t.raw("tok.added", bytes: ab, alignment: 4).assumingMemoryBound(to: UInt32.self)
        var added: [Unicode.Scalar: [(scalars: [Unicode.Scalar], id: Int)]] = [:], special = Set<Int>(), isAdded = Set<Int>()
        for i in 0..<(ab / 8) {
            let id = Int(a[2 * i])
            guard id < vocab else { throw AntKernelsError.format("added token \(id) past the vocabulary") }
            let s = Array(String(decoding: blob[offsets[id]..<offsets[id + 1]], as: UTF8.self).unicodeScalars)
            guard let first = s.first else { throw AntKernelsError.format("added token \(id) is empty") }
            added[first, default: []].append((s, id))
            isAdded.insert(id)
            if a[2 * i + 1] != 0 { special.insert(id) }
        }
        for k in added.keys { added[k]!.sort { $0.scalars.count > $1.scalars.count } }
        self.added = added; self.special = special
        var byteID = [Int32](repeating: -1, count: 256)
        for id in 0..<vocab where offsets[id + 1] - offsets[id] == 1 && !isAdded.contains(id) {
            let b = Int(blob[offsets[id]])
            if byteID[b] < 0 { byteID[b] = Int32(id) }
        }
        guard byteID.allSatisfy({ $0 >= 0 }) else { throw AntKernelsError.format("the vocabulary lacks a byte") }
        self.byteID = byteID
    }

    /// The ids of `text`, with no start token.
    public func encode(_ text: String) -> [Int] {
        let s = Array(text.unicodeScalars)
        var out: [Int] = [], i = 0, start = 0
        while i < s.count {
            guard let hit = added[s[i]]?.first(where: { a in
                a.scalars.count <= s.count - i && zip(a.scalars, s[i...]).allSatisfy { $0 == $1 }
            }) else {
                i += 1
                continue
            }
            encodePlain(s[start..<i], into: &out)
            out.append(hit.id)
            i += hit.scalars.count
            start = i
        }
        encodePlain(s[start...], into: &out)
        return out
    }

    /// The text of `ids`, special tokens left out; invalid UTF-8 becomes U+FFFD.
    public func decode(_ ids: [Int]) -> String {
        var bytes: [UInt8] = []
        for id in ids where id >= 0 && id < offsets.count - 1 && !special.contains(id) { bytes += blob[offsets[id]..<offsets[id + 1]] }
        return String(decoding: bytes, as: UTF8.self)
    }

    func encodePlain(_ s: ArraySlice<Unicode.Scalar>, into out: inout [Int]) {
        for piece in Self.split(s) {
            var bytes: [UInt8] = []
            for c in piece { bytes += Array(String(c).utf8) }
            out += bpe(bytes)
        }
    }

    func bpe(_ bytes: [UInt8]) -> [Int] {
        var ids = bytes.map { byteID[Int($0)] }
        while ids.count > 1 {
            var best: (rank: Int32, at: Int, id: Int32)? = nil
            for k in 0..<(ids.count - 1) {
                if let r = ranks[UInt64(UInt32(ids[k])) << 32 | UInt64(UInt32(ids[k + 1]))], best == nil || r.rank < best!.rank {
                    best = (r.rank, k, r.id)
                }
            }
            guard let b = best else { break }
            ids[b.at] = b.id
            ids.remove(at: b.at + 1)
        }
        return ids.map { Int($0) }
    }

    // cl100k's split, alternative by alternative as a backtracking regex engine takes them:
    // (?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+
    static let contractions: [[Set<Unicode.Scalar>]] = [["sSſ"], ["tT"], ["rR", "eE"], ["vV", "eE"], ["mM"], ["lL", "lL"], ["dD"]]
        .map { $0.map { Set($0.unicodeScalars) } }

    static func letter(_ c: Unicode.Scalar) -> Bool {
        switch c.properties.generalCategory {
        case .uppercaseLetter, .lowercaseLetter, .titlecaseLetter, .modifierLetter, .otherLetter: true
        default: false
        }
    }

    static func number(_ c: Unicode.Scalar) -> Bool {
        switch c.properties.generalCategory {
        case .decimalNumber, .letterNumber, .otherNumber: true
        default: false
        }
    }

    /// Unicode's White_Space.
    static func space(_ c: Unicode.Scalar) -> Bool {
        switch c.value {
        case 0x09...0x0D, 0x20, 0x85, 0xA0, 0x1680, 0x2000...0x200A, 0x2028, 0x2029, 0x202F, 0x205F, 0x3000: true
        default: false
        }
    }

    static func newline(_ c: Unicode.Scalar) -> Bool { c == "\r" || c == "\n" }

    static func split(_ text: ArraySlice<Unicode.Scalar>) -> [ArraySlice<Unicode.Scalar>] {
        let t = text, n = t.endIndex
        var out: [ArraySlice<Unicode.Scalar>] = [], i = t.startIndex
        func other(_ c: Unicode.Scalar) -> Bool { !(space(c) || letter(c) || number(c)) }
        while i < n {
            let c = t[i]
            var j = 0
            if c == "'" {
                for w in contractions where i + w.count < n && w.indices.allSatisfy({ w[$0].contains(t[i + 1 + $0]) }) {
                    j = i + 1 + w.count
                    break
                }
            }
            if j == 0 {
                let k = !newline(c) && !letter(c) && !number(c) && i + 1 < n && letter(t[i + 1]) ? i + 1 : i
                if k < n && letter(t[k]) {
                    j = k
                    while j < n && letter(t[j]) { j += 1 }
                }
            }
            if j == 0 && number(c) {
                j = i
                while j < n && j - i < 3 && number(t[j]) { j += 1 }
            }
            if j == 0 {
                let k = c == " " && i + 1 < n && other(t[i + 1]) ? i + 1 : i
                if k < n && other(t[k]) {
                    j = k
                    while j < n && other(t[j]) { j += 1 }
                    while j < n && newline(t[j]) { j += 1 }
                }
            }
            if j == 0 && space(c) {
                var e = i
                while e < n && space(t[e]) { e += 1 }
                if let last = (i..<e).last(where: { newline(t[$0]) }) {
                    j = last + 1
                } else if e == n {
                    j = e
                } else if e - 1 > i {
                    j = e - 1
                } else {
                    j = e
                }
            }
            if j == 0 { j = i + 1 }
            out.append(t[i..<j])
            i = j
        }
        return out
    }
}
