import Foundation
import Testing
@testable import Voz

/// Voz folds words to compare them across windows. On Android the host folds when it registered a callback; a process
/// without one (a native tool, NDK code, another language's bindings) folds with the standard library alone. These hold
/// that path to the folding the host does, so a native process splices seams as the Kotlin SDK's does.
@Suite struct FoldWithoutHostTests {
    /// Unicode CaseFolding's full (C and F) mappings for the scalars a plain lowercase-of-uppercase gets wrong, and
    /// for a few it gets right that seams depend on. ICU's full folding, the Android host's, gives these.
    @Test func portableFoldGivesUnicodesFullCaseFolding() {
        let cases: [(String, String)] = [
            ("STRASSE", "strasse"), ("straße", "strasse"), ("\u{1E9E}", "ss"),     // capital sharp s
            ("ı", "ı"), ("I", "i"), ("İ", "i\u{0307}"),                            // dotless i has no folding
            ("ΣΟΦΙΑ", "σοφια"), ("ς", "σ"), ("ﬁnal", "final"), ("ǅ", "ǆ"),
            ("\u{13A0}", "\u{13A0}"), ("\u{AB70}", "\u{13A0}"), ("\u{13F8}", "\u{13F0}"),   // Cherokee folds to capitals
            ("\u{1C80}", "\u{0432}"),                                              // rounded ve folds to ve
            ("Ἀθῆναι", "ἀθῆναι"), ("ᾈ", "ἀι"), ("Ⅻ", "ⅻ"), ("Ⓐ", "ⓐ"), ("𐐀", "𐐨"),
        ]
        for (text, folded) in cases {
            #expect(portableCaseFold(text) == folded, "\(text): \(portableCaseFold(text).unicodeScalars.map { String($0.value, radix: 16) })")
        }
    }

    /// Against Foundation's folding over every assigned scalar: the two differ only where Foundation departs from
    /// Unicode's CaseFolding (it lowercases Cherokee and leaves U+1C80-1C88 alone), where the portable fold follows
    /// CaseFolding as the host's ICU does.
    @Test func portableFoldAgreesWithFoundationButForItsDepartures() {
        var differ: [UInt32] = []
        for v in UInt32(0)...0x10FFFF {
            guard let u = Unicode.Scalar(v), u.properties.generalCategory != .unassigned else { continue }
            let s = String(u)
            if portableCaseFold(s) != s.folding(options: [.caseInsensitive], locale: nil) { differ.append(v) }
        }
        let departures = differ.filter { v in
            if (0x13A0...0x13FF).contains(v) || (0xAB70...0xABBF).contains(v) || (0x1C80...0x1C88).contains(v) { return false }
            // Foundation on Linux folds with its own ICU, older than the standard library's Unicode data: it leaves
            // scalars from Unicode 16.0 on unchanged.
            let u = Unicode.Scalar(v)!, s = String(u)
            if let age = u.properties.age, age.major >= 16, s.folding(options: [.caseInsensitive], locale: nil) == s { return false }
            return true
        }
        #expect(departures.isEmpty, "\(departures.map { String($0, radix: 16) })")
    }

    static func w(_ text: String, _ start: Double) -> Word { Word(text: text, start: start, end: start + 0.3) }

    /// Seams as the S26 left them without a host: a window that starts mid-sentence capitalises or punctuates the seam
    /// word. Folding without the host splices them as folding with it does: each word once.
    @Test func seamsSpliceTheSameWithoutTheHost() {
        let seams: [([Word], [Word], [String])] = [
            ([Self.w("the", 9.0), Self.w("ground", 9.3), Self.w("covered", 9.6), Self.w("in", 9.9), Self.w("snow", 10.2)],
             [Self.w("Covered", 9.62), Self.w("in", 9.92), Self.w("snow", 10.22), Self.w("again", 10.5)],
             ["the", "ground", "covered", "in", "snow", "again"]),
            ([Self.w("it", 20.0), Self.w("was", 20.3), Self.w("cold", 20.6)],
             [Self.w("cold,", 20.64), Self.w("and", 21.0), Self.w("dark.", 21.3)],
             ["it", "was", "cold", "and", "dark."]),
            ([Self.w("its", 40.0), Self.w("main", 40.3), Self.w("feature,", 40.6), Self.w("including", 40.9)],
             [Self.w("Including", 40.95), Self.w("a", 41.3), Self.w("Straße", 41.5)],
             ["its", "main", "feature,", "including", "a", "Straße"]),
        ]
        for (previous, next, want) in seams {
            let boundary = next[0].start, overlap = 1.0
            let withHost = spliceOverlap(previous, next, boundary: boundary, overlap: overlap).map(\.text)
            let withoutHost = WordFolding.$withoutHost.withValue(true) {
                spliceOverlap(previous, next, boundary: boundary, overlap: overlap).map(\.text)
            }
            #expect(withoutHost == withHost)
            #expect(withoutHost == want, "\(withoutHost)")
        }
    }
}
