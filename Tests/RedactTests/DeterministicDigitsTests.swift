import Testing
@testable import Redact

/// Redact's patterns and checksums read the same digits, ASCII 0-9, on every platform: a number written in another
/// script's digits is left to the model and can't trap a checker. An Arabic email with a CPR-shaped number in
/// Arabic-Indic digits took Redact down on Linux, where `\d` used to take any decimal digit.
struct DeterministicDigitsTests {
    /// Every Unicode decimal digit block's zero, full-width included.
    static let zeros: [Unicode.Scalar] = (0...0x10FFFF).compactMap { v -> Unicode.Scalar? in
        guard let s = Unicode.Scalar(v), s.properties.generalCategory == .decimalNumber, s.properties.numericValue == 0,
              !("0"..."9").contains(s) else { return nil }
        return s
    }

    /// One text per checker, ASCII digits, each with the context its checker asks for.
    static let templates: [String] = {
        var t = [
            "Mail anna.k2@mail42.com or visit https://shop9.example.com/item/123?id=45",
            "server ip 192.168.1.20, ip address 2001:db8::1, MAC 00:1A:2B:3C:4D:5E",
            "credit card 4111 1111 1111 1111 exp 12/27",
            "IBAN DE89 3704 0044 0532 0130 00 and swift BIC DEUTDEFF500",
            "DNI 12345678Z", "CPR: 120385-4567", "CPR-nr 1203854567",
            "codice fiscale RSSMRA85T10A562S", "HETU 131052-308T", "henkilötunnus 010101A123N",
            "IMEI 490154203237518", "SSN 123-45-6789", "social security 078 05 1120",
            "personnummer 811228-9874", "personnummer 19811228-9874",
            "passport number X1234567", "passport no. 123456789",
            "driver's license D1234567", "prawo jazdy 12345/67/8901", "document id AB123456",
            "routing number 011000015", "ABA 021000021",
            "123 Main Street, Springfield, IL 62704", "Apt 4B, Suite 12, Room 7", "Unit 5-12a",
        ]
        for n in [9, 10, 11, 13, 15] { t.append("personal id number " + String(String(repeating: "8501011234567890", count: 2).prefix(n))) }
        for cc in ["AT", "BE", "BG", "CY", "CZ", "DE", "DK", "EE", "EL", "GR", "ES", "FI", "FR", "HR", "HU", "IE", "IT", "LT",
                   "LU", "LV", "MT", "NL", "PL", "PT", "RO", "SE", "SI", "SK"] {
            for body in ["U12345678", "0123456789", "12345678L", "1234567T", "1234567TW", "123456789B01", "123456789012", "12345678901", "1234567"] {
                t.append("VAT number \(cc)\(body)")
            }
        }
        return t
    }()

    /// `text` with its ASCII digits rewritten by `f`, given each digit's index among the digits.
    static func digits(_ text: String, _ f: (Int, UInt32) -> String) -> String {
        var out = "", k = 0
        for s in text.unicodeScalars {
            if ("0"..."9").contains(s) { out += f(k, s.value - 48); k += 1 } else { out.unicodeScalars.append(s) }
        }
        return out
    }

    static func run(_ text: String) {
        let t = UTF16Text(text)
        let det = Deterministic.detect(text)
        let street = [Span(0, min(4, text.utf16.count), "STREET_ADDRESS")]
        var kept = Pipeline.attachBuildingNumbers(t, street)
        kept = Pipeline.redactSecondaryAddress(t, Pipeline.attachStateCodes(t, Pipeline.redactUsStreet(t, kept)))
        _ = Pipeline.cleanSpans(text, Pipeline.relabelByContext(text, Pipeline.resolve(det, kept)))
        _ = Pipeline.maskText(text, det)
    }

    @Test func thereAreDigitBlocksToSweep() {
        #expect(Self.zeros.count > 60)
        #expect(Self.zeros.contains("\u{0660}") && Self.zeros.contains("\u{06F0}") && Self.zeros.contains("\u{FF10}") && Self.zeros.contains("\u{0E50}"))
    }

    /// Every checker, on every decimal digit block: all digits swapped, every other digit swapped, and a block digit
    /// against each side of every ASCII digit. A checker that trapped would take the test run down.
    @Test func noCheckerTrapsOnAnyDecimalDigit() {
        for z in Self.zeros {
            let d = { (v: UInt32) in String(Unicode.Scalar(z.value + v)!) }
            for text in Self.templates {
                Self.run(Self.digits(text) { _, v in d(v) })
                Self.run(Self.digits(text) { k, v in k % 2 == 0 ? d(v) : String(v) })
                Self.run(Self.digits(text) { _, v in d(v) + String(v) + d(v) })
            }
        }
    }

    @Test func aNumberInAnotherScriptsDigitsIsLeftToTheModel() {
        let numeric: Set<String> = ["GOVERNMENT_ID", "TAX_ID", "SSN", "CREDIT_CARD", "IMEI", "ROUTING_NUMBER", "IP_ADDRESS"]
        for z in Self.zeros {
            for text in Self.templates {
                let swapped = Self.digits(text) { _, v in String(Unicode.Scalar(z.value + v)!) }
                #expect(!Deterministic.detect(swapped).contains { numeric.contains($0.label) }, "\(swapped)")
            }
        }
    }

    @Test func asciiDigitsStillValidate() {
        #expect(Deterministic.detect("CPR: 120385-4567").contains { $0.label == "GOVERNMENT_ID" })
        #expect(Deterministic.detect("routing number 011000015").contains { $0.label == "ROUTING_NUMBER" })
        #expect(Deterministic.detect("credit card 4111 1111 1111 1111").contains { $0.label == "CREDIT_CARD" })
    }

    @Test func patternsReadDigitsAsASCII() {
        #expect(asciiDigits(#"(?<!\d)\d{6}[- ]?\d{4}"#) == #"(?<![0-9])[0-9]{6}[- ]?[0-9]{4}"#)
        #expect(asciiDigits(#"[\d .\-]\.\\d"#) == #"[0-9 .\-]\.\\d"#)
        #expect(rx(#"^\d+$"#).test("١٢٣") == false && rx(#"^\d+$"#).test("123"))
    }
}
