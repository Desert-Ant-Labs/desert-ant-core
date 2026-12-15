import DesertAnt

/// Redact's patterns, compiled with `\d` read as ASCII 0-9 on every engine. ICU (Apple, Linux, Windows) takes any
/// Unicode decimal digit for `\d`, while Java (Android) and JS (the browser) take 0-9 only, and the checksums read
/// 0-9 only. Rewriting the pattern makes every platform match the same text and keeps the checks able to read
/// every digit a pattern accepts. This `rx` shadows the Regex module's inside Redact.
func rx(_ pattern: String, ci: Bool = false) -> Pattern {
    let compiled = try! Pattern(asciiDigits(pattern))
    return ci ? compiled.ignoresCase() : compiled
}

/// `pattern` with each `\d` as `[0-9]`, or `0-9` inside a character class. Redact's patterns use no `\D`.
func asciiDigits(_ pattern: String) -> String {
    var out = "", inClass = false, escaped = false
    for c in pattern {
        if escaped {
            escaped = false
            if c == "d" { out += inClass ? "0-9" : "[0-9]"; continue }
            out += "\\" + String(c); continue
        }
        switch c {
        case "\\": escaped = true; continue
        case "[" where !inClass: inClass = true
        case "]" where inClass: inClass = false
        default: break
        }
        out.append(c)
    }
    return out
}
