#if os(Android)
import CHostBridge
import CStrings

/// Regex engine for Android: the host's `java.util.regex` via CHostBridge. The
/// host returns newline-separated matches, each `"g0s,g0e;g1s,g1e;..."` of
/// UTF-16 group offsets (`-1,-1` for an unmatched group).
struct RegexEngine {
    private let pattern: String
    private let caseInsensitive: Bool

    // The host compiles lazily; a bad pattern yields no matches rather than
    // throwing (patterns here are compile-time constants). A process with no host
    // engine registered stops at its first match rather than matching nothing.
    init(_ pattern: String, caseInsensitive: Bool) throws {
        self.pattern = pattern
        self.caseInsensitive = caseInsensitive
    }

    func matches(in text: String, firstOnly: Bool) -> [[(start: Int, end: Int)?]] {
        let bytes = Array(text.utf8)
        guard bytes.count <= Int(Int32.max) else { return [] }
        guard let ptr = pattern.withCString({ p in
            bytes.withUnsafeBytes { raw in
                host_regex_matches(p, caseInsensitive ? 1 : 0, raw.baseAddress?.assumingMemoryBound(to: CChar.self), Int32(bytes.count), firstOnly ? 1 : 0)
            }
        }) else {
            // No host engine at all: no matches would read as "nothing found" and change what the caller computes,
            // and the standard library's Regex differs from java.util.regex on these patterns (no lookbehind, other
            // word boundaries), so it can't stand in.
            if host_has_regex_matches() == 0 {
                preconditionFailure("regex: no host regex engine is registered. Load ai.desertant:core's HostBridge (the Kotlin SDK does) before running a model that matches text.")
            }
            return []
        }
        defer { host_free(ptr) }
        let encoded = decodeCString(ptr)
        if encoded.isEmpty { return [] }
        return encoded.split(separator: "\n", omittingEmptySubsequences: true).map { line in
            line.split(separator: ";", omittingEmptySubsequences: false).map { field -> (start: Int, end: Int)? in
                let parts = field.split(separator: ",", omittingEmptySubsequences: false)
                guard parts.count == 2, let start = Int(parts[0]), let end = Int(parts[1]),
                      start >= 0, end >= start else { return nil }
                return (start, end)
            }
        }
    }
}
#endif
