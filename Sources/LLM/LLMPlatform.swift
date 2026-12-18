#if canImport(AntKernels)
#if os(Android)
import Android
import FoundationEssentials

// The few Foundation types the LLM uses that FoundationEssentials doesn't have. Android links only FoundationEssentials,
// since full Foundation brings ICU into the library.

/// A pthread mutex, as `NSLock` is elsewhere.
final class LLMLock: @unchecked Sendable {
    private let mutex: UnsafeMutablePointer<pthread_mutex_t>

    init(recursive: Bool = false) {
        mutex = .allocate(capacity: 1)
        var attributes = pthread_mutexattr_t()
        pthread_mutexattr_init(&attributes)
        if recursive { pthread_mutexattr_settype(&attributes, Int32(PTHREAD_MUTEX_RECURSIVE)) }
        pthread_mutex_init(mutex, &attributes)
        pthread_mutexattr_destroy(&attributes)
    }

    deinit {
        pthread_mutex_destroy(mutex)
        mutex.deallocate()
    }

    func lock() { pthread_mutex_lock(mutex) }
    func unlock() { pthread_mutex_unlock(mutex) }

    func withLock<T>(_ body: () throws -> T) rethrows -> T {
        lock()
        defer { unlock() }
        return try body()
    }
}

enum LLMPlatform {
    static func writeToStandardError(_ text: String) {
        let bytes = Array(text.utf8)
        _ = bytes.withUnsafeBytes { write(2, $0.baseAddress, $0.count) }
    }

    /// The folder free disk space is read from when the app names no cache folder. Android always names one.
    static var homeDirectory: String { "/" }

    static func number(_ value: Any?) -> UInt64? {
        if let n = value as? UInt64 { return n }
        if let n = value as? Int64 { return n >= 0 ? UInt64(n) : nil }
        if let n = value as? Int { return n >= 0 ? UInt64(n) : nil }
        return nil
    }

    static func pow(_ x: Double, _ y: Double) -> Double { Android.pow(x, y) }
}

/// The two sets the chat code trims with, as Foundation defines them.
struct CharacterSet: Sendable {
    let contains: @Sendable (Unicode.Scalar) -> Bool

    static let whitespaces = CharacterSet { $0 == "\t" || $0.properties.generalCategory == .spaceSeparator }
    static let whitespacesAndNewlines = CharacterSet {
        whitespaces.contains($0) || ("\u{0A}"..."\u{0D}").contains($0) || $0 == "\u{85}" || $0 == "\u{2028}" || $0 == "\u{2029}"
    }
}

struct LLMCompareOptions: OptionSet, Sendable {
    let rawValue: Int
    static let backwards = LLMCompareOptions(rawValue: 1)
}

// Literal, scalar-by-scalar versions of Foundation's string searches. Foundation also matches canonically equivalent
// sequences; the markers and template strings searched for here are plain ASCII, where the two agree.
extension StringProtocol {
    func trimmingCharacters(in set: CharacterSet) -> String {
        let scalars = unicodeScalars
        guard let first = scalars.firstIndex(where: { !set.contains($0) }) else { return "" }
        let last = scalars.lastIndex(where: { !set.contains($0) })!
        return String(String.UnicodeScalarView(scalars[first...last]))
    }

    func range(of needle: String, options: LLMCompareOptions = [], range: Range<Index>? = nil) -> Range<Index>? {
        let target = Array(needle.unicodeScalars)
        guard !target.isEmpty else { return nil }
        let scalars = unicodeScalars
        let lower = range?.lowerBound ?? startIndex, upper = range?.upperBound ?? endIndex
        var found: Range<Index>?
        var start = lower
        while start < upper {
            var i = start, k = 0
            while k < target.count, i < upper, scalars[i] == target[k] {
                i = scalars.index(after: i)
                k += 1
            }
            if k == target.count {
                found = start..<i
                if !options.contains(.backwards) { return found }
            }
            start = scalars.index(after: start)
        }
        return found
    }

    func replacingOccurrences(of target: String, with replacement: String) -> String {
        var out = ""
        var cursor = startIndex
        while let r = range(of: target, range: cursor..<endIndex) {
            out += self[cursor..<r.lowerBound]
            out += replacement
            cursor = r.upperBound
        }
        out += self[cursor...]
        return out
    }
}

extension String {
    /// `printf` formatting for the few numbers the LLM formats (`%d`, `%02X`, `%.2f`).
    init(format: String, _ arguments: CVarArg...) {
        let size = withVaList(arguments) { vsnprintf(nil, 0, format, $0) }
        guard size > 0 else { self = ""; return }
        var buffer = [CChar](repeating: 0, count: Int(size) + 1)
        _ = withVaList(arguments) { vsnprintf(&buffer, buffer.count, format, $0) }
        self = String(decoding: buffer.prefix(Int(size)).map { UInt8(bitPattern: $0) }, as: UTF8.self)
    }
}
#else
import Foundation

typealias LLMLock = NSLock

enum LLMPlatform {
    static func writeToStandardError(_ text: String) {
        FileHandle.standardError.write(Data(text.utf8))
    }

    static var homeDirectory: String { NSHomeDirectory() }

    static func number(_ value: Any?) -> UInt64? {
        (value as? NSNumber)?.uint64Value
    }

    static func pow(_ x: Double, _ y: Double) -> Double { Foundation.pow(x, y) }
}
#endif
#endif
