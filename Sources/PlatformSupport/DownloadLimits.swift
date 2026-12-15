// How long a model download may wait, on every platform: a download that goes
// `stallSeconds` without a byte fails, and so does a model whose files take
// more than `fetchSeconds` in all. The browser's Ant Kernels runtime
// (@desert-ant-labs/ant-web) takes the same two names and defaults per load.
//
// A host sets them through `DesertAnt.stallSeconds` and `DesertAnt.fetchSeconds`
// (Swift, Kotlin and JavaScript alike). On Android the Kotlin host's values are
// the ones read; on wasm, `globalThis.__dalStallSeconds` and `__dalFetchSeconds`.

#if os(Android)
import CHostBridge
#elseif os(WASI)
import JavaScriptKit
#endif
#if !os(WASI)
import Dispatch
#endif

public enum DownloadLimits {
    /// 30s without a byte, and 30 minutes for a model's files in all.
    public static let defaultStallSeconds: Double = 30
    public static let defaultFetchSeconds: Double = 1800

    /// Seconds a download may go without a byte, headers included.
    public static var stallSeconds: Double { withLock { host().stall ?? storedStall } }

    /// Seconds a model's downloads may take together.
    public static var fetchSeconds: Double { withLock { host().fetch ?? storedFetch } }

    /// Set either limit or both: seconds above 0, or `.infinity` for none. Both are checked before either changes,
    /// and a value that isn't seconds above 0 throws ``DownloadLimitError`` (the same rule and message as the Kotlin
    /// and JavaScript SDKs').
    public static func set(stallSeconds: Double? = nil, fetchSeconds: Double? = nil) throws {
        for (name, value) in [("stallSeconds", stallSeconds), ("fetchSeconds", fetchSeconds)] {
            if let value, !valid(value) { throw DownloadLimitError(name: name, value: value) }
        }
        withLock {
            if let stallSeconds { storedStall = stallSeconds }
            if let fetchSeconds { storedFetch = fetchSeconds }
        }
    }

    public static func valid(_ seconds: Double) -> Bool { seconds > 0 && !seconds.isNaN }

    private nonisolated(unsafe) static var storedStall = defaultStallSeconds
    private nonisolated(unsafe) static var storedFetch = defaultFetchSeconds

    /// What the host set, where the host owns the settings.
    private static func host() -> (stall: Double?, fetch: Double?) {
#if os(Android)
        var stall = 0.0, fetch = 0.0
        guard host_download_limits(&stall, &fetch) != 0 else { return (nil, nil) }
        return (valid(stall) ? stall : nil, valid(fetch) ? fetch : nil)
#elseif os(WASI)
        let stall = JSObject.global.__dalStallSeconds.number, fetch = JSObject.global.__dalFetchSeconds.number
        return (stall.flatMap { valid($0) ? $0 : nil }, fetch.flatMap { valid($0) ? $0 : nil })
#else
        return (nil, nil)
#endif
    }

#if os(WASI)
    private static func withLock<T>(_ body: () -> T) -> T { body() }
#else
    private static let lock = DispatchSemaphore(value: 1)

    private static func withLock<T>(_ body: () -> T) -> T {
        lock.wait()
        defer { lock.signal() }
        return body()
    }
#endif
}

/// A download limit that isn't seconds above 0.
public struct DownloadLimitError: Error, Equatable, Sendable, CustomStringConvertible {
    public let message: String

    init(name: String, value: Double) {
        let shown = value.isNaN ? "NaN" : value == -.infinity ? "-Infinity" : DownloadBudget.seconds(value)
        message = "DesertAnt.setDownloadLimits: \(name) takes seconds above 0 (Infinity for no limit), not \(shown)"
    }

    public var description: String { message }
}

/// One model download's limits, as the store hands them to its transport: the
/// stall window, and the instant the model's downloads must be done by.
public struct DownloadBudget: Sendable {
    public let stallSeconds: Double
    /// Seconds since the budget's clock started that the downloads may run; infinite for none.
    public let fetchSeconds: Double
    private let started: ContinuousClock.Instant

    public init(stallSeconds: Double = DownloadLimits.stallSeconds, fetchSeconds: Double = DownloadLimits.fetchSeconds) {
        self.stallSeconds = stallSeconds
        self.fetchSeconds = fetchSeconds
        self.started = .now
    }

    /// Seconds left before the deadline (`.infinity` for none); 0 or less once it passed.
    public var remainingSeconds: Double {
        guard fetchSeconds.isFinite else { return .infinity }
        let elapsed = ContinuousClock.now - started
        return fetchSeconds - (Double(elapsed.components.seconds) + Double(elapsed.components.attoseconds) / 1e18)
    }

    /// The message a stall fails with, as every platform words it.
    public func stalled(_ url: String, at bytes: Int64, of size: Int64?) -> String {
        "fetching \(url) stalled at \(bytes) of \(size.map(String.init) ?? "?") bytes for \(Self.seconds(stallSeconds))s"
    }

    /// The message the deadline fails with.
    public func tooLong(_ url: String, at bytes: Int64, of size: Int64?) -> String {
        "fetching \(url) took over the \(Self.seconds(fetchSeconds))s a model's files may take "
            + "(\(bytes) of \(size.map(String.init) ?? "?") bytes)"
    }

    /// 30 rather than 30.0, 0.5 as itself.
    static func seconds(_ s: Double) -> String {
        s == s.rounded() && abs(s) < 1e15 ? String(Int64(s)) : String(s)
    }
}
