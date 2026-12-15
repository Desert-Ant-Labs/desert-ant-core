#if os(Android)
import Android
#elseif canImport(Glibc)
import Glibc
#elseif canImport(Musl)
import Musl
#endif

/// Holds what a model loaded, and when the last reference to the holder goes, releases it and then hands the memory
/// the release freed back to the system.
///
/// Every model's runtime lives in one of these (``LoadedModel`` for the model SDKs, Voz for its pipeline), so this
/// deinit is the one place a model's memory is released. glibc keeps freed memory in the arena of the thread that
/// allocated it, so an app that loads a model on one thread after releasing one loaded on another grows by a whole
/// model each time: Eye's tests, loading an Eye per test, peaked at 2.50GB on Linux, and 1.84GB with the trim.
/// Android's allocator doesn't grow that way, but keeps about 60MB of a released Eye until it's purged.
public final class ModelLifetime<Value>: @unchecked Sendable {
    // Written by init, replace and deinit; the owner serializes replace with every read (Voz: inside its actor).
    private var held: Value?
    private let release: @Sendable () -> Void

    /// - Parameters:
    ///   - value: what the model loaded.
    ///   - release: runs after `value` is released; the allocator trim unless a test passes its own.
    public init(_ value: Value, release: @escaping @Sendable () -> Void = { FreedMemory.trim() }) {
        held = value
        self.release = release
    }

    public var value: Value { held! }

    /// Release what's held and hand its memory back, as the holder going away does, then hold `value`. The caller runs
    /// this where nothing reads ``value`` at the same time, and drops its own references to the old value first, or
    /// they keep it past the trim.
    public func replace(with value: Value) {
        held = nil
        release()
        held = value
    }

    deinit {
        held = nil
        release()
    }
}

/// Hands memory the process freed back to the system, where the C library can.
public enum FreedMemory {
    /// How this platform hands freed heap back, looked up at run time: glibc's `malloc_trim(0)`, Android's
    /// `mallopt(M_PURGE_ALL)` (Android 12 and later) or `mallopt(M_PURGE)` (10 and 11). Nil on Apple, musl, Windows and
    /// the browser, whose C libraries have neither. Returns whether the C library took the request.
    public static let giveBack: (@Sendable () -> Bool)? = {
        #if os(Android)
        // RTLD_DEFAULT: null on 64-bit Android, all ones on 32-bit; Swift doesn't import the macro.
        #if arch(arm) || arch(i386)
        let handle = UnsafeMutableRawPointer(bitPattern: 0xffff_ffff)
        #else
        let handle = UnsafeMutableRawPointer(bitPattern: 0)
        #endif
        guard let symbol = dlsym(handle, "mallopt") else { return nil }
        let mallopt = unsafeBitCast(symbol, to: (@convention(c) (Int32, Int32) -> Int32).self)
        let purgeAll: Int32 = -104, purge: Int32 = -101  // M_PURGE_ALL, M_PURGE; older Android refuses both with 0
        return { mallopt(purgeAll, 0) == 1 || mallopt(purge, 0) == 1 }
        #elseif canImport(Glibc) || canImport(Musl)
        // RTLD_DEFAULT is the null handle on glibc and musl; Swift doesn't import the macro.
        guard let symbol = dlsym(UnsafeMutableRawPointer(bitPattern: 0), "malloc_trim") else { return nil }
        let mallocTrim = unsafeBitCast(symbol, to: (@convention(c) (Int) -> Int32).self)
        return { _ = mallocTrim(0); return true }
        #else
        return nil
        #endif
    }()

    /// Hand freed heap back with `giveBack`, or do nothing without one.
    ///
    /// - Returns: whether the C library took the request.
    @discardableResult
    public static func trim(with giveBack: (@Sendable () -> Bool)? = giveBack) -> Bool {
        giveBack?() ?? false
    }
}
