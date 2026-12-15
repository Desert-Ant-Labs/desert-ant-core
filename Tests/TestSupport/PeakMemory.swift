// The test process's peak resident memory, for suites that hold a model budget.
//
// A model-backed suite that loads more copies of a model than it needs passes on a
// developer machine and is killed on a small CI host, where the runner shares 13GB
// with other jobs. A budget check after each model test turns that into a failure
// with a number in it.

#if canImport(Darwin)
import Darwin
#elseif canImport(Glibc)
import Glibc
#elseif canImport(Musl)
import Musl
#endif

/// The most memory this process has held resident so far, in bytes, or nil where
/// the platform does not report it (Windows, wasm).
public func peakResidentBytes() -> Int? {
    #if canImport(Darwin) || canImport(Glibc) || canImport(Musl)
    var usage = rusage()
    #if canImport(Glibc)
    let who = __rusage_who_t(RUSAGE_SELF.rawValue)  // Glibc imports RUSAGE_SELF as an enum case
    #else
    let who = RUSAGE_SELF
    #endif
    guard getrusage(who, &usage) == 0 else { return nil }
    #if canImport(Darwin)
    return Int(usage.ru_maxrss)  // bytes on Darwin
    #else
    return Int(usage.ru_maxrss) * 1024  // kilobytes on Linux
    #endif
    #else
    return nil
    #endif
}
