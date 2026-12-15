// Windows' half of the selection crash guard's liveness check (Inference, RuntimeCrashGuard): POSIX takes flock there.
#if os(Windows)
import CAntKernels

public enum LiveLock {
    /// Holds `path` for the life of the process; false when it can't.
    public static func hold(_ path: String) -> Bool { ant_live_hold(path) != nil }
    /// Whether another process holds `path`.
    public static func held(_ path: String) -> Bool { ant_live_held(path) != 0 }
}
#endif
