// The environment switches that only debug and bench builds (-D DESERTANT_BENCH) read. A release build ignores them so
// the environment can't move a shipping app's runtime; one line a process says so when any is set, since a run that
// sets DESERTANT_ANT_GPU=0 on a release build and gets the GPU anyway otherwise looks like a CPU run.
#if os(Android) || os(WASI)
import FoundationEssentials
#else
import Foundation
#endif
import PlatformSupport

public enum BuildSwitches {
    /// Every switch only debug and bench builds read, by exact name or by prefix (a name ending in "_").
    public static let debugOnly: [String] = [
        "DESERTANT_ANT_GPU", "DAL_SELECTION_FAULT", "VOZ_CUDA_TEST_", "VOZ_GPU_SPLIT", "VOZ_GPU_TRANSCRIBE",
    ]
    /// Switches a release build reads only to narrow what it does: an entry turns off, never on.
    public static let narrowOnly: [String] = ["VOZ_GPU_POLICY", "TITLE_GPU_POLICY"]

    /// Whether this build reads the debug-only switches.
    public static let readsDebugSwitches: Bool = {
        #if DEBUG || DESERTANT_BENCH
        return true
        #else
        return false
        #endif
    }()

    /// The debug-only switches `environment` sets that a build reading them as `reads` ignores, sorted.
    public static func ignored(in environment: [String: String], reads: Bool = readsDebugSwitches) -> [String] {
        guard !reads else { return [] }
        return environment.keys.filter { k in
            debugOnly.contains { $0.hasSuffix("_") ? k.hasPrefix($0) : k == $0 }
        }.sorted()
    }

    /// The line for `environment`, nil when it sets nothing this build ignores or narrows.
    public static func line(for environment: [String: String], reads: Bool = readsDebugSwitches) -> String? {
        var parts: [String] = []
        let off = ignored(in: environment, reads: reads)
        if !off.isEmpty { parts.append("\(off.joined(separator: ", ")) \(off.count == 1 ? "is" : "are") set but ignored in this release build") }
        let narrowed = reads ? [] : narrowOnly.filter { environment[$0].map { !$0.isEmpty } ?? false }
        if !narrowed.isEmpty { parts.append("\(narrowed.joined(separator: ", ")) only \(narrowed.count == 1 ? "turns" : "turn") entries off in this release build") }
        guard !parts.isEmpty else { return nil }
        return parts.joined(separator: "; ") + " (debug and bench builds read them)."
    }

    /// Logs the line once a process; later calls do nothing.
    public static func noteOnce() { _ = noted }
    private static let noted: Bool = {
        if let l = line(for: ProcessInfo.processInfo.environment) { Log.warning(l, source: "selection") }
        return true
    }()
}
