#if !os(WASI)
import Foundation
import Testing
import TestSupport
@testable import Eye

/// The Eyes every model-backed test shares, one plain and one with faceprints, each loaded once per test process.
///
/// A test that builds its own Eye loads the model again, about 1GB resident on LiteRT. On Linux, glibc keeps a dropped
/// Eye's memory in the allocator arena of the thread that loaded it, so the next load, on another thread, takes fresh
/// memory. With an Eye per test the suite reached 6.3GB on a 13GB CI host and the kernel killed it. Eye runs
/// concurrent analyses safely (each model run holds the model's lock), so the suites share these two.
enum SharedEye {
    static let plain = make(faceprints: false)
    static let faceprints = make(faceprints: true)

    static func make(faceprints: Bool) -> Eye {
        if let dir = ProcessInfo.processInfo.environment["EYE_MODEL_DIR"] { return Eye(directory: dir, faceprints: faceprints) }
        return Eye(faceprints: faceprints)
    }

    /// The most the Eye test process may hold resident on Linux, where CI runs Eye on LiteRT beside other jobs. The
    /// whole process counts: the runner and the suites without a model add little beside a 1GB Eye. Peaks in release,
    /// x86_64: the two shared Eyes reach 1.6-1.9GB on one host and 2.45GB on a CI host, because how much of a freed
    /// load's memory gets reused depends on the host's allocator arenas. An Eye per test, the pattern that took CI down,
    /// reaches 3.4-4.1GB and 6.3GB on the same hosts. The budget sits between the two. The spread between hosts is
    /// about one Eye, so a single extra load can pass; the guard is for the suite sliding back to loading per test.
    static let linuxPeakBudget = 3_000 << 20

    /// Fails the test when the process's peak resident memory is over ``linuxPeakBudget``: a suite back on an Eye per
    /// test shows up here, before it takes a CI host down. Linux only, the platform the budget was measured on.
    static func expectWithinMemoryBudget(sourceLocation: SourceLocation = #_sourceLocation) {
        #if os(Linux)
        guard let peak = peakResidentBytes() else { return }
        #expect(peak <= linuxPeakBudget,
                "peak resident memory \(peak >> 20)MB is over the \(linuxPeakBudget >> 20)MB budget: are the tests loading an Eye each again?",
                sourceLocation: sourceLocation)
        #endif
    }
}
#endif
