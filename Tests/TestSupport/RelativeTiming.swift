// Speed limits a busy machine cannot fail: a run's time over a fixed reference workload's, both the fastest of
// several runs taken in turn. Load that slows one slows the other, and the fastest run is the one the load left most
// alone.

#if !os(WASI)
import Foundation
#if canImport(Darwin)
import Darwin
#elseif canImport(Glibc)
import Glibc
#elseif canImport(Android)
import Android
#elseif os(Windows)
import CRT
#endif

public enum RelativeTiming {
    /// How many reference workloads `body` costs: the fastest of `runs` timings of each, taken in turn.
    public static func cost(runs: Int = 10, _ body: () async throws -> Void) async rethrows -> (ratio: Double, best: Double, reference: Double) {
        var best = Double.infinity, reference = Double.infinity
        for _ in 0..<max(1, runs) {
            reference = min(reference, seconds { workload() })
            let start = DispatchTime.now().uptimeNanoseconds
            try await body()
            best = min(best, Double(DispatchTime.now().uptimeNanoseconds - start) / 1e9)
        }
        return (best / reference, best, reference)
    }

    /// The reference: 512MB moved between two 64MB buffers by the C library, 13-15ms on an Apple M4 whether the tests
    /// are built for debug or release, since the work is the library's, not the test's code.
    public static func workload() {
        let (a, b) = buffers
        for i in 0..<8 { if i % 2 == 0 { memmove(b, a, size) } else { memmove(a, b, size) } }
    }

    private static let size = 64 << 20

    private nonisolated(unsafe) static let buffers: (UnsafeMutableRawPointer, UnsafeMutableRawPointer) = {
        let a = UnsafeMutableRawPointer.allocate(byteCount: size, alignment: 64)
        let b = UnsafeMutableRawPointer.allocate(byteCount: size, alignment: 64)
        memset(a, 1, size)
        memset(b, 2, size)
        return (a, b)
    }()

    private static func seconds(_ body: () -> Void) -> Double {
        let start = DispatchTime.now().uptimeNanoseconds
        body()
        return Double(DispatchTime.now().uptimeNanoseconds - start) / 1e9
    }
}
#endif
