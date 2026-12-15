#if canImport(AntKernels) && canImport(CAntGPU) && (os(Linux) || os(Android) || os(Windows)) && (arch(arm64) || arch(x86_64))
import Foundation
import Testing
@testable import Voz

struct HostExecutorTests {
    /// Waits up to five seconds for the executor's threads to reach `n`.
    func threads(of e: HostExecutor, reach n: Int) async -> Bool {
        let until = Date(timeIntervalSinceNow: 5)
        while e.threads != n, Date() < until { try? await Task.sleep(nanoseconds: 10_000_000) }
        return e.threads == n
    }

    /// A closed executor's threads end, so an encoder dropped or reloaded leaves none behind.
    @Test func aClosedExecutorsThreadsEnd() async {
        let e = HostExecutor(threads: 4)
        let ran = await withTaskExecutorPreference(e) { 41 + 1 }
        #expect(ran == 42)
        #expect(e.threads == 4)
        e.close()
        #expect(await threads(of: e, reach: 0))
    }

    /// A job enqueued after close still runs, on a thread that ends with the queue.
    @Test func aJobAfterCloseStillRuns() async {
        let e = HostExecutor(threads: 2)
        e.close()
        #expect(await threads(of: e, reach: 0))
        let ran = await withTaskExecutorPreference(e) { 7 }
        #expect(ran == 7)
        #expect(await threads(of: e, reach: 0))
    }
}
#endif
