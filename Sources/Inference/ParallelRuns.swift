#if os(Android) || os(WASI)
// Do not import Foundation on Android: it pulls in the full ICU payload.
// Use FoundationEssentials to keep ICU out of the SDK.
import FoundationEssentials
#else
import Foundation
#endif

/// Run independent pieces of work across the inference backend, as widely as
/// that backend can take them.
///
/// Items that do not depend on each other (windows of audio, chunks of a
/// spectrogram, frames of video) leave the machine idle when run one at a time,
/// and what to do about it depends on the runtime rather than the model:
///
/// - **Core ML** takes several requests in flight on one session and spreads
///   them itself, including across the two Neural Engines of an Ultra part.
///   Voz's encoder on an M3 Ultra: 34.8 ms per call one at a time, 13.2 ms with
///   four in flight. On single-engine chips the same depth is free rather than
///   useful.
/// - **The Ant Kernels** cannot: a runner serializes its whole run under a
///   lock, so concurrency there means several sessions, one request each. That
///   is what a caller's session pool is for, and why passing more than one
///   session here is how an Ant Kernels model runs two calls at once.
///
/// So the caller says what its work is and hands over the sessions it has; this
/// decides how many to keep in flight. A pool of one on Core ML runs four deep;
/// a pool of four on the Ant Kernels runs one deep in each.
public enum ParallelRuns {

    /// How many requests to keep in flight per session.
    ///
    /// Four rather than two because the second engine of an Ultra is not the
    /// only thing depth buys: a dispatch's fixed host cost is hidden by the
    /// next request being already queued, which is why the small models gain
    /// from it on every chip measured (Voz's mel, 0.31 ms to 0.13 on an M5).
    /// Above four nothing measured gains (an Ultra flattens at 13.2 ms), and
    /// each request in flight costs the caller a set of input buffers.
    ///
    /// One where a run holds a lock for its duration, since queueing behind it
    /// buys nothing and costs a task.
    public static func depth(perSession session: any InferenceSession) -> Int {
        if let pinned = ProcessInfo.processInfo.environment["DAL_RUN_DEPTH"],
           let value = Int(pinned), value > 0 { return value }
        return session.runsConcurrently ? 4 : 1
    }

    /// Run `count` items, `body` receiving the item index and the session to
    /// run it on. Rethrows the first failure and cancels the rest.
    ///
    /// Items may complete in any order. A caller that needs ordering should
    /// write into a preallocated slot per index.
    ///
    /// Every session starts with `depth` items, and each completion hands the
    /// next item to the session that just freed a slot. A session never holds
    /// more than its `depth`, so one that serializes never sees two runs at
    /// once, and a slow session simply asks for items less often than a fast
    /// one instead of being dealt a fixed share up front.
    public static func run(
        count: Int,
        sessions: [any InferenceSession],
        body: @escaping @Sendable (Int, any InferenceSession) async throws -> Void
    ) async throws {
        guard count > 0, !sessions.isEmpty else { return }
        try await withThrowingTaskGroup(of: Int.self) { group in
            var next = 0
            func issue(to index: Int) {
                guard next < count else { return }
                let item = next
                next += 1
                let session = sessions[index]
                group.addTask {
                    try await body(item, session)
                    return index
                }
            }
            for index in sessions.indices {
                for _ in 0..<depth(perSession: sessions[index]) { issue(to: index) }
            }
            while let freed = try await group.next() {
                issue(to: freed)
            }
        }
    }
}
