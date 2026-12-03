import Foundation
import Testing
@testable import Inference

// The strategy, checked without hardware: which shape of parallelism a backend
// gets is the whole point, and it is decided by one bool.

private final class Session: InferenceSession, @unchecked Sendable {
    let runsConcurrently: Bool
    /// Nanoseconds the first run sleeps for, so one session can be made to lag
    /// the rest of the pool.
    var firstRunDelay: UInt64 = 1_000_000
    private let lock = NSLock()
    private var _seen: [Int] = []
    private var _peak = 0
    private var active = 0
    private var runs = 0

    init(concurrent: Bool) { runsConcurrently = concurrent }

    var seen: [Int] { locked { _seen } }
    var peak: Int { locked { _peak } }

    private func locked<T>(_ body: () -> T) -> T {
        lock.lock(); defer { lock.unlock() }
        return body()
    }

    func run(inputs: [String: Tensor], outputs: [String], deviceId: String?) async throws -> [Tensor] {
        let delay: UInt64 = locked {
            active += 1
            _peak = max(_peak, active)
            runs += 1
            return runs == 1 ? firstRunDelay : 1_000_000
        }
        try? await Task.sleep(nanoseconds: delay)
        locked { active -= 1 }
        return []
    }

    func note(_ item: Int) { locked { _seen.append(item) } }
}

private func drive(_ sessions: [Session], count: Int) async throws {
    try await ParallelRuns.run(count: count, sessions: sessions) { item, session in
        (session as! Session).note(item)
        _ = try await session.run(inputs: [:], outputs: [])
    }
}

@Test func aSessionThatOverlapsGetsSeveralInFlight() async throws {
    let session = Session(concurrent: true)
    try await drive([session], count: 16)
    #expect(session.seen.count == 16)
    #expect(session.peak > 1, "a concurrent session should be given more than one at a time")
    #expect(session.peak <= 4, "and no more than the depth")
}

@Test func aSessionThatLocksIsGivenOneAtATime() async throws {
    // LiteRT holds its session for the length of a run, so queueing behind it
    // buys nothing: the parallelism there is the pool, not the depth.
    let session = Session(concurrent: false)
    try await drive([session], count: 8)
    #expect(session.seen.count == 8)
    #expect(session.peak == 1)
}

@Test func aPoolHandsOutEveryItemOnceInOrder() async throws {
    // Items go out first in, first out, to whichever session frees a slot, so
    // the share per session is not fixed; what holds is that each session
    // starts with an item, sees its items in order, and never two at once.
    let pool = (0..<4).map { _ in Session(concurrent: false) }
    try await drive(pool, count: 16)
    #expect(pool.map { $0.seen.first } == [0, 1, 2, 3])
    #expect(pool.allSatisfy { $0.seen == $0.seen.sorted() })
    #expect(pool.flatMap { $0.seen }.sorted() == Array(0..<16))
    #expect(pool.allSatisfy { $0.peak == 1 })
}

@Test func aSessionIsNeverGivenTwoRunsAtOnceWhenAnotherFinishesFirst() async throws {
    // Session 0's first run is slow, so the others finish while it is busy.
    let pool = (0..<4).map { _ in Session(concurrent: false) }
    pool[0].firstRunDelay = 50_000_000
    try await drive(pool, count: 16)
    #expect(pool[0].peak == 1, "a locked session must never run two at once")
    #expect(pool.flatMap { $0.seen }.sorted() == Array(0..<16), "and every item still ran once")
}

@Test(.timeLimit(.minutes(1))) func aBusySessionDoesNotHoldBackTheNextItem() async throws {
    // Item 0 holds session 0 until the last item starts. Dealt round robin,
    // item 2 waits behind it, the last item never starts, and the limit fails
    // the test.
    let pool = (0..<2).map { _ in Session(concurrent: false) }
    let (gate, open) = AsyncStream<Void>.makeStream()
    try await ParallelRuns.run(count: 4, sessions: pool) { item, session in
        (session as! Session).note(item)
        if item == 0 { for await _ in gate {} }
        if item == 3 { open.finish() }
    }
    #expect(pool[0].seen == [0])
    #expect(pool[1].seen == [1, 2, 3])
}

@Test func nothingToRunIsNotAnError() async throws {
    let session = Session(concurrent: true)
    try await drive([session], count: 0)
    try await ParallelRuns.run(count: 4, sessions: []) { _, _ in }
    #expect(session.seen.isEmpty)
}

@Test func aFailureStopsTheRunAndIsRethrown() async throws {
    struct Boom: Error {}
    let session = Session(concurrent: true)
    await #expect(throws: Boom.self) {
        try await ParallelRuns.run(count: 64, sessions: [session]) { item, _ in
            if item == 2 { throw Boom() }
            try? await Task.sleep(nanoseconds: 2_000_000)
        }
    }
}
