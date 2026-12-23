#if canImport(AntKernels)
#if canImport(Dispatch)
import Dispatch
#endif
import Foundation
import Testing
@testable import LLM

@Suite struct LLMSessionCacheStoreTests {
    @Test func sessionIDValidationRejectsTraversalAndSpecialChars() throws {
        let root = FileManager.default.temporaryDirectory
            .appendingPathComponent("dal-session-store-val-\(UUID().uuidString)", isDirectory: true)
        defer { try? FileManager.default.removeItem(at: root) }
        let store = LLMSessionCacheStore(rootDirectory: root, maxBytes: 1024 * 1024)

        _ = try store.directory(forSessionID: "chat-01_main.v2")
        for bad in ["", ".", "..", "../escape", "a/b", "a\\b", "has space", "bad:char", String(repeating: "a", count: 129)] {
            #expect(throws: LLMError.self) {
                _ = try store.directory(forSessionID: bad)
            }
        }
    }

    #if !os(WASI)
    @Test func lruPruneEvictsOldestInactiveAndProtectsActiveSessions() throws {
        let root = FileManager.default.temporaryDirectory
            .appendingPathComponent("dal-session-store-lru-\(UUID().uuidString)", isDirectory: true)
        defer { try? FileManager.default.removeItem(at: root) }
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)

        // Create 4 synthetic session directories with distinct sizes and mtimes.
        let baseDate = Date(timeIntervalSince1970: 1_700_000_000)
        let payload = Data(repeating: 0xAB, count: 16 * 1024) // 16 KiB each
        let specs: [(id: String, ageOffset: TimeInterval)] = [
            ("sess-oldest", 10),
            ("sess-active", 20),
            ("sess-mid", 30),
            ("sess-newest", 40),
        ]
        for spec in specs {
            let dir = root.appendingPathComponent(spec.id, isDirectory: true)
            try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
            let stateFile = dir.appendingPathComponent("state.bin")
            try payload.write(to: stateFile)
            try FileManager.default.setAttributes(
                [.modificationDate: baseDate.addingTimeInterval(spec.ageOffset)],
                ofItemAtPath: stateFile.path
            )
        }

        // Place an unrelated non-checkpoint directory in rootDirectory (no state.bin or session.json)
        // with an ancient mtime and verify list() skips it and prune() never deletes it.
        let unrelatedDir = root.appendingPathComponent("unrelated-cache", isDirectory: true)
        try FileManager.default.createDirectory(at: unrelatedDir, withIntermediateDirectories: true)
        let otherFile = unrelatedDir.appendingPathComponent("other.dat")
        try payload.write(to: otherFile)
        try FileManager.default.setAttributes([.modificationDate: baseDate], ofItemAtPath: otherFile.path)
        try? FileManager.default.setAttributes([.modificationDate: baseDate], ofItemAtPath: unrelatedDir.path)

        let store = LLMSessionCacheStore(rootDirectory: root, maxBytes: 1024 * 1024)
        let listed = store.list()
        #expect(listed.map(\.id) == ["sess-newest", "sess-mid", "sess-active", "sess-oldest"])
        let singleSize = try #require(listed.first?.sizeBytes)
        #expect(singleSize >= UInt64(payload.count))

        // Cap at 2 * singleSize while protecting sess-active -> should evict sess-oldest and sess-mid,
        // keeping sess-newest, sess-active, and the untouched unrelated directory.
        let evicted = try store.prune(keeping: ["sess-active"], maxBytes: singleSize * 2)
        #expect(evicted == ["sess-oldest", "sess-mid"])
        let remaining = store.list().map(\.id)
        #expect(remaining == ["sess-newest", "sess-active"])
        #expect(FileManager.default.fileExists(atPath: unrelatedDir.path))

        // Touch sess-active to make it newest, then prune to 1 * singleSize without protection ->
        // should evict sess-newest and keep sess-active.
        store.touch(sessionID: "sess-active", date: baseDate.addingTimeInterval(100))
        let evicted2 = try store.prune(keeping: [], maxBytes: singleSize)
        #expect(evicted2 == ["sess-newest"])
        #expect(store.list().map(\.id) == ["sess-active"])
    }
    #endif

    @Test func sidecarRoundTripPreservesChatTurnState() throws {
        let dir = FileManager.default.temporaryDirectory
            .appendingPathComponent("dal-session-sidecar-\(UUID().uuidString)", isDirectory: true)
        defer { try? FileManager.default.removeItem(at: dir) }
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)

        let sidecar = LLMSessionCacheSidecar(
            position: 128,
            pendingToken: 42,
            unalignedMTPPrefix: [1, 2, 3],
            hasTurns: true,
            turnMessages: [
                .system("Be concise."),
                .user("Hello"),
                .assistant("Hi there.")
            ],
            lastTurnTokens: [10, 20, 30]
        )
        try sidecar.writeAtomically(to: dir)

        let loaded = try #require(LLMSessionCacheSidecar.readIfPresent(from: dir))
        #expect(loaded.position == 128)
        #expect(loaded.pendingToken == 42)
        #expect(loaded.unalignedMTPPrefix == [1, 2, 3])
        #expect(loaded.hasTurns == true)
        #expect(loaded.decodedMessages() == [
            .system("Be concise."),
            .user("Hello"),
            .assistant("Hi there.")
        ])
        #expect(loaded.lastTurnTokens == [10, 20, 30])
    }

    @Test func multimodalSessionsAreRejectedForSessionCacheSave() throws {
        // Fresh text-only session and ordinary text-only turns (where lastUnexpandedTurnTokens
        // equals lastTurnTokens after respond()/stream()) both pass validation.
        try LLMSession.validateSessionCacheSave(
            turnMessages: [.user("Hello"), .assistant("Hi.")],
            lastTurnTokens: [],
            lastUnexpandedTurnTokens: []
        )
        try LLMSession.validateSessionCacheSave(
            turnMessages: [.user("Hello"), .assistant("Hi.")],
            lastTurnTokens: [10, 20, 30],
            lastUnexpandedTurnTokens: [10, 20, 30]
        )

        // Messages containing image parts are rejected before touching disk.
        let image = try LLMImage(width: 4, height: 4, rgb: Data(repeating: 0, count: 4 * 4 * 3))
        let mmMessages: [LLMMessage] = [
            .user(parts: [.image(image), .text("What is this?")]),
            .assistant("A dark square.")
        ]
        #expect(throws: LLMError.self) {
            try LLMSession.validateSessionCacheSave(
                turnMessages: mmMessages,
                lastTurnTokens: [1, 2, 3, 4],
                lastUnexpandedTurnTokens: [1, 2]
            )
        }

        // Divergent unexpanded vs expanded tokens (visual soft-token expansion in KV cache) are rejected.
        #expect(throws: LLMError.self) {
            try LLMSession.validateSessionCacheSave(
                turnMessages: [.user("Hello")],
                lastTurnTokens: [1, 2, 3, 4, 5],
                lastUnexpandedTurnTokens: [1, 2, 3]
            )
        }
    }

    #if !os(WASI) && canImport(Dispatch)
    @Test func inFlightSessionIsProtectedFromConcurrentPruneAndRemove() throws {
        let root = FileManager.default.temporaryDirectory
            .appendingPathComponent("dal-session-store-race-\(UUID().uuidString)", isDirectory: true)
        defer { try? FileManager.default.removeItem(at: root) }
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)

        let baseDate = Date(timeIntervalSince1970: 1_700_000_000)
        let payload = Data(repeating: 0xCD, count: 16 * 1024)
        for (id, offset) in [("sess-inflight", 10.0), ("sess-idle", 20.0)] {
            let dir = root.appendingPathComponent(id, isDirectory: true)
            try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
            let stateFile = dir.appendingPathComponent("state.bin")
            try payload.write(to: stateFile)
            try FileManager.default.setAttributes(
                [.modificationDate: baseDate.addingTimeInterval(offset)],
                ofItemAtPath: stateFile.path
            )
        }

        let store = LLMSessionCacheStore(rootDirectory: root, maxBytes: 0)
        let entered = DispatchSemaphore(value: 0)
        let release = DispatchSemaphore(value: 0)
        let removeStarted = DispatchSemaphore(value: 0)
        let removeFinished = DispatchSemaphore(value: 0)

        // Hold sess-inflight under withSessionLock (simulating an active save/load) on dedicated OS threads
        // so loaded iOS Simulator / CI dispatch pools never starve the test.
        Thread.detachNewThread {
            store.withSessionLock(id: "sess-inflight") {
                entered.signal()
                _ = release.wait(timeout: .now() + 30)
            }
        }
        #expect(entered.wait(timeout: .now() + 30) == .success)

        // Concurrent prune(maxBytes: 0) must evict sess-idle while skipping sess-inflight.
        let evicted = try store.prune(keeping: [], maxBytes: 0)
        #expect(evicted == ["sess-idle"])
        #expect(store.list().map(\.id) == ["sess-inflight"])

        // Concurrent remove(sessionID: "sess-inflight") must block until the in-flight op finishes.
        Thread.detachNewThread {
            removeStarted.signal()
            try? store.remove(sessionID: "sess-inflight")
            removeFinished.signal()
        }
        #expect(removeStarted.wait(timeout: .now() + 30) == .success)
        #expect(removeFinished.wait(timeout: .now() + 0.1) == .timedOut)
        #expect(store.list().map(\.id) == ["sess-inflight"])

        // Releasing the in-flight operation lets remove complete cleanly.
        release.signal()
        #expect(removeFinished.wait(timeout: .now() + 30) == .success)
        #expect(store.list().isEmpty)
    }
    #endif
}
#endif
