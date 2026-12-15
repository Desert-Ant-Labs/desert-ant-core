// The crash guard isn't built on Apple platforms (RuntimeCrashGuard.swift).
#if !os(WASI) && !canImport(Darwin)
import Foundation
import Testing
@testable import Inference
#if canImport(Glibc)
import Glibc
#endif

/// Markers left by crashes in two launches in a row become a learned block, and an open that returns in between starts
/// the count again; a call that returns leaves no marker, and so does a normal exit during one; a marker counts only
/// when its process is gone, whatever its pid; learned blocks from another SDK, or an unreadable file, are discarded.
/// Serialized: the exit handler's test removes every marker the process has in place.
@Suite(.serialized) struct RuntimeCrashGuardTests {
    let dir = FileManager.default.temporaryDirectory.appendingPathComponent("crash-\(UUID().uuidString)")
    let gpu = RuntimeDevice(backend: "vulkan", vendor: 0x5143, device: 0x44050001, name: "Adreno (TM) 810", driverName: "Qualcomm",
                            driverVersion: 9, uuid: Array(repeating: 7, count: 16))

    /// A guard whose liveness check says every other process is gone, or still runs.
    func guardian(sdk: String = "6.0.1", alive: Bool = false) -> RuntimeCrashGuard {
        RuntimeCrashGuard(directory: dir, sdk: sdk, alive: { _, _ in alive })
    }

    /// Leaves a marker as a process that died inside `guarding` does, under `name`.
    func crash(_ scope: RuntimeCrashGuard.Scope, process: String = UUID().uuidString, name: String = "opening-\(Int32.max)-1.json",
               sdk: String = "6.0.1", stage: String? = nil) throws {
        let m = RuntimeCrashGuard.Marker(format: RuntimeCrashGuard.format, sdk: sdk, process: process, scope: scope, stage: stage)
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        try JSONEncoder().encode(m).write(to: dir.appendingPathComponent(name))
    }

    var markers: [String] {
        ((try? FileManager.default.contentsOfDirectory(atPath: dir.path)) ?? []).filter { $0.hasPrefix("opening-") }.sorted()
    }

    /// Two launches in a row that crash inside an open of `scope`; the blocks the second finds.
    func crashTwice(_ g: RuntimeCrashGuard, _ scope: RuntimeCrashGuard.Scope) throws -> [RuntimeCrashGuard.Scope] {
        try crash(scope)
        #expect(g.recover().isEmpty)
        relaunch()
        try crash(scope)
        return g.recover()
    }

    /// The next launch: recover reads the files again.
    func relaunch() {
        RuntimeCrashGuard.state.lock.wait()
        RuntimeCrashGuard.state.recovered = RuntimeCrashGuard.state.recovered.filter { !$0.key.hasPrefix(dir.path) }
        RuntimeCrashGuard.state.lock.signal()
    }

    @Test func aCallThatReturnsLeavesNoMarker() throws {
        let g = RuntimeCrashGuard(directory: dir, sdk: "6.0.1")
        defer { try? FileManager.default.removeItem(at: dir) }
        let inside = g.guarding(.init(gpu)) { markers.count }
        #expect(inside == 1)
        #expect(markers.isEmpty)
        struct Thrown: Error {}
        #expect(throws: Thrown.self) { try g.guarding(.init(gpu)) { throw Thrown() } }
        #expect(markers.isEmpty)
        #expect(g.recover().isEmpty)
    }

    @Test func eachCallHasItsOwnMarker() throws {
        let g = RuntimeCrashGuard(directory: dir, sdk: "6.0.1")
        defer { try? FileManager.default.removeItem(at: dir) }
        let (outer, inner, after) = g.guarding(.init(gpu)) { () -> ([String], [String], [String]) in
            let outer = markers
            let inner = g.guarding(.init(backend: "cuda")) { markers }
            return (outer, inner, markers)
        }
        #expect(outer.count == 1 && inner.count == 2 && after == outer)
        #expect(markers.isEmpty)
    }

    @Test func twoCrashesInARowBlockThatDeviceAndDriver() throws {
        let g = guardian()
        defer { try? FileManager.default.removeItem(at: dir) }
        let blocks = try crashTwice(g, .init(gpu))
        #expect(blocks.count == 1 && blocks[0].covers(gpu))
        #expect(markers.isEmpty && g.uncleanCounts.isEmpty)
        relaunch()
        #expect(g.recover() == blocks)
        // A new driver tries again, and counts from zero.
        var newer = gpu; newer.driverVersion += 1
        #expect(!blocks[0].covers(newer))
        try crash(.init(newer))
        relaunch()
        #expect(g.recover() == blocks)
        // A new SDK tries again.
        #expect(guardian(sdk: "6.0.2").recover().isEmpty)
    }

    /// Launches that end while the open only compiles shaders block the GPU at the fourth in a row, not the second.
    @Test func endsWhileCompilingBlockAtTheHigherBar() throws {
        let g = guardian()
        defer { try? FileManager.default.removeItem(at: dir) }
        for n in 1..<RuntimeCrashGuard.uncleanCompilesToBlock {
            try crash(.init(gpu), stage: RuntimeCrashGuard.compileStage)
            #expect(g.recover().isEmpty, "after \(n)")
            relaunch()
        }
        try crash(.init(gpu), stage: RuntimeCrashGuard.compileStage)
        let blocks = g.recover()
        #expect(blocks.count == 1 && blocks[0].covers(gpu))
    }

    /// Compile-stage ends, then an open that completes: the count starts again. A crash past the compile still blocks at
    /// two, whatever compile-stage ends came before.
    @Test func aCompletedOpenClearsTheEndsWhileCompiling() throws {
        let g = guardian()
        defer { try? FileManager.default.removeItem(at: dir) }
        for _ in 1..<RuntimeCrashGuard.uncleanCompilesToBlock {
            try crash(.init(gpu), stage: RuntimeCrashGuard.compileStage)
            #expect(g.recover().isEmpty)
            relaunch()
        }
        g.guarding(.init(gpu)) {}
        #expect(g.uncleanCounts.isEmpty)
        try crash(.init(gpu), stage: RuntimeCrashGuard.compileStage)
        #expect(g.recover().isEmpty)
        relaunch()
        let blocks = try crashTwice(g, .init(gpu))
        #expect(blocks.count == 1 && blocks[0].covers(gpu))
    }

    /// stage(_:) rewrites the innermost marker of this thread's guarded call, and does nothing outside one.
    @Test func theStageGoesIntoThisThreadsMarker() throws {
        let g = RuntimeCrashGuard(directory: dir, sdk: "6.0.1")
        defer { try? FileManager.default.removeItem(at: dir) }
        func stages() -> [String?] {
            markers.compactMap { try? JSONDecoder().decode(RuntimeCrashGuard.Marker.self, from: Data(contentsOf: dir.appendingPathComponent($0))) }
                .map(\.stage)
        }
        RuntimeCrashGuard.stage(RuntimeCrashGuard.compileStage)
        let seen = g.guarding(.init(gpu)) { () -> [[String?]] in
            let before = stages()
            RuntimeCrashGuard.stage(RuntimeCrashGuard.compileStage)
            let compiling = stages()
            RuntimeCrashGuard.stage(nil)
            return [before, compiling, stages()]
        }
        #expect(seen == [[nil], [RuntimeCrashGuard.compileStage], [nil]])
        #expect(markers.isEmpty)
    }

    /// One crash, then an open that returns: the GPU stays on, and a later single crash doesn't block it either.
    @Test func aCleanOpenBetweenCrashesKeepsTheGPU() throws {
        let g = guardian()
        defer { try? FileManager.default.removeItem(at: dir) }
        try crash(.init(gpu))
        #expect(g.recover().isEmpty)
        #expect(g.uncleanCounts.values.sorted() == [1])
        g.guarding(.init(gpu)) {}
        #expect(g.uncleanCounts.isEmpty)
        relaunch()
        try crash(.init(gpu))
        #expect(g.recover().isEmpty)
    }

    @Test func crashesBeforeAnyDeviceIsKnownBlockTheWholeBackend() throws {
        let g = guardian()
        defer { try? FileManager.default.removeItem(at: dir) }
        let b = try crashTwice(g, .init(backend: "vulkan"))
        #expect(b.count == 1 && b[0].wholeBackend && b[0].covers(gpu))
        var cuda = gpu; cuda.backend = "cuda"
        #expect(!b[0].covers(cuda))
    }

    /// A block learned on one build of a backend library (libantcuda.so) leaves another build alone, on the device and
    /// for the whole backend, and a crash on the new build counts from zero.
    @Test func aFixedLibraryRunsAgain() throws {
        let g = guardian()
        defer { try? FileManager.default.removeItem(at: dir) }
        var broken = gpu; broken.backend = "cuda"; broken.library = "CUDA 12.9, commit a"
        var fixed = broken; fixed.library = "CUDA 12.9, commit b"
        let blocks = try crashTwice(g, .init(broken))
        #expect(blocks.count == 1 && blocks[0].covers(broken) && !blocks[0].covers(fixed))
        try crash(.init(fixed))
        relaunch()
        #expect(g.recover() == blocks)
        #expect(g.uncleanCounts.count == 1)
        let whole = RuntimeCrashGuard.Scope(backend: "cuda", library: broken.library)
        #expect(whole.blocks(backend: "cuda", library: broken.library) && !whole.blocks(backend: "cuda", library: fixed.library))
        #expect(RuntimeCrashGuard.Scope(backend: "cuda").blocks(backend: "cuda", library: fixed.library))
    }

    @Test func anUnreadableOrOldMarkerOrLearnedFileIsDiscarded() throws {
        let g = guardian()
        defer { try? FileManager.default.removeItem(at: dir) }
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        try Data("{".utf8).write(to: g.learnedURL)
        try Data("not json".utf8).write(to: dir.appendingPathComponent("opening-5-1.json"))
        // A marker from before process ids, which said nothing of its process.
        try Data(#"{"format":1,"sdk":"6.0.1","scope":{"backend":"vulkan"}}"#.utf8).write(to: dir.appendingPathComponent("opening-6.json"))
        #expect(g.recover().isEmpty)
        #expect(markers.isEmpty)
    }

    /// Containers start every app as pid 1 and Android reuses pids: a marker with this process's pid, or a running
    /// pid, from another process that is gone is a crash.
    @Test func aMarkerWithAReusedPidIsStillACrash() throws {
        let g = RuntimeCrashGuard(directory: dir, sdk: "6.0.1")
        defer { try? FileManager.default.removeItem(at: dir) }
        try crash(.init(gpu), name: "opening-\(RuntimeCrashGuard.pid)-1.json")
        try crash(.init(gpu), name: "opening-1-1.json")
        let b = g.recover()  // two processes that are gone: two unclean opens
        #expect(b.count == 1 && markers.isEmpty)
    }

    @Test func thisProcesssOwnMarkerIsNoCrash() throws {
        let g = guardian()
        defer { try? FileManager.default.removeItem(at: dir) }
        try crash(.init(gpu), process: RuntimeCrashGuard.process)
        #expect(g.recover().isEmpty)
        #expect(markers.count == 1)
    }

    @Test func aMarkerOfAProcessStillRunningIsNoCrash() throws {
        defer { try? FileManager.default.removeItem(at: dir) }
        try crash(.init(gpu))
        #expect(guardian(alive: true).recover().isEmpty)
        #expect(markers.count == 1 && guardian().uncleanCounts.isEmpty)
        relaunch()
        #expect(guardian(alive: false).recover().isEmpty)
        #expect(guardian().uncleanCounts.values.sorted() == [1])
    }

    #if !os(Windows)
    /// The real check: a process holding its lock runs; once the lock is let go, its marker is a crash.
    @Test func aHeldLockMeansTheProcessRuns() throws {
        defer { try? FileManager.default.removeItem(at: dir) }
        let other = UUID().uuidString
        try crash(.init(gpu), process: other)
        let lock = RuntimeCrashGuard.lockURL(other, in: dir)
        let fd = open(lock.path, O_RDWR | O_CREAT, 0o644)
        #expect(fd >= 0 && flock(fd, LOCK_EX) == 0)
        let g = RuntimeCrashGuard(directory: dir, sdk: "6.0.1")
        #expect(g.recover().isEmpty && markers.count == 1 && g.uncleanCounts.isEmpty)
        close(fd)
        relaunch()
        #expect(g.recover().isEmpty && markers.isEmpty)
        #expect(g.uncleanCounts.values.sorted() == [1])
        #expect(!FileManager.default.fileExists(atPath: lock.path))
    }
    #endif

    /// A process that exits normally while a guarded call runs on another thread (the GPU still opening) removes its
    /// marker, so the next launch learns nothing.
    @Test func aNormalExitDuringACallLeavesNoMarker() throws {
        defer { try? FileManager.default.removeItem(at: dir) }
        let g = RuntimeCrashGuard(directory: dir, sdk: "6.0.1")
        let left = g.guarding(.init(gpu)) { () -> [String] in
            RuntimeCrashGuard.removeOpenMarkers()  // what the exit handler runs
            return markers
        }
        #expect(left.isEmpty)
        relaunch()
        #expect(guardian(alive: false).recover().isEmpty)
        #expect(guardian().uncleanCounts.isEmpty)
    }
}
#endif
