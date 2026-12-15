#if canImport(AntKernels) && canImport(CAntGPU) && (os(Linux) || os(Android) || os(Windows))
import AntKernels
import Foundation
import Testing
import SelectionTestSupport
@testable import Inference

/// Two image transformer files of one model, revision and SDK under one cache root each get their own GPU self-test: a
/// pass kept for one never selects the GPU for the other, and a mismatch kept for one never blocks the other untested.
/// Serialized: the deadline test shortens ViTGPU.checkSeconds, which every load in the suite reads.
@Suite(.serialized, .isolatedSelection) struct ViTGPUSelectionTests {
    let dir = FileManager.default.temporaryDirectory.appendingPathComponent("vit-selection-\(UUID().uuidString)")
    let device = RuntimeDevice(backend: "vulkan", vendor: 0x1002, device: 0x15bf, name: "Radeon 780M", driverName: "radv", driverVersion: 1,
                               uuid: Array(repeating: 3, count: 16))

    @Test func eachFileGetsItsOwnSelfTest() throws {
        defer { try? FileManager.default.removeItem(at: dir) }
        let files = dir.appendingPathComponent("models/eye")
        try FileManager.default.createDirectory(at: files, withIntermediateDirectories: true)
        let good = files.appendingPathComponent("eye-a.ant"), bad = files.appendingPathComponent("eye-b.ant")
        try Data(repeating: 1, count: 64).write(to: good)
        try Data(repeating: 2, count: 96).write(to: bad)
        let gpu = RuntimePolicy.Entry(id: "g", backend: .init("vulkan"), numerics: .approximate, tolerance: 0.999, evidence: "e.md")
        let policy = RuntimePolicy(preferences: [.init(deviceClass: .init(id: "c", vendor: 0x1002), entries: [gpu, .antCPU])])
        let selection = AntGPUSelection(policy: policy, model: "eye", revision: "v1", sdk: "6.0.1", cacheRoot: dir)
        var checked: [String] = []
        func load(_ file: URL, _ verdict: RuntimeCheck) -> String? {
            let s = RuntimeSelect.run(ViTGPU.setup(path: file.path, selection: selection), policy: policy, device: device, faults: .init(),
                                      open: { $0.id }, check: { e, _ in
                                          if e.id == "g" { checked.append(file.lastPathComponent) }
                                          return e.id == "g" ? verdict : .passed
                                      }, close: { _ in })
            if case .selected(let e, _, _) = s { return e.id }
            return nil
        }
        #expect(load(good, .passed) == "g")
        #expect(load(bad, .mismatch("x")) == "ant-cpu", "the other file runs its own self-test, which fails")
        #expect(load(good, .mismatch("not run")) == "g", "the first file's pass is still kept")
        #expect(checked == ["eye-a.ant", "eye-b.ant"])
    }

    /// A GPU open that stops answering (a device creation or a shader build that never returns) leaves the CPU kernels
    /// serving once the open's deadline passes, and later loads pass the entry over without opening it again.
    @Test func anOpenPastItsDeadlineLeavesTheCPUKernelsServing() throws {
        defer { try? FileManager.default.removeItem(at: dir) }
        let file = dir.appendingPathComponent("models/vit/vit.antk")
        try FileManager.default.createDirectory(at: file.deletingLastPathComponent(), withIntermediateDirectories: true)
        try Data(repeating: 1, count: 64).write(to: file)
        let gpu = RuntimePolicy.Entry(id: "g", backend: .init("vulkan"), numerics: .approximate, tolerance: 0.999, evidence: "e.md")
        let policy = RuntimePolicy(preferences: [.init(deviceClass: .init(id: "c", vendor: 0x1002), entries: [gpu, .antCPU])])
        let selection = AntGPUSelection(policy: policy, model: "vit", revision: "v1", sdk: "6.0.1", cacheRoot: dir)
        ViTGPU.openSeconds = 0.5
        defer { ViTGPU.openSeconds = RuntimeSelect.openSeconds }
        let hung = DispatchSemaphore(value: 0)
        defer { hung.signal() }
        final class Opens: @unchecked Sendable { let lock = NSLock(); var n = 0 }
        let opens = Opens()
        func load() -> (String?, Double) {
            let t0 = Date()
            let s = RuntimeSelect.run(ViTGPU.setup(path: file.path, selection: selection), policy: policy, device: device, faults: .init(),
                                      open: { e -> String in
                                          if e.id == "g" { opens.lock.withLock { opens.n += 1 }; _ = hung.wait(timeout: .now() + 6) }
                                          return e.id
                                      }, check: { _, _ in .passed }, close: { _ in })
            if case .selected(let e, _, _) = s { return (e.id, Date().timeIntervalSince(t0)) }
            return (nil, Date().timeIntervalSince(t0))
        }
        let (first, seconds) = load()
        #expect(first == "ant-cpu" && seconds < 3, "selected \(first ?? "none") after \(seconds)s")
        let (second, _) = load()
        #expect(second == "ant-cpu")
        #expect(opens.lock.withLock { opens.n } == 1, "a later load opened the hung entry again")
    }

    /// A self-test left running past its deadline never runs the CPU model while a request holds it: its CPU side waits
    /// for the request's turn (the model's thread pool takes one caller at a time). The crash guard's marker, kept until
    /// the self-test returns, shows whether it got through while the turn was held.
    @Test(.enabled(if: Self.gpu != nil)) func aSelfTestPastItsDeadlineWaitsForTheRequestsTurn() throws {
        defer { try? FileManager.default.removeItem(at: dir) }
        let files = dir.appendingPathComponent("models/vit")
        try FileManager.default.createDirectory(at: files, withIntermediateDirectories: true)
        let file = files.appendingPathComponent("tiny_vit.antk")
        try FileManager.default.copyItem(at: Self.tinyViT, to: file)
        let gpu = RuntimePolicy.Entry(id: "g", backend: .init("vulkan"), numerics: .approximate, tolerance: 0.5, evidence: "e.md")
        let policy = RuntimePolicy(preferences: [.init(deviceClass: .init(id: "c", vendor: Self.gpu!.vendor), entries: [gpu, .antCPU])])
        let selection = AntGPUSelection(policy: policy, model: "tiny-vit", revision: "v1", sdk: "6.0.1", cacheRoot: dir)
        ViTGPU.checkSeconds = 0
        defer { ViTGPU.checkSeconds = 60 }
        let shared = ViTRunner.Shared(try ViTModel(path: file.path, threads: 1))
        // A request holds the model's turn from before selection starts, so the self-test can't reach its CPU side first.
        let held = DispatchSemaphore(value: 0), release = DispatchSemaphore(value: 0), released = DispatchSemaphore(value: 0)
        final class Holder: @unchecked Sendable { let shared: ViTRunner.Shared; init(_ s: ViTRunner.Shared) { shared = s } }
        let holder = Holder(shared)
        Thread.detachNewThread {
            holder.shared.running.withLock { _ in
                held.signal()
                _ = release.wait(timeout: .now() + 60)
            }
            released.signal()
        }
        held.wait()
        let g = ViTRunner.selectGPU(shared, path: file.path, selection: selection)
        #expect(g == nil, "past its deadline the self-test leaves the CPU kernels serving")
        let selectionDir = try #require(RuntimeSelect.directory(cacheRoot: dir))
        let markers = { (try? FileManager.default.contentsOfDirectory(atPath: selectionDir.path))?.filter { $0.hasPrefix("opening-") } ?? [] }
        // The marker stays until the self-test returns, which it can't while the turn is held.
        Thread.sleep(forTimeInterval: 1)
        #expect(!markers().isEmpty, "the self-test ran the CPU model while a request held it")
        release.signal()
        released.wait()
        let until = Date().addingTimeInterval(30)
        while !markers().isEmpty, Date() < until { Thread.sleep(forTimeInterval: 0.02) }
        #expect(markers().isEmpty, "the self-test finishes once the request's turn is free")
    }

    /// An open left past its deadline holds the model it opens: when it returns after the load's own references are
    /// gone, it still reads a live model, never a freed one.
    @Test(.enabled(if: Self.gpu != nil)) func anOpenLeftPastItsDeadlineStillReadsALiveModel() throws {
        defer { try? FileManager.default.removeItem(at: dir) }
        let files = dir.appendingPathComponent("models/vit")
        try FileManager.default.createDirectory(at: files, withIntermediateDirectories: true)
        let file = files.appendingPathComponent("tiny_vit.antk")
        try FileManager.default.copyItem(at: Self.tinyViT, to: file)
        let gpu = RuntimePolicy.Entry(id: "g", backend: .init("vulkan"), numerics: .approximate, tolerance: 0.5, evidence: "e.md")
        let policy = RuntimePolicy(preferences: [.init(deviceClass: .init(id: "c", vendor: Self.gpu!.vendor), entries: [gpu, .antCPU])])
        let selection = AntGPUSelection(policy: policy, model: "tiny-vit", revision: "v1", sdk: "6.0.1", cacheRoot: dir)
        ViTGPU.openSeconds = 0.3
        defer { ViTGPU.openSeconds = RuntimeSelect.openSeconds }
        final class Seen: @unchecked Sendable { var functions: [String] = [] }
        let release = DispatchSemaphore(value: 0), done = DispatchSemaphore(value: 0), seen = Seen()
        weak var held: ViTModel?
        var want: [String] = []
        do {
            let model = try ViTModel(path: file.path, threads: 1)
            want = model.functions.map(\.name)
            held = model
            let g = ViTGPU.select(model: model, path: file.path, selection: selection, cpu: { _, _, _ in [:] }, open: { m, _ in
                // Bounded, so an open that selection waits on (no deadline) fails the test rather than hanging it.
                _ = release.wait(timeout: .now() + 8)
                seen.functions = m.functions.map(\.name)
                done.signal()
                throw InferenceError.sessionUnavailable("left past its deadline")
            })
            #expect(g == nil, "past its deadline the open leaves the CPU kernels serving")
        }
        #expect(held != nil, "the load's references are gone, and the abandoned open holds the model")
        release.signal()
        #expect(done.wait(timeout: .now() + 10) == .success)
        #expect(seen.functions == want && !want.isEmpty)
    }

    static let gpu = (try? GPUDevice.list().get())?.first { $0.unsupported == nil && !$0.cpu }
    static let tinyViT = URL(fileURLWithPath: #filePath).deletingLastPathComponent().deletingLastPathComponent()
        .appendingPathComponent("Fixtures/ant/tiny_vit.antk")
}
#endif
