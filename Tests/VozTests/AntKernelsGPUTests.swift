#if canImport(AntKernels) && canImport(CAntGPU) && (os(Linux) || os(Android) || os(Windows)) && (arch(arm64) || arch(x86_64))
import AntKernels
import AudioIO
import CAntGPU
import Foundation
import Testing
import TestSupport
@testable import Inference
@testable import Voz

/// Voz on a GPU the policy names gives the CPU kernels' transcript, and so does every failure on the way: a GPU lost
/// mid-recording hands its windows to the CPU kernels, and one that fails its self-test never takes a window. Needs the
/// Ant Kernels' files in VOZ_MODEL_DIR, a speech clip in VOZ_CLIP and a GPU the exact kernels run on.
@Suite(.serialized, .isolatedSelection, .enabled(if: ProcessInfo.processInfo.environment["VOZ_MODEL_DIR"] != nil
                                 && ProcessInfo.processInfo.environment["VOZ_CLIP"] != nil
                                 && ((try? GPUDevice.list().get()) ?? []).contains { $0.unsupported == nil && !$0.cpu }))
struct AntKernelsGPUTests {
    static let env = ProcessInfo.processInfo.environment

    /// Sets or, with nil, removes an environment variable. Windows has no setenv; its _putenv_s removes a variable set
    /// to "".
    static func setEnv(_ name: String, _ value: String?) {
        #if os(Windows)
        _ = _putenv_s(name, value ?? "")
        #else
        if let value { setenv(name, value, 1) } else { unsetenv(name) }
        #endif
    }

    /// A policy running vulkan.exact on every GPU vendor, batches of 4, judged as the catalog judges it.
    static let gpuPolicy = RuntimePolicy(preferences: [0x1002, 0x10de, 0x8086, 0x5143, 0x13b5, 0x144d, 0x14e4].map { vendor -> RuntimePolicy.Preference in
        .init(deviceClass: .init(id: "test-\(String(vendor, radix: 16))", vendor: UInt32(vendor)),
              entries: [VozModel.vulkanExact(layout: .init(batch: 4), state: .on, evidence: "test"), .antCPU])
    }, gate: "test")

    /// The model's files.
    static let gpuDirectory: URL = {
        let fm = FileManager.default, from = URL(fileURLWithPath: env["VOZ_MODEL_DIR"]!)
        let to = fm.temporaryDirectory.appendingPathComponent("voz-gpu-\(UInt32.random(in: 0...UInt32.max))")
        try! fm.createDirectory(at: to.appendingPathComponent("ant"), withIntermediateDirectories: true)
        for name in try! fm.contentsOfDirectory(atPath: from.path) where name != "ant" {
            try! fm.createSymbolicLink(at: to.appendingPathComponent(name), withDestinationURL: from.appendingPathComponent(name))
        }
        try! fm.createSymbolicLink(at: to.appendingPathComponent(VozModel.encoderCPU), withDestinationURL: from.appendingPathComponent(VozModel.encoderCPU))
        return to
    }()

    /// The clip and the CPU kernels' transcript of it, once.
    actor Reference {
        static let shared = Reference()
        private var value: ([Float], String)?
        func get() async throws -> ([Float], String) {
            if let value { return value }
            let samples = try await AudioIO.decode(path: env["VOZ_CLIP"]!, sampleRate: 16_000)
            // An empty policy: the CPU kernels, whatever VOZ_GPU_POLICY says.
            let voz = try VozModel.$runtimePolicyOverride.withValue(RuntimePolicy()) {
                try Voz(modelDirectory: URL(fileURLWithPath: env["VOZ_MODEL_DIR"]!))
            }
            let text = try await voz.transcribe(samples: samples).text
            value = (samples, text)
            return (samples, text)
        }
    }

    /// Where the last transcribe() encoded its windows (Voz.windowPlacements).
    nonisolated(unsafe) static var placements: String?

    /// The transcript and the backends the run recorder saw. The GPU opens in the background; `waitForGPU` has the engine
    /// wait for it, so the GPU takes the transcription's windows.
    func transcribe(waitForGPU: Bool = true) async throws -> (String, [String], String) {
        let (samples, cpu) = try await Reference.shared.get()
        let wait = GPUOpen.waitSeconds
        GPUOpen.waitSeconds = waitForGPU ? 300 : 0
        defer { GPUOpen.waitSeconds = wait }
        let voz = try VozModel.$runtimePolicyOverride.withValue(Self.gpuPolicy) {
            try Voz(modelDirectory: Self.gpuDirectory)
        }
        let recorder = RunRecorder()
        let text = try await InferenceContext.$runRecorder.withValue(recorder) { try await voz.transcribe(samples: samples).text }
        Self.placements = await voz.windowPlacements
        return (text, recorder.recorded.compactMap(\.backend), cpu)
    }

    @Test func theGPUGivesTheCPUKernelsTranscript() async throws {
        let (text, backends, cpuText) = try await transcribe()
        #expect(text == cpuText)
        // The decode step stays on the CPU kernels, so the CPU shows up as well.
        #expect(backends.contains { $0.hasPrefix("GPU") })
        // Opened before the transcription: the GPU encoded every window.
        let placements = try #require(Self.placements)
        #expect(placements.hasPrefix("0-") && placements.hasSuffix(" gpu-vulkan-exact") && !placements.contains(","), "\(placements)")
    }

    /// A window encodes to the same bits alone and gathered into one call with seven others, so recordings transcribed
    /// at the same time can share the GPU's calls (Voz's WindowQueue) and keep the transcript each gets alone.
    @Test func aWindowEncodesToTheSameBitsAloneAndInAFullBatch() async throws {
        let (samples, _) = try await Reference.shared.get()
        let directory = try ModelLayout.antKernels.resolve(Self.gpuDirectory)
        let assets = try ModelLayout.antKernels.assets(directory)
        let policy = RuntimePolicy(preferences: Self.gpuPolicy.preferences.map {
            .init(deviceClass: $0.deviceClass, entries: [VozModel.vulkanExact(layout: .init(batch: 8), state: .on, evidence: "test"), .antCPU])
        }, gate: "test")
        let plan = try #require(VozModel.$runtimePolicyOverride.withValue(policy) { AntEncoders.gpuPlan(directory: directory) })
        let ant = try #require(try AntEncoders.open(directory: directory, configuration: assets.configuration, gpu: plan))
        let slot = try #require(ant.gpuSlot)
        #expect(slot.wait(seconds: 300))
        let gpu = try #require(ant.gpu)
        // Eight windows of the clip, 3s to 10s, from different starts.
        let windows: [[Float]] = (0..<8).map { i in
            let length = min(samples.count, 16_000 * (3 + i)), start = (i * 7_919) % max(1, samples.count - length + 1)
            return Array(samples[start..<(start + length)])
        }
        let features = windows.map { ReferenceMel.features($0) }
        let keys = zip(windows, features).map { w, f in min((w.count + 1279) / 1280, ConformerGPU.frames(melFrames: f.frames)) }
        let alone = try features.indices.map { try gpu.encode(feats: features[$0].feats, n: features[$0].frames, keys: keys[$0]) }
        let together = try await withThrowingTaskGroup(of: (Int, [Float]).self) { group in
            for i in features.indices {
                group.addTask { (i, try gpu.encode(feats: features[i].feats, n: features[i].frames, keys: keys[i])) }
            }
            var out = [[Float]](repeating: [], count: features.count)
            for try await (i, p) in group { out[i] = p }
            return out
        }
        for i in features.indices { #expect(alone[i].map(\.bitPattern) == together[i].map(\.bitPattern), "window \(i)") }
    }

    /// Sixteen windows in one call encode to the bits each gets alone. On a slow GPU that call is the longest submission
    /// Voz makes: on a Ryzen 9950X3D's Radeon (RADV) sixteen windows take 4s, and amdgpu resets a graphics queue whose
    /// job outlives 2s, signaling its fence as if it had finished. The call goes in submissions short enough to finish.
    @Test func aCallOfSixteenWindowsEncodesToTheBitsEachGetsAlone() async throws {
        let (samples, _) = try await Reference.shared.get()
        try await Self.withSelectionDirectory { _ in
            let directory = try ModelLayout.antKernels.resolve(Self.gpuDirectory)
            let assets = try ModelLayout.antKernels.assets(directory)
            let policy = RuntimePolicy(preferences: Self.gpuPolicy.preferences.map {
                .init(deviceClass: $0.deviceClass, entries: [VozModel.vulkanExact(layout: .init(batch: 16), state: .on, evidence: "test"), .antCPU])
            }, gate: "test")
            let plan = try #require(VozModel.$runtimePolicyOverride.withValue(policy) { AntEncoders.gpuPlan(directory: directory) })
            let ant = try #require(try AntEncoders.open(directory: directory, configuration: assets.configuration, gpu: plan))
            let slot = try #require(ant.gpuSlot)
            #expect(slot.wait(seconds: 300))
            let encoder = try #require(ant.gpu)
            let gpu = try #require(encoder.gpu as? ConformerGPU)
            let stride = encoder.melFrames, mels = encoder.mels, width = gpu.outWidth, rows = ConformerGPU.frames(melFrames: stride)
            let windows: [[Float]] = (0..<16).map { i in
                let length = min(samples.count, 16_000 * (3 + i % 8)), start = (i * 23_757) % max(1, samples.count - length + 1)
                return Array(samples[start..<(start + length)])
            }
            let features = windows.map { ReferenceMel.features($0) }
            let keys = zip(windows, features).map { w, f in min((w.count + 1279) / 1280, ConformerGPU.frames(melFrames: f.frames)) }
            /// The windows `ws` in one call: each window's own rows of projections.
            func encode(_ ws: [Int]) throws -> [[Float]] {
                var input = [Float](repeating: 0, count: ws.count * stride * mels)
                for (k, w) in ws.enumerated() { input.replaceSubrange((k * stride * mels)..<(k * stride * mels + features[w].feats.count), with: features[w].feats) }
                var out = [Float](repeating: 0, count: ws.count * rows * width)
                try input.withUnsafeBufferPointer { f in
                    try out.withUnsafeMutableBufferPointer { o in
                        try gpu.encodeBatch(features: f.baseAddress!, melFrames: stride, n: ws.map { features[$0].frames }, keys: ws.map { keys[$0] },
                                            out: o.baseAddress!, checks: false, started: nil)
                    }
                }
                return ws.indices.map { k in Array(out[(k * rows * width)..<(k * rows * width + ConformerGPU.frames(melFrames: features[ws[k]].frames) * width)]) }
            }
            let alone = try features.indices.map { try encode([$0])[0] }
            let together = try encode(Array(features.indices))
            for i in features.indices { #expect(alone[i].map(\.bitPattern) == together[i].map(\.bitPattern), "window \(i)") }
        }
    }

    /// A submission whose fence signals before it ran to its end (a driver that reset the queue under it) fails its
    /// batch like a lost device: its windows go to the CPU kernels, never as the zeros or stale rows left in the output.
    @Test func aSubmissionThatDidNotRunToItsEndHandsItsWindowsToTheCPU() async throws {
        _ = try await Reference.shared.get()
        try await Self.withSelectionDirectory { _ in
            // Past the self-test's two runs and two batches.
            ag_inject(Int32(AG_DROPPED), 4)
            defer { ag_inject(0, 0) }
            let (text, backends, cpuText) = try await transcribe()
            #expect(text == cpuText)
            #expect(backends.contains { $0.hasPrefix("GPU") })
            #expect(backends.contains { $0.hasPrefix("CPU") })
        }
    }

    @Test func aWindowUnderTheGPUsFewestFramesIsEncodedOnTheCPU() async throws {
        // 0.3s: 31 mel frames, 4 encoder frames, under ConformerGPU.minFrames. The CPU kernels run their small-row
        // products there, which the GPU kernels don't implement, so a CPU encoder takes the window.
        let (samples, _) = try await Reference.shared.get()
        let short = Array(samples.prefix(4_800))
        let cpu = try VozModel.$runtimePolicyOverride.withValue(RuntimePolicy()) {
            try Voz(modelDirectory: URL(fileURLWithPath: Self.env["VOZ_MODEL_DIR"]!))
        }
        let cpuText = try await cpu.transcribe(samples: short).text
        let wait = GPUOpen.waitSeconds
        GPUOpen.waitSeconds = 300
        defer { GPUOpen.waitSeconds = wait }
        let voz = try VozModel.$runtimePolicyOverride.withValue(Self.gpuPolicy) {
            try Voz(modelDirectory: Self.gpuDirectory)
        }
        let text = try await voz.transcribe(samples: short).text
        let placements = try #require(await voz.windowPlacements)
        #expect(text == cpuText)
        #expect(placements.hasSuffix(" cpu-short") && !placements.contains("gpu-"), "\(placements)")
    }

    /// A selection directory of the test's own while `body` runs: a run-time failure is kept with the self-test
    /// results, and must not reach the host's own cache or the tests after this one.
    static func withSelectionDirectory<T>(_ body: (URL) async throws -> T) async rethrows -> T {
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent("voz-selection-\(UInt32.random(in: 0...UInt32.max))")
        defer { try? FileManager.default.removeItem(at: dir) }
        return try await RuntimeSelect.$selectionDirectoryOverride.withValue(dir.path) { try await body(dir) }
    }

    @Test func aGPULostMidRecordingHandsItsWindowsToTheCPU() async throws {
        _ = try await Reference.shared.get()
        try await Self.withSelectionDirectory { _ in
            // Past the self-test's two runs and two batches.
            ag_inject(Int32(AG_DEVICE_LOST), 4)
            defer { ag_inject(0, 0) }
            let (text, backends, cpuText) = try await transcribe()
            #expect(text == cpuText)
            #expect(backends.contains { $0.hasPrefix("GPU") })
            #expect(backends.contains { $0.hasPrefix("CPU") })
        }
    }

    /// The GPU entry's kept self-test result, once `ready` holds for it (the run-time failure is kept on a thread of its
    /// own).
    static func kept(in dir: URL, until ready: (RuntimeSelfTestCache.Record) -> Bool) async throws -> RuntimeSelfTestCache.Record? {
        let until = Date(timeIntervalSinceNow: 30)
        while true {
            let cache = RuntimeSelfTestCache(url: dir.appendingPathComponent("selftest.json"), sdk: VozModel.sdkVersion)
            let r = cache.entries.first { $0.key.contains("|vulkan.exact|") }?.value
            if let r, ready(r) { return r }
            if Date() > until {
                print("selection directory \(dir.path): \((try? String(contentsOf: dir.appendingPathComponent("selftest.json"), encoding: .utf8)) ?? "no selftest.json")")
                return r
            }
            try await Task.sleep(nanoseconds: 50_000_000)
        }
    }

    /// A GPU lost at run time doesn't serve its kept pass to the next engine: the next one tests it again and runs on it,
    /// and after a second loss the engines after that leave it off.
    @Test func aGPULostAtRunTimeIsTestedAgainThenPassedOver() async throws {
        _ = try await Reference.shared.get()
        try await Self.withSelectionDirectory { dir in
            ag_inject(Int32(AG_DEVICE_LOST), 4)
            let (first, _, cpuText) = try await transcribe()
            ag_inject(0, 0)
            #expect(first == cpuText)
            let lost = try await Self.kept(in: dir) { $0.runFailures == 1 }
            #expect(lost?.runFailures == 1 && lost?.loads == RuntimeSelfTestCache.recheckEvery, "\(String(describing: lost))")
            // The next engine tests the GPU again, passes and runs on it.
            let (second, backends2, _) = try await transcribe()
            #expect(second == cpuText)
            #expect(backends2.contains { $0.hasPrefix("GPU") })
            let retested = try await Self.kept(in: dir) { $0.loads == 0 }
            #expect(retested?.passed == true && retested?.loads == 0 && retested?.runFailures == 1, "\(String(describing: retested))")
            ag_inject(Int32(AG_DEVICE_LOST), 4)
            _ = try await transcribe()
            ag_inject(0, 0)
            let twice = try await Self.kept(in: dir) { $0.runFailures == 2 }
            #expect(twice?.passed == false && twice?.runFailures == 2, "\(String(describing: twice))")
            let (fourth, backends4, _) = try await transcribe()
            #expect(fourth == cpuText)
            #expect(!backends4.contains { $0.hasPrefix("GPU") })
        }
    }

    @Test func aGPUThatStallsHandsItsWindowsToTheCPU() async throws {
        _ = try await Reference.shared.get()
        try await Self.withSelectionDirectory { _ in
            // A submission that never completes, past the self-test's two runs and two batches: the watchdog gives up on it
            // after 1s instead of 12s, and the CPU kernels encode its windows and every later one.
            let limit = GPUEncoder.stallSeconds
            GPUEncoder.stallSeconds = 1
            ag_inject(Int32(AG_STALL), 4)
            defer { ag_inject(0, 0); GPUEncoder.stallSeconds = limit }
            let t0 = Date()
            let (text, backends, cpuText) = try await transcribe()
            #expect(text == cpuText)
            #expect(backends.contains { $0.hasPrefix("GPU") })
            #expect(backends.contains { $0.hasPrefix("CPU") })
            // Without the watchdog the batch would wait out the injected stall's 10 minutes.
            #expect(Date().timeIntervalSince(t0) < 300)
        }
    }

    @Test func aGPUWhoseCompilerDoesNotFinishLeavesTheCPUKernelsEncoding() async throws {
        _ = try await Reference.shared.get()
        try await Self.withSelectionDirectory { _ in
            // One module's compile held for 150s, longer than a transcription on the CPU kernels: the transcription doesn't wait
            // for it, the CPU kernels encode every window, and an engine made while that open has run past its 1s doesn't
            // start another beside it.
            let seconds = GPUOpen.seconds
            GPUOpen.seconds = 1
            Self.setEnv("AG_SLOW_BUILD", "glu:150000")
            defer {
                Self.setEnv("AG_SLOW_BUILD", nil)
                GPUOpen.seconds = seconds
                // The held open finishes and is dropped before the next test.
                GPUOpen.waitForAll(seconds: 300)
            }
            let t0 = Date()
            let (text, backends, cpuText) = try await transcribe(waitForGPU: false)
            #expect(text == cpuText)
            #expect(!backends.contains { $0.hasPrefix("GPU") })
            // The GPU slots' windows went to the CPU kernels while it opened.
            #expect(Self.placements?.contains("cpu-opening") == true && Self.placements?.contains("gpu-") == false, "\(Self.placements ?? "none")")
            #expect(Date().timeIntervalSince(t0) < 140)
            // A fast CPU transcribes before the open reaches its 1s: wait for it there. The compile holds it for 150s.
            let held = Date(timeIntervalSinceNow: 120)
            while GPUOpen.unusable == nil, Date() < held { try await Task.sleep(nanoseconds: 50_000_000) }
            #expect(GPUOpen.unusable != nil)
            let (again, backends2, _) = try await transcribe(waitForGPU: false)
            #expect(again == cpuText)
            #expect(!backends2.contains { $0.hasPrefix("GPU") })
        }
    }

    @Test func aGPUThatFailsItsSelfTestNeverTakesAWindow() async throws {
        _ = try await Reference.shared.get()
        try await Self.withSelectionDirectory { _ in
            ag_inject(Int32(AG_NONFINITE), 0)
            defer { ag_inject(0, 0) }
            let (text, backends, cpuText) = try await transcribe()
            #expect(text == cpuText)
            #expect(!backends.contains { $0.hasPrefix("GPU") })
        }
    }

    @Test func aGPUThatFailsToOpenKeepsTheCPUKernels() async throws {
        _ = try await Reference.shared.get()
        try await Self.withSelectionDirectory { _ in
            ag_inject(Int32(AG_COMPILE), 0)
            defer { ag_inject(0, 0) }
            let (text, backends, cpuText) = try await transcribe()
            #expect(text == cpuText)
            #expect(!backends.contains { $0.hasPrefix("GPU") })
        }
    }

    /// An app that quits while the default pick's GPU is opening, or soon after it opened, exits cleanly. Each run is a
    /// child process, this test binary running exitsWhileTheGPUOpens, on a fresh install: no self-test result or
    /// compiled pipeline kept, so the GPU lists, compiles and self-tests from scratch. Even runs exit 0 to 3.6s after
    /// the load (densest in the first 100ms, the first builds), during the open, with the driver's own shader cache
    /// empty too, so its compiler runs for the first time; odd runs wait for the GPU to open first, as a benchmark does,
    /// then exit as long after.
    @Test(.enabled(if: ProcessInfo.processInfo.environment["VOZ_EXIT_AFTER_MS"] == nil))
    func quittingWhileTheGPUOpensExitsCleanly() throws {
        let fm = FileManager.default
        let root = fm.temporaryDirectory.appendingPathComponent("voz-exit-\(UInt32.random(in: 0...UInt32.max))")
        defer { try? fm.removeItem(at: root) }
        for run in 0..<20 {
            var environment = Self.env
            let after = [0, 20, 50, 100, 200, 400, 800, 1600, 2400, 3600][run / 2]
            environment["VOZ_EXIT_AFTER_MS"] = String(after)
            environment["VOZ_GPU_WAIT_SECONDS"] = run % 2 == 1 ? "120" : nil
            environment["DAL_SELECTION_DIR"] = root.appendingPathComponent("selection-\(run)").path
            environment["VOZ_GPU_CACHE_DIR"] = root.appendingPathComponent("pipelines-\(run)").path
            // Where NVIDIA's and Mesa's drivers keep their compiled shaders.
            if run % 2 == 0 { environment["XDG_CACHE_HOME"] = root.appendingPathComponent("cache-\(run)").path }
            let log = root.appendingPathComponent("child-\(run).log")
            try fm.createDirectory(at: root, withIntermediateDirectories: true)
            fm.createFile(atPath: log.path, contents: nil)
            let child = Process()
            child.executableURL = URL(fileURLWithPath: CommandLine.arguments[0])
            child.arguments = ["--testing-library", "swift-testing", "--filter", "exitsWhileTheGPUOpens"]
            child.environment = environment
            child.standardOutput = FileHandle.nullDevice
            child.standardError = try FileHandle(forWritingTo: log)
            try child.run()
            child.waitUntilExit()
            let clean = child.terminationReason == .exit && child.terminationStatus == 0
            let output = String(decoding: (try? Data(contentsOf: log)) ?? Data(), as: UTF8.self).split(separator: "\n").suffix(60)
            let when = "\(after)ms after the load\(run % 2 == 1 ? " and the GPU's open" : "")"
            #expect(clean, Comment(rawValue: "run \(run), exit \(when): \(child.terminationReason == .exit ? "status" : "signal") "
                                   + "\(child.terminationStatus)\n" + output.joined(separator: "\n")))
        }
    }

    /// An app that quits while a pipeline builds waits for that build, not for the exit's 10s cap: the build that finishes
    /// during the exit doesn't block on the exit. conv's build is held for 2s and the child quits 0.5s after the load,
    /// on a fresh install.

    @Test(.enabled(if: ProcessInfo.processInfo.environment["VOZ_EXIT_AFTER_MS"] == nil))
    func quittingDuringABuildWaitsForTheBuildNotTheCap() throws {
        let fm = FileManager.default
        let root = fm.temporaryDirectory.appendingPathComponent("voz-exit-build-\(UInt32.random(in: 0...UInt32.max))")
        defer { try? fm.removeItem(at: root) }
        try fm.createDirectory(at: root, withIntermediateDirectories: true)
        var environment = Self.env
        environment["VOZ_EXIT_AFTER_MS"] = "500"
        environment["AG_SLOW_BUILD"] = "conv:2000"
        environment["DAL_SELECTION_DIR"] = root.appendingPathComponent("selection").path
        environment["VOZ_GPU_CACHE_DIR"] = root.appendingPathComponent("pipelines").path
        let child = Process()
        child.executableURL = URL(fileURLWithPath: CommandLine.arguments[0])
        child.arguments = ["--testing-library", "swift-testing", "--filter", "exitsWhileTheGPUOpens"]
        child.environment = environment
        child.standardOutput = FileHandle.nullDevice
        child.standardError = FileHandle.nullDevice
        let took = try ContinuousClock().measure {
            try child.run()
            child.waitUntilExit()
        }
        #expect(child.terminationReason == .exit && child.terminationStatus == 0)
        #expect(took < .seconds(8), "the child took \(took) to quit during a 2s build")
    }

    /// The child of quittingWhileTheGPUOpensExitsCleanly: Voz on the default pick, held as an app holds it, then exit
    /// after VOZ_EXIT_AFTER_MS.
    @Test(.enabled(if: ProcessInfo.processInfo.environment["VOZ_EXIT_AFTER_MS"] != nil))
    func exitsWhileTheGPUOpens() throws {
        let voz = try Voz(modelDirectory: URL(fileURLWithPath: Self.env["VOZ_MODEL_DIR"]!))
        withExtendedLifetime(voz) {
            Thread.sleep(forTimeInterval: Double(Self.env["VOZ_EXIT_AFTER_MS"].flatMap(UInt32.init) ?? 0) / 1000)
            exit(0)
        }
    }
}
#endif
