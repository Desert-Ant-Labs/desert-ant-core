#if canImport(CAntCUDAFake) && !os(Android)
import CAntCUDAFake
import CAntCUDAShim
import Foundation
import Testing
import TestSupport
@testable import Inference
@testable import Title

/// Title's CUDA backend on the fake libantcuda.so: selection by the runtime policy, the self-test against the CPU
/// kernels' reply, and every failure the library can return, each one ending on the CPU kernels without a crash.
@Suite(.serialized, .isolatedSelection, .usesFakeCUDA) final class TitleCUDATests {
    static let prompt = [11, 22, 33, 44]

    /// This test's selection directory: kept results never carry over from another test, wherever the model path
    /// points (/models is writable on some hosts).
    let selection = FileManager.default.temporaryDirectory.appendingPathComponent("title-cuda-\(UUID().uuidString)")
    deinit { try? FileManager.default.removeItem(at: selection) }

    /// A handle on the fake in `mode`.
    static func fake(_ mode: Int32) throws -> TitleCUDALibrary {
        acs_fake_set(mode)
        var h: OpaquePointer?
        let (r, text) = titleWithError { acs_open_resolver(acs_fake_resolve, nil, &h, $0, $1) }
        guard r == 0, let h else { throw TitleCUDAError.refused(status: UInt32(bitPattern: r), message: text) }
        return TitleCUDALibrary(handle: h)
    }

    /// The fake's reply: what the CPU kernels would write in a real run.
    static func reference(_ prompt: [Int] = prompt, max: Int = TitleCUDA.selfTestTokens) -> (tokens: [Int], stopped: Bool) {
        var out = [Int32](repeating: 0, count: max)
        var stopped: Int32 = 0
        let p = prompt.map(Int32.init)
        var stop: Int32 = 0
        let n = acs_fake_reply(p, Int32(p.count), Int32(max), &stop, 1, &out, &stopped)
        return (out.prefix(Int(n)).map(Int.init), stopped != 0)
    }

    /// The compiled policy with cuda.q4 turned on for `deviceClass`.
    static func on(_ deviceClass: RuntimePolicy.DeviceClass = .init(id: "nvidia-rtx5090", vendor: 0x10de, nameContains: "RTX 5090"))
        -> RuntimePolicy
    {
        RuntimePolicy(preferences: [.init(deviceClass: deviceClass, entries: [TitleModel.cudaQ4(state: .on), .antCPU])], fallback: .antCPU)
    }

    /// Whether `policy` turns a CUDA entry on anywhere.
    static func cudaOn(_ policy: RuntimePolicy) -> Bool {
        policy.preferences.contains { $0.entries.contains { $0.backend.id == "cuda" && $0.state == .on } }
    }

    /// `build`: the library build the fake reports, else its default.
    func select(_ policy: RuntimePolicy, mode: Int32, reference: (() throws -> (tokens: [Int], stopped: Bool))? = nil,
                loads: UnsafeMutablePointer<Int>? = nil, build: String? = nil) -> TitleCUDA? {
        TitleCUDA.select(policy: policy, path: "/models/title/ant/title.antk", context: 0, selfTestPrompt: Self.prompt,
                         reference: reference ?? { Self.reference() },
                         library: {
                             loads?.pointee += 1
                             let lib = try Self.fake(mode)
                             if let build { acs_fake_set_build(build) }
                             return lib
                         }, selection: selection)
    }

    /// The compiled policy turns cuda.q4 on for the RTX 5090 class alone, with its gate evidence, ahead of vulkan.float.
    /// Apple platforms compile the Metal policy: no CUDA entry, and the library never loads.
    @Test func theCompiledPolicyRunsCUDAOnTheGatedClassOnly() throws {
        let p = TitleModel.runtimePolicy
        #if canImport(Metal)
        #expect(!Self.cudaOn(p))
        var loads = 0
        #expect(select(p, mode: Int32(ACS_FAKE_OK), loads: &loads) == nil)
        #expect(loads == 0)
        #else
        let on = p.preferences.filter { $0.entries.contains { $0.backend.id == "cuda" && $0.state == .on } }
        #expect(on.map(\.deviceClass.id) == ["nvidia-rtx5090"])
        #expect(on.first?.entries.map(\.id) == ["cuda.q4", "vulkan.float", "ant-cpu"])
        #expect(on.first?.entries.first?.evidence == "docs/notes/title-cuda/rtx5090.md")
        // The fake's first device is an RTX 5090: the compiled policy opens CUDA there once its self-test holds.
        let gpu = try #require(select(p, mode: Int32(ACS_FAKE_OK)))
        #expect(gpu.device.name.contains("RTX 5090"))
        gpu.close()
        #endif
    }

    @Test func anEntryThatIsOnRunsAfterItsSelfTest() throws {
        let gpu = try #require(select(Self.on(), mode: Int32(ACS_FAKE_OK)))
        #expect(acs_fake_last_device() == 0)
        #expect(gpu.device.name == "NVIDIA GeForce RTX 5090")
        #expect(String(cString: acs_fake_last_weights()) == "/models/title/ant/title.antk")
        let p = [5, 6, 7]
        let g = try gpu.generate(prompt: p, maxTokens: 96)
        #expect(g.tokens == Self.reference(p, max: 96).tokens)
        gpu.close()
        #expect(acs_fake_decoder_closes() == 1)
    }

    /// A kept pass is the libantcuda.so build's that passed it: another build on the same GPU, driver and model file
    /// runs the self-test again before it opens.
    @Test func aNewLibraryBuildRunsTheSelfTestAgain() throws {
        let first = try #require(select(Self.on(), mode: Int32(ACS_FAKE_OK)))
        #expect(first.device.library == "fake CUDA 12.9, sm_90a sm_120")
        #expect(acs_fake_decoder_generates() > 0)
        first.close()
        let kept = try #require(select(Self.on(), mode: Int32(ACS_FAKE_OK)))
        #expect(acs_fake_decoder_generates() == 0)
        kept.close()
        let rebuilt = try #require(select(Self.on(), mode: Int32(ACS_FAKE_OK), build: "fake CUDA 12.9, sm_90a sm_120, rebuilt"))
        #expect(acs_fake_decoder_generates() > 0)
        rebuilt.close()
    }

    @Test func theFirstDeviceItsClassNamesIsTheOneOpened() throws {
        let h200 = RuntimePolicy.DeviceClass(id: "nvidia-h200", vendor: 0x10de, computeCapability: [9, 0], nameContains: "H200")
        let gpu = try #require(select(Self.on(h200), mode: Int32(ACS_FAKE_OK)))
        #expect(acs_fake_last_device() == 1)
        gpu.close()
    }

    @Test(arguments: [
        (Int32(ACS_FAKE_NO_DECODER), "a library from before the decoder"),
        (Int32(ACS_FAKE_NO_DRIVER), "no driver"),
        (Int32(ACS_FAKE_OLD_DRIVER), "an old driver"),
        (Int32(ACS_FAKE_NO_DEVICE), "no device"),
        (Int32(ACS_FAKE_OLD_ABI), "another ABI"),
        (Int32(ACS_FAKE_DECODER_BAD_FILE), "a refused file"),
    ])
    func aRefusalKeepsTheCPU(mode: Int32, what: String) {
        #expect(select(Self.on(), mode: mode) == nil, "\(what)")
        #expect(acs_fake_decoder_closes() == 0)
    }

    @Test func noDeviceIsAnEmptyList() throws {
        let lib = try Self.fake(Int32(ACS_FAKE_NO_DEVICE))
        #expect(try lib.devices().isEmpty)
    }

    @Test func anUnsupportedArchKeepsTheCPU() {
        let t4 = RuntimePolicy.DeviceClass(id: "nvidia-t4", vendor: 0x10de, nameContains: "T4")
        #expect(select(Self.on(t4), mode: Int32(ACS_FAKE_TURING)) == nil)
        #expect(acs_fake_decoder_opens() == 0)
    }

    @Test func aSelfTestThatDiffersClosesTheDecoder() {
        #expect(select(Self.on(), mode: Int32(ACS_FAKE_DECODER_WRONG)) == nil)
        #expect(acs_fake_decoder_opens() == 1)
        #expect(acs_fake_decoder_closes() == 1)
    }

    @Test func aReferenceThatFailsClosesTheDecoder() {
        struct CPUFailed: Error {}
        #expect(select(Self.on(), mode: Int32(ACS_FAKE_OK), reference: { throw CPUFailed() }) == nil)
        #expect(acs_fake_decoder_closes() == 1)
    }

    @Test func aSelfTestThatTimesOutLosesTheLibrary() throws {
        #expect(select(Self.on(), mode: Int32(ACS_FAKE_DECODER_TIMEOUT)) == nil)
        // the shim leaks a decoder on a lost handle rather than call into the library
        #expect(acs_fake_decoder_closes() == 0)
    }

    @Test func aNonFiniteStepIsItsOwnErrorAndTheDecoderStaysUsable() throws {
        let gpu = try #require(select(Self.on(), mode: Int32(ACS_FAKE_OK)))
        acs_fake_set(Int32(ACS_FAKE_DECODER_NON_FINITE))
        #expect(throws: TitleCUDAError.nonFinite(message: "akc_decoder_generate: a non-finite logit at step 2")) {
            try gpu.generate(prompt: [1, 2, 3], maxTokens: 96)
        }
        acs_fake_set(Int32(ACS_FAKE_OK))
        #expect(try gpu.generate(prompt: [1, 2, 3], maxTokens: 96).tokens == Self.reference([1, 2, 3], max: 96).tokens)
        gpu.close()
    }

    @Test(arguments: [Int32(ACS_FAKE_DECODER_TIMEOUT), Int32(ACS_FAKE_DECODER_LOST)])
    func aTimeoutOrALostDeviceLosesTheHandle(mode: Int32) throws {
        let gpu = try #require(select(Self.on(), mode: Int32(ACS_FAKE_OK)))
        acs_fake_set(mode)
        #expect {
            try gpu.generate(prompt: [1, 2, 3], maxTokens: 96)
        } throws: { error in
            if case TitleCUDAError.lost = error { return true }
            return false
        }
        #expect(gpu.lib.lost)
        // every later call stops at the shim
        let before = acs_fake_decoder_generates()
        #expect(throws: (any Error).self) { try gpu.generate(prompt: [1, 2, 3], maxTokens: 8) }
        #expect(acs_fake_decoder_generates() == before)
        gpu.close()
        #expect(acs_fake_decoder_closes() == 0)
    }

    @Test func promptsTheDecoderCantTakeNeverReachTheLibrary() throws {
        let gpu = try #require(select(Self.on(), mode: Int32(ACS_FAKE_OK)))
        let before = acs_fake_decoder_generates()
        for p in [[], [1, -1], [1, Int(ACS_FAKE_VOCAB)], [Int](repeating: 1, count: Int(ACS_FAKE_CONTEXT) + 1), [1, Int.max]] {
            #expect(throws: (any Error).self) { try gpu.generate(prompt: p, maxTokens: 8) }
        }
        #expect(throws: (any Error).self) { try gpu.generate(prompt: [1], maxTokens: -1) }
        #expect(acs_fake_decoder_generates() == before)
        #expect(try gpu.generate(prompt: [1], maxTokens: 0).tokens.isEmpty)
        gpu.close()
    }

    @Test func aClosedDecoderRefusesAndClosesOnce() throws {
        let gpu = try #require(select(Self.on(), mode: Int32(ACS_FAKE_OK)))
        gpu.close()
        gpu.close()
        #expect(acs_fake_decoder_closes() == 1)
        #expect(throws: (any Error).self) { try gpu.generate(prompt: [1, 2], maxTokens: 8) }
    }

    /// A self-test whose GPU reply comes after its deadline leaves the CPU kernels serving, and when that reply does come
    /// the abandoned self-test never runs the CPU reference on the runner the requests now use.
    @Test func aSelfTestPastItsDeadlineNeverRunsTheCPUReferenceLater() throws {
        final class Count: @unchecked Sendable { let lock = NSLock(); var n = 0 }
        let calls = Count()
        let gpu = TitleCUDA.select(policy: Self.on(), path: "/models/title/ant/title.antk", context: 0, selfTestPrompt: Self.prompt,
                                   reference: { calls.lock.withLock { calls.n += 1 }; return Self.reference() }, checkSeconds: 0.1,
                                   library: {
                                       let lib = try Self.fake(Int32(ACS_FAKE_DECODER_SLOW))
                                       // Far past the deadline: a loaded CI machine fired the 100ms deadline only after a
                                       // 300ms reply, and selection then took the GPU's reply as on time.
                                       acs_fake_set_decoder_slow(3000)
                                       return lib
                                   }, selection: selection)
        #expect(gpu == nil)
        // the fake's reply takes 3s: well past it, the abandoned self-test has had its GPU reply
        Thread.sleep(forTimeInterval: 3.5)
        #expect(calls.lock.withLock { calls.n } == 0, "the abandoned self-test ran the CPU reference after selection returned")
        acs_fake_set(Int32(ACS_FAKE_OK))
    }

    @Test func closeWaitsForTheCallInProgress() throws {
        let gpu = try #require(select(Self.on(), mode: Int32(ACS_FAKE_OK)))
        acs_fake_set(Int32(ACS_FAKE_DECODER_SLOW))
        let before = acs_fake_decoder_generates()
        // The call on a thread of its own and the wait for it blocking: on a loaded CI machine the cooperative pool
        // had no thread for a task's call, and an awaited sleep resumed only after the whole 300ms call.
        final class Call: @unchecked Sendable { var result: Result<[Int], Error>?; let done = DispatchSemaphore(value: 0) }
        let call = Call()
        Thread {
            call.result = Result { try gpu.generate(prompt: [9, 9], maxTokens: 16).tokens }
            call.done.signal()
        }.start()
        #expect(Self.waitForGenerate(after: before), "the call never reached the library")
        let t0 = Date()
        gpu.close()
        // the slow call takes 300ms, and close returned only after it
        #expect(Date().timeIntervalSince(t0) > 0.1)
        #expect(call.done.wait(timeout: .now() + 10) == .success)
        #expect(try call.result?.get() == Self.reference([9, 9]).tokens)
        #expect(acs_fake_decoder_closes() == 1)
    }

    /// Whether the fake's decoder took a generate call past `count` within 10 seconds, polled without suspending.
    static func waitForGenerate(after count: Int32) -> Bool {
        let deadline = Date().addingTimeInterval(10)
        while acs_fake_decoder_generates() == count && Date() < deadline { Thread.sleep(forTimeInterval: 0.0005) }
        return acs_fake_decoder_generates() > count
    }

    @Test func aPolicyFromTheEnvironmentOnlyNarrowsInARelease() {
        // An overlay can turn the compiled entry off, and can't turn an entry on.
        let off = RuntimePolicy(preferences: [.init(deviceClass: .init(id: "nvidia-rtx5090", vendor: 0x10de, nameContains: "RTX 5090"),
                                                    entries: [TitleModel.cudaQ4(), .antCPU])], fallback: .antCPU)
        #expect(!Self.cudaOn(TitleModel.runtimePolicy.restricted(by: off)))
        #expect(!Self.cudaOn(off.restricted(by: Self.on())))
    }
}

#if os(Linux)
/// Title on a real NVIDIA GPU: TITLE_ANTK names the shipped file, and libantcuda.so is on the library path. AntTitle
/// with cuda.q4 on writes the same cards as the CPU kernels; with the compiled policy it stays on the CPU.
@Suite(.serialized, .isolatedSelection, .enabled(if: ProcessInfo.processInfo.environment["TITLE_ANTK"] != nil)) struct TitleCUDADeviceTests {
    static let env = ProcessInfo.processInfo.environment
    static let file = env["TITLE_ANTK"] ?? ""
    static let passages = [
        AntTitle.selfTestPassage,
        "Researchers measured how fast glaciers in the Alps retreated over the last decade and found the pace doubled since 2015.",
        "The recipe calls for two cups of flour, a pinch of salt and butter cut into small cubes before it goes into the oven.",
        String(repeating: "A long passage keeps going with more sentences about the harbor, its ships and the people who work there. ", count: 120),
    ]

    /// Through AntTitle with cuda.q4 on: CUDA serves after its self-test; its replies to the reference passages' prompt
    /// ids (TITLE_REF, lines whose "file" starts with TITLE_REF_KEY) are PyTorch's; cards on free text parse. Both
    /// backends' replies to the free passages go to TITLE_CUDA_OUT, one JSON line each, for PyTorch to judge.
    @Test func cudaServesAndWritesTheReferenceReplies() throws {
        let policy = RuntimePolicy(preferences: [.init(deviceClass: .init(id: "nvidia", vendor: 0x10de),
                                                       entries: [TitleModel.cudaQ4(state: .on), .antCPU])], fallback: .antCPU)
        let title = try AntTitle(path: Self.file, policy: policy)
        #expect(title.onCUDA)
        if let ref = Self.env["TITLE_REF"], let key = Self.env["TITLE_REF_KEY"] {
            var same = 0, n = 0
            for line in try String(contentsOfFile: ref, encoding: .utf8).split(separator: "\n") {
                guard let o = try JSONSerialization.jsonObject(with: Data(line.utf8)) as? [String: Any],
                      (o["file"] as? String)?.hasPrefix(key) == true,
                      let p = o["prompt_ids"] as? [Int], let want = o["output_ids"] as? [Int] else { continue }
                n += 1
                // the reference holds the stop token; the reply leaves it out
                if try title.reply(to: p, cuda: true) == Array(want.dropLast()) { same += 1 }
            }
            print("reference passages on CUDA through the SDK: \(same) of \(n) identical")
            #expect(n > 0 && same == n)
        }
        var lines: [String] = []
        for (i, text) in Self.passages.enumerated() {
            let card = try title.describe(text)
            #expect(!card.title.isEmpty && !card.description.isEmpty)
            let ids = try title.promptIDs(for: text)
            let gpu = try #require(try title.reply(to: ids, cuda: true)), cpu = try #require(try title.reply(to: ids, cuda: false))
            let first = zip(gpu, cpu).enumerated().first { $0.element.0 != $0.element.1 }?.offset ?? min(gpu.count, cpu.count)
            print("passage \(i): \(ids.count) prompt tokens, CUDA \(gpu.count) and CPU \(cpu.count) reply tokens, \(gpu == cpu ? "identical" : "first differ at \(first)")")
            let o: [String: Any] = ["id": i, "prompt_ids": ids, "cuda_ids": gpu, "cpu_ids": cpu]
            lines.append(String(decoding: try JSONSerialization.data(withJSONObject: o), as: UTF8.self))
        }
        if let out = Self.env["TITLE_CUDA_OUT"] { try (lines.joined(separator: "\n") + "\n").write(toFile: out, atomically: true, encoding: .utf8) }
        #expect(title.onCUDA)
    }

    /// The compiled policy runs CUDA on an RTX 5090 and keeps the CPU kernels on every other NVIDIA GPU.
    @Test func theCompiledPolicyRunsCUDAOnTheRTX5090() throws {
        let rtx5090 = try TitleCUDALibrary.shared().devices().contains { $0.name.contains("RTX 5090") }
        #expect(try AntTitle(path: Self.file, policy: TitleModel.runtimePolicy).onCUDA == rtx5090)
    }
}
#endif
#endif
