#if canImport(CAntCUDAShim) && canImport(CAntCUDAFake)
import CAntCUDAFake
import CAntCUDAShim
import Foundation
import Testing
import TestSupport
@testable import Inference
@testable import Voz

/// The CUDA backend against a fake libantcuda.so that injects one failure at a time: every failure throws, none hangs,
/// and a lost device turns CUDA off for the process.
@Suite(.serialized, .isolatedSelection, .usesFakeCUDA)
final class CUDARuntimeTests {
    /// The next suite in this process loads the real library again, never this suite's fake.
    deinit { CUDALibrary.replace(nil) }

    static let files = AntModelFiles(directory: URL(fileURLWithPath: "/models/voz"))
    /// The transcriber's batch equal to the encoder's, so the open asks for 3 windows either way.
    static let entry = RuntimePolicy.Entry(id: "cuda-lut", backend: RuntimeBackend("cuda", options: ["transcribeBatch": "3"]),
                                           numerics: .approximate, tolerance: 0.98, layout: .init(batch: 3, streams: 2))

    /// A fresh fake in `mode`, installed as the process's library.
    @discardableResult
    static func fake(_ mode: Int32) throws -> CUDALibrary {
        acs_fake_set(mode)
        var h: OpaquePointer?
        let (r, text) = withError { acs_open_resolver(acs_fake_resolve, nil, &h, $0, $1) }
        guard akcStatus(r) == AKC_OK, let h else { throw CUDAError(status: akcStatus(r), message: text) }
        let lib = CUDALibrary(handle: h)
        CUDALibrary.replace { lib }
        return lib
    }

    static func status(_ body: () throws -> Void) -> akc_status? {
        do { try body(); return nil } catch let e as CUDAError { return e.status } catch { return nil }
    }

    static func lost(_ body: () throws -> Void) -> Bool {
        do { try body(); return false } catch let e as AntGPUError { return e == .deviceLost(processWide: true) } catch { return false }
    }

    @Test func devicesListUuidCapabilityDriverNameAndLibrary() throws {
        try Self.fake(Int32(ACS_FAKE_OK))
        let devices = try CUDARuntime.devices().get()
        #expect(devices.count == 2)
        let d = devices[0]
        #expect(d.backend == "cuda" && d.vendor == 0x10DE && d.device == nil)
        #expect(d.computeCapability == [12, 0] && devices[1].computeCapability == [9, 0])
        #expect(d.name == "NVIDIA GeForce RTX 5090" && devices[1].name == "NVIDIA H200")
        #expect(d.driverName == "NVIDIA" && d.driverVersion == 12090)
        #expect(d.uuid == Array(0..<16) && devices[1].uuid == Array(16..<32))
        // the library's build, which a kept self-test result is keyed by
        #expect(devices.allSatisfy { $0.library == "fake CUDA 12.9, sm_90a sm_120" })
    }

    /// A library one ABI behind or ahead of the shim is refused as no library, with both numbers in the error: ABI 7
    /// changed what a stream answers after an out-of-memory call, which a caller built for 6 would count as a failure.
    @Test func missingSymbolAndOtherABIsRefuseTheLibrary() {
        #expect(AKC_ABI_VERSION == 7)
        for (mode, words) in [(Int32(ACS_FAKE_MISSING_SYMBOL), "no akc_encode"), (Int32(ACS_FAKE_OLD_ABI), "ABI 0, this SDK needs \(AKC_ABI_VERSION)"),
                              (Int32(ACS_FAKE_PREV_ABI), "ABI 6, this SDK needs 7"), (Int32(ACS_FAKE_NEXT_ABI), "ABI 8, this SDK needs 7")] {
            acs_fake_set(mode)
            var h: OpaquePointer?
            let (r, text) = withError { acs_open_resolver(acs_fake_resolve, nil, &h, $0, $1) }
            #expect(akcStatus(r) == AKC_NO_LIBRARY && h == nil)
            #expect(text.contains(words), "\(text)")
        }
    }

    @Test func aMissingLibraryIsAnError() {
        var h: OpaquePointer?
        let (r, text) = withError { acs_open_library("/nonexistent/libantcuda.so", &h, $0, $1) }
        #expect(akcStatus(r) == AKC_NO_LIBRARY && h == nil)
        #if os(Linux)
        #expect(text.contains("can't load libantcuda.so"), "\(text)")
        #else
        #expect(text.contains("only on Linux"), "\(text)")
        #endif
    }

    #if os(Linux)
    @Test func aLibraryWithoutTheSymbolsIsAnError() {
        var h: OpaquePointer?
        let (r, text) = withError { acs_open_library("libc.so.6", &h, $0, $1) }
        #expect(akcStatus(r) == AKC_NO_LIBRARY && h == nil)
        #expect(text.contains("has no akc_abi_version"), "\(text)")
    }
    #endif

    @Test func noDriverAndOldDriverFailDevices() throws {
        for (mode, words) in [(Int32(ACS_FAKE_NO_DRIVER), "libcuda.so.1"), (Int32(ACS_FAKE_OLD_DRIVER), "needs 12000")] {
            try Self.fake(mode)
            let result = CUDARuntime.devices()
            #expect(Self.status { _ = try result.get() } == AKC_NO_DRIVER)
            if case .failure(let e) = result { #expect((e as? CUDAError)?.message.contains(words) == true, "\(e)") }
        }
    }

    @Test func noDeviceIsAnEmptyList() throws {
        let lib = try Self.fake(Int32(ACS_FAKE_NO_DEVICE))
        // the fake answers as libantcuda.so does on a machine with no CUDA device
        var n: Int32 = -1
        let (r, _) = withError { acs_device_count(lib.handle, 1_000, &n, $0, $1) }
        #expect(akcStatus(r) == AKC_NO_DEVICE && n == 0)
        #expect(try CUDARuntime.devices().get().isEmpty)
        #expect(acs_lost(lib.handle) == 0)
    }

    @Test func aHungCuInitTimesOutAndTurnsCUDAOff() throws {
        let lib = try Self.fake(Int32(ACS_FAKE_HANG_INIT))
        defer { acs_fake_release() }
        var n: Int32 = 0
        let t0 = Date()
        let (r, text) = withError { acs_device_count(lib.handle, 200, &n, $0, $1) }
        #expect(akcStatus(r) == AKC_TIMEOUT && -t0.timeIntervalSinceNow < 5, "\(text)")
        #expect(acs_lost(lib.handle) != 0)
        #expect(Self.lost { _ = try CUDARuntime.devices().get() })
    }

    @Test func openPassesTheDefaultsAndPicksTheDeviceByUuid() throws {
        try Self.fake(Int32(ACS_FAKE_OK))
        let devices = try CUDARuntime.devices().get()
        let opened = try CUDARuntime.open(device: devices[1], entry: Self.entry, files: Self.files)
        #expect(opened.decoding == nil)
        let e = opened.encoding
        #expect(!e.exact && e.maxWindows == 3 && e.streamCount == 2 && e.outWidth == 4)
        #expect(acs_fake_last_device() == 1 && acs_fake_last_max_windows() == 3)
        #expect(String(cString: acs_fake_last_numerics()) == "lin=q+lut")
        #expect(String(cString: acs_fake_last_weights()) == "/models/voz/ant/encoder.antk")
        e.close()
        #expect(acs_fake_destroys() == 2 && acs_fake_closes() == 1)
    }

    /// A T4 (7.5) is listed, and open refuses it before the library opens anything.
    @Test func aDeviceBelowComputeCapability8IsListedAndNeverOpened() throws {
        try Self.fake(Int32(ACS_FAKE_TURING))
        let devices = try CUDARuntime.devices().get()
        let t4 = devices[1]
        #expect(t4.name == "Tesla T4" && t4.computeCapability == [7, 5])
        #expect(!CUDARuntime.supports(t4) && CUDARuntime.supports(devices[0]))
        #expect(Self.status { _ = try CUDARuntime.open(device: t4, entry: Self.entry, files: Self.files) } == AKC_ARCH_UNSUPPORTED)
        #expect(acs_fake_last_device() == -1)
        var a100 = t4
        a100.computeCapability = [8, 0]
        #expect(CUDARuntime.supports(a100))
    }

    /// The policy's batch is an upper bound: the library may settle lower to fit free memory, and with no batch the
    /// library picks the most that fits.
    @Test func theBatchIsWhatTheOpenSettledOn() throws {
        try Self.fake(Int32(ACS_FAKE_LOW_MEMORY))
        let d = try CUDARuntime.devices().get()[0]
        let e = try CUDARuntime.open(device: d, entry: Self.entry, files: Self.files).encoding
        #expect(acs_fake_last_max_windows() == 3 && e.maxWindows == 2)
        let feats = [Float](repeating: 0, count: 3 * 8 * 128)
        var out = [Float](repeating: 0, count: 3 * 4)
        #expect(Self.status { try e.encodeBatch(features: feats, melFrames: 8, n: [8, 8, 8], keys: [1, 1, 1], out: &out, started: nil) }
                == AKC_BAD_ARGUMENT)
        e.close()
        try Self.fake(Int32(ACS_FAKE_OK))
        var unset = Self.entry
        unset.layout.batch = nil
        let all = try CUDARuntime.open(device: d, entry: unset, files: Self.files).encoding
        #expect(acs_fake_last_max_windows() == 0 && all.maxWindows == Int(AKC_MAX_WINDOWS))
        all.close()
        // A transcribing entry asks for the larger of its encoder batch and its transcribe batch (32 by default).
        var plain = Self.entry
        plain.backend = RuntimeBackend("cuda")
        let big = try CUDARuntime.open(device: d, entry: plain, files: Self.files).encoding
        #expect(acs_fake_last_max_windows() == 32 && big.maxWindows == 32)
        big.close()
    }

    /// One window of 8 mel frames, its first row summing to 1, through `e`: the fake's first projection row.
    static func firstRow(_ e: any AntGPUEncoding) throws -> [Float] {
        var feats = [Float](repeating: 0, count: 8 * 128)
        feats[0] = 1
        var out = [Float](repeating: 0, count: 4)
        try e.encodeBatch(features: feats, melFrames: 8, n: [8], keys: [1], out: &out, started: nil)
        return out
    }

    /// The self-test runs the lut itself, on the streams that serve users: no lin=q canary stream is made.
    @Test func theSelfTestRunsTheLutItself() throws {
        try Self.fake(Int32(ACS_FAKE_LUT_NOISE))
        let d = try CUDARuntime.devices().get()[0]
        let e = try #require(try CUDARuntime.open(device: d, entry: Self.entry, files: Self.files).encoding as? CUDAEncoding)
        defer { e.close() }
        #expect(try e.selfTest { try Self.firstRow(e) } == [-1, -2, -3, -4])
        #expect(String(cString: acs_fake_last_stream_numerics()).isEmpty)
    }

    /// A lut whose output is wrong (the fake's lut streams negate their projections) fails cuda.lut's self-test, and
    /// selection moves on to the CPU kernels.
    @Test func aCorruptedLutFailsTheSelfTestAndTheCPUKernelsEncode() throws {
        try Self.fake(Int32(ACS_FAKE_LUT_NOISE))
        let d = try CUDARuntime.devices().get()[0]
        var lut = Self.entry
        lut.evidence = "test"
        let cls = RuntimePolicy.DeviceClass(id: "test-5090", vendor: 0x10DE, computeCapability: [12, 0])
        let policy = RuntimePolicy(preferences: [.init(deviceClass: cls, entries: [lut, .antCPU])])
        guard case .selected(let e, let opened, _) = Self.select(policy, device: d) else { Issue.record("no selection"); return }
        #expect(e.id == RuntimePolicy.Entry.antCPU.id)
        opened?.close()
    }

    /// Selection with the compiled catalog over `device`, opening CUDA entries through the installed library.
    static func select(_ policy: RuntimePolicy, device d: RuntimeDevice) -> RuntimeSelection<CUDAEncoding?> {
        RuntimeSelect.run(RuntimeSelectionSetup(model: VozModel.id, revision: "test", sdk: "test", directory: nil), policy: policy, device: d,
                          open: { e -> CUDAEncoding? in
                              e.backend.id == CUDARuntime.id ? try CUDARuntime.open(device: d, entry: e, files: Self.files).encoding as? CUDAEncoding : nil
                          },
                          check: { _, enc in
                              guard let enc else { return .passed }
                              return try enc.selfTest { try Self.firstRow(enc) } == [1, 2, 3, 4] ? .passed : .mismatch("lut")
                          },
                          close: { $0?.close() })
    }

    /// The compiled catalog on the fake's RTX 5090 (ordinal 0) and H200 (ordinal 1): listing picks the faster class, the
    /// H200, whatever CUDA's order, and on each, cuda.lut passes its self-test on its own numerics.
    @Test func theCatalogSelectsCUDALutOnTheH200AndTheRTX5090() throws {
        try Self.fake(Int32(ACS_FAKE_OK))
        let setup = RuntimeSelectionSetup(model: VozModel.id, revision: "test", sdk: "test", directory: nil)
        let first = RuntimeSelect.device(backends: [CUDARuntime.self], policy: VozModel.runtimePolicy, setup: setup, drivers: { _ in true })
        #expect(first?.name == "NVIDIA H200")
        for (ordinal, d) in try CUDARuntime.devices().get().enumerated() {
            guard case .selected(let e, let opened, _) = Self.select(VozModel.runtimePolicy, device: d) else { Issue.record("\(d.name)"); continue }
            #expect(e.id == "cuda.lut" && acs_fake_last_device() == Int32(ordinal), "\(d.name)")
            #expect(String(cString: acs_fake_last_numerics()) == "lin=q+lut")
            opened?.close()
        }
    }

    /// A Vulkan backend that lists the RTX 5090.
    enum Vulkan5090: AntGPUBackend {
        static let id = "vulkan"
        static func devices() -> Result<[AntGPUDeviceInfo], Error> {
            .success([RuntimeDevice(backend: "vulkan", vendor: 0x10de, device: 0x2b85, name: "NVIDIA GeForce RTX 5090", driverName: "NVIDIA",
                                    driverVersion: 7, uuid: Array(repeating: 0, count: 16))])
        }
        static func open(device: AntGPUDeviceInfo, entry: RuntimePolicy.Entry, files: AntModelFiles) throws -> AntGPUOpened {
            throw AntGPUError.deviceLost(processWide: false)
        }
    }

    /// libantcuda downloads on demand, so it can be missing: listing skips CUDA for the next backend, and an H200 whose
    /// library went missing before the open falls to the CPU kernels.
    @Test func aMissingLibrarySkipsCUDACleanly() throws {
        CUDALibrary.replace { throw CUDAError(status: AKC_NO_LIBRARY, message: "can't load libantcuda.so") }
        let setup = RuntimeSelectionSetup(model: VozModel.id, revision: "test", sdk: "test", directory: nil)
        let d = RuntimeSelect.device(backends: [CUDARuntime.self, Vulkan5090.self], policy: VozModel.runtimePolicy, setup: setup,
                                     drivers: { _ in true })
        #expect(d?.backend == "vulkan" && d?.name == "NVIDIA GeForce RTX 5090")
        let h200 = RuntimeDevice(backend: "cuda", vendor: 0x10de, computeCapability: [9, 0], name: "NVIDIA H200", driverName: "NVIDIA",
                                 driverVersion: 12090, uuid: Array(16..<32))
        guard case .selected(let e, _, let attempts) = Self.select(VozModel.runtimePolicy, device: h200) else { Issue.record("not selected"); return }
        #expect(e.id == "ant-cpu" && attempts.map(\.entry) == ["cuda.lut", "ant-cpu"])
    }

    /// A canary the library refuses fails the entry without losing the device.
    @Test func anUnknownUuidIsNotOpened() throws {
        try Self.fake(Int32(ACS_FAKE_OK))
        var d = try CUDARuntime.devices().get()[0]
        d.uuid = Array(repeating: 0xEE, count: 16)
        #expect(Self.status { _ = try CUDARuntime.open(device: d, entry: Self.entry, files: Self.files) } == AKC_NO_DEVICE)
    }

    /// Windows padded to melFrames go to the library packed, and come back padded with zeros past each window's frames.
    @Test func encodeBatchRepacksWindows() throws {
        try Self.fake(Int32(ACS_FAKE_OK))
        let d = try CUDARuntime.devices().get()[0]
        let e = try CUDARuntime.open(device: d, entry: Self.entry, files: Self.files).encoding
        defer { e.close() }
        let melFrames = 40, mels = 128, n = [40, 17], keys = [5, 3]
        var feats = [Float](repeating: 0, count: n.count * melFrames * mels)
        feats[0] = 1                    // window 0's first row sums to 1
        feats[melFrames * mels] = 10    // window 1's to 10
        let frames = (melFrames + 7) / 8
        var out = [Float](repeating: -1, count: n.count * frames * 4)
        var stream: Int?
        try e.encodeBatch(features: feats, melFrames: melFrames, n: n, keys: keys, out: &out) { stream = $0 }
        #expect(stream != nil)
        #expect(Array(out[0..<4]) == [1, 2, 3, 4])
        let w1 = frames * 4, k1 = (17 + 7) / 8
        #expect(Array(out[w1..<(w1 + 4)]) == [10, 11, 12, 13])
        #expect(out[(w1 + k1 * 4)...].allSatisfy { $0 == 0 })
        #expect(e.progress(stream: stream!).count == 2 && e.progress(stream: stream!).stage == "encoder")
    }

    /// The default entry opens the model with the decode, and transcribeBatch returns each window's tokens, frames and
    /// durations at the library's lengths; "decode": "cpu" opens without it, and transcribeBatch refuses.
    @Test func transcribeBatchReturnsEachWindowsTokens() throws {
        try Self.fake(Int32(ACS_FAKE_OK))
        let d = try CUDARuntime.devices().get()[0]
        let e = try CUDARuntime.open(device: d, entry: Self.entry, files: Self.files).encoding
        defer { e.close() }
        #expect(acs_fake_last_decode() == 1)
        let t = try #require(e as? any AntGPUTranscribing)
        let samples = [48_017, 240_000, 1]
        let audio = [Float](repeating: 0, count: samples.reduce(0, +))
        var stream: Int?
        let starts = [0, 48_017, 288_017]
        let r = try t.transcribeBatch(audio: audio, count: audio.count, starts: starts, samples: samples) { stream = $0 }
        #expect(stream != nil && r.count == 3 && acs_fake_transcribes() == 1)
        #expect(r[0] == AntGPUTokens(tokens: [17, 18, 19], frames: [0, 12, 24], durations: [3, 3, 3]))
        #expect(r[1].tokens.count == 15 && r[1].tokens.first == 0 && r[2].tokens.isEmpty)
        // A window longer than 15s, an empty one, one past the span, and more windows than the batch are refused.
        #expect(Self.status { _ = try t.transcribeBatch(audio: audio, count: audio.count, starts: [0], samples: [240_001], started: nil) } == AKC_BAD_ARGUMENT)
        #expect(Self.status { _ = try t.transcribeBatch(audio: audio, count: audio.count, starts: [0], samples: [0], started: nil) } == AKC_BAD_ARGUMENT)
        #expect(Self.status { _ = try t.transcribeBatch(audio: audio, count: 10, starts: [5], samples: [6], started: nil) } == AKC_BAD_ARGUMENT)
        #expect(Self.status { _ = try t.transcribeBatch(audio: audio, count: 4, starts: [0, 1, 2, 3], samples: [1, 1, 1, 1], started: nil) }
                == AKC_BAD_ARGUMENT)
        // Overlapping windows in one span are fine.
        #expect(try t.transcribeBatch(audio: audio, count: 32_000, starts: [0, 16_000], samples: [32_000, 16_000], started: nil).count == 2)

        var cpu = Self.entry
        cpu.layout.decode = "cpu"
        let e2 = try CUDARuntime.open(device: d, entry: cpu, files: Self.files).encoding
        defer { e2.close() }
        #expect(acs_fake_last_decode() == 0)
        let t2 = try #require(e2 as? any AntGPUTranscribing)
        #expect(Self.status { _ = try t2.transcribeBatch(audio: audio, count: 16_000, starts: [0], samples: [16_000], started: nil) } == AKC_BAD_ARGUMENT)
    }

    /// A staging keeps a stream from beginStage to endStage, takes the recording on one thread while the windows come in
    /// on another, and gives transcribeBatch's tokens for the same recording and windows; what it can't take is refused.
    @Test func aStagingGivesTranscribeBatchsTokens() throws {
        try Self.fake(Int32(ACS_FAKE_OK))
        let d = try CUDARuntime.devices().get()[0]
        let e = try #require(try CUDARuntime.open(device: d, entry: Self.entry, files: Self.files).encoding as? CUDAEncoding)
        defer { e.close() }
        let audio = (0..<520_000).map { Float(($0 / 200_000) % 8) / 64 }
        let starts = [0, 200_000, 400_000], samples = [240_000, 240_000, 120_000]
        let want = try e.transcribeBatch(audio: audio, count: audio.count, starts: starts, samples: samples, started: nil)
        let s = try #require(try e.beginStage(count: audio.count))
        #expect(acs_fake_stagings() == 1)
        let up = DispatchGroup()
        up.enter()
        final class Box: @unchecked Sendable { var error: Error? }
        let box = Box()
        Thread { audio.withUnsafeBufferPointer { a in do { try e.stageAudio(stream: s, audio: a.baseAddress!) } catch { box.error = error } }; up.leave() }.start()
        try e.stageMel(stream: s, first: 0, starts: [0], samples: [240_000])
        try e.stageMel(stream: s, first: 1, starts: [200_000], samples: [240_000])
        #expect(up.wait(timeout: .now() + 10) == .success && box.error == nil)
        // A window past the recording, and windows out of order, are refused before the library.
        #expect(Self.status { try e.stageMel(stream: s, first: 2, starts: [400_000], samples: [200_000]) } == AKC_BAD_ARGUMENT)
        var started: Int?
        let got = try e.transcribeStaged(stream: s, starts: starts, samples: samples) { started = $0 }
        #expect(got == want && started == s && acs_fake_staged_calls() == 1 && acs_fake_staged_mels() == 2)
        e.endStage(stream: s)
        // The other stream stays free while one is staged; with both kept, beginStage finds none.
        let s2 = try #require(try e.beginStage(count: audio.count))
        #expect(s2 == s)
        let s3 = try #require(try e.beginStage(count: audio.count))
        let none = try e.beginStage(count: audio.count)
        #expect(s3 != s && none == nil)
        e.endStage(stream: s2)
        e.endStage(stream: s3)
        // A recording longer than one call's windows isn't staged.
        let long = try e.beginStage(count: 3 * 240_000 + 1)
        #expect(long == nil)
        let again = try e.transcribeBatch(audio: audio, count: audio.count, starts: starts, samples: samples, started: nil)
        #expect(again == want)
    }

    /// GPUEncoder stages a lone recording: the windows' mel as they come, then the tokens a transcribe call gives. A busy
    /// device stages nothing, a cancelled staging gives its stream back, and a fault in the upload fails the call and the GPU.
    @Test func theEncoderStagesALoneRecording() async throws {
        try Self.fake(Int32(ACS_FAKE_OK))
        let d = try CUDARuntime.devices().get()[0]
        var entry = Self.entry
        entry.layout.streams = 1
        let e = try CUDARuntime.open(device: d, entry: entry, files: Self.files).encoding
        defer { e.close() }
        let g = try GPUEncoder(gpu: e, device: d, path: "/models/voz/ant/encoder.antk", numerics: .approximate, batch: 3, cpuSlots: 0,
                               melFrames: 1500, mels: 128, width: e.outWidth, callWindows: 3)
        let audio = (0..<520_000).map { Float(($0 / 200_000) % 8) / 64 }
        let starts = [0, 200_000, 400_000], samples = [240_000, 240_000, 120_000]
        let want = try g.transcribeWaiting(span: audio[...], starts: starts, samples: samples)
        let staging = try #require(g.stage(span: audio[...]))
        #expect(!g.isIdle && g.stage(span: audio[...]) == nil)
        staging.mel(first: 0, starts: [0, 200_000], samples: [240_000, 240_000])
        staging.mel(first: 2, starts: [400_000], samples: [120_000])
        let got = try await staging.transcribe(starts: starts, samples: samples)
        #expect(got == want && acs_fake_staged_calls() == 1 && acs_fake_staged_mels() == 3)
        staging.cancel()
        // Cancelled before its call: the stream comes back and the device takes calls again.
        let dropped = try #require(g.stage(span: audio[...]))
        dropped.cancel()
        var idle = false
        for _ in 0..<200 where !idle { idle = g.isIdle; if !idle { try await Task.sleep(nanoseconds: 5_000_000) } }
        #expect(idle)
        let after = try g.transcribeWaiting(span: audio[...], starts: starts, samples: samples)
        #expect(after == want)
        // A sticky error in the upload: transcribe throws, and the GPU is off for the encoder.
        try Self.fake(Int32(ACS_FAKE_STAGE_LOST))
        let lost = try #require(g.stage(span: audio[...]))
        lost.mel(first: 0, starts: starts, samples: samples)
        await #expect(throws: (any Error).self) { _ = try await lost.transcribe(starts: starts, samples: samples) }
        #expect(g.failed != nil && g.stage(span: audio[...]) == nil)
    }

    /// After the open, each stream no call has run on gets one window, once: the streams a self-test or a transcription
    /// already used are left alone, and a second pass finds nothing to do.
    @Test func idleStreamsAreSetUpOnceEach() throws {
        try Self.fake(Int32(ACS_FAKE_OK))
        let d = try CUDARuntime.devices().get()[0]
        let e = try #require(try CUDARuntime.open(device: d, entry: Self.entry, files: Self.files).encoding as? CUDAEncoding)
        defer { e.close() }
        #expect(e.streamCount == 2)
        let (audio, samples) = GPUEncoder.voicedSignal()
        _ = try e.transcribeBatch(audio: audio, count: samples, starts: [0], samples: [samples], started: nil)
        #expect(acs_fake_transcribes() == 1)
        #expect(try e.setUpIdleStreams(audio: audio, samples: samples) == 1)
        #expect(acs_fake_transcribes() == 2)
        #expect(try e.setUpIdleStreams(audio: audio, samples: samples) == 0)
        #expect(acs_fake_transcribes() == 2)

        let fresh = try #require(try CUDARuntime.open(device: d, entry: Self.entry, files: Self.files).encoding as? CUDAEncoding)
        defer { fresh.close() }
        #expect(try fresh.setUpIdleStreams(audio: audio, samples: samples) == 2)
        // A call that fails is an error for the caller to log.
        let failing = try #require(try CUDARuntime.open(device: d, entry: Self.entry, files: Self.files).encoding as? CUDAEncoding)
        defer { failing.close() }
        #expect(throws: (any Error).self) { try failing.setUpIdleStreams(audio: audio, samples: 0) }
    }

    /// Transcribe calls made at the same time are gathered into shared device calls, oldest first, up to the pool's
    /// windows, and every caller gets its own windows' tokens: the fake's tokens name each window's audio and length.
    @Test func concurrentTranscribeCallsShareDeviceCalls() throws {
        try Self.fake(Int32(ACS_FAKE_OK))
        acs_fake_set_call_delay(40)
        let d = try CUDARuntime.devices().get()[0]
        var entry = Self.entry
        entry.backend.options["poolBatch"] = "12"
        entry.layout.streams = 1
        let e = try CUDARuntime.open(device: d, entry: entry, files: Self.files).encoding
        defer { e.close() }
        #expect(e.maxWindows == 12)
        let g = try GPUEncoder(gpu: e, device: d, path: "/models/voz/ant/encoder.antk", numerics: .approximate, batch: 3, cpuSlots: 0,
                               melFrames: 1500, mels: 128, width: e.outWidth, callWindows: 3)
        #expect(g.batchWindows == 3)
        // Caller c: three windows of 1s, 2s and 3s plus c samples, its audio all c / 64 (the fake reads the number back).
        let callers = 16
        @Sendable func audio(_ c: Int) -> (span: [Float], starts: [Int], samples: [Int]) {
            let samples = [16_000 + c, 32_000 + c, 48_000 + c]
            return ([Float](repeating: Float(c % 8) / 64, count: samples.reduce(0, +)), [0, samples[0], samples[0] + samples[1]], samples)
        }
        final class Results: @unchecked Sendable { let lock = NSLock(); var r = [[AntGPUTokens]?](repeating: nil, count: 16) }
        let results = Results()
        // A thread per caller, not concurrentPerform, which runs about one caller per core: on a 4-core host most of the
        // 16 would never wait together, and the calls they share would be narrower than the test means to see.
        let done = DispatchGroup()
        for c in 0..<callers {
            done.enter()
            Thread {
                let a = audio(c)
                let r = try? g.transcribeWaiting(span: a.span[...], starts: a.starts, samples: a.samples)
                results.lock.lock(); results.r[c] = r; results.lock.unlock()
                done.leave()
            }.start()
        }
        #expect(done.wait(timeout: .now() + 60) == .success)
        for c in 0..<callers {
            let want = audio(c).samples.map { n in
                let k = n / 16_000
                return AntGPUTokens(tokens: (0..<k).map { 1000 * (c % 8) + n % 100 + $0 }, frames: (0..<k).map { 12 * $0 },
                                    durations: [Int](repeating: 3, count: k))
            }
            #expect(results.r[c] == want, "caller \(c)")
        }
        // The first call runs alone while the others wait, then they go four callers a call.
        #expect(acs_fake_widest_call() == 12)
        #expect(acs_fake_transcribes() + acs_fake_window_calls() < callers)
    }

    /// Sixteen transcriptions side by side, one window a call: far fewer windows than the 64 a second stream waits for,
    /// but once half of them have a call waiting the second stream takes them, so the two streams' calls overlap rather
    /// than run one at a time, and every caller still gets its own tokens.
    @Test func fewTranscriptionsSideBySideKeepBothStreamsBusy() throws {
        try Self.fake(Int32(ACS_FAKE_OK))
        acs_fake_set_call_delay(20)
        let d = try CUDARuntime.devices().get()[0]
        var entry = Self.entry
        entry.backend.options["poolBatch"] = "1024"
        let e = try CUDARuntime.open(device: d, entry: entry, files: Self.files).encoding
        defer { e.close() }
        #expect(e.streamCount == 2 && e.maxWindows == 1024)
        let g = try GPUEncoder(gpu: e, device: d, path: "/models/voz/ant/encoder.antk", numerics: .approximate, batch: 3, cpuSlots: 0,
                               melFrames: 1500, mels: 128, width: e.outWidth, callWindows: 3)
        let callers = 16, calls = 6
        for _ in 0..<callers { g.transcriptionBegan() }
        final class Results: @unchecked Sendable { let lock = NSLock(); var right = 0 }
        let results = Results()
        let done = DispatchGroup()
        for c in 0..<callers {
            done.enter()
            Thread {
                for k in 0..<calls {
                    // One window of 1s plus c * calls + k samples, its audio all c / 64 (the fake reads the number back).
                    let n = 16_000 + c * calls + k
                    let r = try? g.transcribeWaiting(span: [Float](repeating: Float(c % 8) / 64, count: n)[...], starts: [0], samples: [n])
                    let want = [AntGPUTokens(tokens: [1000 * (c % 8) + n % 100], frames: [0], durations: [3])]
                    if r == want { results.lock.lock(); results.right += 1; results.lock.unlock() }
                }
                g.transcriptionEnded()
                done.leave()
            }.start()
        }
        #expect(done.wait(timeout: .now() + 60) == .success)
        #expect(results.right == callers * calls)
        #expect(acs_fake_most_at_once() == 2)
    }

    /// The library's window arithmetic is the pipeline's, at every length a window can have.
    @Test func theLibrarysWindowLengthsAreThePipelines() throws {
        let lib = try Self.fake(Int32(ACS_FAKE_OK))
        let c = try JSONDecoder().decode(Configuration.self, from: Data(#"{"sample_rate": 16000, "window_seconds": 15.0, "n_samples": 240000, "hop_length": 160, "n_fft": 512, "preemph": 0.97, "n_padded_samples": 240480, "n_rows": 1503, "n_mels": 128, "valid_frames": 1500, "enc_frames": 188, "pred_hidden": 640, "pred_layers": 2, "joint_hidden": 640, "n_logits": 8198, "vocab_size": 8192, "blank_idx": 8192, "num_durations": 5, "durations": [0, 1, 2, 3, 4], "decode_width": 1, "batch": 1, "reduce_in_graph": false, "encoder_chunks": 1}"#.utf8))
        for n in Array(1...3000) + Array(stride(from: 3001, through: 240_000, by: 97)) + [239_999, 240_000] {
            #expect(Int(acs_valid_frames(lib.handle, Int32(n))) == Pipeline.validEncoderFrames(sampleCount: n, configuration: c), "\(n)")
            #expect(Int(acs_attended_frames(lib.handle, Int32(n))) == Pipeline.attendedEncoderFrames(sampleCount: n, configuration: c), "\(n)")
        }
    }

    /// A sticky error in transcribe throws deviceLost(processWide: true), as encode's does.
    @Test func aFaultInTranscribeLosesTheDeviceForTheProcess() throws {
        try Self.fake(Int32(ACS_FAKE_TRANSCRIBE_LOST))
        let d = try CUDARuntime.devices().get()[0]
        let e = try CUDARuntime.open(device: d, entry: Self.entry, files: Self.files).encoding
        let t = try #require(e as? any AntGPUTranscribing)
        let audio = [Float](repeating: 0, count: 16_000)
        #expect(Self.lost { _ = try t.transcribeBatch(audio: audio, count: 16_000, starts: [0], samples: [16_000], started: nil) })
        #expect(Self.lost { _ = try t.transcribeBatch(audio: audio, count: 16_000, starts: [0], samples: [16_000], started: nil) })
        #expect(acs_fake_transcribes() == 1)
        e.close()
        #expect(Self.lost { _ = try CUDARuntime.devices().get() })
    }

    /// Out of device memory in a call throws AntGPUOutOfMemory, which selection doesn't hold against the entry (no
    /// failedAtRunTime), and leaves CUDA on; a lost device in a call still counts. Out of memory at the open stays a
    /// CUDAError, an open failure.
    @Test func outOfMemoryInACallIsTransientAndLeavesCUDAOn() throws {
        try Self.fake(Int32(ACS_FAKE_TRANSCRIBE_OOM))
        let d = try CUDARuntime.devices().get()[0]
        let e = try CUDARuntime.open(device: d, entry: Self.entry, files: Self.files).encoding
        let t = try #require(e as? any AntGPUTranscribing)
        let audio = [Float](repeating: 0, count: 16_000)
        var thrown: Error?
        do { _ = try t.transcribeBatch(audio: audio, count: 16_000, starts: [0], samples: [16_000], started: nil) } catch { thrown = error }
        #expect(thrown as? AntGPUOutOfMemory == AntGPUOutOfMemory(backend: "cuda"))
        #expect(thrown.map(AntEncoders.isTransientGPUFailure) == true)
        thrown = nil
        audio.withUnsafeBufferPointer { a in
            do { _ = try t.transcribeWindows([a.baseAddress!], samples: [16_000], started: nil) } catch { thrown = error }
        }
        #expect(thrown is AntGPUOutOfMemory)
        e.close()
        #expect((try? CUDARuntime.devices().get())?.count == 2)

        try Self.fake(Int32(ACS_FAKE_TRANSCRIBE_LOST))
        let lostOne = try CUDARuntime.open(device: d, entry: Self.entry, files: Self.files).encoding
        let l = try #require(lostOne as? any AntGPUTranscribing)
        thrown = nil
        do { _ = try l.transcribeBatch(audio: audio, count: 16_000, starts: [0], samples: [16_000], started: nil) } catch { thrown = error }
        #expect(thrown.map(AntEncoders.isTransientGPUFailure) == false)
        lostOne.close()

        try Self.fake(Int32(ACS_FAKE_STREAM_OOM))
        thrown = nil
        do { _ = try CUDARuntime.open(device: d, entry: Self.entry, files: Self.files) } catch { thrown = error }
        #expect((thrown as? CUDAError)?.status == AKC_OUT_OF_MEMORY)
    }

    @Test func badWeightsThrowAndLeaveCUDAOn() throws {
        try Self.fake(Int32(ACS_FAKE_BAD_WEIGHTS))
        let d = try CUDARuntime.devices().get()[0]
        #expect(Self.status { _ = try CUDARuntime.open(device: d, entry: Self.entry, files: Self.files) } == AKC_BAD_WEIGHTS)
        #expect((try? CUDARuntime.devices().get())?.count == 2)
    }

    @Test func anOpenTimeoutIsADeviceLost() throws {
        try Self.fake(Int32(ACS_FAKE_OPEN_TIMEOUT))
        let d = try CUDARuntime.devices().get()[0]
        #expect(Self.lost { _ = try CUDARuntime.open(device: d, entry: Self.entry, files: Self.files) })
        #expect(Self.lost { _ = try CUDARuntime.devices().get() })
    }

    @Test func aFailedStreamFreesWhatOpenMade() throws {
        try Self.fake(Int32(ACS_FAKE_STREAM_OOM))
        let d = try CUDARuntime.devices().get()[0]
        #expect(Self.status { _ = try CUDARuntime.open(device: d, entry: Self.entry, files: Self.files) } == AKC_OUT_OF_MEMORY)
        #expect(acs_fake_destroys() == 1 && acs_fake_closes() == 1)
    }

    /// A sticky error or a deadline in encode throws deviceLost(processWide: true); close then leaks instead of
    /// calling into the dead context, and the backend stays off.
    @Test(arguments: [Int32(ACS_FAKE_ENCODE_LOST), Int32(ACS_FAKE_ENCODE_TIMEOUT)])
    func aFaultInEncodeLosesTheDeviceForTheProcess(mode: Int32) throws {
        try Self.fake(mode)
        let d = try CUDARuntime.devices().get()[0]
        let e = try CUDARuntime.open(device: d, entry: Self.entry, files: Self.files).encoding
        let feats = [Float](repeating: 0, count: 8 * 128)
        var out = [Float](repeating: 0, count: 4)
        #expect(Self.lost { try e.encodeBatch(features: feats, melFrames: 8, n: [8], keys: [1], out: &out, started: nil) })
        #expect(Self.lost { try e.encodeBatch(features: feats, melFrames: 8, n: [8], keys: [1], out: &out, started: nil) })
        #expect(acs_fake_encodes() == 1)
        let t0 = Date()
        e.close()
        #expect(-t0.timeIntervalSinceNow < 1 && acs_fake_destroys() == 0 && acs_fake_closes() == 0)
        #expect(Self.lost { _ = try CUDARuntime.devices().get() })
        #expect(Self.lost { _ = try CUDARuntime.open(device: d, entry: Self.entry, files: Self.files) })
    }

    /// Both streams time out while other threads read the lost flag and the streams' progress: every batch throws
    /// deviceLost, and the flag reads as set once the batches have returned.
    @Test func aDeadlineOnOneStreamIsSeenByEveryThread() throws {
        let lib = try Self.fake(Int32(ACS_FAKE_ENCODE_TIMEOUT))
        let d = try CUDARuntime.devices().get()[0]
        let e = try CUDARuntime.open(device: d, entry: Self.entry, files: Self.files).encoding
        final class Shared: @unchecked Sendable {
            let e: any AntGPUEncoding, handle: OpaquePointer
            let lock = NSLock(); var lostBatches = 0
            init(_ e: any AntGPUEncoding, _ handle: OpaquePointer) { self.e = e; self.handle = handle }
        }
        let s = Shared(e, lib.handle)
        let batches = 2, readers = 6
        DispatchQueue.concurrentPerform(iterations: batches + readers) { i in
            if i < batches {
                let feats = [Float](repeating: 0, count: 8 * 128)
                var out = [Float](repeating: 0, count: 4)
                let lost = Self.lost { try s.e.encodeBatch(features: feats, melFrames: 8, n: [8], keys: [1], out: &out, started: nil) }
                s.lock.lock(); if lost { s.lostBatches += 1 }; s.lock.unlock()
            } else {
                for _ in 0..<2000 {
                    _ = s.e.progress(stream: i % s.e.streamCount)
                    if acs_lost(s.handle) != 0 { break }
                }
            }
        }
        #expect(s.lostBatches == batches)
        #expect(acs_lost(lib.handle) != 0)
        #expect(e.progress(stream: 0).count == 0)
        e.close()
    }
}
#endif

#if canImport(CAntCUDAShim) && os(Linux)
import AudioIO
import CAntCUDAShim
import Foundation
import Testing
@testable import Inference
@testable import Voz

/// CUDARuntime on a real NVIDIA GPU: VOZ_CUDA_LIB names libantcuda.so, VOZ_CUDA_MODEL_DIR the model's files and
/// VOZ_CUDA_WEIGHTS the weights relative to it (the default ant/encoder.antk when unset).
/// Nested in CUDARuntimeTests, whose .serialized keeps it from running beside the fake library's tests: both swap the
/// process's library.
extension CUDARuntimeTests {
    @Suite(.isolatedSelection, .enabled(if: ProcessInfo.processInfo.environment["VOZ_CUDA_LIB"] != nil
                        && ProcessInfo.processInfo.environment["VOZ_CUDA_MODEL_DIR"] != nil))
    final class Device {
        static let env = ProcessInfo.processInfo.environment
        static let melFrames = 1500, mels = 128

        init() {
            CUDALibrary.path = Self.env["VOZ_CUDA_LIB"]
            CUDALibrary.replace(nil)
        }
        deinit { CUDALibrary.path = nil; CUDALibrary.replace(nil) }

        static func entry(batch: Int, streams: Int) -> RuntimePolicy.Entry {
            var options = ["numerics": "lin=q+lut"]
            if let w = env["VOZ_CUDA_WEIGHTS"] { options["weights"] = w }
            return RuntimePolicy.Entry(id: "cuda.lut", backend: RuntimeBackend("cuda", options: options), numerics: .approximate,
                                       tolerance: 0.98, layout: .init(batch: batch, cpuSlots: 0, streams: streams))
        }

        static func device() throws -> AntGPUDeviceInfo {
            let devices = try CUDARuntime.devices().get()
            for d in devices {
                print("cuda device: \(d.name), cc \(d.computeCapability ?? []), driver \(d.driverVersion) build \(d.driverBuild ?? "?"), uuid \(d.uuidHex)")
            }
            return try #require(devices.first(where: CUDARuntime.supports))
        }

        static func noise(_ windows: Int, seed: UInt64) -> [Float] {
            var g = SplitMix(seed: seed)
            return (0..<(windows * melFrames * mels)).map { _ in Float(g.unit() * 4 - 2) }
        }

        @Test func listsTheGPU() throws {
            let d = try Self.device()
            #expect(d.backend == "cuda" && d.vendor == 0x10DE && d.uuid.count == 16 && d.driverVersion >= 12000)
        }

        /// Two batches at once on two streams give the same projections as one at a time, every value finite, the rows
        /// past each window's frames zero.
        @Test func encodesOnTwoStreams() throws {
            let d = try Self.device()
            let files = AntModelFiles(directory: URL(fileURLWithPath: Self.env["VOZ_CUDA_MODEL_DIR"]!))
            let t0 = Date()
            let e = try CUDARuntime.open(device: d, entry: Self.entry(batch: 4, streams: 2), files: files).encoding
            print("cuda open: \(String(format: "%.2f", -t0.timeIntervalSinceNow))s, maxWindows \(e.maxWindows), outWidth \(e.outWidth)")
            #expect(e.outWidth == 640 && e.streamCount == 2 && !e.exact)
            let lib = try CUDALibrary.shared()
            func frames(_ n: Int) -> Int { Int(acs_encoder_frames(lib.handle, Int32(n))) }
            let k = frames(Self.melFrames), k1 = frames(333), width = e.outWidth
            let feats = Self.noise(2, seed: 7), n = [Self.melFrames, 333], keys = [k, k1]
            @Sendable func run() throws -> [Float] {
                var out = [Float](repeating: .nan, count: 2 * k * width)
                try e.encodeBatch(features: feats, melFrames: Self.melFrames, n: n, keys: keys, out: &out, started: nil)
                return out
            }
            let one = try run()
            let finite = one.allSatisfy { $0.isFinite }
            let padded = one[(k * width + k1 * width)...].allSatisfy { $0 == 0 }
            let filled = one[0..<(k * width)].contains { $0 != 0 }
            #expect(finite && padded && filled)
            final class Results: @unchecked Sendable { let lock = NSLock(); var runs: [[Float]] = [[], []] }
            let both = Results()
            DispatchQueue.concurrentPerform(iterations: 2) { i in
                let r = (try? run()) ?? []
                both.lock.lock(); both.runs[i] = r; both.lock.unlock()
            }
            let t1 = Date()
            for _ in 0..<10 { _ = try run() }
            print("cuda encode: \(String(format: "%.1f", -t1.timeIntervalSinceNow * 100))ms a batch of 2 windows")
            e.close()
            #expect(both.runs[0] == one && both.runs[1] == one)
        }

        /// Weights the library refuses (AKC_BAD_WEIGHTS) fail that entry only: selection logs the status, the load runs
        /// on the CPU kernels, and the next open on the same device works.
        @Test func refusedWeightsFallBackAndLeaveCUDAOn() throws {
            let d = try Self.device()
            let files = AntModelFiles(directory: URL(fileURLWithPath: Self.env["VOZ_CUDA_MODEL_DIR"]!))
            var bad = Self.entry(batch: 4, streams: 1)
            bad.backend.options["weights"] = "ant/missing.antk"
            bad.numerics = .exact
            let cls = RuntimePolicy.DeviceClass(id: "test-nvidia", vendor: 0x10DE, computeCapability: d.computeCapability)
            let policy = RuntimePolicy(preferences: [.init(deviceClass: cls, entries: [bad, .antCPU])])
            let setup = RuntimeSelectionSetup(model: VozModel.id, revision: "test", sdk: "test", directory: nil)
            let s = RuntimeSelect.run(setup, policy: policy, device: d,
                                      open: { e -> (any AntGPUEncoding)? in
                                          e.backend.id == CUDARuntime.id ? try CUDARuntime.open(device: d, entry: e, files: files).encoding : nil
                                      },
                                      check: { _, _ in .passed }, close: { $0?.close() })
            guard case .selected(let e, _, let attempts) = s else { Issue.record("selection: \(s)"); return }
            print("cuda fallback: \(attempts)")
            #expect(e.id == RuntimePolicy.Entry.antCPU.id)
            #expect(attempts.contains { $0.entry == bad.id && $0.result == .error("CUDA: the weights failed their checks") })
            let good = try CUDARuntime.open(device: d, entry: Self.entry(batch: 4, streams: 1), files: files).encoding
            #expect(good.maxWindows >= 1)
            good.close()
        }

        /// Voz through selection with a CUDA entry, against the CPU kernels, on each clip in VOZ_CUDA_CLIPS: needs the
        /// SDK's Ant Kernels files in VOZ_CUDA_SDK_MODEL. Writes both transcripts to VOZ_CUDA_OUT, to compare with the
        /// runner's.
        @Test(.enabled(if: ProcessInfo.processInfo.environment["VOZ_CUDA_SDK_MODEL"] != nil
                           && ProcessInfo.processInfo.environment["VOZ_CUDA_CLIPS"] != nil
                           && ProcessInfo.processInfo.environment["VOZ_CUDA_OUT"] != nil))
        func transcribesThroughSelection() async throws {
            let d = try Self.device()
            let model = URL(fileURLWithPath: Self.env["VOZ_CUDA_SDK_MODEL"]!), out = URL(fileURLWithPath: Self.env["VOZ_CUDA_OUT"]!)
            var cuda = Self.entry(batch: 8, streams: 2)
            cuda.backend.options["weights"] = nil
            cuda.layout.decode = "cpu"
            cuda.evidence = "test"
            let cls = RuntimePolicy.DeviceClass(id: "test-nvidia", vendor: 0x10DE, computeCapability: d.computeCapability)
            let policy = RuntimePolicy(preferences: [.init(deviceClass: cls, entries: [cuda, .antCPU])])
            let wait = GPUOpen.waitSeconds
            GPUOpen.waitSeconds = 300
            defer { GPUOpen.waitSeconds = wait }
            let clips = try FileManager.default.contentsOfDirectory(atPath: Self.env["VOZ_CUDA_CLIPS"]!).filter { $0.hasSuffix(".wav") }.sorted()
            for clip in clips {
                let samples = try await AudioIO.decode(path: Self.env["VOZ_CUDA_CLIPS"]! + "/" + clip, sampleRate: 16_000)
                let cpuVoz = try VozModel.$runtimePolicyOverride.withValue(RuntimePolicy()) {
                    try Voz(modelDirectory: model)
                }
                let cpuText = try await cpuVoz.transcribe(samples: samples).text
                let gpuVoz = try VozModel.$runtimePolicyOverride.withValue(policy) {
                    try Voz(modelDirectory: model)
                }
                let recorder = RunRecorder()
                let t0 = Date()
                let text = try await InferenceContext.$runRecorder.withValue(recorder) { try await gpuVoz.transcribe(samples: samples).text }
                let seconds = -t0.timeIntervalSinceNow
                let backends = Set(recorder.recorded.compactMap(\.backend))
                let name = clip.replacingOccurrences(of: ".wav", with: "")
                try Data(text.utf8).write(to: out.appendingPathComponent("\(name)-sdk-cuda.txt"))
                try Data(cpuText.utf8).write(to: out.appendingPathComponent("\(name)-sdk-cpu.txt"))
                let a = text.split(separator: " "), b = cpuText.split(separator: " ")
                let same = zip(a, b).filter { $0 == $1 }.count
                print("cuda transcript \(name): \(String(format: "%.2f", seconds))s, \(a.count) words, \(same) in place against the CPU kernels' \(b.count), "
                      + "equal \(text == cpuText), backends \(backends.sorted())")
                #expect(backends.contains { $0.contains("GPU") })
            }
        }

        /// Transcriptions on one Voz side by side, each clip in VOZ_CUDA_CLIPS three times at once, give exactly what each
        /// gives alone, text and every word's times, while the device gathers their windows into shared calls. Needs the
        /// SDK's Ant Kernels files in VOZ_CUDA_SDK_MODEL.
        @Test(.enabled(if: ProcessInfo.processInfo.environment["VOZ_CUDA_SDK_MODEL"] != nil
                           && ProcessInfo.processInfo.environment["VOZ_CUDA_CLIPS"] != nil))
        func transcriptionsSideBySideEqualEachAlone() async throws {
            let d = try Self.device()
            let model = URL(fileURLWithPath: Self.env["VOZ_CUDA_SDK_MODEL"]!)
            var cuda = Self.entry(batch: 8, streams: 2)
            cuda.backend.options["weights"] = nil
            cuda.backend.options["poolBatch"] = "128"
            cuda.evidence = "test"
            let cls = RuntimePolicy.DeviceClass(id: "test-nvidia", vendor: 0x10DE, computeCapability: d.computeCapability)
            let policy = RuntimePolicy(preferences: [.init(deviceClass: cls, entries: [cuda, .antCPU])])
            let wait = GPUOpen.waitSeconds
            GPUOpen.waitSeconds = 300
            defer { GPUOpen.waitSeconds = wait }
            let dir = Self.env["VOZ_CUDA_CLIPS"]!
            let names = try FileManager.default.contentsOfDirectory(atPath: dir).filter { $0.hasSuffix(".wav") }.sorted()
            var clips: [[Float]] = []
            for n in names { clips.append(try await AudioIO.decode(path: dir + "/" + n, sampleRate: 16_000)) }
            let voz = try VozModel.$runtimePolicyOverride.withValue(policy) { try Voz(modelDirectory: model) }
            var alone: [Voz.Result] = []
            for c in clips { alone.append(try await voz.transcribe(samples: c)) }
            let before = GPUEncoder.countLock.withLock { GPUEncoder.gatheredCalls }
            let copies = 3
            let t0 = Date()
            let together = try await withThrowingTaskGroup(of: (Int, Voz.Result).self) { group in
                for i in 0..<(clips.count * copies) {
                    let c = clips[i % clips.count]
                    group.addTask { (i, try await voz.transcribe(samples: c)) }
                }
                var r = [Voz.Result?](repeating: nil, count: clips.count * copies)
                for try await (i, x) in group { r[i] = x }
                return r.map { $0! }
            }
            let seconds = -t0.timeIntervalSinceNow
            let gathered = GPUEncoder.countLock.withLock { GPUEncoder.gatheredCalls } - before
            print("cuda side by side: \(clips.count * copies) transcriptions in \(String(format: "%.3f", seconds))s, \(gathered) gathered calls")
            for (i, r) in together.enumerated() {
                let a = alone[i % clips.count]
                #expect(r.text == a.text && r.words == a.words, "\(names[i % clips.count]) copy \(i / clips.count)")
            }
            #expect(gathered > 0)
        }

        /// The same with the library failing a call in the middle (VOZ_CUDA_FAIL_CALL, default the 3rd: the self-test's
        /// result is cached from the first Voz here, so the calls counted are the transcriptions'): the transcriptions in flight when the GPU fails start over the usual way, so every result is
        /// exactly the transcription alone on the GPU or alone on the CPU kernels, some of each, and none fails.
        @Test(.enabled(if: ProcessInfo.processInfo.environment["VOZ_CUDA_SDK_MODEL"] != nil
                           && ProcessInfo.processInfo.environment["VOZ_CUDA_CLIPS"] != nil))
        func aGPUFailureSideBySideRerunsThoseTranscriptions() async throws {
            let d = try Self.device()
            let model = URL(fileURLWithPath: Self.env["VOZ_CUDA_SDK_MODEL"]!)
            var cuda = Self.entry(batch: 8, streams: 2)
            cuda.backend.options["weights"] = nil
            cuda.backend.options["poolBatch"] = "128"
            cuda.evidence = "test"
            let cls = RuntimePolicy.DeviceClass(id: "test-nvidia", vendor: 0x10DE, computeCapability: d.computeCapability)
            let policy = RuntimePolicy(preferences: [.init(deviceClass: cls, entries: [cuda, .antCPU])])
            let wait = GPUOpen.waitSeconds, fail = GPUTestHooks.failAfter
            GPUOpen.waitSeconds = 300
            defer { GPUOpen.waitSeconds = wait; GPUTestHooks.failAfter = fail }
            let dir = Self.env["VOZ_CUDA_CLIPS"]!
            let names = try FileManager.default.contentsOfDirectory(atPath: dir).filter { $0.hasSuffix(".wav") }.sorted()
            var clips: [[Float]] = []
            for n in names { clips.append(try await AudioIO.decode(path: dir + "/" + n, sampleRate: 16_000)) }
            let gpuVoz = try VozModel.$runtimePolicyOverride.withValue(policy) { try Voz(modelDirectory: model) }
            let cpuVoz = try VozModel.$runtimePolicyOverride.withValue(RuntimePolicy()) { try Voz(modelDirectory: model) }
            var gpu: [Voz.Result] = [], cpu: [Voz.Result] = []
            for c in clips { gpu.append(try await gpuVoz.transcribe(samples: c)); cpu.append(try await cpuVoz.transcribe(samples: c)) }
            // A third model on the same library, failing its third call: on the RTX 5090, 23 of 57 transcriptions came
            // back from the GPU and 16 from the CPU kernels, the rest the same either way
            GPUTestHooks.failAfter = Self.env["VOZ_CUDA_FAIL_CALL"].flatMap(Int32.init) ?? 3
            let voz = try VozModel.$runtimePolicyOverride.withValue(policy) { try Voz(modelDirectory: model) }
            let copies = 3
            let together = try await withThrowingTaskGroup(of: (Int, Voz.Result).self) { group in
                for i in 0..<(clips.count * copies) {
                    let c = clips[i % clips.count]
                    group.addTask { (i, try await voz.transcribe(samples: c)) }
                }
                var r = [Voz.Result?](repeating: nil, count: clips.count * copies)
                for try await (i, x) in group { r[i] = x }
                return r.map { $0! }
            }
            var onCPU = 0, onGPU = 0
            for (i, r) in together.enumerated() {
                let k = i % clips.count
                let isGPU = r.text == gpu[k].text && r.words == gpu[k].words, isCPU = r.text == cpu[k].text && r.words == cpu[k].words
                if isCPU && !isGPU { onCPU += 1 }
                if isGPU && !isCPU { onGPU += 1 }
                #expect(isGPU || isCPU, "\(names[k]) copy \(i / clips.count)")
            }
            print("cuda side by side with a failure: \(onGPU) of \(together.count) transcriptions from the GPU, \(onCPU) from the CPU kernels")
            #expect(onCPU > 0 && onGPU > 0)
        }

        /// F2 on the device: cuda.lut, then vulkan.exact on the same GPU, then the CPU kernels, with the library failing a
        /// call in the middle (VOZ_CUDA_FAIL_CALL, default the 8th). The failure walks on to vulkan.exact, not straight to
        /// the CPU kernels: the outcome log counts cuda.lut's runtime failure, and once the walk has settled the model
        /// gives exactly what vulkan.exact alone gives on this GPU, every run.
        @Test(.enabled(if: ProcessInfo.processInfo.environment["VOZ_CUDA_SDK_MODEL"] != nil
                           && ProcessInfo.processInfo.environment["VOZ_CUDA_CLIPS"] != nil))
        func aCUDAFailureWalksOnToVulkanOnTheSameGPU() async throws {
            _ = try Self.device()
            let model = URL(fileURLWithPath: Self.env["VOZ_CUDA_SDK_MODEL"]!)
            var cuda = Self.entry(batch: 8, streams: 2)
            cuda.backend.options["weights"] = nil
            cuda.evidence = "test"
            let vulkan = VozModel.vulkanExact(layout: .init(batch: 8, cpuSlots: 0), state: .on, evidence: "test")
            // No compute capability: the class names the GPU through CUDA and through Vulkan alike.
            let cls = RuntimePolicy.DeviceClass(id: "test-nvidia", vendor: 0x10DE)
            let both = RuntimePolicy(preferences: [.init(deviceClass: cls, entries: [cuda, vulkan, .antCPU])])
            let vulkanOnly = RuntimePolicy(preferences: [.init(deviceClass: cls, entries: [vulkan, .antCPU])])
            let fail = GPUTestHooks.failAfter
            defer { GPUTestHooks.failAfter = fail }
            let dir = Self.env["VOZ_CUDA_CLIPS"]!
            let names = try FileManager.default.contentsOfDirectory(atPath: dir).filter { $0.hasSuffix(".wav") }.sorted()
            var clips: [[Float]] = []
            for n in names { clips.append(try await AudioIO.decode(path: dir + "/" + n, sampleRate: 16_000)) }
            let vk = try VozModel.$runtimePolicyOverride.withValue(vulkanOnly) { try Voz(modelDirectory: model) }
            var want: [Voz.Result] = []
            for c in clips { want.append(try await vk.transcribe(samples: c)) }
            let selection = try #require(VozModel.selectionDirectory(modelDirectory: model))
            func failures() -> Int {
                RuntimeOutcomeLog.reading(directory: selection).rows.filter { $0.entry == "cuda.lut" && $0.result == "failed" }.reduce(0) { $0 + $1.count }
            }
            let before = failures()
            GPUTestHooks.failAfter = Self.env["VOZ_CUDA_FAIL_CALL"].flatMap(Int32.init) ?? 8
            let voz = try VozModel.$runtimePolicyOverride.withValue(both) { try Voz(modelDirectory: model) }
            // The pass that runs into the failure: windows in flight go to the CPU kernels; nothing throws.
            for c in clips { _ = try await voz.transcribe(samples: c) }
            GPUTestHooks.failAfter = 0
            // The outcome row is written on a thread of its own.
            for _ in 0..<50 where failures() == before { try await Task.sleep(nanoseconds: 100_000_000) }
            #expect(failures() == before + 1)
            for (i, c) in clips.enumerated() {
                let r = try await voz.transcribe(samples: c)
                #expect(r.text == want[i].text && r.words == want[i].words, "\(names[i]) after the walk went on to vulkan.exact")
            }
        }

        /// The same walk with the library running out of device memory in a call instead (AKC_OUT_OF_MEMORY on call 1, or
        /// VOZ_CUDA_FAIL_CALL): that launch walks on to vulkan.exact as after a failed open, the outcome log gets an error
        /// row and no failed row, and nothing is kept against cuda.lut, so after two such launches (two failures at run
        /// time would pass it over) the next launch still loads cuda.lut. A plain launch first keeps cuda.lut's pass, so
        /// call 1 is the warm-up of the stream the first transcription then takes: the stream that call left dead must
        /// fail that transcription as out of memory too, not as some other failure.
        @Test(.enabled(if: ProcessInfo.processInfo.environment["VOZ_CUDA_SDK_MODEL"] != nil
                           && ProcessInfo.processInfo.environment["VOZ_CUDA_CLIPS"] != nil))
        func anOutOfMemoryCallWalksOnForThatLaunchOnly() async throws {
            _ = try Self.device()
            let model = URL(fileURLWithPath: Self.env["VOZ_CUDA_SDK_MODEL"]!)
            var cuda = Self.entry(batch: 8, streams: 2)
            cuda.backend.options["weights"] = nil
            cuda.evidence = "test"
            let vulkan = VozModel.vulkanExact(layout: .init(batch: 8, cpuSlots: 0), state: .on, evidence: "test")
            let cls = RuntimePolicy.DeviceClass(id: "test-nvidia", vendor: 0x10DE)
            let both = RuntimePolicy(preferences: [.init(deviceClass: cls, entries: [cuda, vulkan, .antCPU])])
            let fail = GPUTestHooks.failAfter
            defer { GPUTestHooks.failAfter = fail }
            let dir = Self.env["VOZ_CUDA_CLIPS"]!
            let names = try FileManager.default.contentsOfDirectory(atPath: dir).filter { $0.hasSuffix(".wav") }.sorted()
            var clips: [[Float]] = []
            for n in names { clips.append(try await AudioIO.decode(path: dir + "/" + n, sampleRate: 16_000)) }
            let selection = try #require(VozModel.selectionDirectory(modelDirectory: model))
            func rows(_ result: String) -> Int {
                RuntimeOutcomeLog.reading(directory: selection).rows.filter { $0.entry == "cuda.lut" && $0.result == result }.reduce(0) { $0 + $1.count }
            }
            // The rows are written on threads of their own.
            func settle(_ result: String, above n: Int) async throws {
                for _ in 0..<50 where rows(result) <= n { try await Task.sleep(nanoseconds: 100_000_000) }
            }
            do {
                let voz = try VozModel.$runtimePolicyOverride.withValue(both) { try Voz(modelDirectory: model) }
                for c in clips { _ = try await voz.transcribe(samples: c) }
            }
            let failedBefore = rows("failed")
            for launch in 1...2 {
                let errors = rows("error")
                GPUTestHooks.failAfter = -(Self.env["VOZ_CUDA_FAIL_CALL"].flatMap(Int32.init) ?? 1)
                let voz = try VozModel.$runtimePolicyOverride.withValue(both) { try Voz(modelDirectory: model) }
                // Windows in flight go to the CPU kernels and the walk goes on to vulkan.exact; nothing throws.
                for c in clips { _ = try await voz.transcribe(samples: c) }
                GPUTestHooks.failAfter = 0
                try await settle("error", above: errors)
                #expect(rows("error") == errors + 1, "launch \(launch): the out-of-memory call's error row")
                #expect(rows("failed") == failedBefore, "launch \(launch): no run-time failure kept against cuda.lut")
            }
            let loaded = rows("loaded")
            let voz = try VozModel.$runtimePolicyOverride.withValue(both) { try Voz(modelDirectory: model) }
            for c in clips { _ = try await voz.transcribe(samples: c) }
            try await settle("loaded", above: loaded)
            #expect(rows("loaded") == loaded + 1, "the next launch loads cuda.lut again")
        }

        /// F5 on the device, with the compiled policy (cuda.lut, then vulkan.exact, both approximate): a model's first
        /// transcription right after load gives what its later ones give, since the windows wait for the selection
        /// instead of going to the CPU kernels while the GPU opens. Also times what that costs: load and first call with
        /// the wait (GPUOpen.waitSeconds as shipped) and without it (0, the old behavior), alternated, on launches
        /// whose self-test result is kept. VOZ_CLIP is the recording; VOZ_F5_ROUNDS the rounds (default 3).
        @Test(.enabled(if: ProcessInfo.processInfo.environment["VOZ_CUDA_SDK_MODEL"] != nil
                           && ProcessInfo.processInfo.environment["VOZ_CLIP"] != nil))
        func F5_theFirstTranscriptionIsTheLaterOnesAndWhatTheWaitCosts() async throws {
            _ = try Self.device()
            let model = URL(fileURLWithPath: Self.env["VOZ_CUDA_SDK_MODEL"]!)
            let clip = try await AudioIO.decode(path: Self.env["VOZ_CLIP"]!, sampleRate: 16_000)
            let shipped = GPUOpen.waitSeconds
            defer { GPUOpen.waitSeconds = shipped }
            #expect(shipped > 0)
            func launch() async throws -> (load: Double, first: Double, same: Bool) {
                let t0 = Date()
                let voz = try VozModel.$runtimePolicyOverride.withValue(nil) { try Voz(modelDirectory: model) }
                let t1 = Date()
                let first = try await voz.transcribe(samples: clip)
                let t2 = Date()
                // By now the GPU has settled either way: the later transcriptions' reference.
                let later = try await voz.transcribe(samples: clip)
                return (t1.timeIntervalSince(t0), t2.timeIntervalSince(t1), first.text == later.text && first.words == later.words)
            }
            // The warm-up keeps the self-test's pass, so every measured launch is a kept-result launch.
            _ = try await launch()
            var waits: [(Double, Double)] = [], olds: [(Double, Double)] = []
            var oldDiffered = 0
            for _ in 0..<(Self.env["VOZ_F5_ROUNDS"].flatMap(Int.init) ?? 3) {
                GPUOpen.waitSeconds = 0
                let o = try await launch()
                olds.append((o.load, o.first)); if !o.same { oldDiffered += 1 }
                GPUOpen.waitSeconds = shipped
                let w = try await launch()
                waits.append((w.load, w.first))
                #expect(w.same, "the first transcription after load differs from the later ones")
            }
            func median(_ x: [Double]) -> Double { let s = x.sorted(); return s[s.count / 2] }
            print(String(format: "F5 kept-result launches, %d rounds: with the wait load %.3fs first call %.3fs; without it load %.3fs first call %.3fs; "
                         + "without it the first transcript differed from the later ones in %d of %d",
                         waits.count, median(waits.map(\.0)), median(waits.map(\.1)), median(olds.map(\.0)), median(olds.map(\.1)),
                         oldDiffered, olds.count))
        }

        /// The cosine of CUDA's projections against the CPU kernels' on the same .antk, per input: uniform noise like
        /// the self-test's, and Gaussian noise at two scales. VOZ_CUDA_NUMERICS picks the numerics.
        @Test(.enabled(if: ProcessInfo.processInfo.environment["VOZ_CUDA_COSINE"] != nil))
        func cosineAgainstTheCPUKernels() throws {
            let d = try Self.device()
            let dir = URL(fileURLWithPath: Self.env["VOZ_CUDA_MODEL_DIR"]!)
            var entry = Self.entry(batch: 2, streams: 1)
            entry.backend.options["weights"] = nil
            if let n = Self.env["VOZ_CUDA_NUMERICS"] { entry.backend.options["numerics"] = n }
            let e = try CUDARuntime.open(device: d, entry: entry, files: AntModelFiles(directory: dir)).encoding
            defer { e.close() }
            let cpu = try AntSession(modelPath: dir.appendingPathComponent(VozModel.encoderCPU).path, options: AntOptions(threads: 8))
            let lib = try CUDALibrary.shared()
            var g = SplitMix(seed: 0x5eed)
            func gauss() -> Float { Float((-2 * log(max(1e-12, g.unit()))).squareRoot() * cos(2 * .pi * g.unit())) }
            let inputs: [(String, () -> Float)] = [("uniform 2", { Float(g.unit() * 4 - 2) }), ("gauss 1", { gauss() }), ("gauss 0.5", { gauss() * 0.5 })]
            for (name, draw) in inputs {
                for n in [Self.melFrames, 333] {
                    let feats = (0..<(n * Self.mels)).map { _ in draw() }
                    let k = Int(acs_encoder_frames(lib.handle, Int32(n)))
                    var padded = [Float](repeating: 0, count: Self.melFrames * Self.mels)
                    padded.replaceSubrange(0..<feats.count, with: feats)
                    let kk = Int(acs_encoder_frames(lib.handle, Int32(Self.melFrames)))
                    var out = [Float](repeating: 0, count: kk * e.outWidth)
                    try e.encodeBatch(features: padded, melFrames: Self.melFrames, n: [n], keys: [k], out: &out, started: nil)
                    let mine = Array(out[0..<(k * e.outWidth)])
                    let theirs = try cpu.runSync(inputs: ["mels": Tensor(float32: feats, shape: [n, Self.mels]),
                                                          "keys": Tensor(int32: [Int32(k)], shape: [1])], outputs: ["frames"])[0].float32Values ?? []
                    var dot = 0.0, aa = 0.0, bb = 0.0, worst: Float = 0
                    for (x, y) in zip(mine, theirs) { dot += Double(x) * Double(y); aa += Double(x) * Double(x); bb += Double(y) * Double(y); worst = max(worst, abs(x - y)) }
                    print("cuda cosine \(entry.backend.options["numerics"]!) \(name) n=\(n): \(dot / max(1e-30, (aa * bb).squareRoot())), max abs \(worst), counts \(mine.count)/\(theirs.count)")
                }
            }
        }

        /// The lut self-test exercises the lut: with the shipped scales it passes on the voiced signal; with a scale file in
        /// the library's format whose every scale is 64 times too small (the activation table saturates), it fails.
        @Test func aCorruptedLutTableFailsTheVoicedSelfTest() throws {
            let d = try Self.device()
            let dir = URL(fileURLWithPath: Self.env["VOZ_CUDA_MODEL_DIR"]!)
            let c = try ModelLayout.antKernels.assets(dir).configuration
            let cpu = try CPUEncoder(path: dir.appendingPathComponent(VozModel.encoderCPU).path, configuration: c, slot: 0, sharing: nil)
            let bad = FileManager.default.temporaryDirectory.appendingPathComponent("voz-lut-corrupt-\(getpid()).scales")
            defer { try? FileManager.default.removeItem(at: bad) }
            var text = "# corrupted on purpose for the self-test's test, 0 utterances\n"
            for l in 0..<24 { for f in 1...2 { text += "\(l) \(f) 0.0005 128 0.0005 128\n" } }
            try text.write(to: bad, atomically: true, encoding: .utf8)
            for (scales, passes) in [(String?.none, true), (bad.path, false)] {
                var entry = Self.entry(batch: 2, streams: 1)
                if let scales { entry.backend.options["lutScales"] = scales }
                let opened = try CUDARuntime.open(device: d, entry: entry, files: AntModelFiles(directory: dir))
                defer { opened.encoding.close() }
                let g = try GPUEncoder(gpu: opened.encoding, device: d, path: dir.appendingPathComponent(VozModel.encoderCPU).path,
                                       numerics: .approximate, tolerance: 0.98, batch: 2, cpuSlots: 0, melFrames: c.validFrames,
                                       mels: c.nMels, width: c.jointHidden, vocabSize: c.vocabSize)
                let verdict = try g.selfTest(against: CPUSelfTestReference(cpu: cpu) { try ModelLayout.antKernels.assets(dir) })
                print("cuda lut self-test, \(scales == nil ? "shipped scales" : "corrupted scales"): \(verdict ?? "passed")")
                #expect((verdict == nil) == passes)
            }
        }

        /// The shipped .antk: opens once track a's loader lands; until then a clean AKC_BAD_WEIGHTS that leaves CUDA on.
        @Test func opensTheShippedAntk() throws {
            let d = try Self.device()
            let files = AntModelFiles(directory: URL(fileURLWithPath: Self.env["VOZ_CUDA_MODEL_DIR"]!))
            var entry = Self.entry(batch: 4, streams: 1)
            entry.backend.options["weights"] = Self.env["VOZ_CUDA_ANTK"] ?? "ant/encoder.antk"
            do {
                let e = try CUDARuntime.open(device: d, entry: entry, files: files).encoding
                print("cuda .antk: opened, maxWindows \(e.maxWindows)")
                e.close()
            } catch let error as CUDAError {
                print("cuda .antk: \(error.debugDescription)")
                #expect(error.status == AKC_BAD_WEIGHTS)
                #expect((try? CUDARuntime.devices().get())?.isEmpty == false)
            }
        }
    }
}
#endif
