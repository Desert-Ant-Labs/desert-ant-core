// On Android the locks are AntLock and AntCondition (Engine+AntKernels.swift), which need the Ant Kernels.
#if canImport(CAntCUDAShim) && (!os(Android) || (canImport(AntKernels) && (arch(arm64) || arch(x86_64))))
import CAntCUDAShim
import DesertAnt
#if os(Android) || os(WASI)
// Do not import Foundation on Android: it pulls in the full ICU payload.
import FoundationEssentials
private typealias CUDALock = AntLock
private typealias CUDACondition = AntCondition
#else
import Foundation
private typealias CUDALock = NSLock
private typealias CUDACondition = NSCondition
#endif

/// Voz's encoder on an NVIDIA GPU through libantcuda.so, loaded at run time. Only Linux loads the library; on Android
/// `devices()` fails and selection keeps the model's default entry. Not built on Windows or Apple platforms.
///
/// The default numerics are the shipped ant/encoder.antk with int8 products and the lut scales ("lin=q+lut"). An
/// entry's options can name other files or numerics: "weights", "lutScales", "numerics", "openTimeoutMs" and
/// "timeoutMs", and "batch" and "streams" where the layout leaves them out.
enum CUDARuntime: AntGPUBackend {
    static let id = "cuda"
    static let vendor: UInt32 = 0x10DE
    static let defaultWeights = "ant/encoder.antk"
    static let defaultNumerics = "lin=q+lut"
    /// The oldest GPUs CUDA opens on: Ampere, compute capability 8.0. devices() still lists an older GPU such as the
    /// T4 (7.5), and open() refuses it without loading weights, so selection moves on to the CPU kernels.
    static let minComputeCapability = [8, 0]

    /// Whether CUDA opens on `device`: compute capability minComputeCapability or newer.
    static func supports(_ device: AntGPUDeviceInfo) -> Bool {
        guard let cc = device.computeCapability, cc.count == 2 else { return false }
        return cc.lexicographicallyPrecedes(minComputeCapability) == false
    }

    /// How long listing devices may take: cuInit has no deadline of its own.
    static let listTimeoutMs: Int32 = 10_000
    /// akc_encode's deadline, under the 12s Voz's GPU encoder waits for progress before it gives up on a batch.
    static let encodeTimeoutMs: Int32 = 10_000

    static func library() -> String? {
        (try? CUDALibrary.shared()).map { String(cString: acs_build_info($0.handle)) }
    }

    static func devices() -> Result<[AntGPUDeviceInfo], Error> {
        Result {
            let lib = try CUDALibrary.shared()
            var count: Int32 = 0
            let listed = withError { acs_device_count(lib.handle, listTimeoutMs, &count, $0, $1) }
            // the library reports a machine with no CUDA device as AKC_NO_DEVICE: an empty list, not a failure
            if akcStatus(listed.0) == AKC_NO_DEVICE { return [] }
            try lib.check(listed)
            var build = [CChar](repeating: 0, count: 64)
            let driverBuild = acs_driver_build(&build, Int32(build.count)) != 0 ? text(build) : nil
            // libantcuda.so ships apart from the SDK: a kept self-test result is the build's that passed it.
            let library = String(cString: acs_build_info(lib.handle))
            return try (0..<count).map { ordinal in
                var info = akc_device_info()
                try lib.check(withError { acs_device_info(lib.handle, ordinal, &info, $0, $1) })
                return AntGPUDeviceInfo(backend: id, vendor: vendor, computeCapability: [Int(info.cc_major), Int(info.cc_minor)],
                                        name: info.nameString, driverName: "NVIDIA", driverVersion: UInt32(clamping: info.driver_version),
                                        driverBuild: driverBuild, uuid: info.uuidBytes, library: library)
            }
        }
    }

    static func open(device: AntGPUDeviceInfo, entry: RuntimePolicy.Entry, files: AntModelFiles) throws -> AntGPUOpened {
        guard supports(device) else {
            let cc = device.computeCapability.map { $0.map(String.init).joined(separator: ".") } ?? "unknown"
            throw CUDAError(status: AKC_ARCH_UNSUPPORTED, message: "\(device.name) has compute capability \(cc); CUDA needs 8.0 or newer")
        }
        let lib = try CUDALibrary.shared()
        let ordinal = try ordinal(of: device, in: lib)
        let o = entry.backend.options
        let weights = files.url(o["weights"] ?? defaultWeights).path
        let lut = GPUTestHooks.lutScales ?? o["lutScales"].map { $0.hasPrefix("/") ? $0 : files.url($0).path }
        let numerics = GPUTestHooks.cudaNumerics ?? o["numerics"] ?? defaultNumerics
        // The mel and the decode run beside the encoder unless the entry asks for the CPU's decode ("decode": "cpu").
        let transcribes = (entry.layout.decode ?? "gpu") != "cpu"
        // An upper bound: 0 lets the library pick the most that fits, and the open may settle lower to fit free memory.
        // A transcribing model takes whole groups of windows a call ("transcribeBatch", 32 by default: one graph of mel,
        // encoder and decode on every GPU the decode takes 32 lanes at once); the encoder alone takes the layout's batch.
        // Recordings transcribed at the same time share calls of up to "poolBatch" windows: by default 1,024 on a GPU of
        // 64GB or more (H100, H200, B200), where a call that size fits beside everything else, and one recording's
        // transcribeBatch on smaller ones, which then open no larger than before.
        let encoderBatch = max(0, entry.layout.batch ?? o["batch"].flatMap(Int.init) ?? 0)
        let transcribeBatch = max(1, o["transcribeBatch"].flatMap(Int.init) ?? 32)
        let large = try memoryBytes(ordinal, lib) >= 64 << 30
        let poolBatch = min(Int(AKC_MAX_WINDOWS), max(transcribeBatch, GPUTestHooks.poolBatch ?? o["poolBatch"].flatMap(Int.init)
                                                       ?? (large ? Int(AKC_MAX_WINDOWS) : transcribeBatch)))
        let maxWindows = transcribes && encoderBatch > 0 ? max(encoderBatch, poolBatch) : encoderBatch
        let streams = max(1, GPUTestHooks.cudaStreams ?? entry.layout.streams ?? o["streams"].flatMap(Int.init) ?? 1)
        let openTimeout = o["openTimeoutMs"].flatMap(Int32.init) ?? 60_000
        let encodeTimeout = o["timeoutMs"].flatMap(Int32.init) ?? encodeTimeoutMs
        let encoding = try CUDAEncoding(lib: lib, ordinal: ordinal, weights: weights, bundle: files.directory.path, numerics: numerics,
                                        lut: lut, maxWindows: maxWindows, streams: streams, openTimeoutMs: openTimeout,
                                        encodeTimeoutMs: encodeTimeout, decode: transcribes)
        return AntGPUOpened(encoding: encoding)
    }

    /// The device's memory, as the library reports it.
    static func memoryBytes(_ ordinal: Int32, _ lib: CUDALibrary) throws -> UInt64 {
        var info = akc_device_info()
        try lib.check(withError { acs_device_info(lib.handle, ordinal, &info, $0, $1) })
        return info.memory_bytes
    }

    /// The CUDA ordinal of the device selection picked, found by uuid: ordinals follow CUDA_VISIBLE_DEVICES.
    static func ordinal(of device: AntGPUDeviceInfo, in lib: CUDALibrary) throws -> Int32 {
        var count: Int32 = 0
        try lib.check(withError { acs_device_count(lib.handle, listTimeoutMs, &count, $0, $1) })
        for i in 0..<count {
            var info = akc_device_info()
            try lib.check(withError { acs_device_info(lib.handle, i, &info, $0, $1) })
            if info.uuidBytes == device.uuid { return i }
        }
        throw CUDAError(status: AKC_NO_DEVICE, message: "no CUDA device has uuid \(device.uuidHex)")
    }
}

/// A failure from libantcuda.so or from loading it. A lost device or a deadline throws AntGPUError.deviceLost instead,
/// and a call that runs out of device memory AntGPUOutOfMemory (CUDALibrary.checkCall).
/// The selection log gets only the status's name: `message` can hold file paths and the driver's own text.
struct CUDAError: RuntimeLoggableError, CustomDebugStringConvertible, Equatable {
    let status: akc_status
    let message: String
    var description: String { "CUDA: \(Self.name(status))" }
    var debugDescription: String { "\(description): \(message)" }

    static func name(_ s: akc_status) -> String {
        switch s {
        case AKC_OK: "ok"
        case AKC_NO_LIBRARY: "no libantcuda.so, or a different ABI"
        case AKC_NO_DRIVER: "no NVIDIA driver, or one too old"
        case AKC_NO_DEVICE: "no such device"
        case AKC_ARCH_UNSUPPORTED: "compute capability not supported"
        case AKC_OUT_OF_MEMORY: "out of GPU memory"
        case AKC_BAD_WEIGHTS: "the weights failed their checks"
        case AKC_BAD_ARGUMENT: "bad argument"
        case AKC_TIMEOUT: "timeout"
        case AKC_DEVICE_LOST: "device lost"
        default: "internal error \(s.rawValue)"
        }
    }
}

func akcStatus(_ r: Int32) -> akc_status { akc_status(rawValue: UInt32(bitPattern: r)) }

/// Runs `body` with an error buffer and returns its status with the text.
func withError(_ body: (UnsafeMutablePointer<CChar>, Int32) -> Int32) -> (Int32, String) {
    var buf = [CChar](repeating: 0, count: 512)
    let r = buf.withUnsafeMutableBufferPointer { body($0.baseAddress!, Int32($0.count)) }
    return (r, text(buf))
}

/// A C string in a buffer, up to its first NUL.
func text(_ buf: [CChar]) -> String {
    String(decoding: buf.prefix { $0 != 0 }.map { UInt8(bitPattern: $0) }, as: UTF8.self)
}

/// libantcuda.so, opened once per process. A load that fails stays failed: the process keeps today's path.
final class CUDALibrary: @unchecked Sendable {
    let handle: OpaquePointer

    init(handle: OpaquePointer) { self.handle = handle }
    deinit { acs_release(handle) }

    private static let lock = CUDALock()
    nonisolated(unsafe) private static var loaded: Result<CUDALibrary, Error>?
    /// Where libantcuda.so is; nil searches the default library path.
    nonisolated(unsafe) static var path: String?

    static func shared() throws -> CUDALibrary {
        lock.lock(); defer { lock.unlock() }
        if loaded == nil {
            var h: OpaquePointer?
            let (r, text) = withError { acs_open_library(path, &h, $0, $1) }
            loaded = akcStatus(r) == AKC_OK && h != nil ? .success(CUDALibrary(handle: h!)) : .failure(CUDAError(status: akcStatus(r), message: text))
        }
        let lib = try loaded!.get()
        if acs_lost(lib.handle) != 0 { throw AntGPUError.deviceLost(processWide: true) }
        return lib
    }

    /// Tests: the library `make` returns from now on, or a fresh load when nil.
    static func replace(_ make: (() throws -> CUDALibrary)?) {
        lock.lock(); defer { lock.unlock() }
        loaded = make.map { m in Result { try m() } }
    }

    /// Throws on a failed status: AntGPUError.deviceLost(processWide: true) on a lost device or a deadline, since
    /// either leaves the whole process's CUDA context unusable.
    func check(_ result: (Int32, String)) throws {
        let (r, text) = result
        let status = akcStatus(r)
        if status == AKC_OK { return }
        if status == AKC_DEVICE_LOST || status == AKC_TIMEOUT {
            Log.warning("CUDA is off for this process: \(text)", source: VozModel.id)
            throw AntGPUError.deviceLost(processWide: true)
        }
        throw CUDAError(status: status, message: text)
    }

    /// check for a call on an open model's stream: AKC_OUT_OF_MEMORY there means another process filled the device after
    /// the open, not that the entry is broken, so it throws AntGPUOutOfMemory, which selection treats as a failed open
    /// (this launch walks on, nothing is kept against cuda.lut). A lost device and every other failure throw as check.
    func checkCall(_ result: (Int32, String)) throws {
        if akcStatus(result.0) == AKC_OUT_OF_MEMORY {
            Log.warning("A CUDA call ran out of device memory: \(result.1)", source: VozModel.id)
            throw AntGPUOutOfMemory(backend: CUDARuntime.id)
        }
        try check(result)
    }
}

/// Voz's encoder, and with the decode its mel and decode too, on one CUDA device: the model's weights once, and one
/// akc_stream per batch in flight.
///
/// The self-test runs the entry's own numerics (the lut for cuda.lut) on the streams that serve users, on GPUEncoder's
/// voiced test signal: a noise window drives the lut far below its floor against the CPU kernels while speech and the
/// voiced signal stay above it, so the check judges what ships.

final class CUDAEncoding: AntGPUEncoding, AntGPUStaging, @unchecked Sendable {
    let lib: CUDALibrary
    let exact = false
    /// The numerics the streams run.
    let numerics: String
    let maxWindows: Int
    let outWidth: Int
    var streamCount: Int { streams.count }
    static let mels = 128

    private let model: OpaquePointer
    private let streams: [OpaquePointer]
    private let encodeTimeoutMs: Int32
    private let cond = CUDACondition()
    private var busy: [Bool]
    /// Streams a call has run on.
    private var used: [Bool]
    private var closed = false

    /// Whether the model was opened with the decode, so transcribeBatch runs.
    let decodes: Bool
    /// The most tokens a window returns: a 15s window emits a few hundred at most.
    static let maxTokens = 2048

    init(lib: CUDALibrary, ordinal: Int32, weights: String, bundle: String, numerics: String, lut: String?, maxWindows: Int,
         streams count: Int, openTimeoutMs: Int32, encodeTimeoutMs: Int32, decode: Bool = false) throws {
        self.lib = lib
        decodes = decode
        self.numerics = numerics
        self.encodeTimeoutMs = encodeTimeoutMs
        var m: OpaquePointer?
        let opened = weights.withCString { w in
            bundle.withCString { b in
                numerics.withCString { n in
                    withOptionalCString(lut) { l in withOptionalCString(GPUTestHooks.cudaSwitches) { sw in
                        var o = akc_options()
                        o.struct_size = Int32(MemoryLayout<akc_options>.size)
                        o.device = ordinal
                        o.weights_path = w
                        o.bundle_dir = b
                        o.numerics = n
                        o.lut_scales = l
                        o.max_windows = Int32(maxWindows)
                        o.streams = Int32(count)
                        o.decode = decode ? 1 : 0
                        o.test_fail_after = GPUTestHooks.failAfter
                        o.open_timeout_ms = openTimeoutMs
                        o.test_switches = sw
                        o.flags = GPUTestHooks.cudaFlags
                        return withError { acs_model_open(lib.handle, &o, &m, $0, $1) }
                    } }
                }
            }
        }
        try lib.check(opened)
        guard let model = m else { throw CUDAError(status: AKC_INTERNAL, message: "akc_model_open returned no model") }
        let settled = Int(acs_model_max_windows(lib.handle, model))
        guard settled >= 1 else {
            acs_model_close(lib.handle, model)
            throw CUDAError(status: AKC_OUT_OF_MEMORY, message: "akc_model_open settled on no windows")
        }
        var made: [OpaquePointer] = []
        do {
            for _ in 0..<count {
                var s: OpaquePointer?
                try lib.check(withError { acs_stream_create(lib.handle, model, &s, $0, $1) })
                guard let s else { throw CUDAError(status: AKC_INTERNAL, message: "akc_stream_create returned no stream") }
                made.append(s)
            }
        } catch {
            for s in made { acs_stream_destroy(lib.handle, s) }
            acs_model_close(lib.handle, model)
            throw error
        }
        self.model = model
        self.maxWindows = maxWindows > 0 ? min(maxWindows, settled) : settled
        self.streams = made
        busy = Array(repeating: false, count: made.count)
        used = busy
        outWidth = Int(acs_projection_width(lib.handle))
    }

    deinit { close() }

    /// Runs `body` on the first idle stream, or on stream `only`; callers keep at most streamCount batches in flight, so
    /// one frees up.
    private func withStream<T>(only: Int? = nil, started: ((Int) -> Void)?, _ body: (OpaquePointer) throws -> T) throws -> T {
        cond.lock()
        var stream: Int?, handle: OpaquePointer?
        while !closed {
            let idle: Int? = if let only { busy[only] ? nil : only } else { busy.firstIndex(of: false) }
            if let i = idle { busy[i] = true; used[i] = true; stream = i; handle = streams[i]; break }
            cond.wait()
        }
        cond.unlock()
        guard let stream, let handle else { throw CUDAError(status: AKC_BAD_ARGUMENT, message: "the CUDA encoder is closed") }
        defer { cond.lock(); busy[stream] = false; cond.broadcast(); cond.unlock() }
        started?(stream)
        return try body(handle)
    }

    func encodeBatch(features: UnsafePointer<Float>, melFrames: Int, n: [Int], keys: [Int], out: UnsafeMutablePointer<Float>,
                     started: ((Int) -> Void)?) throws {
        guard n.count == keys.count, !n.isEmpty, n.count <= maxWindows, n.allSatisfy({ $0 > 0 && $0 <= melFrames }) else {
            throw CUDAError(status: AKC_BAD_ARGUMENT, message: "\(n.count) windows for a batch of \(maxWindows), frames \(n) of \(melFrames)")
        }
        try withStream(started: started) { handle in try encode(on: handle, features: features, melFrames: melFrames, n: n, keys: keys, out: out) }
    }

    private func encode(on handle: OpaquePointer, features: UnsafePointer<Float>, melFrames: Int, n: [Int], keys: [Int],
                        out: UnsafeMutablePointer<Float>) throws {

        // The library takes windows packed at their own lengths; the caller's are padded to melFrames.
        let mels = Self.mels, width = outWidth
        let rows = n.map { Int(acs_encoder_frames(lib.handle, Int32($0))) }
        let padded = Int(acs_encoder_frames(lib.handle, Int32(melFrames)))
        var feats = [Float](repeating: 0, count: n.reduce(0, +) * mels)
        var at = 0
        for (w, frames) in n.enumerated() {
            feats.withUnsafeMutableBufferPointer { f in
                (f.baseAddress! + at).update(from: features + w * melFrames * mels, count: frames * mels)
            }
            at += frames * mels
        }
        var packed = [Float](repeating: 0, count: rows.reduce(0, +) * width)
        let melCounts = n.map(Int32.init), keyCounts = keys.map { Int32(clamping: $0) }
        let timeout = encodeTimeoutMs
        try lib.checkCall(withError { err, len in
            acs_encode(lib.handle, handle, feats, Int32(n.count), melCounts, keyCounts, &packed, timeout, err, len)
        })
        at = 0
        for (w, k) in rows.enumerated() {
            let dst = out + w * padded * width
            packed.withUnsafeBufferPointer { p in dst.update(from: p.baseAddress! + at, count: k * width) }
            if padded > k { (dst + k * width).update(repeating: 0, count: (padded - k) * width) }
            at += k * width
        }
    }

    /// The audio's checks: a batch the model takes, every window 1 to a full window of samples inside the span.
    private func checkAudio(count: Int, starts: [Int], samples: [Int]) throws {
        guard !samples.isEmpty, samples.count <= maxWindows, starts.count == samples.count, count >= 1,
              count <= samples.count * Self.windowSamples,
              zip(starts, samples).allSatisfy({ $1 > 0 && $1 <= Self.windowSamples && $0 >= 0 && $0 + $1 <= count }) else {
            throw CUDAError(status: AKC_BAD_ARGUMENT, message: "\(samples.count) windows in \(count) samples for a batch of \(maxWindows): "
                            + "starts \(starts), samples \(samples)")
        }
    }
    /// The longest window akc_encode_audio and akc_transcribe take: 15s at 16kHz.
    static let windowSamples = 240_000

    func transcribeBatch(audio: UnsafePointer<Float>, count: Int, starts: [Int], samples: [Int], started: ((Int) -> Void)?) throws
        -> [AntGPUTokens] {
        try transcribeBatch(audio: audio, count: count, starts: starts, samples: samples, stream: nil, started: started)
    }

    /// transcribeBatch on stream `only`, or on the first idle one.
    private func transcribeBatch(audio: UnsafePointer<Float>, count: Int, starts: [Int], samples: [Int], stream only: Int?,
                                 started: ((Int) -> Void)? = nil) throws -> [AntGPUTokens] {
        guard decodes else { throw CUDAError(status: AKC_BAD_ARGUMENT, message: "the CUDA model was opened without the decode") }
        try checkAudio(count: count, starts: starts, samples: samples)
        let w = samples.count, k = Self.maxTokens
        var counts = [Int32](repeating: 0, count: w)
        var tokens = [Int32](repeating: 0, count: w * k), frames = tokens, durations = tokens
        let n = samples.map { Int32($0) }, timeout = encodeTimeoutMs
        try withStream(only: only, started: started) { handle in
            try lib.checkCall(withError { err, len in
                acs_transcribe(lib.handle, handle, audio, count, Int32(w), starts, n, Int32(k), &counts, &tokens, &frames, &durations,
                               timeout, err, len)
            })
        }
        return (0..<w).map { i in
            let c = Int(counts[i]), r = (i * k)..<(i * k + c)
            return AntGPUTokens(tokens: tokens[r].map(Int.init), frames: frames[r].map(Int.init), durations: durations[r].map(Int.init))
        }
    }

    func transcribeWindows(_ windows: [UnsafePointer<Float>], samples: [Int], started: ((Int) -> Void)?) throws -> [AntGPUTokens] {
        guard decodes else { throw CUDAError(status: AKC_BAD_ARGUMENT, message: "the CUDA model was opened without the decode") }
        guard !samples.isEmpty, samples.count <= maxWindows, windows.count == samples.count,
              samples.allSatisfy({ $0 > 0 && $0 <= Self.windowSamples }) else {
            throw CUDAError(status: AKC_BAD_ARGUMENT, message: "\(samples.count) windows for a batch of \(maxWindows): samples \(samples)")
        }
        let w = samples.count, k = Self.maxTokens(samples)
        var counts = [Int32](repeating: 0, count: w)
        var tokens = [Int32](repeating: 0, count: w * k), frames = tokens, durations = tokens
        let n = samples.map { Int32($0) }, timeout = encodeTimeoutMs
        let pointers: [UnsafePointer<Float>?] = windows
        try withStream(started: started) { handle in
            try lib.checkCall(withError { err, len in
                acs_transcribe_windows(lib.handle, handle, Int32(w), pointers, n, Int32(k), &counts, &tokens, &frames, &durations,
                                       timeout, err, len)
            })
        }
        return (0..<w).map { i in
            let c = Int(counts[i]), r = (i * k)..<(i * k + c)
            return AntGPUTokens(tokens: tokens[r].map(Int.init), frames: frames[r].map(Int.init), durations: durations[r].map(Int.init))
        }
    }
    /// The most tokens any of these windows can return: each of a window's encoder frames emits at most ten tokens of no
    /// duration before one that advances, so eleven a frame bounds it; never above maxTokens.
    static func maxTokens(_ samples: [Int]) -> Int {
        let frames = samples.map { min(188, (min(1500, $0 / 160 + 1) + 7) / 8) }.max() ?? 1
        return min(maxTokens, frames * 11 + 1)
    }

    func decodeBatch(projections: UnsafePointer<Float>, valid: [Int]) throws -> [AntGPUTokens] {
        guard decodes else { throw CUDAError(status: AKC_BAD_ARGUMENT, message: "the CUDA model was opened without the decode") }
        guard !valid.isEmpty, valid.count <= maxWindows, valid.allSatisfy({ $0 >= 1 && $0 <= 188 }) else {
            throw CUDAError(status: AKC_BAD_ARGUMENT, message: "decode of \(valid.count) windows, valid \(valid)")
        }
        let w = valid.count, k = Self.maxTokens
        var counts = [Int32](repeating: 0, count: w)
        var tokens = [Int32](repeating: 0, count: w * k), frames = tokens, durations = tokens
        let v = valid.map { Int32($0) }, timeout = encodeTimeoutMs
        try withStream(started: nil) { handle in
            try lib.checkCall(withError { err, len in
                acs_decode(lib.handle, handle, projections, Int32(w), v, Int32(k), &counts, &tokens, &frames, &durations, timeout, err, len)
            })
        }
        return (0..<w).map { i in
            let c = Int(counts[i]), r = (i * k)..<(i * k + c)
            return AntGPUTokens(tokens: tokens[r].map(Int.init), frames: frames[r].map(Int.init), durations: durations[r].map(Int.init))
        }
    }

    func encodeAudioBatch(audio: UnsafePointer<Float>, count: Int, starts: [Int], samples: [Int], out: UnsafeMutablePointer<Float>) throws {
        try checkAudio(count: count, starts: starts, samples: samples)
        let n = samples.map { Int32($0) }, timeout = encodeTimeoutMs
        try withStream(started: nil) { handle in
            try lib.checkCall(withError { err, len in
                acs_encode_audio(lib.handle, handle, audio, count, Int32(n.count), starts, n, out, timeout, err, len)
            })
        }
    }

    // MARK: Staging

    /// The recording each staged stream holds, in floats.
    private var stagedCount: [Int: Int] = [:]

    func beginStage(count: Int) throws -> Int? {
        guard decodes, count >= 1, count <= maxWindows * Self.windowSamples else { return nil }
        cond.lock()
        guard !closed, let s = busy.firstIndex(of: false) else { cond.unlock(); return nil }
        busy[s] = true; used[s] = true; stagedCount[s] = count
        cond.unlock()
        do {
            let timeout = encodeTimeoutMs
            try lib.checkCall(withError { err, len in acs_stage_begin(lib.handle, streams[s], count, timeout, err, len) })
        } catch {
            endStage(stream: s)
            throw error
        }
        return s
    }

    func stageAudio(stream s: Int, audio: UnsafePointer<Float>) throws {
        let timeout = encodeTimeoutMs
        try lib.checkCall(withError { err, len in acs_stage_audio(lib.handle, streams[s], audio, timeout, err, len) })
    }

    func stageMel(stream s: Int, first: Int, starts: [Int], samples: [Int]) throws {
        cond.lock(); let count = stagedCount[s] ?? 0; cond.unlock()
        guard !samples.isEmpty, starts.count == samples.count, first >= 0, first + samples.count <= maxWindows,
              zip(starts, samples).allSatisfy({ $1 > 0 && $1 <= Self.windowSamples && $0 >= 0 && $0 + $1 <= count }) else {
            throw CUDAError(status: AKC_BAD_ARGUMENT, message: "windows \(first) on of \(count) samples: starts \(starts), samples \(samples)")
        }
        let n = samples.map { Int32($0) }
        try lib.checkCall(withError { err, len in acs_stage_mel(lib.handle, streams[s], Int32(first), Int32(n.count), starts, n, err, len) })
    }

    func transcribeStaged(stream s: Int, starts: [Int], samples: [Int], started: ((Int) -> Void)?) throws -> [AntGPUTokens] {
        cond.lock(); let count = stagedCount[s] ?? 0; cond.unlock()
        try checkAudio(count: count, starts: starts, samples: samples)
        let w = samples.count, k = Self.maxTokens
        var counts = [Int32](repeating: 0, count: w)
        var tokens = [Int32](repeating: 0, count: w * k), frames = tokens, durations = tokens
        let n = samples.map { Int32($0) }, timeout = encodeTimeoutMs
        started?(s)
        try lib.checkCall(withError { err, len in
            acs_transcribe_staged(lib.handle, streams[s], Int32(w), starts, n, Int32(k), &counts, &tokens, &frames, &durations, timeout, err, len)
        })
        return (0..<w).map { i in
            let c = Int(counts[i]), r = (i * k)..<(i * k + c)
            return AntGPUTokens(tokens: tokens[r].map(Int.init), frames: frames[r].map(Int.init), durations: durations[r].map(Int.init))
        }
    }

    func endStage(stream s: Int) {
        cond.lock(); busy[s] = false; stagedCount[s] = nil; cond.broadcast(); cond.unlock()
    }

    /// One window through each stream no call has run on, one stream at a time, so a transcription that starts
    /// meanwhile finds another idle. The open made every buffer a stream uses; a stream's first call of a batch size
    /// still captures that size's graph, which the self-test does for one stream only.
    func setUpIdleStreams(audio: [Float], samples: Int) throws -> Int {
        var n = 0
        for s in streams.indices {
            cond.lock(); let ran = used[s]; cond.unlock()
            if ran { continue }
            _ = try audio.withUnsafeBufferPointer { a in
                try transcribeBatch(audio: a.baseAddress!, count: samples, starts: [0], samples: [samples], stream: s)
            }
            n += 1
        }
        return n
    }

    func progress(stream: Int) -> (count: UInt64, stage: String) {
        guard streams.indices.contains(stream) else { return (0, "") }
        var count: UInt64 = 0
        var stage: UnsafePointer<CChar>?
        acs_stream_progress(lib.handle, streams[stream], &count, &stage)
        return (count, stage.map { String(cString: $0) } ?? "")
    }

    /// Frees the streams and the weights. A batch still running gets its own deadline to finish; a stream still busy
    /// after that is leaked with the weights. On a lost device the shim leaks everything and returns at once.
    func close() {
        cond.lock()
        if closed { cond.unlock(); return }
        closed = true
        cond.broadcast()
        let until = Date(timeIntervalSinceNow: Double(encodeTimeoutMs) / 1000 + 1)
        while busy.contains(true), acs_lost(lib.handle) == 0, cond.wait(until: until) {}
        let idle = busy
        cond.unlock()
        for (s, b) in zip(streams, idle) where !b { acs_stream_destroy(lib.handle, s) }
        if !idle.contains(true) { acs_model_close(lib.handle, model) }
    }
}

private func withOptionalCString<R>(_ s: String?, _ body: (UnsafePointer<CChar>?) -> R) -> R {
    guard let s else { return body(nil) }
    return s.withCString { body($0) }
}

extension CUDAEncoding: AntGPUWarming {}

extension akc_device_info {
    var nameString: String {
        withUnsafeBytes(of: name) { raw in
            let bytes = raw.prefix { $0 != 0 }
            return String(decoding: bytes, as: UTF8.self)
        }
    }
    var uuidBytes: [UInt8] { withUnsafeBytes(of: uuid) { Array($0) } }
}
#endif
