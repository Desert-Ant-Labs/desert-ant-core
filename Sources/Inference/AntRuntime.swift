// The runtimes a RuntimePolicy entry can open, as Swift protocols: AntRuntime for any of them, AntGPUBackend for a GPU
// backend (Vulkan, CUDA) that lists its devices and opens a model's encoder on one. Selection calls them on the
// background open thread; a backend throws rather than hangs, and the CPU kernels serve meanwhile.
#if os(Android) || os(WASI)
import FoundationEssentials
#else
import Foundation
#endif

/// A runtime a policy entry names by `id` (RuntimeBackend.id).
public protocol AntRuntime {
    static var id: String { get }
}

/// A device a GPU backend can run on, as RuntimePolicy matches it.
public typealias AntGPUDeviceInfo = RuntimeDevice

/// Where a model's files are. An entry's options name files relative to it ("weights": "ant/encoder.antk").
public struct AntModelFiles: Sendable, Equatable {
    public var directory: URL
    public init(directory: URL) { self.directory = directory }
    public func url(_ relative: String) -> URL { directory.appendingPathComponent(relative) }
}

/// A model's encoder open on a GPU.
public protocol AntGPUEncoding: AnyObject, Sendable {
    /// Whether the encoder runs its exact numerics (the CPU kernels' arithmetic, operation for operation) rather than
    /// fast ones. Neither is bit-exact on every input, so the self-test judges a GPU entry by its cosine floor.
    var exact: Bool { get }
    /// The most windows one encodeBatch takes.
    var maxWindows: Int { get }
    /// Batches that can be in flight at once.
    var streamCount: Int { get }
    /// Values per encoder frame in `out`.
    var outWidth: Int { get }
    /// Windows' projections: features [w][melFrames][mels], window w with n[w] frames of audio attending to keys[w]
    /// encoder frames. Writes out[w][frames(melFrames)][outWidth]. `started` gets the stream the batch runs on before
    /// any GPU work, for progress(stream:). Throws on any failure; AntGPUError.deviceLost when the device is gone,
    /// AntGPUOutOfMemory when the call ran out of device memory.
    func encodeBatch(features: UnsafePointer<Float>, melFrames: Int, n: [Int], keys: [Int], out: UnsafeMutablePointer<Float>,
                     started: ((Int) -> Void)?) throws
    /// A count that stands still while the stream's device hangs, and what the stream is doing ("capture", "encode").
    func progress(stream: Int) -> (count: UInt64, stage: String)
    /// Frees the device's resources. Returns on a lost or hung device, leaking rather than blocking.
    func close()
    /// Runs the self-test's batches in `body`. A backend whose numerics a noise window can't check runs them on numerics
    /// it can (CUDA's lut runs them on lin=q); throws when it can't set that up.
    func selfTest<T>(_ body: () throws -> T) throws -> T
}

extension AntGPUEncoding {
    public func selfTest<T>(_ body: () throws -> T) throws -> T { try body() }
}

/// One window's greedy decode: its tokens, the frame each starts on and how many frames each spans.
public struct AntGPUTokens: Sendable, Equatable {
    public var tokens: [Int], frames: [Int], durations: [Int]
    public init(tokens: [Int], frames: [Int], durations: [Int]) { self.tokens = tokens; self.frames = frames; self.durations = durations }
}

/// An encoder that also runs the mel front end and the greedy decode on its device, from windows of audio, so only the
/// audio goes over and only the tokens come back.
public protocol AntGPUTranscribing: AnyObject, Sendable {
    /// The numerics the device runs, as the entry names them ("lin=q+lut"), for the self-test's log.
    var numerics: String { get }
    /// Windows' tokens: window w is samples[w] floats (at most a full window) of `audio`, which holds `count` floats, from
    /// offset starts[w]; windows may overlap, and the span crosses to the device once. Framed and masked as the pipeline
    /// frames and masks them. `started` as encodeBatch's. Throws on any failure; AntGPUError.deviceLost when the device
    /// is gone.
    func transcribeBatch(audio: UnsafePointer<Float>, count: Int, starts: [Int], samples: [Int], started: ((Int) -> Void)?) throws
        -> [AntGPUTokens]
    /// The same as transcribeBatch for windows anywhere in memory, as when they come from several recordings: window w is
    /// samples[w] floats at windows[w], copied once on their way to the device.
    func transcribeWindows(_ windows: [UnsafePointer<Float>], samples: [Int], started: ((Int) -> Void)?) throws -> [AntGPUTokens]
    /// The greedy decode alone of projections the host holds: window w is valid[w] rows of outWidth floats, packed one
    /// window after another.
    func decodeBatch(projections: UnsafePointer<Float>, valid: [Int]) throws -> [AntGPUTokens]
    /// The same windows' projections, packed at each window's own encoder frames, as encodeBatch writes them for one window.
    func encodeAudioBatch(audio: UnsafePointer<Float>, count: Int, starts: [Int], samples: [Int], out: UnsafeMutablePointer<Float>) throws
}

/// A transcriber that takes one recording's audio ahead of its windows: the audio goes up, and each window's mel runs,
/// while the caller is still finding the windows, on a stream kept for that recording from beginStage to endStage.
public protocol AntGPUStaging: AntGPUTranscribing {
    /// A stream kept for a recording of `count` floats, its staging begun; nil when no stream is idle or the recording
    /// is longer than one call takes.
    func beginStage(count: Int) throws -> Int?
    /// The recording (`count` floats at `audio`) on its way to the device; returns once `audio` is no longer read. May run
    /// on one thread while stageMel runs on another.
    func stageAudio(stream: Int, audio: UnsafePointer<Float>) throws
    /// Windows `first` on, in order from 0: window w is samples[w] floats from offset starts[w]. Never waits for the GPU.
    func stageMel(stream: Int, first: Int, starts: [Int], samples: [Int]) throws
    /// The tokens transcribeBatch gives for the recording and these windows, the ones stageMel took first; once
    /// stageAudio has returned. `started` as transcribeBatch's.
    func transcribeStaged(stream: Int, starts: [Int], samples: [Int], started: ((Int) -> Void)?) throws -> [AntGPUTokens]
    /// The stream back to the others, whether or not transcribeStaged ran.
    func endStage(stream: Int)
}

/// A model's decoder open on a GPU. Its calls land with the first backend that decodes through this protocol.
public protocol AntGPUDecoding: AnyObject, Sendable {
    func close()
}

public struct AntGPUOpened: Sendable {
    public var encoding: any AntGPUEncoding
    public var decoding: (any AntGPUDecoding)?
    public init(encoding: any AntGPUEncoding, decoding: (any AntGPUDecoding)? = nil) {
        self.encoding = encoding; self.decoding = decoding
    }
}

public enum AntGPUError: Error, Sendable, Equatable {
    /// The device stopped answering. With processWide, the backend is off for the rest of the process.
    case deviceLost(processWide: Bool)
}

/// A call on an open GPU ran out of device memory: another process filled the device after the open. The device and
/// the entry are sound, so selection treats it as it treats a failed open: this launch walks on to the next entry,
/// and nothing counts against the entry for later launches (no RuntimeSelfTestCache.failedAtRunTime).
public struct AntGPUOutOfMemory: RuntimeLoggableError, Sendable, Equatable {
    /// The backend whose call failed, such as "cuda".
    public var backend: String
    public init(backend: String) { self.backend = backend }
    public var description: String { "\(backend): out of GPU memory in a call" }
}

public protocol AntGPUBackend: AntRuntime {
    /// The devices this backend can use; a failure (no loader, no driver, a driver too old) is an error, not a crash.
    static func devices() -> Result<[AntGPUDeviceInfo], Error>
    /// Opens `entry` (its options and layout) on `device` with the model's `files`. Runs on the background open thread.
    static func open(device: AntGPUDeviceInfo, entry: RuntimePolicy.Entry, files: AntModelFiles) throws -> AntGPUOpened
    /// The build of the library this backend loads apart from the SDK, loading it if need be; nil when the kernels ship
    /// inside the SDK or the library doesn't load. Crash blocks and kept self-test results are keyed by it.
    static func library() -> String?
}

public extension AntGPUBackend {
    static func library() -> String? { nil }
}
