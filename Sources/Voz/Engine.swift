#if os(Android) || os(WASI)
// Do not import Foundation on Android: it pulls in the full ICU payload.
// Use FoundationEssentials to keep ICU out of the SDK.
import FoundationEssentials
#else
import Foundation
#endif
import DesertAnt

/// How the three models get run, and the only thing that differs between a
/// Neural Engine and a browser.
///
/// `Pipeline` owns the windowing, the lane-batched decode and the splice, and
/// none of that cares which runtime is underneath. What does differ is the cost
/// model at the boundary:
///
/// * Core ML is handed the preallocated `MLMultiArray`s directly and writes its
///   results back into ours through `outputBackings`, so a call copies nothing.
/// * The wasm host copies every tensor across the JavaScript boundary in both
///   directions, so the shapes matter: this is why the decode step takes a
///   gathered `enc_step` and returns two argmaxes rather than taking the whole
///   projection buffer and returning 8198 logits per frame.
///
/// Both are `async` because the JS host is. On Apple the calls never suspend,
/// apart from the encode, which is `async` there so several can be in flight.
protocol Engine: AnyObject {
    /// See the defaults in `extension Engine`.
    func memoryWarning(now: Date) -> Bool
    func reopenAfterMemoryWarning(now: Date)

    /// Windows decoded per dispatch, read from the model rather than assumed.
    var decodeLanes: Int { get }

    /// The runtime encoding now, for the outcome log's loaded row: a GPU that opens after the load replaces the CPU
    /// kernels' entry the load landed on.
    var loadEntry: String { get }
    /// The device class of `loadEntry`, when the policy matched one.
    var loadDeviceClass: String? { get }
    /// Where slot `slot`'s last encode ran, for the transcription's record of its windows; nil when the engine has only
    /// one place to run.
    func encodedOn(slot: Int) -> String?

    /// Windows encoded per dispatch.
    ///
    /// One on Core ML: the Neural Engine is fed a window at a time and the
    /// shipping models are exported that way. More than one in a browser, where
    /// each call costs a dispatch and a readback that batching amortises, and
    /// windows never interact - attention is within a window - so it is exact.
    var encodeBatch: Int { get }
    /// A fixed split of batches between the first `gpuSlots` slots and the rest: batch b goes to the others when
    /// b % every == every - 1, else to the first. nil lends any free slot.
    var fixedSplit: (gpuSlots: Int, every: Int)? { get }
    /// When the free slots are lent out (no fixed split): slots from this index up run on the CPU beside a GPU, and
    /// take a window only when no GPU slot is free and more than `cpuTail` windows remain, so the faster GPU ends the
    /// group. Their output must be the GPU's to the bit, since which windows they take depends on timing.
    var cpuSlotsFrom: Int? { get }
    var cpuTail: Int { get }
    /// Windows a CPU slot takes at once: one when it runs beside this thread, a batch when it shares it.
    var cpuBatch: Int { get }
    /// Whether the engine's slots and decode lanes may carry the windows of several transcriptions at once through a
    /// shared WindowQueue (default false): its encode is exact one window at a time, and its decode step runs each
    /// lane on its own, so a window gives the same tokens whatever shares its calls.
    var sharesWindows: Bool { get }

    /// How many encodes may be in flight at once, and so how many slots of
    /// frontend buffers the pipeline keeps.
    ///
    /// The other half of ``encodeBatch``: batch is how many windows one call
    /// carries, depth is how many calls are outstanding. Core ML places
    /// concurrent requests itself, including across the two Neural Engines of
    /// an Ultra part, so it takes one window per call and several calls at
    /// once; the browser is one call at a time and puts its windows inside it.
    var encodeDepth: Int { get }

    /// Does the decode step reduce its own logits to a token and a duration?
    ///
    /// The Core ML step returns raw logits and the host takes the argmax, which
    /// is free when the result is a shared page. Across a copying boundary the
    /// same choice ships a quarter of a megabyte per call to extract two
    /// integers, so the wasm export reduces in the graph instead.
    var reducesInGraph: Bool { get }

    /// Whether the decode step runs on another processor than the encoder, so
    /// the two can overlap.
    var decodeRunsBesideEncoder: Bool { get }

    /// One batch of windows, from the staged audio rows of `slot` to that
    /// slot's encoder projections.
    ///
    /// Slots share nothing but the read-only `padMask`, so calls on different
    /// slots may overlap. Whether the frontend is a call of its own or folded
    /// into the encoder is the engine's business: both forms leave the same
    /// values in `encOut`.
    ///
    /// `lanes` is how many of the batch's lanes hold a window. The last group
    /// of a file, and every retry, stage fewer than the batch is wide: a
    /// fixed-shape graph runs the empty lanes anyway, while one with a dynamic
    /// batch axis can be handed just the live prefix. It is a parameter rather
    /// than something set beforehand because two encodes are in flight at
    /// depth, and a count kept on the engine would belong to whichever called
    /// last.
    func encode(slot: Int, lanes: Int, buffers: PipelineBuffers,
                isolation: isolated (any Actor)?) async throws

    /// Run one lane-batched decode step.
    ///
    /// Writes either `logits` (Core ML) or `tok`/`dur` (wasm), per
    /// ``reducesInGraph``, along with the new recurrent state.
    /// `activeLanes` hold a window; an engine may skip the rest.
    /// The whole decode on a device, when the engine has one and its policy picks it (default nil).
    var deviceDecoder: DeviceDecoder? { get }
    /// Mel, encoder and decode of whole windows on a device (default nil).
    var deviceTranscriber: DeviceTranscriber? { get }

    func runDecodeStep(embed: Buffer, hIn: Buffer, cIn: Buffer, encStep: Buffer,
                       logits: Buffer, tok: inout [Int32], dur: inout [Int32],
                       hOut: Buffer, cOut: Buffer, activeLanes: [Int],
                       isolation: isolated (any Actor)?) async throws
}


/// A whole decode on a device: every window's tokens with their first frames and ends from the projections
/// [window][joint][frames], as Pipeline's greedy decode makes them without a vocabulary bias.
protocol DeviceDecoder: AnyObject {
    func decode(projections: UnsafePointer<Element>, frames: Int, valid: [Int], blank: Int, durations: [Int]) throws
        -> (tokens: [[Int]], frames: [[Int]], ends: [[Int]])
}

/// Mel, encoder and the greedy decode of whole windows on a device, from their audio: only the audio goes over and only
/// the tokens come back. For windows decoded without a vocabulary bias; not bit-exact to the CPU kernels.
protocol DeviceTranscriber: AnyObject, Sendable {
    /// Where transcriptions side by side run their host work (reads, words): a TaskExecutor with as many threads as the
    /// CPUs the process may use, so a cgroup quota below the machine's cores can't throttle them into the GPU's way.
    /// AnyObject so the protocol needs no TaskExecutor availability; nil to run on Swift's pool.
    var hostExecutor: AnyObject? { get }
    /// Windows one call takes, and calls that may be in flight at once.
    var batchWindows: Int { get }
    var depth: Int { get }
    /// Every window's tokens with their first frames and durations: window w is samples[w] floats of `span` from offset
    /// starts[w]. Throws on any failure; the caller then runs the windows the usual way.
    func transcribe(span: ArraySlice<Float>, starts: [Int], samples: [Int]) async throws -> [AntGPUTokens]
    /// Whether no call is running or waiting: a transcription that finds it so is alone on the device, and can spend
    /// host time while its call runs that side-by-side transcriptions need for feeding it.
    var isIdle: Bool { get }
    /// Under GPUTestHooks.split mel: the device runs the mel and the encoder only, and project gives each window's projections
    /// [frames][width] for the CPU's decode.
    var melOnly: Bool { get }
    func project(span: ArraySlice<Float>, starts: [Int], samples: [Int]) throws -> [[Float]]
    /// One recording staged on the device while the caller finds its windows (DeviceStaging), when the device stages and
    /// nothing else is on it: `span` is the whole recording. nil otherwise, and the caller transcribes as usual.
    func stage(span: ArraySlice<Float>) -> DeviceStaging?
    /// A transcription beside others starts on the device, and ends: a device that gathers their calls sizes its calls
    /// by how many run.
    func transcriptionBegan()
    func transcriptionEnded()
}

extension DeviceTranscriber {
    var isIdle: Bool { false }
    func transcriptionBegan() {}
    func transcriptionEnded() {}
    func stage(span: ArraySlice<Float>) -> DeviceStaging? { nil }
}

/// One recording on a device ahead of its windows (DeviceTranscriber.stage): its audio goes up and each window's mel runs
/// as the caller hands the windows in, in order from window 0, while it is still finding the rest. Ends with transcribe
/// or cancel, either of which gives the device back.
protocol DeviceStaging: AnyObject, Sendable {
    /// Windows `first` on. Never waits for the device; a failure comes back from transcribe.
    func mel(first: Int, starts: [Int], samples: [Int])
    /// Every window's tokens, as DeviceTranscriber.transcribe gives them for the recording: the windows mel took first.
    /// Throws on any failure; the caller then runs the windows the usual way.
    func transcribe(starts: [Int], samples: [Int]) async throws -> [AntGPUTokens]
    /// Ends a staging transcribe never took. Does nothing after transcribe.
    func cancel()
}

extension Engine {
    /// The system's memory warning: releases what the engine can load again later, true when it released anything.
    /// Most engines hold nothing they can do without.
    func memoryWarning(now: Date) -> Bool { false }
    /// Loads again what `memoryWarning` released, once `VozMemory.reopenInterval` has passed. Called as a transcription
    /// starts.
    func reopenAfterMemoryWarning(now: Date) {}
    var fixedSplit: (gpuSlots: Int, every: Int)? { nil }
    var cpuSlotsFrom: Int? { nil }
    var cpuTail: Int { 2 }
    var cpuBatch: Int { encodeBatch }
    var sharesWindows: Bool { false }
    /// Mel, encoder and decode on a device, when the engine's GPU has them and its policy picks them.
    var deviceTranscriber: DeviceTranscriber? { nil }
    var loadEntry: String { String(describing: type(of: self)) }
    var loadDeviceClass: String? { nil }
    /// The decode on a device, when the engine has one and its policy picks it.
    var deviceDecoder: DeviceDecoder? { nil }
    func encodedOn(slot: Int) -> String? { nil }
}

/// Which steps beside the encoder run on the device.
enum GPUSplit: String { case both = "", mel, decode }

/// Switches for tests and measurements, never reachable in a shipping build: the test targets set them; debug and
/// bench builds (-D DESERTANT_BENCH) also read them from the environment, for the benchmark runners.
enum GPUTestHooks {
    /// Runs as Voz releases the pipeline it held, before the heap is trimmed, in the task that released it: the GPU
    /// fall-through's test checks there that the failed engine is already gone.
    @TaskLocal static var beforeTrim: (@Sendable () -> Void)?
    /// The library fails its Nth encode, decode or transcribe call (VOZ_CUDA_TEST_FAIL_AFTER), to drive the fallback; -N
    /// fails call N with AKC_OUT_OF_MEMORY instead, as a full device would.
    nonisolated(unsafe) static var failAfter: Int32 = env("VOZ_CUDA_TEST_FAIL_AFTER").flatMap(Int32.init) ?? 0
    /// A scale file in place of the entry's (VOZ_CUDA_TEST_LUT_SCALES), to break the lut and see the self-test fail.
    nonisolated(unsafe) static var lutScales: String? = env("VOZ_CUDA_TEST_LUT_SCALES")
    /// Which of the mel and the decode run beside the encoder (VOZ_GPU_SPLIT=mel or decode), to measure each.
    nonisolated(unsafe) static var split: GPUSplit = env("VOZ_GPU_SPLIT").flatMap(GPUSplit.init(rawValue:)) ?? .both
    /// The windows a CUDA call gathered from recordings transcribed at the same time may carry (VOZ_CUDA_TEST_POOL_BATCH),
    /// in place of the entry's poolBatch, to measure gathering on a GPU whose default keeps one recording's batch.
    nonisolated(unsafe) static var poolBatch: Int? = env("VOZ_CUDA_TEST_POOL_BATCH").flatMap(Int.init)
    /// The most encoder rows a gathered CUDA call carries (VOZ_CUDA_TEST_POOL_ROWS), in place of the entry's poolRows.
    nonisolated(unsafe) static var poolRows: Int? = env("VOZ_CUDA_TEST_POOL_ROWS").flatMap(Int.init)
    /// The CUDA streams (VOZ_CUDA_TEST_STREAMS), in place of the entry's layout.
    nonisolated(unsafe) static var cudaStreams: Int? = env("VOZ_CUDA_TEST_STREAMS").flatMap(Int.init)
    /// More akc_options.flags for the CUDA open (VOZ_CUDA_TEST_FLAGS, a number: 16 AKC_NO_PACK, 32 AKC_FF_DOWN_TMA), for A/B runs.
    nonisolated(unsafe) static var cudaFlags: Int32 = env("VOZ_CUDA_TEST_FLAGS").flatMap(Int32.init) ?? 0
    /// Numerics in place of the CUDA entry's (VOZ_CUDA_TEST_NUMERICS: lin=q+lut, lin=q or lin=h), to compare with builds
    /// that ran other numerics.
    nonisolated(unsafe) static var cudaNumerics: String? = env("VOZ_CUDA_TEST_NUMERICS")
    /// Side-by-side transcriptions enter Voz's actor before and after each run, as they did before the lane
    /// (VOZ_TEST_BESIDE_THROUGH_ACTOR=1), or run on Swift's pool instead of the device's host executor
    /// (VOZ_TEST_BESIDE_ON_POOL=1), to measure where host work belongs.
    nonisolated(unsafe) static var besideThroughActor = env("VOZ_TEST_BESIDE_THROUGH_ACTOR") == "1"
    nonisolated(unsafe) static var besideOnPool = env("VOZ_TEST_BESIDE_ON_POOL") == "1"
    /// Windows a recording sends a device call (VOZ_TEST_CALL_WINDOWS), in place of the device's batchWindows; a call of
    /// that many starts on a second stream without waiting for company, to measure one long recording over two streams.
    nonisolated(unsafe) static var callWindows: Int? = env("VOZ_TEST_CALL_WINDOWS").flatMap(Int.init)
    /// Threads of the device's host executor (VOZ_TEST_HOST_THREADS), in place of CPUProfile.cpus.
    nonisolated(unsafe) static var hostThreads: Int? = env("VOZ_TEST_HOST_THREADS").flatMap(Int.init)
    /// The kernels' switches for akc_options.test_switches (VOZ_CUDA_TEST_SWITCHES, "NAME=value;..."), for A/B runs.
    nonisolated(unsafe) static var cudaSwitches: String? = env("VOZ_CUDA_TEST_SWITCHES")
    /// Word ends' frame energies worked out while the device runs (VOZ_TEST_ENERGIES_EARLY=0: after it, as before).
    nonisolated(unsafe) static var energiesEarly = env("VOZ_TEST_ENERGIES_EARLY") != "0"
    /// The device's streams set up once it opens (GPUEncoder.warmUp; VOZ_GPU_WARM=0 turns it off), for before-and-after
    /// comparisons.
    nonisolated(unsafe) static var warm = env("VOZ_GPU_WARM") != "0"
    /// A lone recording's audio and mel staged on the device while its windows are found (VOZ_TEST_STAGE=0 turns it
    /// off), for before-and-after comparisons.
    nonisolated(unsafe) static var stage = env("VOZ_TEST_STAGE") != "0"
    /// The device transcriber at all (VOZ_GPU_TRANSCRIBE=0 turns it off), for before-and-after comparisons.
    nonisolated(unsafe) static var transcribe = env("VOZ_GPU_TRANSCRIBE") != "0"

    private static func env(_ name: String) -> String? {
        #if DEBUG || DESERTANT_BENCH
        return ProcessInfo.processInfo.environment[name]
        #else
        return nil
        #endif
    }
}
