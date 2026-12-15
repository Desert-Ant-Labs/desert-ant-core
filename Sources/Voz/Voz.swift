#if canImport(CoreML)
import CoreML
#endif
#if os(Android) || os(WASI)
// Do not import Foundation on Android: it pulls in the full ICU payload.
// Use FoundationEssentials to keep ICU out of the SDK.
import FoundationEssentials
#else
import Foundation
#endif
import DesertAnt

public enum VozError: Error, CustomStringConvertible, Sendable {
    case unsupportedPlatform
    case invalidModel(String)
    case invalidAudio(String)
    /// The model version this SDK loads isn't on the Hub yet, so it can't download; a model directory you have
    /// still loads.
    case modelUnavailable(String)
    /// The runtime this device has for Voz can't run here: on Android, Linux and Windows that's the Ant Kernels, whose
    /// self-test failed on this CPU, whose file didn't load, or which computed a value that isn't finite.
    case unsupported(String)

    public var description: String {
        switch self {
        case .unsupportedPlatform:
            return "Voz has no inference backend on this platform"
        case .unsupported(let m): return "Voz can't run on this device: \(m)"
        case .invalidModel(let m): return "invalid model: \(m)"
        case .invalidAudio(let m): return "invalid audio: \(m)"
        case .modelUnavailable(let m): return "model unavailable: \(m)"
        }
    }
}

extension VozModel {
    /// `body`, a download of this version's files, with the Hub's answer that it doesn't have them (no such tag yet,
    /// or a tag without these files) as a VozError.
    static func downloading<T>(_ body: () async throws -> T) async throws -> T {
        do {
            return try await body()
        } catch ModelStoreError.notInRepo {
            throw VozError.modelUnavailable("Voz \(revision) isn't available to download yet")
        }
    }
}

/// On-device speech recognition: a transcript with word-level timestamps.
/// On Apple platforms the encoder runs on the Neural Engine and the decoder
/// on the CPU; on Android, Linux and Windows the whole pipeline runs on the Ant Kernels, on a GPU the runtime policy
/// gates for this device or on the CPU.
///
/// ```swift
/// let voz = try await Voz()
/// let result = try await voz.transcribe(url) { print($0.fractionCompleted) }
/// print(result.text, result.words.first?.start ?? 0)
/// ```
///
/// The model downloads on first use and is cached; pass a `directory` to adopt
/// files you have already placed somewhere, or call ``download(progress:)`` to
/// fetch it ahead of time. On Apple platforms, use a writable folder so the
/// SDK can save the Core ML programs there.
public actor Voz {

    /// How far along a transcription is.
    public struct Progress: Sendable {
        /// 0...1 over the whole request.
        public let fractionCompleted: Double
    }

    public struct Result: Sendable {
        public let text: String
        /// Resolution is 80 ms.
        public let words: [Word]
        /// Length of the audio transcribed.
        public let duration: TimeInterval
        /// Wall-clock time spent transcribing it.
        public let processingTime: TimeInterval
        /// Seconds of audio processed per second of wall clock.
        public var realtimeFactor: Double {
            processingTime > 0 ? duration / processingTime : 0
        }
    }

    // Released through ModelLifetime, as every model SDK's runtime is (LoadedModel), so the heap is trimmed once it's gone.
    private let lifetime: ModelLifetime<Pipeline>
    private var pipeline: Pipeline { lifetime.value }
    #if !os(WASI)
    /// This load's row in the outcome log, which takes the throttling of the first runs.
    private var load: RuntimeLoad?
    #endif
    #if os(Windows) && canImport(AntKernels) && (arch(arm64) || arch(x86_64))
    /// The runtime Voz moves to when the GPU the policy planned doesn't open: the CPU kernels in their own layout.
    private var gpuFallThrough: GPUFallThrough<Pipeline>?
    #endif
    // Actor isolation is not a lock across awaits, and a transcription suspends
    // at every model call (the browser's are promises, and the native decode
    // join is an await) while the pipeline's buffers are still live. Two
    // concurrent calls would interleave into one set of them.
    private var transcribing = false
    private var waiting: [CheckedContinuation<Void, Never>] = []
    /// The time the reopen after a memory warning is held against; tests stand in another.
    private var memoryClock: @Sendable () -> Date = { Date() }
    #if canImport(CoreML)
    /// Calls memoryWarning on the system's memory warning. Set once, in the initializer.
    private nonisolated(unsafe) var pressure: DispatchSourceMemoryPressure?
    deinit { pressure?.cancel() }
    #endif
    #if canImport(AntKernels) && canImport(CAntGPU) && (os(Linux) || os(Android) || os(Windows)) && (arch(arm64) || arch(x86_64))
    /// Device-only pipelines for transcriptions beside each other (``transcribeBeside``), behind a lock of their own so
    /// a transcription on the device never waits for this actor.
    private nonisolated let beside = BesideLane()
    #endif

    private func acquirePipeline() async {
        if transcribing {
            await withCheckedContinuation { waiting.append($0) }
        } else {
            transcribing = true
        }
    }

    /// The system's memory warning (iOS's on its own, Android's onTrimMemory through the Kotlin SDK): releases what Voz
    /// can load again (see `VozMemory`), once the windows in flight end, and runs on what stays. The first
    /// transcription that starts `VozMemory.reopenInterval` later loads it again. True when anything was released.
    @discardableResult
    func memoryWarning() -> Bool {
        let released = pipeline.engine.memoryWarning(now: memoryClock())
        #if canImport(AntKernels) && canImport(CAntGPU) && (os(Linux) || os(Android) || os(Windows)) && (arch(arm64) || arch(x86_64))
        beside.trim()
        #endif
        if released { Log.warning("Voz released what it can load again on a memory warning", source: VozModel.id) }
        return released
    }

    /// Tests: the time the reopen after a memory warning is held against.
    func setMemoryClock(_ clock: @escaping @Sendable () -> Date) { memoryClock = clock }

    #if canImport(CoreML)
    /// Tests: how many narrow decode steps the Core ML engine holds.
    var narrowDecodeSteps: Int { (pipeline.engine as? CoreMLEngine)?.narrowSteps ?? 0 }
    #endif

    private func releasePipeline() {
        if waiting.isEmpty {
            transcribing = false
        } else {
            waiting.removeFirst().resume()
        }
    }
    /// Audio rate the model expects. Input at another rate is resampled.
    public nonisolated let sampleRate: Double


    /// The languages the model was trained on, as ISO 639-1 codes.
    ///
    /// It does not detect which one it is hearing, and audio in a language that
    /// is not here produces confident nonsense rather than an error. A caller
    /// routing mixed input should name the language first (see `Ear`) and check
    /// it against this set.
    public static let supportedLanguages: Set<String> = [
        "bg", "cs", "da", "de", "el", "en", "es", "et", "fi",
        "fr", "hr", "hu", "it", "lt", "lv", "mt", "nl", "pl",
        "pt", "ro", "ru", "sk", "sl", "sv", "uk",
    ]

    // MARK: - Availability

    /// Whether the model is already on disk, so a caller can decide whether to
    /// show a download step.
    public static func isDownloaded(directory: String? = nil, cacheRoot: String? = nil) -> Bool {
        VozModel.isAvailable(directory: directory, cacheRoot: cacheRoot)
    }

    /// Download the weights and return the download directory. Both scopes use the same files.
    /// Pass the returned folder to `Voz(directory:)`. On Apple this download also builds the Core ML programs.
    /// Core ML can still take time to open them on first use.
    @discardableResult
    public static func download(
        directory: String? = nil,
        cacheRoot: String? = nil,
        computeUnits: ComputeUnits = .all,
        scope: DownloadScope = .selectedRuntime,
        progress: @Sendable @escaping (DownloadProgress) -> Void = { _ in }
    ) async throws -> String {
        try await VozModel.downloading {
            let stored = try await VozModel.resolve(directory: directory, cacheRoot: cacheRoot, scope: scope, progress: progress)
            _ = try await VozModel.distribution.prepare(stored)
            return stored.rootPath
        }
    }

    // MARK: - Creation

    #if canImport(CoreML) || (canImport(AntKernels) && (os(Linux) || os(Android) || os(Windows)) && (arch(arm64) || arch(x86_64)))
    /// Load the model, downloading it first if needed. `computeUnits` is the hardware Voz may run on (see
    /// ``ComputeUnits``).
    ///
    /// On Android, Linux and Windows the whole pipeline runs on the Ant Kernels, which have no stand-in there: a
    /// device they can't run on throws ``VozError/unsupported(_:)``.
    public init(
        directory: String? = nil,
        cacheRoot: String? = nil,
        computeUnits: ComputeUnits = .all,
        progress: @Sendable @escaping (DownloadProgress) -> Void = { _ in }
    ) async throws {
        guard VozModel.supports(.current) else { throw VozError.unsupportedPlatform }
        #if !canImport(CoreML)
        let computeUnits = computeUnits.onThisPlatform(model: VozModel.id)
        #if os(Android) && canImport(AntKernels) && canImport(CAntGPU) && (arch(arm64) || arch(x86_64))
        // The app's cache directory, where the GPU's compiled pipelines are kept between launches.
        if let cacheRoot, GPUOpen.appCacheRoot == nil { GPUOpen.appCacheRoot = cacheRoot }
        #endif
        #endif
        let prepared = try await VozModel.downloading {
            let stored = try await VozModel.resolve(directory: directory, cacheRoot: cacheRoot, progress: progress)
            return try await VozModel.distribution.prepare(stored)
        }
        try self.init(modelDirectory: URL(fileURLWithPath: prepared.rootPath), computeUnits: computeUnits)
    }
    #endif

    #if canImport(CoreML)
    /// Open a directory of compiled programs and sidecars. Use the async initializer
    /// `Voz(directory:)` for a directory of Ant Kernels weights.
    ///
    /// With `.all` the encoder tries the Neural Engine first, then the CPU if the program fails to open.
    /// `.cpuAndGPU` and `.cpuAndNPU` try the preferred processor first. `.cpuOnly` limits the encoder to the CPU.
    /// The decode step always runs on the CPU.
    public init(modelDirectory: URL, computeUnits: ComputeUnits = .all) throws {
        try self.init(modelDirectory: modelDirectory, policy: CoreMLPolicy.policy(computeUnits, model: VozModel.coreMLPolicy),
                      exactly: nil)
    }

    /// Load from a directory of model files you manage yourself, with the
    /// encoder on Core ML's `computeUnits` as they are and the
    /// decode step on the CPU. With nil, the same as `computeUnits: .all`.
    @available(*, deprecated, message: "Pass ComputeUnits: .cpuOnly, .cpuAndGPU, .cpuAndNPU or .all")
    public init(modelDirectory: URL, computeUnits: MLComputeUnits?) throws {
        try self.init(modelDirectory: modelDirectory, policy: VozModel.coreMLPolicy, exactly: computeUnits)
    }

    private init(modelDirectory: URL, policy: RuntimePolicy, exactly computeUnits: MLComputeUnits?) throws {
        let load = VozModel.beginLoad(modelDirectory: modelDirectory)
        let modelDirectory = try ModelLayout.coreML.resolve(modelDirectory)
        let assets = try Assets(directory: modelDirectory, meta: ModelLayout.coreML.geometry)
        // The decoder's lane count sizes the buffers shared with the encoder.
        let decodeStep = try CoreMLEngine.loadDecodeStep(directory: modelDirectory)
        let lanes = try CoreMLEngine.declaredLanes(of: decodeStep)
        let buffers = try PipelineBuffers(configuration: assets.configuration, lanes: lanes,
                                          batch: 1, depth: CoreMLEngine.encodeDepthForLoad)
        func open(_ units: MLComputeUnits) throws -> CoreMLEngine {
            try CoreMLEngine(directory: modelDirectory, computeUnits: units, decodeStep: decodeStep, buffers: buffers)
        }
        let engine: CoreMLEngine
        if let computeUnits {
            engine = try open(computeUnits)
        } else {
            engine = try CoreMLPolicy.open(model: VozModel.id, policy: policy) { try open($0.mlComputeUnits) }
        }
        lifetime = ModelLifetime(Pipeline(assets: assets, engine: engine, buffers: buffers))
        sampleRate = Double(assets.configuration.sampleRate)
        self.load = load
        load.loaded(entry: engine.loadEntry)
        licenseOnLoad(VozModel.sdkInfo)
        let source = DispatchSource.makeMemoryPressureSource(eventMask: [.warning, .critical], queue: .global(qos: .utility))
        source.setEventHandler { [weak self] in
            guard let self else { return }
            Task { await self.memoryWarning() }
        }
        source.resume()
        pressure = source
    }
    #elseif canImport(AntKernels) && (os(Linux) || os(Android) || os(Windows)) && (arch(arm64) || arch(x86_64))
    /// Load from a directory of model files you manage yourself: the Ant Kernels' file (`ant/encoder.antk`), with
    /// `meta.json`, `vocab.json` and `embedding.f16` beside it (``VozModel/runtimeFiles``). The mel, the encoder and the
    /// decode step all run on the Ant Kernels; nothing else runs Voz here. Throws ``VozError/unsupported(_:)`` when the
    /// Ant Kernels can't run on this device, and ``VozError/invalidModel(_:)`` for a file without a decode step.
    ///
    /// With `.cpuOnly`, no GPU is listed or opened. Every other value lets the runtime policy put the encoder on a GPU
    /// where one passes its self-test, which is all a GPU or NPU preference can do here.
    public init(modelDirectory: URL, computeUnits: ComputeUnits = .all) throws {
        let computeUnits = computeUnits.onThisPlatform(model: VozModel.id)
        let load = VozModel.beginLoad(modelDirectory: modelDirectory)
        let (assets, engine, buffers) = try Self.antKernels(modelDirectory, computeUnits: computeUnits)
        #if os(Windows)
        self.init(assets: assets, engine: engine, buffers: buffers,
                  gpuFallThrough: Self.fallThrough(engine, directory: modelDirectory), load: load)
        #else
        self.init(assets: assets, engine: engine, buffers: buffers, load: load)
        #endif
    }

    #if os(Windows)
    /// Load from a directory of model files you manage yourself: `computeUnits: .all` for true, `.cpuOnly` for false.
    @available(*, deprecated, message: "Pass computeUnits: .cpuOnly in place of useGPU: false")
    public init(modelDirectory: URL, useGPU: Bool) throws {
        try self.init(modelDirectory: modelDirectory, computeUnits: useGPU ? .all : .cpuOnly)
    }
    #endif

    /// The Ant Kernels over `directory`, with the GPU `computeUnits` allow.
    static func antKernels(_ directory: URL, computeUnits: ComputeUnits) throws -> (Assets, AntEngine, PipelineBuffers) {
        let directory = try ModelLayout.antKernels.resolve(directory)
        let assets = try ModelLayout.antKernels.assets(directory)
        let (engine, buffers) = try VozModel.withComputeUnits(computeUnits) {
            try AntEngine.load(directory: directory, configuration: assets.configuration)
        }
        return (assets, engine, buffers)
    }

    #if os(Windows)
    /// After a GPU the policy planned, when it fails to open or fails its self-test: the CPU kernels rebuilt in their own
    /// layout, as a `.cpuOnly` load builds them. The move goes into selection's outcomes beside the GPU's own rows. Nil
    /// when no GPU was planned.
    private static func fallThrough(_ engine: AntEngine, directory: URL) -> GPUFallThrough<Pipeline>? {
        guard engine.plannedGPU else { return nil }
        return .after(gpuFailed: { engine.gpuDidNotOpen }, cpuKernels: { try cpuKernelsPipeline(directory) }, moved: { entry in
            guard let dir = VozModel.selectionDirectory(modelDirectory: directory) else { return }
            RuntimeOutcomeLog.update(directory: dir) {
                $0.add(model: VozModel.id, deviceClass: nil, entry: entry.id, result: "fellThrough", detail: "no GPU entry left")
            }
        })
    }
    #endif

    /// The CPU kernels over the Ant Kernels' files in `directory`, built exactly as a `.cpuOnly` load builds them.
    static func cpuKernelsPipeline(_ directory: URL) throws -> Pipeline {
        let (assets, engine, buffers) = try antKernels(directory, computeUnits: .cpuOnly)
        return Pipeline(assets: assets, engine: engine, buffers: buffers)
    }
    #endif

    /// Load from sidecars and an engine the caller built.
    ///
    /// This is the seam the wasm entry point uses: the browser fetched the
    /// files and compiled the models itself, so there is no directory to read.
    #if os(WASI)
    init(assets: Assets, engine: Engine, buffers: PipelineBuffers) {
        lifetime = ModelLifetime(Pipeline(assets: assets, engine: engine, buffers: buffers))
        sampleRate = Double(assets.configuration.sampleRate)
        licenseOnLoad(VozModel.sdkInfo)
    }
    #else
    init(assets: Assets, engine: Engine, buffers: PipelineBuffers, load: RuntimeLoad? = nil) {
        lifetime = ModelLifetime(Pipeline(assets: assets, engine: engine, buffers: buffers))
        sampleRate = Double(assets.configuration.sampleRate)
        self.load = Self.loaded(load, engine)
        licenseOnLoad(VozModel.sdkInfo)
    }
    #endif

    #if os(Windows) && canImport(AntKernels) && (arch(arm64) || arch(x86_64))
    init(assets: Assets, engine: Engine, buffers: PipelineBuffers,
         gpuFallThrough: GPUFallThrough<Pipeline>? = nil, load: RuntimeLoad? = nil) {
        lifetime = ModelLifetime(Pipeline(assets: assets, engine: engine, buffers: buffers)) {
            GPUTestHooks.beforeTrim?()
            FreedMemory.trim()
        }
        sampleRate = Double(assets.configuration.sampleRate)
        self.load = Self.loaded(load, engine)
        self.gpuFallThrough = gpuFallThrough
        licenseOnLoad(VozModel.sdkInfo)
    }

    #endif

    // MARK: - Transcription

    /// Transcribe mono samples at ``sampleRate``.
    ///
    /// `vocabulary`: names and terms the audio likely contains, cased as they
    /// should be written. Keep it relevant to the recording.
    public nonisolated func transcribe(
        samples: [Float],
        vocabulary: [String] = [],
        progress: @Sendable (Progress) -> Void = { _ in }
    ) async throws -> Result {
        guard !samples.isEmpty else { throw VozError.invalidAudio("no samples") }
        try Self.requireFinite(samples)
        #if canImport(AntKernels) && canImport(CAntGPU) && (os(Linux) || os(Android) || os(Windows)) && (arch(arm64) || arch(x86_64))
        // Beside any others on the device without entering the actor: the caller's task goes straight to the device's
        // host executor, and Swift's pool does no work for it. The first transcription sets the lane up in the actor.
        if vocabulary.isEmpty, !GPUTestHooks.besideThroughActor, let p = beside.take(),
           let r = try await transcribeBeside(p, samples: samples, duration: Double(samples.count) / sampleRate, progress: progress) {
            return r
        }
        #endif
        return try await transcribeInTurn(samples: samples, vocabulary: vocabulary, progress: progress)
    }

    /// transcribe(samples:) in the actor: sets up the side-by-side lane when the device transcribes, else takes
    /// `pipeline` in turn.
    private func transcribeInTurn(
        samples: [Float],
        vocabulary: [String],
        progress: @Sendable (Progress) -> Void
    ) async throws -> Result {
        let duration = Double(samples.count) / sampleRate
        #if canImport(AntKernels) && canImport(CAntGPU) && (os(Linux) || os(Android) || os(Windows)) && (arch(arm64) || arch(x86_64))
        if vocabulary.isEmpty, pipeline.transcribesOnDevice, beside.open(from: pipeline, load: load), let p = beside.take(),
           let r = try await transcribeBeside(p, samples: samples, duration: duration, progress: progress) {
            return r
        }
        #endif
        // The device-only lane above takes engines whose device transcribes every window (the CUDA entries); the shared
        // window queue takes the engines whose slots and lanes run windows of several recordings (Engine.sharesWindows).
        if let r = try await transcribeShared(samples: samples, duration: duration, vocabulary: vocabulary, progress: progress) { return r }
        return try await transcribe(stream: ArrayAudioStream(samples), duration: duration, vocabulary: vocabulary, progress: progress)
    }

    /// Where the last transcription encoded each window, as runs of windows ("0-3 cpu-opening, 4-63 gpu-vulkan-exact"),
    /// when the engine has more than one place to run; logged at info after each transcription, on `pipeline` or beside
    /// it.
    #if canImport(AntKernels) && canImport(CAntGPU) && (os(Linux) || os(Android) || os(Windows)) && (arch(arm64) || arch(x86_64))
    /// Kept by the side-by-side lane, which both paths write, so a transcription beside others records it without
    /// entering the actor.
    nonisolated var windowPlacements: String? { beside.placements }

    /// Records and logs where `p`'s last run encoded its windows.
    private nonisolated func noteWindowPlacements(_ p: Pipeline) {
        let placed = Pipeline.summary(p.placements)
        beside.placements = placed
        if let placed { Log.info("windows encoded on: \(placed)", source: VozModel.id) }
    }
    #else
    private(set) var windowPlacements: String?

    /// Records and logs where `p`'s last run encoded its windows.
    private func noteWindowPlacements(_ p: Pipeline) {
        windowPlacements = Pipeline.summary(p.placements)
        if let placed = windowPlacements { Log.info("windows encoded on: \(placed)", source: VozModel.id) }
    }
    #endif

    /// Refuses a sample that is NaN or infinite before any runtime sees it. No runtime can transcribe one, and the
    /// Ant Kernels would report the value it spreads to as a fault of their own.
    static func requireFinite<C: Collection>(_ samples: C, from start: Int = 0) throws where C.Element == Float {
        guard let i = samples.firstIndex(where: { !$0.isFinite }) else { return }
        throw VozError.invalidAudio("sample \(start + samples.distance(from: samples.startIndex, to: i)) is \(samples[i]), not a finite number")
    }

    #if os(Windows) && canImport(AntKernels) && (arch(arm64) || arch(x86_64))
    /// The pipeline the GPU fall-through moves to, once the GPU's open settled without a GPU, else nil. The move's own
    /// check holds the failed engine, so it ends here, before the caller replaces the pipeline and that engine is released.
    private func gpuFallThroughPipeline() async -> Pipeline? {
        guard var move = gpuFallThrough, move.gpuFailed() else { return nil }
        gpuFallThrough = nil
        return await move.take()
    }
    #endif

    /// Transcribe from a source that is read as it goes, so that a long
    /// recording does not have to be resident all at once.
    func transcribe(
        stream: some AudioStream,
        duration: Double,
        vocabulary: [String] = [],
        progress: @Sendable (Progress) -> Void
    ) async throws -> Result {
        licenseOnRun(VozModel.sdkInfo, deviceId: InferenceContext.deviceId)
        await acquirePipeline()
        defer {
            pipeline.booster = nil
            releasePipeline()
        }
        pipeline.engine.reopenAfterMemoryWarning(now: memoryClock())
        #if os(Windows) && canImport(AntKernels) && (arch(arm64) || arch(x86_64))
        // Only once the GPU's open settled without a GPU: while it may still open, the move waits for a later call.
        if let next = await gpuFallThroughPipeline() {
            // The side-by-side lane's pipelines share the failed engine: closed first, so the replace releases it.
            #if canImport(AntKernels) && canImport(CAntGPU) && (os(Linux) || os(Android) || os(Windows)) && (arch(arm64) || arch(x86_64))
            beside.close()
            #endif
            lifetime.replace(with: next)
        }
        #endif
        pipeline.booster = vocabulary.isEmpty ? nil
            : Booster(phrases: vocabulary, vocabulary: pipeline.vocabulary)
        let started = Date()
        let (text, words) = try await pipeline.run(stream: stream) {
            progress(Progress(fractionCompleted: min(1, max(0, $0))))
        }
        noteWindowPlacements(pipeline)
        return try finish(text: text, words: words, duration: duration, started: started, progress: progress)
    }

    #if canImport(AntKernels) && canImport(CAntGPU) && (os(Linux) || os(Android) || os(Windows)) && (arch(arm64) || arch(x86_64))
    /// A transcription on the device beside any others, on `p`, a device-only pipeline of its own from the lane: the
    /// device gathers the windows of transcriptions in flight into shared calls. A window's tokens don't depend on what
    /// shares its call, so the result is what the transcription gives alone. nil when the device failed during this run:
    /// the lane closes, the device is off from then on, and the caller runs it again on `pipeline` in turn.
    private nonisolated func transcribeBeside(_ p: Pipeline, samples: [Float], duration: Double,
                                              progress: @Sendable (Progress) -> Void) async throws -> Result? {
        let started = Date()
        let text: String, words: [Word]
        let device = p.engine.deviceTranscriber
        device?.transcriptionBegan()
        defer { device?.transcriptionEnded() }
        do {
            // On the device's host executor where it has one, so transcriptions side by side use no more threads than
            // the process has CPUs; off any actor, so their host work runs at once instead of in turn.
            (text, words) = try await withoutActuallyEscaping(progress) { progress in
                let report: @Sendable (Double) -> Void = { progress(Progress(fractionCompleted: min(1, max(0, $0)))) }
                if #available(macOS 15.0, iOS 18.0, tvOS 18.0, watchOS 11.0, visionOS 2.0, *),
                   !GPUTestHooks.besideOnPool, let executor = p.hostExecutor as? any TaskExecutor {
                    let stream = ArrayAudioStream(samples)
                    return try await withTaskExecutorPreference(executor) {
                        try await p.run(stream: stream, progress: report, isolation: nil)
                    }
                }
                return try await p.run(stream: ArrayAudioStream(samples), progress: report, isolation: nil)
            }
        } catch is Pipeline.DeviceRequired {
            beside.close()
            return nil
        } catch {
            beside.give(p)
            throw error
        }
        noteWindowPlacements(p)  // before the pipeline goes back, while no other transcription can take it
        beside.give(p)
        licenseOnRun(VozModel.sdkInfo, deviceId: InferenceContext.deviceId)
        beside.ran()
        return try Self.finish(text: text, words: words, duration: duration, started: started, progress: progress)
    }
    #endif

    /// A transcription beside any others on the engine's shared window queue (Pipeline.windowQueue), its host work off
    /// this actor: each on a sibling pipeline, the queue's slots and decode lanes taking every transcription's windows.
    /// nil when it takes `pipeline` in turn instead: the engine has no queue, or the Ant Kernels computed a value that
    /// isn't finite (the run starts over on `pipeline`, whose fallback takes it).
    private func transcribeShared(samples: [Float], duration: Double, vocabulary: [String],
                                  progress: @Sendable (Progress) -> Void) async throws -> Result? {
        #if os(WASI)
        return nil
        #else
        #if os(Windows) && canImport(AntKernels) && (arch(arm64) || arch(x86_64))
        guard gpuFallThrough == nil else { return nil }
        #endif
        guard let p = pipeline.sharedSibling() else { return nil }
        p.booster = vocabulary.isEmpty ? nil : Booster(phrases: vocabulary, vocabulary: p.vocabulary)
        licenseOnRun(VozModel.sdkInfo, deviceId: InferenceContext.deviceId)
        let started = Date()
        let (text, words) = try await p.runShared(samples: samples) {
            progress(Progress(fractionCompleted: min(1, max(0, $0))))
        }
        noteWindowPlacements(p)
        return try finish(text: text, words: words, duration: duration, started: started, progress: progress)
        #endif
    }

    private func finish(text: String, words: [Word], duration: Double, started: Date,
                        progress: @Sendable (Progress) -> Void) throws -> Result {
        #if !os(WASI)
        load?.ran(entry: pipeline.engine.loadEntry, deviceClass: pipeline.engine.loadDeviceClass)
        #endif
        return try Self.finish(text: text, words: words, duration: duration, started: started, progress: progress)
    }

    private static func finish(text: String, words: [Word], duration: Double, started: Date,
                               progress: @Sendable (Progress) -> Void) throws -> Result {
        progress(Progress(fractionCompleted: 1))
        guard !words.isEmpty || duration > 0 else {
            throw VozError.invalidAudio("no samples")
        }
        let bounded = words.map {
            $0.end <= duration ? $0
                : Word(text: $0.text, start: Swift.min($0.start, duration), end: duration)
        }
        return Result(text: text, words: bounded, duration: duration,
                      processingTime: Date().timeIntervalSince(started))
    }
}

#if !os(WASI)
extension VozModel {
    /// Where selection keeps its self-test results, crash markers and outcome log: DAL_SELECTION_DIR; else under the
    /// app's cache directory (an Android app's cacheRoot); else the model store's default cache directory; on Android
    /// without a cacheRoot, beside the model's own directory.
    static func selectionDirectory(modelDirectory: URL?) -> URL? {
        var root: String?
        #if canImport(AntKernels) && canImport(CAntGPU) && (os(Linux) || os(Android) || os(Windows)) && (arch(arm64) || arch(x86_64))
        root = GPUOpen.appCacheRoot
        #endif
        #if canImport(Foundation) && !os(Android) && !os(WASI)
        root = root ?? FoundationFileSystem().defaultCacheRoot()
        #else
        root = root ?? modelDirectory?.deletingLastPathComponent().path
        #endif
        return RuntimeSelect.directory(cacheRoot: root.map { URL(fileURLWithPath: $0) })
    }

    /// Marks the start of a model load, for its row in the outcome log.
    static func beginLoad(modelDirectory: URL? = nil) -> RuntimeLoad {
        RuntimeLoad(model: id, directory: selectionDirectory(modelDirectory: modelDirectory))
    }
}

extension Voz {
    /// `load`'s row, or a load starting now when the caller didn't mark one, ended on `engine`.
    static func loaded(_ load: RuntimeLoad?, _ engine: Engine) -> RuntimeLoad {
        let l = load ?? VozModel.beginLoad()
        l.loaded(entry: engine.loadEntry, deviceClass: engine.loadDeviceClass)
        return l
    }
}
#endif

#if os(WASI)
/// Samples pulled from the JavaScript host a chunk at a time.
///
/// The point is what it does not hold. A caller who hands over a whole
/// `Float32Array` pays for the file twice: once in JS and once copied into wasm
/// memory, which for an hour of audio is 460 MB before the model has allocated
/// anything. This asks for the next chunk when the pipeline needs it, and the
/// pipeline releases audio behind the window it is working on, so what stays
/// resident is a window and a chunk however long the recording is.
final class PulledAudioStream: AudioStream {
    /// Asks the host for up to `count` more samples, and returns however many
    /// it gave. Empty means the source is finished.
    private let pull: (Int) async throws -> [Float]
    let totalSamples: Int?
    private var finished = false

    init(totalSamples: Int?, pull: @escaping (Int) async throws -> [Float]) {
        self.totalSamples = totalSamples
        self.pull = pull
    }

    nonisolated(nonsending) func read(
        _ count: Int, into buffer: inout [Float]
    ) async throws -> Int {
        guard !finished else { return 0 }
        let chunk = try await pull(count)
        if chunk.isEmpty { finished = true; return 0 }
        buffer.append(contentsOf: chunk)
        return chunk.count
    }
}

public extension Voz {
    /// Transcribe audio the host reads in pieces, so neither side holds the
    /// whole recording: `pull` is asked for the next samples when the pipeline
    /// wants them and returns nothing when the source is finished.
    ///
    /// `duration` is what the container says, for progress reporting only.
    @_spi(VozWeb)
    func transcribe(
        duration: TimeInterval, totalSamples: Int?,
        pull: @escaping (Int) async throws -> [Float],
        progress: @Sendable (Progress) -> Void = { _ in }
    ) async throws -> Result {
        try await transcribe(stream: PulledAudioStream(totalSamples: totalSamples, pull: pull),
                             duration: duration, progress: progress)
    }
}
#endif
