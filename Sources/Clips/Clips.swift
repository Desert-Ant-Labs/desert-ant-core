import DesertAnt
import Transcript

/// Errors thrown while loading or running the model. (`MessageError` is
/// `LocalizedError` wherever Foundation exists, so `localizedDescription`
/// shows `message`.)
public enum ClipError: MessageError, Equatable, Sendable {
    /// A model resource (an export or the tokenizer) could not be found.
    case modelNotFound
    /// On-device selection failed or returned an unexpected output.
    case predictionFailed
    /// Clips' runtime can't run on this device: on Android, Linux and x86_64 Windows that's the Ant Kernels, whose
    /// self-test failed here, whose file didn't load, or which computed a value that isn't finite.
    case unsupported(String)

    public var message: String {
        switch self {
        case .modelNotFound: "A Clips model resource was not found."
        case .predictionFailed: "On-device clip selection failed."
        case .unsupported(let m): "Clips can't run on this device: \(m)"
        }
    }
}

/// On-device clip selection: the moments in a transcript worth cutting.
///
/// `Clips` turns a transcript (one string per sentence, in order) into ranked,
/// non-overlapping runs of those sentences. A per-sentence selector proposes
/// candidate spans, a span scorer rates them, and weighted interval scheduling
/// picks the best non-overlapping set. Create one once and reuse it.
///
/// ```swift
/// let clip = Clips()
/// let moments = try await clip.clips(in: transcript)
/// for moment in moments where moment.percentile > 0.8 {
///     print(moment.text)
/// }
/// ```
public final class Clips: @unchecked Sendable {
    /// How many moments a call returns unless the caller says otherwise.
    ///
    /// 10 is a product choice, not a measurement. The model finds a median of 30 disjoint
    /// moments on long-form (`clips-training/runs/e2e/preflight_uncapped_50.jsonl`), and 30 is
    /// the pipeline's internal ceiling, so the true number is higher. The duration curve in
    /// `Pipeline.budget(for:)` (8/11/13/14) comes from the teacher's median count, itself
    /// pinned by the teacher prompt's arbitrary "8 minimum, 15 maximum".
    ///
    /// The limit is also a latency decision, because the emitted count sets the candidate
    /// pool: on an M1 the same 633-sentence podcast takes 23.5 s at 14 clips. Measurements in
    /// `clips-training/runs/e2e/`.
    ///
    /// Pass `nil` to ``clips(in:limit:)`` to use the duration curve instead of this.
    public static let defaultClipLimit = 10

    private let model: LoadedModel<Model>

    /// Creates a selector. Construction does no work and starts no download; the
    /// model loads on the first ``clips(in:limit:)`` or ``download(progress:)``,
    /// off your calling thread.
    ///
    /// Pass a `directory` to use local model files offline or download them there.
    /// Otherwise the SDK uses its own cache. On Apple platforms, use a writable
    /// folder so the SDK can save the Core ML program.
    ///
    /// On Apple platforms, omitting `computeUnits` or passing ``ComputeUnits/all``
    /// lets Clips use the CPU and Neural Engine. If either function fails to open,
    /// Clips retries both on the CPU.
    ///
    /// The default avoids preparing a GPU path for each function. On an iPhone 17 Pro
    /// with the model on disk, Core ML took about 41 seconds to specialize the program
    /// with `.cpuAndNeuralEngine` and 3-4 minutes with Core ML's `.all`. Selection
    /// took 4.92s and 5.31s respectively on a 49-sentence transcript. Pass `.cpuOnly`
    /// to rule out the Neural Engine when diagnosing a partitioning problem.
    public convenience init(directory: String? = nil, computeUnits: ComputeUnits? = nil) {
        self.init(directory: directory, cacheRoot: nil, computeUnits: computeUnits)
    }

    /// Binding entry point that also supplies the platform base cache root under
    /// which the managed layout lives (the app cache dir on Android, node
    /// `~/.cache` on the web). On Apple/Linux FileManager provides it, so the
    /// public `init(directory:)` passes `nil`.
    @_spi(ClipBindings)
    public init(directory: String?, cacheRoot: String?, computeUnits: ComputeUnits? = nil) {
        model = LoadedModel(ClipModel.distribution, directory: directory, cacheRoot: cacheRoot) { files in
            try Model(assets: await .clip(files: files, computeUnits: computeUnits))
        }
    }

    /// Creates a selector from explicitly provided assets (used by the
    /// Android/JNI and custom-deployment paths).
    @_spi(ClipBindings)
    public init(assets: ModelAssets) {
        model = LoadedModel { try Model(assets: assets) }
    }

    /// Whether the model is available for this selector with no network:
    /// cached (for the managed location) or already present in `directory`.
    public func isDownloaded() -> Bool { model.isDownloaded() }

    /// Download and load the model ahead of time, so the first
    /// ``clips(in:limit:)`` is instant. Reports download progress `0...1`.
    /// Concurrent calls, and an implicit load from a selection, share one
    /// download. A no-op once loaded (see ``isDownloaded()``).
    public func download(progress: @Sendable @escaping (Double) -> Void = { _ in }) async throws {
        try await model.download(progress: progress)
    }

    /// Await model readiness. The bindings use this to surface load errors
    /// eagerly; apps can just call ``clips(in:limit:)``.
    @_spi(ClipBindings)
    public func waitUntilLoaded() async throws {
        _ = try await model.value()
    }

    /// Every worthwhile moment in `transcript`, ranked best first and
    /// non-overlapping.
    ///
    /// - Parameters:
    ///   - transcript: one sentence per element, in spoken order.
    ///   - limit: the most moments to return. Defaults to ``defaultClipLimit``.
    ///     Pass `nil` to let the model decide from the video's duration.
    /// - Returns: the moments, best first. A transcript under three sentences
    ///   returns `[]`.
    ///
    /// The limit sizes the work rather than trimming the result: it sets the selection budget,
    /// and the candidate pool is `budget * 4` anchors wide, so a smaller limit means fewer
    /// scorer passes (60-85% of the runtime).
    ///
    /// The result at `limit: 10` is not generally the first ten of the result at `limit: 14`.
    /// Weighted interval scheduling returns the highest-total non-overlapping set of at most k,
    /// and the best set of ten is not the best set of fourteen with four removed.
    public func clips(in transcript: [String],
                      limit: Int? = Clips.defaultClipLimit) async throws -> [Clip] {
        try await model.value().clips(in: transcript, limit: limit)
    }
}
