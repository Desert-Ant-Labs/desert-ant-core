import DesertAnt

/// One stretch of one speaker's speech.
public struct Turn: Sendable, Equatable {
    /// Seconds from the start of the recording.
    public let start: Double
    public let end: Double
    /// `0, 1, 2, ...` in order of first appearance.
    public let speaker: Int

    public var duration: Double { end - start }

    public init(start: Double, end: Double, speaker: Int) {
        self.start = start
        self.end = end
        self.speaker = speaker
    }
}

/// Who spoke when.
public struct Diarization: Sendable, Equatable {
    /// Every turn, by start time. Turns of different speakers may overlap.
    public let turns: [Turn]
    public let speakerCount: Int
    /// The recording's length in seconds.
    public let duration: Double

    public func turns(of speaker: Int) -> [Turn] { turns.filter { $0.speaker == speaker } }

    /// A result from turns numbered as given, for a host that stored one and reads it back.
    public init(turns: [Turn], duration: Double) {
        self.turns = turns.sorted { ($0.start, $0.speaker) < ($1.start, $1.speaker) }
        speakerCount = (turns.map(\.speaker).max() ?? -1) + 1
        self.duration = duration
    }

    /// The speakers whose speech adds up to at least `share` of the recording, in their numbering here.
    /// A share of 0 keeps everyone.
    public func speakers(withMinimumShare share: Double) -> [Int] {
        var total: [Int: Double] = [:]
        for turn in turns { total[turn.speaker, default: 0] += turn.duration }
        return (0..<speakerCount).filter { (total[$0] ?? 0) >= share * duration }
    }

    /// The same result without the speakers under `share` of the recording: their turns are gone and the
    /// rest are numbered by first appearance again.
    public func keepingSpeakers(minimumShare share: Double) -> Diarization {
        let kept = Set(speakers(withMinimumShare: share))
        guard kept.count < speakerCount else { return self }
        return Diarization(turns: turns.filter { kept.contains($0.speaker) }.map { LabelledTurn(start: $0.start, end: $0.end, label: $0.speaker) }, duration: duration)
    }

    init(stretches: [Decision.Stretch], clock: FrameClock, duration: Double) {
        let turns = stretches.map { stretch -> LabelledTurn in
            let (start, end) = clock.bounds(stretch)
            return LabelledTurn(start: start, end: end, label: stretch.query)
        }
        self.init(turns: turns, duration: duration)
    }

    /// Speakers are numbered by when each is first heard, so the labels mean the same from one run to the next.
    init(turns labelled: [LabelledTurn], duration: Double) {
        let ordered = labelled.sorted { ($0.start, $0.label) < ($1.start, $1.label) }
        var label: [Int: Int] = [:]
        var turns: [Turn] = []
        for turn in ordered {
            if label[turn.label] == nil { label[turn.label] = label.count }
            turns.append(Turn(start: turn.start, end: turn.end, speaker: label[turn.label]!))
        }
        self.turns = turns
        speakerCount = label.count
        self.duration = duration
    }
}

/// Errors thrown while loading or running the model.
public enum WhoError: MessageError, Sendable {
    case modelNotFound
    case invalidModel(String)
    case invalidAudio(String)
    case predictionFailed(String)
    /// This device can't run Who: the Ant Kernels didn't load its files or failed their self-test, and nothing stands in.
    case unsupported(String)
    /// The model file is newer than this SDK reads: update the SDK.
    case needsNewerSDK(String)

    public var message: String {
        switch self {
        case .modelNotFound: "A Who model resource was not found."
        case .invalidModel(let detail): "Invalid Who model: \(detail)."
        case .invalidAudio(let detail): "Invalid audio: \(detail)."
        case .predictionFailed(let detail): "On-device speaker labeling failed: \(detail)."
        case .unsupported(let detail): "Who can't run on this device: \(detail)."
        case .needsNewerSDK(let detail): detail
        }
    }
}

/// On-device speaker diarization: who spoke when, in one pass, on the Neural
/// Engine. Built for conversations of up to four speakers; a recording with
/// more is labelled with its four most present voices. Any length: up to five
/// minutes in one pass, longer recordings in five-minute pieces, the speakers
/// joined across them by voice.
///
/// ```swift
/// let who = Who()
/// let result = try await who.diarize(contentsOf: url)
/// result.speakerCount            // 3
/// result.turns.first?.speaker    // 0
/// ```
///
/// Create one and reuse it. Construction starts no download; the model loads on
/// the first ``diarize(samples:sampleRate:)`` or ``download(progress:)``.
/// Pass a `directory` to use local model files offline or download them there.
/// Otherwise the SDK uses its own cache. On Apple platforms, use a writable
/// folder so the SDK can save the Core ML programs.
public final class Who: @unchecked Sendable {
    /// How a recording longer than one piece is read. The defaults are the model's own pipeline.
    ///
    /// Call audio, the far end of a Teams, Meet or Zoom call, needs both: it is silent much of the time,
    /// which skews means taken over the whole recording, and its codec makes every voice sound alike to
    /// the voice embedding, so the join puts everyone on the line together.
    public struct Options: Sendable, Equatable {
        /// Each piece's log-mel is centred on that piece's own means, not the whole recording's.
        public var piecewiseMeans: Bool
        /// Speakers the model tells apart inside one piece are never joined into one, when each speaks
        /// alone for at least this many seconds in it. `nil` lets the voices alone decide.
        public var keepPieceSpeakersApart: Double?

        public init(piecewiseMeans: Bool = false, keepPieceSpeakersApart: Double? = nil) {
            self.piecewiseMeans = piecewiseMeans
            self.keepPieceSpeakersApart = keepPieceSpeakersApart
        }

        /// For the far end of a call, recorded on its own.
        public static let callAudio = Options(piecewiseMeans: true, keepPieceSpeakersApart: 3)
    }

    private let model: LoadedModel<Model>
    /// The requested weight precision.
    public let variant: ModelVariant

    public convenience init(directory: String? = nil, variant: ModelVariant = .default,
                            computeUnits: ComputeUnits? = nil) {
        self.init(directory: directory, cacheRoot: nil, variant: variant, computeUnits: computeUnits)
    }

    /// Binding entry point that also supplies the platform base cache root.
    /// On Apple platforms, Who uses `.cpuAndNPU` when you omit `computeUnits` or
    /// pass `.all`. If any graph fails to open, Who retries the group on the CPU.
    public init(directory: String?, cacheRoot: String?, variant: ModelVariant = .default,
                computeUnits: ComputeUnits? = nil) {
        self.variant = variant
        model = Self.loaded(variant.distribution, directory: directory, cacheRoot: cacheRoot, variant: variant,
                            computeUnits: computeUnits)
    }

    /// The same over an explicit distribution.
    init(distribution: ModelDistribution, directory: String?, cacheRoot: String?, variant: ModelVariant,
         computeUnits: ComputeUnits?) {
        self.variant = variant
        model = Self.loaded(distribution, directory: directory, cacheRoot: cacheRoot, variant: variant, computeUnits: computeUnits)
    }

    /// `distribution`'s files, loaded at first use. A pinned file with other bytes (``WhoModel/sha256``) throws
    /// ``WhoModel/refusal(_:)`` before anything opens it.
    private static func loaded(_ distribution: ModelDistribution, directory: String?, cacheRoot: String?, variant: ModelVariant,
                               computeUnits: ComputeUnits?) -> LoadedModel<Model> {
        guard variant.isAvailable(on: .current) else {
            let error = WhoError.invalidModel("Who requires int8 weights. Use Who() or specify .int8")
            return LoadedModel(resolve: { throw error }, isAvailable: { false }) { _, _ in throw error }
        }
        return LoadedModel(distribution, directory: directory, cacheRoot: cacheRoot, refusal: WhoModel.refusal) { files, _ in
            try await Model(assets: .who(files: files, variant: variant, computeUnits: computeUnits))
        }
    }

    /// Creates a diarizer from explicitly provided assets, for hosts that resolved the files themselves.
    @_spi(WhoBindings)
    public init(assets: ModelAssets, variant: ModelVariant = .default) throws {
        self.variant = variant
        let built = try Model(assets: assets)
        model = LoadedModel { built }
    }

    /// Whether this diarizer's model is present.
    public func isDownloaded() -> Bool { model.isDownloaded() }

    /// Whether the default variant's model is on disk for a given location, before one is built.
    public static func isDownloaded(directory: String? = nil, cacheRoot: String? = nil) -> Bool {
        WhoModel.isAvailable(directory: directory, cacheRoot: cacheRoot)
    }

    /// Fetch and prepare the model without diarizing anything.
    public func download(progress: @Sendable @escaping (Double) -> Void = { _ in }) async throws {
        try await model.download(progress: progress)
    }

    /// Who spoke when, from mono samples at `sampleRate`; audio at another rate is resampled.
    public func diarize(samples: [Float], sampleRate: Double) async throws -> Diarization {
        try await diarize(samples: samples, sampleRate: sampleRate, options: Options())
    }

    /// Who spoke when, from mono samples at `sampleRate`, tuned by `options` for audio the defaults
    /// don't suit, such as the far end of a call.
    public func diarize(samples: [Float], sampleRate: Double, options: Options) async throws -> Diarization {
        guard !samples.isEmpty else { throw WhoError.invalidAudio("no samples") }
        return try await model.value().diarize(samples: samples, sampleRate: sampleRate, options: options)
    }

    /// The rate the model expects, so a file can decode straight to it.
    func modelSampleRate() async throws -> Double {
        Double(try await model.value().sampleRate)
    }

    /// The built pipeline, for the tests that read its logits.
    func loadedModel() async throws -> Model { try await model.value() }
}
