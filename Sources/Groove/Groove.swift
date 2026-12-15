import AudioIO
import DesertAnt

/// Errors thrown while loading or running the model.
public enum GrooveError: MessageError, Equatable, Sendable {
    case modelNotFound
    case invalidModel(String)
    case invalidAudio(String)
    case invalidOptions(String)
    case predictionFailed
    /// The model file is newer than this SDK reads: the message names Groove,
    /// the file and both versions. Updating the SDK fixes it.
    case needsNewerSDK(String)
    /// This device can't run Groove: the Ant Kernels can't run its file here
    /// (a CPU whose self-test fails, a file that doesn't load), and no other
    /// runtime stands in.
    case unsupported(String)

    public var message: String {
        switch self {
        case .modelNotFound: "A Groove model resource was not found."
        case .invalidModel(let detail): "Invalid Groove model: \(detail)."
        case .invalidAudio(let detail): "Invalid audio: \(detail)."
        case .invalidOptions(let detail): "Invalid options: \(detail)."
        case .predictionFailed: "Groove couldn't analyze the audio."
        case .needsNewerSDK(let message): message
        case .unsupported(let why): "Groove can't run on this device: \(why)"
        }
    }
}

/// Finds the beats, bars, tempo, kick, snare and hi-hat hits, sections and
/// energy of a song, on device.
///
/// ```swift
/// let groove = Groove()
/// let song = try await groove.analyze(path: "song.mp3")
/// song.tempo                    // 120.4
/// song.beats.filter(\.isDownbeat)
/// song.position(at: 12.5).phase // 0...1 through the current beat
/// ```
///
/// Create one `Groove` and reuse it. Creating a `Groove` doesn't load or
/// download anything. The SDK loads the model on the first
/// ``analyze(samples:sampleRate:options:)`` or ``download(progress:)``, off
/// your calling thread.
///
/// `directory` is the folder for the model files. If the folder already holds
/// the files, Groove runs offline. Otherwise the SDK downloads the files into
/// the folder on first use. Without a `directory`, the SDK uses its own cache.
/// On Apple platforms, use a writable folder for the Core ML program.
public final class Groove: @unchecked Sendable {
    /// What you already know about the song. Leave a field nil and Groove
    /// estimates it.
    public struct Options: Sendable, Equatable {
        /// The tempo in beats per minute. Groove halves or doubles the beats it
        /// finds to match the tempo.
        public var tempo: Double?
        /// Beats in a bar, from 2 to 16. Groove decodes bars of this length.
        /// A bar can be shorter or longer where Groove realigns the bars after
        /// a missed or extra beat.
        public var beatsPerBar: Int?

        public init(tempo: Double? = nil, beatsPerBar: Int? = nil) {
            self.tempo = tempo
            self.beatsPerBar = beatsPerBar
        }
    }

    private let model: LoadedModel<Model>

    public convenience init(directory: String? = nil, computeUnits: ComputeUnits = .all) {
        self.init(directory: directory, cacheRoot: nil, computeUnits: computeUnits)
    }

    public init(directory: String?, cacheRoot: String?, computeUnits: ComputeUnits = .all) {
        model = LoadedModel(GrooveModel.self, directory: directory, cacheRoot: cacheRoot) {
            try Model(assets: try await .groove(files: $0, computeUnits: computeUnits))
        }
    }

    /// Creates an analyzer from explicitly provided assets, for the wasm and
    /// JNI paths where the host resolved the files itself.
    @_spi(GrooveBindings)
    public init(assets: ModelAssets) throws {
        let built = try Model(assets: assets)
        model = LoadedModel { built }
    }

    /// Whether this analyzer's model is present, so a caller can decide whether
    /// to show a download step.
    public func isDownloaded() -> Bool { model.isDownloaded() }

    /// Whether the model is on disk for a given location, before one is built.
    public static func isDownloaded(directory: String? = nil, cacheRoot: String? = nil) -> Bool {
        GrooveModel.isAvailable(directory: directory, cacheRoot: cacheRoot)
    }

    /// Fetch and prepare the model without analyzing anything.
    public func download(progress: @Sendable @escaping (Double) -> Void = { _ in }) async throws {
        try await model.download(progress: progress)
    }

    /// Analyzes mono samples at any sample rate. The SDK resamples to
    /// 22,050Hz.
    public func analyze(samples: [Float], sampleRate: Double, options: Options = Options()) async throws -> Song {
        guard !samples.isEmpty, sampleRate > 0 else { throw GrooveError.invalidAudio("no samples") }
        if let tempo = options.tempo, !(tempo.isFinite && tempo > 0) {
            throw GrooveError.invalidOptions("tempo must be a positive number of beats per minute")
        }
        if let meter = options.beatsPerBar, !(2...16).contains(meter) {
            throw GrooveError.invalidOptions("beatsPerBar must be from 2 to 16")
        }
        let model = try await model.value()
        let target = Double(model.sampleRate)
        let audio = abs(sampleRate - target) > 1 ? Resample.linear(samples, from: sampleRate, to: target) : samples
        return try await model.analyze(samples: audio, options: options)
    }

    /// The rate the model expects, so the file path can decode straight to it.
    func modelSampleRate() async throws -> Double {
        Double(try await model.value().sampleRate)
    }
}
