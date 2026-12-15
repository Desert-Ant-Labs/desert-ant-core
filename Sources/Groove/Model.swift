import DesertAnt
#if os(Android) || os(WASI)
import FoundationEssentials
#else
import Foundation
#endif

/// Runs the pipeline: log-mel in Swift, the network over 30 s windows through
/// the shared `InferenceSession` (Core ML on Apple, the Ant Kernels on Linux,
/// Android, Windows and the browser), the
/// windows stitched back into one sequence, then the analysis.
final class Model: @unchecked Sendable {
    var sampleRate: Int { frontend.geometry.sampleRate }
    private let frontend: Frontend
    private let analysis: Analysis
    private let session: any InferenceSession
    private let input: String
    private let eventsOutput: String
    private let sectionsOutput: String
    private let windowFrames: Int
    private let context: Int
    private let heads: Int
    private let classes: Int
    /// The session runs ``GrooveModel/antKernels``: the window goes in as
    /// `image` [1, 1, mels, frames] and each output comes back [1, channels, frames, 1].
    private let antKernels: Bool

    private struct Meta: Decodable {
        struct Audio: Decodable { let sample_rate: Int }
        struct FrontendMeta: Decodable {
            let n_fft: Int
            let hop_length: Int
            let n_mels: Int
            let fps: Double
            let log_multiplier: Float
        }
        struct Windows: Decodable { let frames: Int; let context: Int }
        struct Outputs: Decodable { let events: [String]; let sections: Int }
        struct IO: Decodable {
            struct Names: Decodable { let events: String; let sections: String }
            let input: String
            let outputs: Names
        }
        struct Artifacts: Decodable { let coreml: IO }
        let audio: Audio
        let frontend: FrontendMeta
        let windows: Windows
        let outputs: Outputs
        let artifacts: Artifacts
        let analysis: AnalysisSettings
    }

    init(assets: ModelAssets) throws {
        let meta: Meta
        do {
            meta = try JSONDecoder().decode(Meta.self, from: Data(assets.metaJSON.utf8))
        } catch {
            throw GrooveError.invalidModel("groove_meta.json: \(error)")
        }
        frontend = try Frontend(
            geometry: Frontend.Geometry(sampleRate: meta.audio.sample_rate, nFFT: meta.frontend.n_fft,
                                        hop: meta.frontend.hop_length, mels: meta.frontend.n_mels,
                                        logMultiplier: meta.frontend.log_multiplier),
            filterTable: assets.melFilters)
        analysis = Analysis(settings: meta.analysis, fps: meta.frontend.fps, heads: meta.outputs.events)
        antKernels = assets.antKernels
        if antKernels {
            // The Ant file names its tensors itself; groove_meta.json predates it.
            (input, eventsOutput, sectionsOutput) = ("image", "events", "sections")
        } else {
            let io = meta.artifacts.coreml
            input = io.input
            eventsOutput = io.outputs.events
            sectionsOutput = io.outputs.sections
        }
        windowFrames = meta.windows.frames
        context = meta.windows.context
        heads = meta.outputs.events.count
        classes = meta.outputs.sections
        session = assets.session
    }

    func analyze(samples: [Float], options: Groove.Options) async throws -> Song {
        let logmel = frontend.logmel(samples)
        let frames = try await run(logmel: logmel, count: frontend.frameCount(samples.count))
        let duration = Double(samples.count) / Double(frontend.geometry.sampleRate)
        return analysis.song(frames, duration: duration, tempo: options.tempo, beatsPerBar: options.beatsPerBar)
    }

    /// The network over windows of `windowFrames`, `context` frames dropped at
    /// each inner window edge, so every frame comes from a window that saw
    /// music on both sides of it.
    func run(logmel: [Float], count t: Int) async throws -> Frames {
        let mels = frontend.geometry.mels
        let hop = windowFrames - 2 * context
        var starts = Array(stride(from: 0, through: max(t - windowFrames, 0), by: hop))
        if let last = starts.last, last + windowFrames < t { starts.append(t - windowFrames) }
        var events = [Float](repeating: 0, count: t * heads)
        var sections = [Float](repeating: 0, count: t * classes)
        var filled = 0
        for (k, s) in starts.enumerated() {
            var window = [Float](repeating: 0, count: windowFrames * mels)
            let n = min(windowFrames, t - s)
            window.replaceSubrange(0..<(n * mels), with: logmel[(s * mels)..<((s + n) * mels)])
            let (ev, sec) = try await runWindow(window)
            let lo = filled
            let hi = min(t, s + windowFrames - (k < starts.count - 1 ? context : 0))
            guard hi > lo else { continue }
            for f in lo..<hi {
                let src = f - s
                for h in 0..<heads { events[f * heads + h] = ev[src * heads + h] }
                for c in 0..<classes { sections[f * classes + c] = sec[src * classes + c] }
            }
            filled = hi
        }
        return Frames(events: events, sections: sections, logmel: logmel, count: t, heads: heads,
                      classes: classes, mels: mels)
    }

    /// The network on one window, `window` [windowFrames, mels], to its `events` [windowFrames, heads] and `sections`
    /// [windowFrames, classes], whichever runtime runs it.
    func runWindow(_ window: [Float]) async throws -> (events: [Float], sections: [Float]) {
        let mels = frontend.geometry.mels
        guard window.count == windowFrames * mels else { throw GrooveError.predictionFailed }
        let tensor = antKernels
            ? Tensor(float32: Self.transpose(window, rows: windowFrames, columns: mels), shape: [1, 1, mels, windowFrames])
            : Tensor(float32: window, shape: [1, windowFrames, mels])
        let out = try await session.run(inputs: [input: tensor], outputs: [eventsOutput, sectionsOutput])
        guard out.count == 2, var ev = out[0].float32Values, var sec = out[1].float32Values,
              ev.count == windowFrames * heads, sec.count == windowFrames * classes else {
            throw GrooveError.predictionFailed
        }
        if antKernels {
            // [channels, frames] -> [frames, channels], and a value that isn't finite is the kernels' fault.
            guard ev.allSatisfy(\.isFinite), sec.allSatisfy(\.isFinite) else {
                throw GrooveError.unsupported("the Ant Kernels computed an output that isn't finite")
            }
            ev = Self.transpose(ev, rows: heads, columns: windowFrames)
            sec = Self.transpose(sec, rows: classes, columns: windowFrames)
        }
        return (ev, sec)
    }

    /// `values` [rows, columns] as [columns, rows]; the callers check the count.
    static func transpose(_ values: [Float], rows: Int, columns: Int) -> [Float] {
        var out = [Float](repeating: 0, count: rows * columns)
        for r in 0..<rows { for c in 0..<columns { out[c * rows + r] = values[r * columns + c] } }
        return out
    }
}
