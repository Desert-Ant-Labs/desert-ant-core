// The per-filler type labeler. A small sound classifier (`uh` / `um` / `hmm` /
// `other`) trained with CreateML's MLSoundClassifier, so inference runs
// through Apple's SoundAnalysis framework using the built-in audio feature
// extractor; the model is just the classifier head (~13 KB), downloaded
// alongside the detector (`UhmModel.labeler`).
//
// SoundAnalysis exists only on Apple platforms, so everywhere else
// `Detection.type` is nil and `Options.includeTypes` is a no-op.

#if canImport(SoundAnalysis) && canImport(CoreML)
import AVFoundation
import Foundation
import CoreML
import DesertAnt
import SoundAnalysis

/// Per-filler type labeler. Used by `Uhm` to attach a `FillerType` to each
/// detection emitted by the frame-level `FillerDetector`.
final class FillerTypeClassifier: NSObject, @unchecked Sendable {
    struct Config: Sendable {
        var minConfidence: Double
        var mergeGap: Double           // merge adjacent filler windows within this gap (s)
        var minDuration: Double        // discard merged events shorter than this
        var overlapFactor: Double      // SNClassifySoundRequest window overlap
        var fillerLabel: String

        static let `default` = Config(
            minConfidence: 0.6,
            mergeGap: 0.20,
            minDuration: 0.18,
            overlapFactor: 0.5,
            fillerLabel: "filler"
        )
    }

    let config: Config
    private let model: MLModel

    init(modelURL: URL, config: Config = .default, units: ComputeUnits = .all) throws {
        self.config = config
        let compiled = modelURL.pathExtension == "mlmodelc" ? modelURL : try MLModel.compileModel(at: modelURL)
        let policy = CoreMLPolicy.policy(units, model: UhmModel.labelerPolicy)
        self.model = try CoreMLPolicy.open(model: UhmModel.labelerID, policy: policy) { units in
            let configuration = MLModelConfiguration()
            configuration.computeUnits = units.mlComputeUnits
            return try MLModel(contentsOf: compiled, configuration: configuration)
        }
    }

    /// The winning filler type for one clip of samples, or `nil` when nothing
    /// cleared the confidence bar.
    ///
    /// Takes the samples the caller already holds; the file-based path below
    /// would write, analyze and delete a 1 s WAV per filler.
    func bestLabel(for clip: [Float], sampleRate: Int) throws -> String? {
        guard let format = AVAudioFormat(commonFormat: .pcmFormatFloat32,
                                         sampleRate: Double(sampleRate),
                                         channels: 1, interleaved: false),
              let buffer = AVAudioPCMBuffer(pcmFormat: format,
                                            frameCapacity: AVAudioFrameCount(clip.count)),
              let channel = buffer.floatChannelData
        else { return nil }
        buffer.frameLength = AVAudioFrameCount(clip.count)
        clip.withUnsafeBufferPointer { source in
            channel[0].update(from: source.baseAddress!, count: clip.count)
        }

        let analyzer = SNAudioStreamAnalyzer(format: format)
        let request = try SNClassifySoundRequest(mlModel: model)
        request.overlapFactor = config.overlapFactor
        let observer = ResultsObserver(fillerLabel: config.fillerLabel,
                                       minConfidence: config.minConfidence)
        try analyzer.add(request, withObserver: observer)
        analyzer.analyze(buffer, atAudioFramePosition: 0)
        analyzer.completeAnalysis()
        return Self.best(of: mergeAdjacent(observer.hits))
    }

    /// Highest-confidence label among merged events, which is what a caller
    /// attaching one type to one detection wants.
    static func best(of fillers: [Filler]) -> String? {
        fillers.max(by: { $0.confidence < $1.confidence })?.label
    }

    func detect(audioPath: String) throws -> [Filler] {
        let url = URL(fileURLWithPath: audioPath)
        let analyzer = try SNAudioFileAnalyzer(url: url)
        let request = try SNClassifySoundRequest(mlModel: model)
        request.overlapFactor = config.overlapFactor

        let observer = ResultsObserver(fillerLabel: config.fillerLabel,
                                       minConfidence: config.minConfidence)
        try analyzer.add(request, withObserver: observer)
        analyzer.analyze()

        return mergeAdjacent(observer.hits)
    }

    // MARK: - Post-processing

    private struct Hit {
        let start: Double
        let end: Double
        let confidence: Double
        let label: String
    }

    private func mergeAdjacent(_ hits: [Hit]) -> [Filler] {
        guard !hits.isEmpty else { return [] }
        let sorted = hits.sorted { $0.start < $1.start }
        var merged: [(start: Double, end: Double, conf: Double, n: Int, label: String)] = []
        for h in sorted {
            // Merge only when adjacent AND same label, so per-type stays distinct.
            if var last = merged.last, h.start - last.end <= config.mergeGap, last.label == h.label {
                last.end = max(last.end, h.end)
                last.conf += h.confidence
                last.n += 1
                merged[merged.count - 1] = last
            } else {
                merged.append((h.start, h.end, h.confidence, 1, h.label))
            }
        }
        return merged.compactMap { run in
            let dur = run.end - run.start
            guard dur >= config.minDuration else { return nil }
            // Strip "filler_" prefix for output: "filler_uh" -> "uh"
            let displayLabel = run.label.hasPrefix("filler_")
                ? String(run.label.dropFirst("filler_".count))
                : run.label
            return Filler(
                label: displayLabel,
                start: run.start,
                end: run.end,
                confidence: run.conf / Double(run.n))
        }
    }

    // MARK: - SoundAnalysis observer

    private final class ResultsObserver: NSObject, SNResultsObserving {
        let fillerLabel: String
        let minConfidence: Double
        var hits: [Hit] = []

        init(fillerLabel: String, minConfidence: Double) {
            self.fillerLabel = fillerLabel
            self.minConfidence = minConfidence
        }

        func request(_ request: SNRequest, didProduce result: SNResult) {
            guard let r = result as? SNClassificationResult else { return }
            guard let top = r.classifications.first else { return }
            // Accept:
            //   - "filler" (binary detector)
            //   - "filler_*" (per-type detector with prefix)
            //   - "uh"/"um"/"hmm"/"other" (Uhm-Label: forced filler-only model)
            let label = top.identifier
            let knownFillerWords: Set<String> = ["uh", "um", "hmm", "other", "ah", "eh", "er", "mm"]
            let isFiller = label == fillerLabel
                        || label.hasPrefix("filler_")
                        || knownFillerWords.contains(label)
            guard isFiller, Double(top.confidence) >= minConfidence else { return }
            hits.append(Hit(
                start: r.timeRange.start.seconds,
                end: (r.timeRange.start + r.timeRange.duration).seconds,
                confidence: Double(top.confidence),
                label: label
            ))
        }

        func request(_ request: SNRequest, didFailWithError error: Error) {}
        func requestDidComplete(_ request: SNRequest) {}
    }
}
#endif
