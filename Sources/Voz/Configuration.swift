#if os(Android) || os(WASI)
// Do not import Foundation on Android: it pulls in the full ICU payload.
// Use FoundationEssentials to keep ICU out of the SDK.
import FoundationEssentials
#else
import Foundation
#endif

/// Model geometry, read from the export rather than assumed.
///
/// Hardcoding these is a known source of bugs: a window length mismatch
/// silently misframes audio, and a missing `nFFT` drops the centering pad and
/// shifts every frame by 256 samples while still producing fluent output.
struct Configuration: Decodable, Sendable {
    let sampleRate: Int
    let hopLength: Int
    let nSamples: Int
    let nRows: Int
    let nMels: Int
    let nFFT: Int
    let preemph: Float
    let nPaddedSamples: Int
    let validFrames: Int
    let encFrames: Int
    let jointHidden: Int
    let predHidden: Int
    let predLayers: Int
    let vocabSize: Int
    let blankIdx: Int
    let durations: [Int]
    private(set) var decodeWidth: Int

    enum CodingKeys: String, CodingKey {
        case sampleRate = "sample_rate"
        case hopLength = "hop_length"
        case nSamples = "n_samples"
        case nRows = "n_rows"
        case nMels = "n_mels"
        case nFFT = "n_fft"
        case preemph
        case nPaddedSamples = "n_padded_samples"
        case validFrames = "valid_frames"
        case encFrames = "enc_frames"
        case jointHidden = "joint_hidden"
        case predHidden = "pred_hidden"
        case predLayers = "pred_layers"
        case vocabSize = "vocab_size"
        case blankIdx = "blank_idx"
        case durations
        case decodeWidth = "decode_width"
    }

    /// The same geometry for a decode step that reads `width` encoder frames a step: `meta.json` describes Core ML's
    /// step, and the Ant Kernels' file decodes one frame a step.
    func decoding(width: Int) -> Configuration {
        var c = self
        c.decodeWidth = width
        return c
    }

    /// Seconds of audio per encoder frame: the resolution of every word time.
    var secondsPerFrame: Double { Double(hopLength * 8) / Double(sampleRate) }

    func validate() throws {
        guard sampleRate > 0, hopLength > 0, nSamples > 0, nRows > 0, nMels > 0,
              nFFT > 0, encFrames > 0, jointHidden > 0, predHidden > 0, predLayers > 0
        else { throw VozError.invalidModel("model metadata has invalid geometry") }
        guard vocabSize > 0, blankIdx >= 0, blankIdx <= vocabSize, !durations.isEmpty
        else { throw VozError.invalidModel("model metadata has an invalid vocabulary") }
        guard decodeWidth > 0, nPaddedSamples >= nSamples
        else { throw VozError.invalidModel("model metadata has invalid decode geometry") }
    }
}
