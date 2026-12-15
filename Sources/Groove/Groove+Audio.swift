import AudioIO
import DesertAnt
#if os(Android) || os(WASI)
// Do not import Foundation on Android or WASI: it pulls in the full ICU payload.
import FoundationEssentials
#else
import Foundation
#endif

public extension Groove {
    /// Analyze an audio file. Any format `AudioIO` can decode is accepted, and
    /// is downmixed and resampled to the rate the model expects.
    func analyze(contentsOf url: URL, options: Options = Options()) async throws -> Song {
        try await analyze(path: url.path, options: options)
    }

    /// Analyze the audio file at `path`.
    func analyze(path: String, options: Options = Options()) async throws -> Song {
        let rate = try await modelSampleRate()
        let samples = try await AudioIO.decode(path: path, sampleRate: rate)
        guard !samples.isEmpty else { throw GrooveError.invalidAudio("\(path) decoded to no audio") }
        return try await analyze(samples: samples, sampleRate: rate, options: options)
    }

    /// Analyze an audio file held in memory.
    func analyze(bytes: [UInt8], options: Options = Options()) async throws -> Song {
        let rate = try await modelSampleRate()
        let samples = try await AudioIO.decode(bytes: bytes, sampleRate: rate)
        guard !samples.isEmpty else { throw GrooveError.invalidAudio("the bytes decoded to no audio") }
        return try await analyze(samples: samples, sampleRate: rate, options: options)
    }
}
