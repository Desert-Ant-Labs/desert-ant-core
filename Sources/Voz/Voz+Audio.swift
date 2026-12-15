#if canImport(CoreML) || (canImport(AntKernels) && (os(Linux) || os(Android) || os(Windows)) && (arch(arm64) || arch(x86_64)))
import AudioIO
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

public extension Voz {
    /// Transcribe an audio file. Any format `AudioIO` can decode is accepted and
    /// is downmixed and resampled to the rate the model expects.
    ///
    /// `vocabulary`: see ``transcribe(samples:vocabulary:progress:)``.
    func transcribe(
        path: String,
        vocabulary: [String] = [],
        progress: @Sendable (Progress) -> Void = { _ in }
    ) async throws -> Result {
        // An empty file is no audio, not audio in a format no decoder knows.
        if let size = try? FileManager.default.attributesOfItem(atPath: path)[.size],
           (size as? Int ?? (size as? UInt64).map(Int.init) ?? (size as? Int64).map(Int.init)) == 0 {
            throw VozError.invalidAudio("\(path) is empty")
        }
        #if canImport(AVFoundation)
        // Read and convert as we go. Decoding the file up front costs 230 MB of
        // `Float` per hour of audio before the model has allocated anything.
        let stream = try FileAudioStream(url: URL(fileURLWithPath: path),
                                         sampleRate: sampleRate)
        let duration = Double(stream.totalSamples ?? 0) / sampleRate
        return try await transcribe(stream: stream, duration: duration, vocabulary: vocabulary,
                                    progress: progress)
        #else
        let samples = try await AudioIO.decode(path: path, sampleRate: sampleRate)
        guard !samples.isEmpty else {
            throw VozError.invalidAudio("\(path) decoded to no audio")
        }
        return try await transcribe(samples: samples, vocabulary: vocabulary, progress: progress)
        #endif
    }

    /// Transcribe an audio file at `url`.
    func transcribe(
        _ url: URL,
        vocabulary: [String] = [],
        progress: @Sendable (Progress) -> Void = { _ in }
    ) async throws -> Result {
        try await transcribe(path: url.path, vocabulary: vocabulary, progress: progress)
    }

    /// Transcribe already-decoded audio at an arbitrary rate.
    func transcribe(
        samples: [Float],
        sampleRate rate: Double,
        vocabulary: [String] = [],
        progress: @Sendable (Progress) -> Void = { _ in }
    ) async throws -> Result {
        try Self.requireFinite(samples)
        let converted = rate == sampleRate
            ? samples
            : Resample.linear(samples, from: rate, to: sampleRate)
        return try await transcribe(samples: converted, vocabulary: vocabulary, progress: progress)
    }
}
#endif
