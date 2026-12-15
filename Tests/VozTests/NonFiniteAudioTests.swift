import Foundation
import Testing
@testable import Voz

/// A sample that is NaN or infinite is refused as invalid audio before any runtime sees it, so it never reaches the
/// Ant Kernels, whose check on their own outputs would take it for a fault of theirs and count as a fault of theirs.
@Suite struct NonFiniteAudioTests {
    static let geometry = """
    {"sample_rate":16000,"hop_length":160,"n_samples":240000,"n_rows":12,"n_mels":2,
     "n_fft":160,"preemph":0.97,"n_padded_samples":240480,"valid_frames":11,
     "enc_frames":2,"joint_hidden":2,"pred_hidden":2,"pred_layers":1,
     "vocab_size":1,"blank_idx":1,"durations":[1],"decode_width":2}
    """

    final class CountingEngine: Engine, @unchecked Sendable {
        let decodeLanes = 1, encodeBatch = 1, encodeDepth = 1
        let reducesInGraph = true, decodeRunsBesideEncoder = false
        private let lock = NSLock()
        private var _encodes = 0
        var encodes: Int { lock.withLock { _encodes } }

        func encode(slot: Int, lanes: Int, buffers: PipelineBuffers, isolation: isolated (any Actor)?) async throws {
            lock.withLock { _encodes += 1 }
        }
        func runDecodeStep(embed: Buffer, hIn: Buffer, cIn: Buffer, encStep: Buffer, logits: Buffer, tok: inout [Int32],
                           dur: inout [Int32], hOut: Buffer, cOut: Buffer, activeLanes: [Int],
                           isolation: isolated (any Actor)?) async throws {
            tok = [1, 1]
            dur = [0, 0]
        }
    }

    static func voz() throws -> (Voz, CountingEngine) {
        let assets = try Assets(meta: Data(geometry.utf8), vocab: Data("[\"word\"]".utf8), embeddingBytes: Data(repeating: 0, count: 8))
        let engine = CountingEngine()
        let buffers = try PipelineBuffers(configuration: assets.configuration, lanes: 1, batch: engine.encodeBatch, depth: engine.encodeDepth)
        return (Voz(assets: assets, engine: engine, buffers: buffers), engine)
    }

    static func invalidAudio(_ error: any Error, _ message: String) -> Bool {
        guard case VozError.invalidAudio(let m) = error else { return false }
        return m == message
    }

    @Test(arguments: [Float.nan, .infinity, -.infinity])
    func aSampleThatIsNotFiniteIsInvalidAudio(_ bad: Float) async throws {
        let (voz, engine) = try Self.voz()
        var samples = [Float](repeating: 0.01, count: 48_000)
        samples[1234] = bad
        await #expect { _ = try await voz.transcribe(samples: samples) } throws: {
            Self.invalidAudio($0, "sample 1234 is \(bad), not a finite number")
        }
        // The resampling entry point is in the native builds only (Voz+Audio.swift); the web resamples in JavaScript.
        #if canImport(CoreML) || (canImport(AntKernels) && (os(Linux) || os(Android) || os(Windows)) && (arch(arm64) || arch(x86_64)))
        await #expect { _ = try await voz.transcribe(samples: samples, sampleRate: 48_000) } throws: {
            Self.invalidAudio($0, "sample 1234 is \(bad), not a finite number")
        }
        #endif
        #expect(engine.encodes == 0)
        samples[1234] = 0
        _ = try await voz.transcribe(samples: samples)
        #expect(engine.encodes > 0)
    }

    /// Audio read as it goes is checked as each piece arrives, before its window is staged.
    @Test(arguments: [Float.nan, .infinity])
    func aStreamedSampleThatIsNotFiniteIsInvalidAudio(_ bad: Float) async throws {
        let (voz, _) = try Self.voz()
        var samples = [Float](repeating: 0.01, count: 16_000 * 90)
        samples[16_000 * 60 + 7] = bad
        await #expect {
            _ = try await voz.transcribe(stream: ArrayAudioStream(samples), duration: 90, progress: { _ in })
        } throws: {
            Self.invalidAudio($0, "sample \(16_000 * 60 + 7) is \(bad), not a finite number")
        }
    }
}
