#if canImport(AntKernels) && (os(Linux) || os(Android) || os(Windows)) && (arch(arm64) || arch(x86_64))
import Foundation
import Testing
@testable import Voz

/// Audio shorter than one feature frame, one subsampling step or one encoder frame is valid input, alone or at the end
/// of a longer recording: the Ant Kernels' encoder gives no text for it, not a value that isn't finite (under 160
/// samples the mel graph's one-frame deviation was 0/0). Needs `ant/encoder.antk` in VOZ_MODEL_DIR; the lane is this
/// CPU's.
@Suite(.serialized) struct TinyAudioTests {
    static let directory = ProcessInfo.processInfo.environment["VOZ_MODEL_DIR"].map { URL(fileURLWithPath: $0) }

    /// 1 sample; 10ms; a hop (160) either side; one encoder frame (8 hops) either side; two of them; and a 15s window
    /// followed by a tail under one hop, which is a window of its own.
    static let lengths = [1, 2, 80, 159, 160, 161, 319, 320, 321, 1279, 1280, 1281, 2559, 2560, 2561, 240_001, 240_080]

    @Test(.enabled(if: directory != nil), arguments: lengths)
    func tinyAudioGivesNoText(samples count: Int) async throws {
        let voz = try Voz(modelDirectory: Self.directory!)
        // Low noise: silence to the model, but not the all-zero input whose variance is 0.
        var seed: UInt64 = 0x9E37_79B9_7F4A_7C15
        let samples = (0..<count).map { _ -> Float in
            seed = seed &* 6_364_136_223_846_793_005 &+ 1_442_695_040_888_963_407
            return Float(Int64(bitPattern: seed >> 11) % 1000) * 1e-6
        }
        let result = try await voz.transcribe(samples: samples)
        #expect(result.text.isEmpty, "\(count) samples: \(result.text)")
        let zeros = try await voz.transcribe(samples: [Float](repeating: 0, count: count))
        #expect(zeros.text.isEmpty, "\(count) zero samples: \(zeros.text)")
    }

    @Test(.enabled(if: directory != nil))
    func noAudioIsRefused() async throws {
        let voz = try Voz(modelDirectory: Self.directory!)
        await #expect(throws: VozError.self) { try await voz.transcribe(samples: []) }
    }
}
#endif
