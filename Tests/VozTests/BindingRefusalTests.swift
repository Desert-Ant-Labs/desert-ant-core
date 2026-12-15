#if !os(WASI) && (canImport(CoreML) || (canImport(AntKernels) && (os(Linux) || os(Android) || os(Windows)) && (arch(arm64) || arch(x86_64))))
import DesertAnt
import Foundation
import Testing
@testable import Voz

/// The binding refuses a run with no samples or a sample rate that isn't positive before it loads anything, and says
/// which.
@Suite struct BindingRefusalTests {
    static func payload(_ samples: [Float], _ rate: Double) -> FFIReader {
        var w = FFIWriter()
        w.f32Array(samples)
        w.f64(rate)
        return FFIReader(w.bytes)
    }

    @Test(arguments: [([Float](), 16_000.0, "the audio has no samples"), ([0.5], 0, "the sample rate is 0.0"),
                      ([0.5], -8_000, "the sample rate is -8000.0")])
    func aRunItCannotTranscribeIsRefused(_ samples: [Float], _ rate: Double, _ message: String) async {
        let bound = VozBound(cacheRoot: nil, directory: "/nonexistent/voz-binding-refusal")
        await #expect(throws: ModelFailure(.invalidInput, message)) {
            _ = try await bound.runThrowing(input: Self.payload(samples, rate), options: FFIReader([]))
        }
    }
}
#endif
