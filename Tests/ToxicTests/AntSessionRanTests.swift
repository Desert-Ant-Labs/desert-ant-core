#if os(Linux) || os(Android) || os(Windows)
import Foundation
import Testing
import DesertAnt
import TestSupport
@_spi(ToxicBindings) @testable import Toxic

/// Through the public API, off Apple: `Toxic` loads the pinned Ant Kernels file and every window runs through the Ant
/// session, on the CPU, with no fallback. Needs the published files, or `TOXIC_MODEL_DIR` at a local copy of them.
@Suite(.serialized, .modelBacked) struct ToxicAntSessionRanTests {
    static func makeToxic() -> Toxic {
        if let dir = ProcessInfo.processInfo.environment["TOXIC_MODEL_DIR"] { return Toxic(directory: dir) }
        return Toxic()
    }

    @Test func analyzeRunsOnTheAntKernels() async throws {
        let toxic = Self.makeToxic()
        let golden = try Golden.load()
        let recorder = RunRecorder()
        let result = try await InferenceContext.$runRecorder.withValue(recorder) { try await toxic.analyze(golden.texts[4]) }
        #expect(result.flagged.contains(.hateful))
        #expect(!recorder.recorded.isEmpty)
        #expect(recorder.recorded.ranOnAntKernels("toxic.antk"), "\(recorder.recorded)")
    }
}
#endif
