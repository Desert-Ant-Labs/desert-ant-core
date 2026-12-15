#if !os(WASI)
import Testing
import DesertAnt
import TestSupport
@testable import Shapes

@Suite(.hubIntegration)
struct HubDownloadTests {
    @Test func downloadThenRecognize() async throws {
        try await HubDownloadScenario.run(
            ShapesModel.self,
            make: { Shapes(directory: $0) },
            isDownloaded: { $0.isDownloaded() },
            download: { try await $0.download(progress: $1) }
        ) { shapes, cached in
            let traced = try await shapes.recognize(points: ShapesTests.circle())
            guard case .ellipse = traced else {
                Issue.record("expected an ellipse from a traced circle, got \(String(describing: traced))")
                return
            }
            #if canImport(AntKernels) && (os(Linux) || os(Android) || os(Windows)) && (arch(arm64) || arch(x86_64))
            // Off Apple the downloaded build is the Ant Kernels' file, and recognition runs it.
            let recorder = RunRecorder()
            _ = try await InferenceContext.$runRecorder.withValue(recorder) { try await shapes.recognize(points: ShapesTests.circle()) }
            #expect(!recorder.recorded.isEmpty && recorder.recorded.allSatisfy { $0.graph == "shapes.antk" && $0.fallback == nil }, "\(recorder.recorded)")
            #endif
            // The second recognizer reads the same directory with no network.
            let diagonal = try await cached.recognize(points: ShapesTests.diagonal())
            guard case .line = diagonal else {
                Issue.record("expected a line from the cached model, got \(String(describing: diagonal))")
                return
            }
        }
    }
}
#endif
