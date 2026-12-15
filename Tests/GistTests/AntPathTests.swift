#if os(Linux) || os(Android) || os(Windows)
import Foundation
import Testing
import DesertAnt
import TestSupport
@testable import Inference
@testable import Gist

/// Off Apple, Gist's public API runs the pinned `ant/gist.antk` on the Ant Kernels: no LiteRT session opens, and a file
/// whose bytes differ from the pin is `GistError.unsupported` before anything runs.
@Suite(.modelBacked)
struct AntPathTests {
    /// The SDK's own files for the default variant, copied into a fresh directory `Gist(directory:)` adopts.
    static func directory(tamper: Bool = false) async throws -> String {
        let files = try await GistFixture.loaded().files
        let dir = NSTemporaryDirectory() + "gist-ant-\(UUID().uuidString)"
        for f in GistVariant.default.antKernelsFiles {
            var bytes = try files.read(f)
            if tamper && f == GistModel.antKernels { bytes[bytes.count / 2] ^= 1 }
            let url = URL(fileURLWithPath: dir).appendingPathComponent(f)
            try FileManager.default.createDirectory(at: url.deletingLastPathComponent(), withIntermediateDirectories: true)
            try Data(bytes).write(to: url)
        }
        return dir
    }

    @Test func thePublicAPIRunsTheAntFile() async throws {
        let dir = try await Self.directory()
        defer { try? FileManager.default.removeItem(atPath: dir) }
        let recorder = RunRecorder()
        let topics = try await InferenceContext.$runRecorder.withValue(recorder) {
            try await Gist(directory: dir).classify("How to start a podcast with just your iPhone")
        }
        #expect(!topics.isEmpty)
        #expect(recorder.recorded.ranOnAntKernels("gist.antk"), "\(recorder.recorded)")
    }

    @Test func aFileWithOtherBytesIsUnsupported() async throws {
        let dir = try await Self.directory(tamper: true)
        defer { try? FileManager.default.removeItem(atPath: dir) }
        await #expect {
            try await Gist(directory: dir).classify("How to start a podcast")
        } throws: { error in
            guard case GistError.unsupported(let m) = error else { return false }
            return m.contains(GistVariant.default.antKernelsSHA256)
        }
    }
}
#endif
