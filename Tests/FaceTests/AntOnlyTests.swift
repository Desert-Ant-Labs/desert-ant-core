#if os(Linux) || os(Android) || os(Windows)
import Foundation
import Testing
import DesertAnt
@testable import FaceCore
@testable import ModelStore

/// Where the Ant Kernels run Face (FaceModel.antKernelsTargets) they are its only runtime: a graph whose Ant file is
/// missing or doesn't load is refused with `FaceError.unsupported`, and LiteRT's file beside it never stands in. The
/// targets are passed as this host's, so the refusal runs on every Linux, Android and Windows host.
@Suite struct FaceAntOnlyTests {
    static func folder(_ files: [String: [UInt8]]) throws -> StoredModel {
        let root = FileManager.default.temporaryDirectory.appendingPathComponent("face-ant-only-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: root.appendingPathComponent("ant"), withIntermediateDirectories: true)
        for (name, bytes) in files { try Data(bytes).write(to: root.appendingPathComponent(name)) }
        return try StoredModel.platformLocal(rootPath: root.path)
    }

    static func unsupported(_ error: any Error, saying text: String) -> Bool {
        guard case FaceError.unsupported(let message) = error else { return false }
        return message.contains(text)
    }

    static let notAModel = [UInt8]("not a model file".utf8)

    @Test func aMissingAntFileIsRefused() async throws {
        let files = try Self.folder([:])
        await #expect {
            _ = try await FaceRuntime.load(detector: files, embedder: nil, antTargets: .current)
        } throws: { Self.unsupported($0, saying: "\(FaceModel.antDetector) is not in the model's folder") }
    }

    @Test func anAntFileThatDoesntLoadIsRefused() async throws {
        let files = try Self.folder([FaceModel.antDetector: Self.notAModel])
        await #expect {
            _ = try await FaceRuntime.load(detector: files, embedder: nil, antTargets: .current)
        } throws: { Self.unsupported($0, saying: "\(FaceModel.antDetector) did not load") }
    }

    /// Off the Ant targets, loading refuses with `FaceError.unsupported`.
    @Test func offTheTargetsRefuses() async throws {
        let files = try Self.folder([FaceModel.antDetector: Self.notAModel])
        await #expect {
            _ = try await FaceRuntime.load(detector: files, embedder: nil, antTargets: [])
        } throws: { Self.unsupported($0, saying: "Face runs only on the Ant Kernels on this device.") }
    }

    @Test func theMessageIsTheError() {
        #expect(FaceError.unsupported("why").message == "why")
    }
}
#endif
