#if canImport(AntKernels) && (os(Linux) || os(Android) || os(Windows))
import AntKernels
import Foundation
import Testing
@testable import Inference

/// A runner a test puts in place for one task opens that task's sessions only: a session another task opens at the
/// same time gets the family's own runner, so a fault one suite injects can't reach a suite running beside it.
struct AntSessionOverrideTests {
    final class Marked: AntRunner {
        let mark: String
        init(_ mark: String) { self.mark = mark }
        func run(inputs: [String: Tensor], outputs: [String]) throws -> [Tensor] { [] }
        func inputWidth(_ name: String) -> Int? { nil }
    }

    /// A file whose header names `family` and holds nothing else.
    static func file(family: UInt32) throws -> String {
        var b: [UInt8] = []
        for v in [UInt32(0x4B54_4E41), 3, family, 64, 0, 0] { withUnsafeBytes(of: v.littleEndian) { b += $0 } }
        let path = NSTemporaryDirectory() + "override-\(UUID().uuidString).antk"
        try Data(b).write(to: URL(fileURLWithPath: path))
        return path
    }

    static func mark(_ session: AntSession) -> String? { (session.runner as? Marked)?.mark }

    @Test func anOverrideOpensItsOwnTasksSessionsOnly() async throws {
        let family: UInt32 = 0x7E61
        AntSession.register(family) { _, _ in Marked("registered") }
        let path = try Self.file(family: family)
        defer { try? FileManager.default.removeItem(atPath: path) }
        let (inside, child, detached) = try await AntSession.with(family, { _, _ in Marked("override") }) {
            let inside = Self.mark(try AntSession(modelPath: path))
            // A child task inherits it; a task outside this one's tree doesn't.
            let child = try await Task { Self.mark(try AntSession(modelPath: path)) }.value
            let detached = try await Task.detached { Self.mark(try AntSession(modelPath: path)) }.value
            return (inside, child, detached)
        }
        #expect(inside == "override")
        #expect(child == "override")
        #expect(detached == "registered")
        let after = Self.mark(try AntSession(modelPath: path))
        #expect(after == "registered")
    }
}
#endif
