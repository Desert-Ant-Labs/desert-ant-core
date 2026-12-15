import Foundation
import Testing
@testable import ModelStore
@_spi(WhoBindings) @testable import Who

/// Where no runtime for Who's graphs is built (Windows arm64), loading throws the typed refusal rather than failing
/// somewhere deeper, and nothing stands in.
@Suite(.enabled(if: !ModelAssets.runtimeIsBuilt))
struct WhoNoRuntimeTests {
    @Test func loadingIsUnsupported() async throws {
        let directory = FileManager.default.temporaryDirectory.appendingPathComponent("who-no-runtime-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: directory) }
        let files = try StoredModel.platformLocal(rootPath: directory.path)
        await #expect {
            _ = try await ModelAssets.who(files: files, variant: .int8, computeUnits: nil)
        } throws: { error in
            guard case .unsupported(let why)? = error as? WhoError else { return false }
            return why == "no runtime runs Who on this platform"
        }
    }
}
