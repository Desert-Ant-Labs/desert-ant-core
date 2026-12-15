import Foundation
import Testing
@testable import Inference
@testable import Title

/// Rule 6 for Title: a GPU entry that is on, or off with evidence an overlay could turn on, names a gate evidence file
/// that is committed in this repository.
@Suite struct TitleEvidenceTests {
    static let root = URL(fileURLWithPath: #filePath).deletingLastPathComponent().deletingLastPathComponent().deletingLastPathComponent()

    // A wasm run can't read the evidence files from the repo.
    #if !os(WASI)
    @Test func everyEntryThatCanRunHasItsEvidenceCommitted() {
        // Both platforms' entries: the compiled policy, and Metal's entry, which off Apple platforms isn't in it.
        let entries = TitleModel.runtimePolicy.preferences.flatMap(\.entries) + [TitleModel.metalQ4]
        for e in entries where !e.backend.isCPU && e.state != .off {
            let path = e.evidence ?? "(none)"
            #expect(FileManager.default.fileExists(atPath: Self.root.appendingPathComponent(path).path), "\(e.id): \(path)")
        }
    }
    #endif
}
