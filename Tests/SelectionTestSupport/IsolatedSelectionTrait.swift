import Testing
#if !os(WASI)
import Foundation
import Inference
#endif

/// Each test of a suite or test with this trait selects through a selection directory of its own, made empty for it
/// and removed after: no self-test result, crash marker or outcome kept by one test is read by another, and none lands
/// in the cache an app on this machine uses. Code that reads RuntimeSelect.directory on the test's task sees it.
public struct IsolatedSelection: TestTrait, SuiteTrait, TestScoping {
    public var isRecursive: Bool { true }

    public func provideScope(for test: Test, testCase: Test.Case?,
                             performing function: @Sendable () async throws -> Void) async throws {
        #if !os(WASI)
        guard testCase != nil else { return try await function() }
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent("dal-selection-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: dir) }
        try await RuntimeSelect.$selectionDirectoryOverride.withValue(dir.path) { try await function() }
        #else
        try await function()
        #endif
    }
}

public extension Trait where Self == IsolatedSelection {
    /// Its own empty selection directory for every test (IsolatedSelection).
    static var isolatedSelection: Self { IsolatedSelection() }
}
