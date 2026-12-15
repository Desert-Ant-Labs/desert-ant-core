import Testing

/// The fake CUDA library's mode and counters are process-wide, and Title's and Voz's suites that drive it are in
/// different test targets, which `swift test` runs in one process. A suite with this trait runs only while no other
/// one with it does, so neither changes the fake's mode under the other.
public struct UsesFakeCUDA: SuiteTrait, TestScoping {
    public var isRecursive: Bool { false }

    public func provideScope(for test: Test, testCase: Test.Case?,
                             performing function: @Sendable () async throws -> Void) async throws {
        await FakeCUDAGate.shared.enter()
        do {
            try await function()
        } catch {
            await FakeCUDAGate.shared.leave()
            throw error
        }
        await FakeCUDAGate.shared.leave()
    }
}

actor FakeCUDAGate {
    static let shared = FakeCUDAGate()
    private var busy = false
    private var waiting: [CheckedContinuation<Void, Never>] = []

    func enter() async {
        guard busy else { busy = true; return }
        await withCheckedContinuation { waiting.append($0) }
    }

    func leave() {
        if waiting.isEmpty { busy = false } else { waiting.removeFirst().resume() }
    }
}

public extension Trait where Self == UsesFakeCUDA {
    /// Runs the suite apart from every other suite that drives the fake CUDA library (UsesFakeCUDA).
    static var usesFakeCUDA: Self { UsesFakeCUDA() }
}
