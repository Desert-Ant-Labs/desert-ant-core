import Testing
import DesertAnt
@testable import Clips

/// Clips's compute units, one row of the selection matrix (Tests/InferenceTests/SelectionMatrixTests.swift): on Apple
/// platforms its Core ML order starts on the Neural Engine; off them the Ant Kernels run on the CPU.
@Suite struct ClipsComputeUnitsMatrixTests {
    @Test func eachValuePicksItsOrder() {
        let model = ClipModel.runtimePolicy
        func ids(_ units: ComputeUnits) -> [String] { CoreMLPolicy.policy(units, model: model).preferences[0].entries.map(\.id) }
        #expect(ids(.all) == ["coreml-cpuAndNeuralEngine", "coreml-cpuOnly"])
        #expect(CoreMLPolicy.policy(.cpuAndNPU, model: model) == model.withPreference(.cpuAndNPU))
        #expect(ids(.cpuAndGPU) == ["coreml-cpuAndGPU"] + ids(.all))
        #expect(ids(.cpuOnly) == ["coreml-cpuOnly"])
        let onlyCPU = [ComputeUnits.all, .cpuOnly, .cpuAndGPU, .cpuAndNPU].map {
            CoreMLPolicy.units($0, model: model, id: ClipModel.id) == .cpuOnly
        }
        #expect(onlyCPU == [false, true, false, false])
    }
}

private extension RuntimePolicy {
    /// This policy with `units`' entry moved first, as a preference reads it.
    func withPreference(_ units: ComputeUnits) -> RuntimePolicy {
        let first = CoreMLPolicy.entry(units)
        var p = self
        p.preferences = preferences.map { .init(deviceClass: $0.deviceClass, entries: [first] + $0.entries.filter { $0.id != first.id }) }
        return p
    }
}
