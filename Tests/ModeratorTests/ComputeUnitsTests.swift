import Testing
import DesertAnt
@testable import Moderator

/// The compute units an app picks for Moderator, as the Core ML policy and LiteRT's accelerators read them.
@Suite struct ModeratorComputeUnitsTests {
    /// .all is Moderator's own order. A preference opens its units first, then that order. .cpuOnly opens the CPU alone,
    /// and is the one value whose LiteRT session stays off the GPU.
    @Test func eachValuePicksItsOrder() {
        let model = ModeratorModel.runtimePolicy
        func ids(_ units: ComputeUnits) -> [String] { CoreMLPolicy.policy(units, model: model).preferences[0].entries.map(\.id) }
        #expect(CoreMLPolicy.policy(.all, model: model) == model)
        #expect(ids(.cpuAndGPU) == ["coreml-cpuAndGPU"] + ids(.all))
        #expect(ids(.cpuAndNPU) == ["coreml-cpuAndNeuralEngine"] + ids(.all))
        #expect(ids(.cpuOnly) == ["coreml-cpuOnly"])
        // Off Apple platforms the session opens on the policy's default units: LiteRT's CPU for .cpuOnly alone.
        let liteRT = [ComputeUnits.all, .cpuOnly, .cpuAndGPU, .cpuAndNPU].map {
            CoreMLPolicy.defaultUnits(of: CoreMLPolicy.policy($0.onThisPlatform(model: "moderator"), model: model))
        }
        #expect(liteRT.map { $0 == .cpuOnly } == [false, true, false, false])
    }
}
