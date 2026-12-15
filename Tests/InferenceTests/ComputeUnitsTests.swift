import Testing
@testable import Inference

/// The compute units an app picks, the same on every platform: what each lets run, the number a host binding passes,
/// and the Core ML policy each one loads with.
@Suite struct ComputeUnitsTests {
    static let every: [ComputeUnits] = [.all, .cpuOnly, .cpuAndGPU, .cpuAndNPU]

    @available(*, deprecated)
    @Test func theDeprecatedNeuralEngineNameIsCPUAndNPU() {
        #expect(ComputeUnits.cpuAndNeuralEngine == .cpuAndNPU)
    }

    @Test func onlyCPUOnlyKeepsEveryGPUOff() {
        #expect(Self.every.filter { !$0.allowsGPU } == [.cpuOnly])
    }

    @Test func bindingValuesRoundTripAndAnUnknownOneIsAll() {
        #expect(Self.every.map(\.bindingValue) == [0, 1, 2, 3])
        for units in Self.every { #expect(ComputeUnits(bindingValue: units.bindingValue) == units) }
        #expect(ComputeUnits(bindingValue: 4) == .all)
        #expect(ComputeUnits(bindingValue: -1) == .all)
    }

    /// With no NPU path, the NPU preference loads as .all: the fastest path that passes, not the CPU.
    @Test func withoutAnNPUPathCPUAndNPULoadsAsAll() {
        #expect(Self.every.map { $0.withoutNPUPath(model: "test") } == [.all, .cpuOnly, .cpuAndGPU, .all])
        // One log line, for the NPU preference alone.
        var lines: [String] = []
        for units in Self.every { _ = units.withoutNPUPath { lines.append($0) } }
        #expect(lines == ["No NPU path on this device, so the fastest path that passes runs the model."])
        #if canImport(CoreML)
        #expect(Self.every.map { $0.onThisPlatform(model: "test") } == Self.every)
        #else
        #expect(Self.every.map { $0.onThisPlatform(model: "test") } == [.all, .cpuOnly, .cpuAndGPU, .all])
        #endif
    }

    /// .all keeps the model's own policy and .cpuOnly runs cpuOnly alone. A preference tries its units first, then the
    /// model's own entries in order, and keeps the model's fallback.
    @Test func eachValueLoadsWithItsOwnCoreMLPolicy() {
        let model = CoreMLPolicy.policy(today: .all)
        #expect(CoreMLPolicy.policy(.all, model: model) == model)
        func ids(_ units: ComputeUnits, _ m: RuntimePolicy = model) -> [String] {
            CoreMLPolicy.policy(units, model: m).preferences[0].entries.map(\.id)
        }
        #expect(ids(.cpuOnly) == ["coreml-cpuOnly"])
        #expect(CoreMLPolicy.defaultUnits(of: CoreMLPolicy.policy(.cpuOnly, model: model)) == .cpuOnly)
        #expect(ids(.cpuAndGPU) == ["coreml-cpuAndGPU", "coreml-all", "coreml-cpuOnly"])
        #expect(ids(.cpuAndNPU) == ["coreml-cpuAndNeuralEngine", "coreml-all", "coreml-cpuOnly"])
        for units in [ComputeUnits.cpuAndGPU, .cpuAndNPU] {
            #expect(CoreMLPolicy.defaultUnits(of: CoreMLPolicy.policy(units, model: model)) == .all)
        }
        let ane = CoreMLPolicy.policy(today: .cpuAndNPU)
        #expect(CoreMLPolicy.policy(.cpuAndNPU, model: ane) == ane)
    }

    /// With no selection, .all opens the model's own units and every other value its own; .cpuAndNPU loads as .all
    /// where there is no NPU path.
    @Test func unselectedSessionsOpenTheModelsUnitsForAll() {
        let ane = CoreMLPolicy.policy(today: .cpuAndNPU)
        #expect(CoreMLPolicy.units(.all, model: ane, id: "test") == .cpuAndNPU)
        #expect(CoreMLPolicy.units(.cpuOnly, model: ane, id: "test") == .cpuOnly)
        #expect(CoreMLPolicy.units(.cpuAndGPU, model: ane, id: "test") == .cpuAndGPU)
        #expect(CoreMLPolicy.units(.cpuAndNPU, model: CoreMLPolicy.policy(today: .all), id: "test")
                == (ComputeUnits.cpuAndNPU.onThisPlatform(model: "test") == .all ? .all : .cpuAndNPU))
    }
}
