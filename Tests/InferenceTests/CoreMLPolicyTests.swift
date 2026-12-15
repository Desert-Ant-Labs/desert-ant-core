#if canImport(CoreML)
import CoreML
import Foundation
import Testing
@testable import Inference

@Suite struct CoreMLPolicyTests {
    let toxic = CoreMLPolicy.policy(today: .cpuAndNPU)

    @Test func entriesAreTodayThenCPU() {
        #expect(toxic.preferences.map(\.deviceClass.id) == ["apple"])
        #expect(toxic.preferences[0].entries.map(\.id) == ["coreml-cpuAndNeuralEngine", "coreml-cpuOnly"])
        #expect(toxic.defaultEntry.id == "coreml-cpuAndNeuralEngine")
        #expect(CoreMLPolicy.defaultUnits(of: toxic) == .cpuAndNPU)
        #expect(CoreMLPolicy.policy(today: .cpuOnly).preferences[0].entries.map(\.id) == ["coreml-cpuOnly"])
    }

    @Test func optionNamesRoundTrip() {
        for units in [ComputeUnits.all, .cpuAndNPU, .cpuAndGPU, .cpuOnly] {
            #expect(ComputeUnits(optionName: units.optionName) == units)
        }
        // cpuAndNPU keeps Core ML's name, which the policies and the selection cache hold.
        #expect(ComputeUnits.cpuAndNPU.optionName == "cpuAndNeuralEngine")
        #expect(ComputeUnits(optionName: "cpuAndNPU") == nil)
    }

    struct Failed: Error, Equatable { let units: ComputeUnits }

    @Test func aSuccessfulOpenNeedsNoSelfTestOrSelectionCache() throws {
        var opened: [ComputeUnits] = []
        let units = try CoreMLPolicy.open(model: "test", policy: toxic, pinned: false) {
            opened.append($0)
            return $0
        }
        #expect(units == .cpuAndNPU)
        #expect(opened == [.cpuAndNPU])
    }

    @Test func aFailedDefaultOpensTheCPU() throws {
        var opened: [ComputeUnits] = []
        let units = try CoreMLPolicy.open(model: "test", policy: toxic, pinned: false) { units in
            opened.append(units)
            if units == .cpuAndNPU { throw Failed(units: units) }
            return units
        }
        #expect(units == .cpuOnly)
        #expect(opened == [.cpuAndNPU, .cpuOnly])
    }

    @Test func eachOptionOpensAtMostOnceAndTheDefaultErrorSurvives() {
        for pinned in [false, true] {
            var opened: [ComputeUnits] = []
            #expect(throws: Failed(units: .cpuAndNPU)) {
                try CoreMLPolicy.open(model: "test", policy: toxic, pinned: pinned) { units -> Void in
                    opened.append(units)
                    throw Failed(units: units)
                }
            }
            #expect(opened == (pinned ? [.cpuAndNPU] : [.cpuAndNPU, .cpuOnly]))
        }
    }

    @Test func cpuOnlyNeverFallsBack() {
        let policy = CoreMLPolicy.policy(.cpuOnly, model: toxic)
        var opened: [ComputeUnits] = []
        #expect(throws: Failed(units: .cpuOnly)) {
            try CoreMLPolicy.open(model: "test", policy: policy, pinned: false) { units -> Void in
                opened.append(units)
                throw Failed(units: units)
            }
        }
        #expect(opened == [.cpuOnly])
    }
}

/// What a golden vector calls broken and wrong: non-finite or empty output is broken; a cosine far off or labels that
/// disagree are wrong; a scaled output, the drift between compute units, is neither.
@Suite struct CoreMLGoldenCompareTests {
    let values: [Float] = (0..<1000).map { Float(sin(Double($0) * 0.37)) }
    var reference: CoreMLGolden.Reference { CoreMLGolden.reference(values) }

    func verdict(_ v: [Float], tokens: CoreMLGolden.Tokens? = nil) -> CoreMLGolden.Verdict {
        CoreMLGolden.verdict(v, shape: [v.count], reference: reference, tokens: tokens, cosine: 0.8)
    }

    @Test func theSameOutputMatches() { #expect(verdict(values) == .match) }

    @Test func aNaNIsBroken() {
        var bad = values
        bad[500] = .nan
        guard case .broken = verdict(bad) else { Issue.record("a NaN should be broken"); return }
    }

    @Test func anEmptyOutputIsBroken() {
        guard case .broken = verdict([]) else { Issue.record("empty output should be broken"); return }
    }

    @Test func aScaledOutputStillMatches() {
        // Clear's CPU path runs 12% low on an M3 Ultra; the norm never decides a check.
        #expect(verdict(values.map { $0 * 0.88 }) == .match)
    }

    @Test func anUnrelatedOutputWithoutLabelsHasDrifted() {
        // Without labels, only the direction can be compared, and that alone is drift, not a wrong result.
        let other = values.indices.map { Float(cos(Double($0) * 1.91)) }
        guard case .drifted = verdict(other) else { Issue.record("unrelated output should have drifted"); return }
    }

    @Test func anAllButZeroOutputIsCheckedOnlyForFiniteValues() {
        // Eye's sensitive head on a synthetic photo: 8 values near 1e-6, whose direction is rounding.
        let silent: [Float] = [1e-6, -2e-6, 3e-6, 0, 1e-6, 0, -1e-6, 2e-6]
        let flipped = silent.map { -$0 }
        let reference = CoreMLGolden.reference(silent)
        #expect(CoreMLGolden.confidentTokens(silent, shape: [1, 8], axis: 1).positions.isEmpty)
        #expect(CoreMLGolden.verdict(flipped, shape: [1, 8], reference: reference, tokens: nil, cosine: 0.8) == .match)
        guard case .broken = CoreMLGolden.verdict(flipped.map { $0 / 0 }, shape: [1, 8], reference: reference, tokens: nil,
                                                  cosine: 0.8)
        else { Issue.record("a NaN in an all-but-zero output should be broken"); return }
    }

    @Test func labelsDecideAtConfidentPositionsOnly() {
        // Shape [4, 3], labels along axis 1: rows 0 and 2 have a clear winner, rows 1 and 3 are near ties.
        let ref: [Float] = [9, 0, 0,  1, 1.01, 0,  0, 0, 9,  0, 5, 5.02]
        let tokens = CoreMLGolden.confidentTokens(ref, shape: [4, 3], axis: 1)
        #expect(tokens.positions == [0, 2])
        #expect(tokens.values == [0, 2])
        let tiesFlipped: [Float] = [9, 0, 0,  1.01, 1, 0,  0, 0, 9,  0, 5.02, 5]
        #expect(CoreMLGolden.verdict(tiesFlipped, shape: [4, 3], reference: nil, tokens: tokens, cosine: 0.8) == .match)
        let winnerChanged: [Float] = [0, 9, 0,  1, 1.01, 0,  9, 0, 0,  0, 5, 5.02]
        guard case .wrong = CoreMLGolden.verdict(winnerChanged, shape: [4, 3], reference: nil, tokens: tokens, cosine: 0.8)
        else { Issue.record("changed winners should be wrong"); return }
    }

    @Test func argmaxRunsAlongTheAxis() {
        // Shape [2, 3, 2]: argmax over axis 1 for each of the 2 x 2 other positions.
        let v: [Float] = [0, 5, 9, 1, 2, 3,
                          4, 0, 1, 7, 2, 2]
        #expect(CoreMLGolden.argmax(v, shape: [2, 3, 2], axis: 1) == [1, 0, 0, 1])
    }

    @Test func gridValuesAreExactInHalfPrecision() throws {
        let half = try MLMultiArray(shape: [1], dataType: .float16)
        var rng = CoreMLGolden.SplitMix64(seed: 7)
        for _ in 0..<1000 {
            let x = CoreMLGolden.value(.grid(0.125), 0, 1, &rng)
            half[0] = NSNumber(value: x)
            #expect(half[0].floatValue == x)
        }
    }
}
#endif
