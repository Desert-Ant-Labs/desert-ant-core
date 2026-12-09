#if !os(WASI)
import DesertAnt
import Testing

@testable import Groove

/// Edge cases of the analysis that the reference outputs don't reach.
struct AnalysisTests {
    @Test func aLongFlatTopIsOnePeak() throws {
        var logits = [Float](repeating: -10, count: 40)
        for i in 10..<18 { logits[i] = 5 }
        let (times, _) = try GrooveFixtures.analysis().pickPeaks(logits, threshold: 0.5, radius: 3)
        #expect(times.count == 1)
        #expect(abs(times[0] * 50 - 13.5) < 1e-9)
    }

    @Test func energyEdgesFollowTheSignal() throws {
        var x = [Float](repeating: -100, count: 200)  // silence, in decibels
        for i in 50..<150 { x[i] = -20 }
        let curve = try GrooveFixtures.analysis().normalize(x)
        #expect(curve[0] < 1e-6 && curve[199] < 1e-6)
    }

    @Test func theMeterHintIsKeptWithoutDownbeats() throws {
        let analysis = try GrooveFixtures.analysis()
        #expect(analysis.barPositions(beatCount: 2, downbeats: [], meter: 3).meter == 3)
        #expect(analysis.barPositions(beatCount: 20, downbeats: [0, 9, 18], meter: 9).meter == 9)
    }

    @Test func badOptionsThrowBeforeTheModelLoads() async {
        let groove = Groove(directory: "/nonexistent")
        await #expect(throws: GrooveError.self) {
            try await groove.analyze(samples: [0, 0], sampleRate: 22050, options: .init(beatsPerBar: 40))
        }
        await #expect(throws: GrooveError.self) {
            try await groove.analyze(samples: [0, 0], sampleRate: 22050, options: .init(tempo: .nan))
        }
    }

    @Test func aMeterThatIsNotAnIntegerFailsTheCallInsteadOfTrapping() async {
        for meter in [Double.nan, .infinity, 1e300, 3.5] {
            var input = FFIWriter()
            input.f32Array([0, 0])
            input.f64(22050)
            var options = FFIWriter()
            options.f64(0)
            options.f64(meter)
            let out = await Groove(directory: "/nonexistent").run(input: FFIReader(input.bytes), options: FFIReader(options.bytes))
            #expect(out == nil)
        }
    }
}
#endif
