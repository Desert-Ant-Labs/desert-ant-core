#if !os(WASI)
import Foundation
import Testing

@testable import Groove

/// The Swift port against the Python it was ported from, on the same inputs.
///
/// If the frontend drifts, the network reads features it never trained on and
/// still answers plausibly; if the analysis drifts, the beats move without any
/// error. These are the tests that catch either.
struct GoldenFrontendTests {
    struct Golden: Decodable { let frames: Int; let mels: Int; let logmel: String }

    /// The reference signal: sines and a decaying click every half second.
    static func signal() -> [Float] {
        let sr = 22050.0, n = Int(2 * sr)
        var x = (0..<n).map { i -> Double in
            let t = Double(i) / sr
            return 0.3 * sin(2 * .pi * 110 * t) + 0.2 * sin(2 * .pi * 440 * t) + 0.05 * sin(2 * .pi * 3520 * t)
        }
        for k in 0..<4 {
            let s = Int(Double(k) * 0.5 * sr)
            for j in 0..<min(64, n - s) { x[s + j] += 0.8 * exp(-Double(j) / 8) }
        }
        return x.map(Float.init)
    }

    @Test func logmelMatchesTheReference() throws {
        let golden = try JSONDecoder().decode(Golden.self, from: try GrooveFixtures.data("groove_frontend_golden", "json"))
        let want = GrooveFixtures.floats(base64: golden.logmel)
        let frontend = try GrooveFixtures.frontend()
        let x = Self.signal()
        #expect(frontend.frameCount(x.count) == golden.frames)
        let got = frontend.logmel(x)
        #expect(got.count == want.count)
        let worst = zip(got, want).map { abs($0 - $1) }.max() ?? 0
        #expect(worst < 1e-3, "largest log-mel difference \(worst)")
    }
}

struct GoldenAnalysisTests {
    struct Golden: Decodable {
        struct Case: Decodable {
            struct Opts: Decodable { let tempo: Double?; let beatsPerBar: Int? }
            let options: Opts
            let song: Expected
        }
        struct Expected: Decodable {
            struct B: Decodable { let time: Double; let bar: Int; let beat: Int; let strength: Double }
            struct H: Decodable { let time: Double; let kind: String; let strength: Double }
            struct S: Decodable { let start: Double; let end: Double; let index: Int; let group: Int; let strength: Double; let energy: Double }
            let duration: Double
            let tempo: Double
            let beatsPerBar: Int
            let beats: [B]
            let hits: [H]
            let sections: [S]
            let energy: [String: [Double]]
        }
        let frames: Int
        let duration: Double
        let events: String
        let sections: String
        let logmel: String
        let cases: [String: Case]
    }

    static func load() throws -> (Golden, Frames) {
        let g = try JSONDecoder().decode(Golden.self, from: try GrooveFixtures.data("groove_analysis_golden", "json"))
        let frames = Frames(events: GrooveFixtures.floats(base64: g.events),
                            sections: GrooveFixtures.floats(base64: g.sections),
                            logmel: GrooveFixtures.floats(base64: g.logmel),
                            count: g.frames, heads: 7, classes: 8, mels: 128)
        return (g, frames)
    }

    @Test(arguments: ["plain", "hinted", "nine"])
    func timelineMatchesThePythonAnalysis(_ name: String) throws {
        let (g, frames) = try Self.load()
        let c = try #require(g.cases[name])
        let song = try GrooveFixtures.analysis().song(frames, duration: g.duration, tempo: c.options.tempo,
                                                      beatsPerBar: c.options.beatsPerBar)
        let want = c.song
        #expect(abs(song.duration - want.duration) < 1e-6)
        #expect(abs(song.tempo - want.tempo) < 0.01)
        #expect(song.beatsPerBar == want.beatsPerBar)
        #expect(song.beats.count == want.beats.count)
        for (a, b) in zip(song.beats, want.beats) {
            #expect(abs(a.time - b.time) < 1e-3 && a.bar == b.bar && a.beat == b.beat && abs(a.strength - b.strength) < 2e-3)
        }
        let hits = Dictionary(grouping: song.hits, by: \.kind.rawValue)
        let wantHits = Dictionary(grouping: want.hits, by: \.kind)
        for kind in ["kick", "snare", "hihat"] {
            let a = hits[kind] ?? [], b = wantHits[kind] ?? []
            #expect(a.count == b.count, "\(kind)")
            for (x, y) in zip(a, b) { #expect(abs(x.time - y.time) < 1e-3) }
        }
        #expect(song.sections.count == want.sections.count)
        for (a, b) in zip(song.sections, want.sections) {
            #expect(abs(a.start - b.start) < 1e-3 && abs(a.end - b.end) < 1e-3)
            #expect(a.index == b.index && a.group == b.group)
            #expect(abs(a.strength - b.strength) < 2e-3 && abs(a.energy - b.energy) < 2e-3)
        }
        for band in Energy.Band.allCases {
            let a = song.energy.curve(band), b = try #require(want.energy[band.rawValue])
            #expect(a.count == b.count)
            let worst = zip(a, b).map { abs(Double($0) - $1) }.max() ?? 0
            #expect(worst < 2e-3, "\(band) curve differs by \(worst)")
        }
    }
}
#endif
