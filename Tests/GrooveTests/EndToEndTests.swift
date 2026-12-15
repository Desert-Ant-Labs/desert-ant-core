#if !os(WASI)
import Foundation
import Testing

@testable import Groove

#if canImport(CoreML)
import TestSupport

@Test(.modelBacked)
func grooveBuildsFromTheDownloadedWeights() async throws {
    let files = try await ModelFixture.files(GrooveModel.self)
    let groove = Groove(directory: files.rootPath)
    #expect(groove.isDownloaded())
    var clicks = [Float](repeating: 0, count: 8 * 22_050)
    for i in stride(from: 0, to: clicks.count, by: 11_025) { clicks[i] = 1 }
    let song = try await groove.analyze(samples: clicks, sampleRate: 22_050)
    #expect(abs(song.duration - 8) < 0.001)
    #expect(song.tempo.isFinite)
    #expect(files.exists(".antcompiled/" + GrooveModel.coreML))
}
#endif

/// The whole pipeline, audio file to Song, against the Python pipeline on the
/// same file (`groove_pipeline_golden.json`, LiteRT).
///
/// Needs the model files and the song: GROOVE_MODEL_DIR and GROOVE_AUDIO. The
/// runtimes differ (Core ML at fp16 on Apple, LiteRT here), so the bar is
/// agreement within what a person would hear, not equality.
@Suite(.enabled(if: GrooveFixtures.modelDirectory != nil && GrooveFixtures.pipelineAudio != nil,
                "set GROOVE_MODEL_DIR and GROOVE_AUDIO"))
struct EndToEndTests {
    struct Golden: Decodable {
        struct Expected: Decodable {
            struct B: Decodable { let time: Double; let beat: Int }
            struct S: Decodable { let start: Double; let group: Int }
            let tempo: Double
            let beatsPerBar: Int
            let beats: [B]
            let sections: [S]
        }
        let song: Expected
    }

    @Test func aSongMatchesThePythonPipeline() async throws {
        let golden = try JSONDecoder().decode(Golden.self, from: try GrooveFixtures.data("groove_pipeline_golden", "json")).song
        let groove = Groove(directory: GrooveFixtures.modelDirectory)
        let clock = ContinuousClock()
        let start = clock.now
        let song = try await groove.analyze(path: try #require(GrooveFixtures.pipelineAudio))
        print("analyzed \(Int(song.duration)) s in \(clock.now - start)")
        #expect(abs(song.tempo - golden.tempo) < 0.5)
        #expect(song.beatsPerBar == golden.beatsPerBar)
        // beats within 20 ms of a Python beat, both ways
        let got = song.beats.map(\.time), want = golden.beats.map(\.time)
        func matched(_ a: [Double], _ b: [Double]) -> Double {
            Double(a.filter { t in b.contains { abs($0 - t) < 0.02 } }.count) / Double(max(a.count, 1))
        }
        #expect(matched(got, want) > 0.97 && matched(want, got) > 0.97,
                "beats \(got.count) against \(want.count)")
        let downbeats = song.beats.filter(\.isDownbeat).map(\.time)
        let wantDownbeats = golden.beats.filter { $0.beat == 1 }.map(\.time)
        #expect(matched(downbeats, wantDownbeats) > 0.95)
        print("sections", song.sections.map { "\($0.start)/\($0.group)" }, golden.sections.map { "\($0.start)/\($0.group)" })
        #expect(abs(song.sections.count - golden.sections.count) <= 1)
    }
}
#endif
