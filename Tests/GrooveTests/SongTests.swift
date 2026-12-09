import Testing

@testable import Groove

/// What an app reads off a Song.
struct SongTests {
    static let song = Song(
        duration: 4, tempo: 120, beatsPerBar: 4,
        beats: [Beat(time: 0.5, bar: 1, beat: 1, strength: 1), Beat(time: 1.0, bar: 1, beat: 2, strength: 1),
                Beat(time: 1.5, bar: 1, beat: 3, strength: 1)],
        hits: [], sections: [],
        energy: Energy(fps: 2, overall: [0, 1, 0.5], low: [0, 0, 0], mid: [0, 0, 0], high: [0, 0, 0]))

    @Test func phaseRunsThroughEachBeat() {
        let p = Self.song.position(at: 0.75)
        #expect(p.bar == 1 && p.beat == 1)
        #expect(abs(p.phase - 0.5) < 1e-9)
        #expect(Self.song.position(at: 1.0).beat == 2)
        #expect(abs(Self.song.position(at: 1.0).phase) < 1e-9)
    }

    @Test func beforeTheFirstBeatIsTheFirstBeatAtZero() {
        let p = Self.song.position(at: 0.1)
        #expect(p.beat == 1 && p.phase == 0)
    }

    @Test func afterTheLastBeatThePhaseKeepsCycling() {
        let p = Self.song.position(at: 2.25)
        #expect(p.beat == 3)
        #expect(abs(p.phase - 0.5) < 1e-9)
    }

    @Test func energyInterpolatesBetweenFrames() {
        #expect(abs(Self.song.energy.value(at: 0.25) - 0.5) < 1e-9)
        #expect(Self.song.energy.value(at: 99) == 0.5)
    }

    @Test func downbeatsAreBeatOne() {
        #expect(Self.song.beats.filter(\.isDownbeat).count == 1)
    }
}
