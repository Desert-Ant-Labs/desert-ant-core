#if os(Android) || os(WASI)
// Do not import Foundation on Android or WASI: it pulls in the full ICU payload.
import FoundationEssentials
#else
import Foundation
#endif

/// The timeline of a song: its beats, bars, drum hits, sections and energy.
///
/// Every time is in seconds from the start of the audio.
public struct Song: Sendable, Equatable, Codable {
    /// Length of the audio.
    public let duration: Double
    /// Beats per minute, from the median gap between beats.
    public let tempo: Double
    /// Beats in a bar, 3 or 4 (or the meter you passed in `Options`).
    public let beatsPerBar: Int
    /// Every beat, in order.
    public let beats: [Beat]
    /// Kick, snare and hi-hat hits, in order of time.
    public let hits: [Hit]
    /// The song split where the music changes, in order, covering the whole song.
    public let sections: [Section]
    /// How loud the song is, moment by moment.
    public let energy: Energy

    public init(duration: Double, tempo: Double, beatsPerBar: Int, beats: [Beat], hits: [Hit],
                sections: [Section], energy: Energy) {
        self.duration = duration
        self.tempo = tempo
        self.beatsPerBar = beatsPerBar
        self.beats = beats
        self.hits = hits
        self.sections = sections
        self.energy = energy
    }

    /// The bar and beat that contain `time`, and how far through that beat
    /// `time` is.
    ///
    /// Before the first beat, `position(at:)` returns the first beat at phase 0.
    /// After the last beat, the phase keeps cycling at the last beat's spacing.
    public func position(at time: Double) -> Position {
        guard let first = beats.first, time >= first.time else {
            return Position(bar: beats.first?.bar ?? 0, beat: beats.first?.beat ?? 0, phase: 0)
        }
        // The last beat at or before `time`.
        var lo = 0, hi = beats.count - 1
        while lo < hi {
            let mid = (lo + hi + 1) / 2
            if beats[mid].time <= time { lo = mid } else { hi = mid - 1 }
        }
        let beat = beats[lo]
        let gap: Double
        if lo + 1 < beats.count {
            gap = beats[lo + 1].time - beat.time
        } else if lo > 0 {
            gap = beat.time - beats[lo - 1].time
        } else {
            gap = 0
        }
        guard gap > 0 else { return Position(bar: beat.bar, beat: beat.beat, phase: 0) }
        let phase = ((time - beat.time) / gap).truncatingRemainder(dividingBy: 1)
        return Position(bar: beat.bar, beat: beat.beat, phase: phase)
    }

}

extension Song {
    /// The Song as JSON, for the bindings: every host decodes these fields
    /// into its own types.
    func encodedJSON() throws -> String {
        String(decoding: try JSONEncoder().encode(self), as: UTF8.self)
    }
}

/// One beat.
public struct Beat: Sendable, Equatable, Codable {
    public let time: Double
    /// Bar number, from 1. Bar 0 holds the pickup beats before the first downbeat.
    public let bar: Int
    /// Position in the bar, from 1 (the downbeat), usually up to
    /// `Song.beatsPerBar`. A bar can be shorter or longer where Groove
    /// realigns the bars after a missed or extra beat.
    public let beat: Int
    /// Beat probability from the network, `0...1`.
    public let strength: Double

    public init(time: Double, bar: Int, beat: Int, strength: Double) {
        self.time = time
        self.bar = bar
        self.beat = beat
        self.strength = strength
    }

    /// Whether this beat starts a bar.
    public var isDownbeat: Bool { beat == 1 }
}

/// A drum hit.
public struct Hit: Sendable, Equatable, Codable {
    public enum Kind: String, Sendable, Codable, CaseIterable {
        case kick, snare, hihat
    }

    public let time: Double
    public let kind: Kind
    /// Hit probability from the network, `0...1`.
    public let strength: Double

    public init(time: Double, kind: Kind, strength: Double) {
        self.time = time
        self.kind = kind
        self.strength = strength
    }
}

/// A stretch of the song between two changes in the music. Each section has
/// an index and a group number. Groove doesn't label sections as verse or
/// chorus.
public struct Section: Sendable, Equatable, Codable {
    public let start: Double
    public let end: Double
    /// Position in the song, from 0.
    public let index: Int
    /// Sections that sound like the same part of the song share a group (the
    /// second chorus has the first chorus's group). Numbered by first appearance.
    public let group: Int
    /// How much the music changes at the start of this section, `0...1`. The first section has strength 1.
    public let strength: Double
    /// Mean of `Song.energy.overall` over the section, `0...1`.
    public let energy: Double

    public init(start: Double, end: Double, index: Int, group: Int, strength: Double, energy: Double) {
        self.start = start
        self.end = end
        self.index = index
        self.group = group
        self.strength = strength
        self.energy = energy
    }
}

/// Loudness curves measured from the audio, each scaled to `0...1` over the song.
public struct Energy: Sendable, Equatable, Codable {
    public enum Band: String, Sendable, Codable, CaseIterable {
        /// The whole spectrum.
        case overall
        /// Below about 250 Hz: bass and kick.
        case low
        /// About 250 Hz to 4 kHz.
        case mid
        /// Above about 4 kHz: cymbals and brightness.
        case high
    }

    /// Values per second in every curve.
    public let fps: Double
    public let overall: [Float]
    public let low: [Float]
    public let mid: [Float]
    public let high: [Float]

    public init(fps: Double, overall: [Float], low: [Float], mid: [Float], high: [Float]) {
        self.fps = fps
        self.overall = overall
        self.low = low
        self.mid = mid
        self.high = high
    }

    /// The curve for `band`.
    public func curve(_ band: Band) -> [Float] {
        switch band {
        case .overall: overall
        case .low: low
        case .mid: mid
        case .high: high
        }
    }

    /// The value at `time`, interpolated between frames, `0...1`.
    public func value(at time: Double, band: Band = .overall) -> Double {
        let values = curve(band)
        guard !values.isEmpty else { return 0 }
        let x = max(0, min(time * fps, Double(values.count - 1)))
        let i = Int(x)
        let j = min(i + 1, values.count - 1)
        let w = x - Double(i)
        return Double(values[i]) * (1 - w) + Double(values[j]) * w
    }
}

/// Where a moment falls in the music.
public struct Position: Sendable, Equatable, Codable {
    public let bar: Int
    /// Position in the bar, from 1.
    public let beat: Int
    /// How far through the current beat, `0..<1`.
    public let phase: Double

    public init(bar: Int, beat: Int, phase: Double) {
        self.bar = bar
        self.beat = beat
        self.phase = phase
    }
}
