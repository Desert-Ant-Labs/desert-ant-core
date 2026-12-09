#if canImport(Darwin)
import Darwin
#elseif canImport(Glibc)
import Glibc
#elseif canImport(Android)
import Android
#elseif canImport(WASILibc)
import WASILibc
#elseif canImport(CRT)
import CRT
#endif

// From the network's per-frame outputs to the Song. `Tests/GrooveTests` checks
// it against reference output (groove_analysis_golden.json). Rounding follows numpy
// (half to even) wherever a time becomes a frame index, because a beat refined
// to the midpoint of a two-frame plateau lands exactly on a half frame.

/// The settings `groove_meta.json` carries under `analysis`.
struct AnalysisSettings: Sendable, Decodable {
    struct Peaks: Sendable, Decodable { let threshold: Double; let radius: Int }
    struct Bars: Sendable, Decodable {
        let meters: [Int]
        let switch_: Double
        let sharpness: Double
        let window: Int
        enum CodingKeys: String, CodingKey { case meters, switch_ = "switch", sharpness, window }
    }
    struct Sections: Sendable, Decodable {
        let boundary_weight: Double
        let context_bars: Int
        let threshold: Double
        let min_bars: Int
        let pooled_bands: Int
        let boundary_window_seconds: Double
    }
    struct EnergySettings: Sendable, Decodable {
        let smooth: Int
        let percentiles: [Double]
        let low_bands: Int
        let high_from_band: Int
    }
    let beat: Peaks
    let hits: Peaks
    let bars: Bars
    let sections: Sections
    let energy: EnergySettings
}

/// The network's outputs over a whole song, frame-major.
struct Frames: Sendable {
    /// `[count * heads]`, logits; head order in `Analysis.heads`.
    let events: [Float]
    /// `[count * classes]`, logits.
    let sections: [Float]
    /// `[count * mels]`, the log-mel the network read.
    let logmel: [Float]
    let count: Int
    let heads: Int
    let classes: Int
    let mels: Int

    func event(_ head: Int) -> [Float] {
        (0..<count).map { events[$0 * heads + head] }
    }
}

struct Analysis: Sendable {
    let settings: AnalysisSettings
    let fps: Double
    /// Event head order (`beat`, `downbeat`, ..., `kick`, `snare`, `hihat`, `boundary`).
    let heads: [String]

    /// - Parameter duration: the audio's length in seconds. The frame count
    ///   over `fps` runs up to one frame longer, so it is only the fallback.
    func song(_ frames: Frames, duration: Double? = nil, tempo hint: Double?, beatsPerBar meterHint: Int?) -> Song {
        let t = frames.count
        let duration = duration ?? Double(t) / fps
        let meterHint = (meterHint ?? 0) >= 2 ? meterHint : nil
        func head(_ name: String) -> [Float] {
            guard let i = heads.firstIndex(of: name) else { return [Float](repeating: -30, count: t) }
            return frames.event(i)
        }
        let beatLogits = head("beat"), downbeatLogits = head("downbeat")

        var (beats, beatProbs) = pickPeaks(beatLogits, threshold: settings.beat.threshold,
                                           radius: settings.beat.radius)
        if let bpm = hint, bpm > 0 {
            let hinted = applyTempoHint(beats, downbeatLogits: downbeatLogits, bpm: bpm)
            if hinted.count != beats.count {
                beats = hinted
                beatProbs = beats.map { sigmoid(beatLogits[frameIndex($0, count: t)]) }
            }
        }
        let meters = meterHint.map { [$0] } ?? settings.bars.meters
        let downbeats = decodeBars(beats, downbeatLogits: downbeatLogits, meters: meters)
        let tempo = estimateTempo(beats)
        let (positions, meter) = barPositions(beatCount: beats.count, downbeats: downbeats, meter: meterHint)

        var beatList: [Beat] = []
        beatList.reserveCapacity(beats.count)
        var bar = 0
        for i in beats.indices {
            if positions[i] == 1 { bar += 1 }
            beatList.append(Beat(time: beats[i], bar: bar, beat: positions[i], strength: beatProbs[i]))
        }

        var hits: [Hit] = []
        for kind in Hit.Kind.allCases {
            let (times, probs) = pickPeaks(head(kind.rawValue), threshold: settings.hits.threshold,
                                           radius: settings.hits.radius)
            for (time, p) in zip(times, probs) { hits.append(Hit(time: time, kind: kind, strength: p)) }
        }
        hits.sort { $0.time < $1.time }

        let energy = energyCurves(frames)
        let downbeatTimes = downbeats.map { beats[$0] }
        let (edges, descriptors) = barDescriptors(frames, downbeats: downbeatTimes, duration: duration)
        let points = changePoints(head("boundary"), descriptors: descriptors, edges: edges)
        let sections = sectionsFrom(points, frames: frames, edges: edges, energy: energy.overall)
        return Song(duration: duration, tempo: tempo, beatsPerBar: meter, beats: beatList, hits: hits,
                    sections: sections, energy: energy)
    }

    // MARK: - Peaks and tempo

    /// Local maxima within `radius` frames above `threshold` probability. A
    /// flat top of any length is one peak at its centre, and an equal maximum
    /// within `radius` frames after it joins it. Single-frame peaks are
    /// refined to sub-frame time by a parabola.
    func pickPeaks(_ logits: [Float], threshold: Double, radius: Int) -> (times: [Double], probs: [Double]) {
        let t = logits.count
        guard t > 0 else { return ([], []) }
        let cut = Float(log(threshold / (1 - threshold)))
        var spans: [(first: Int, last: Int)] = []  // each flat top
        for i in 0..<t where logits[i] > cut {
            if let last = spans.last, i - last.last <= radius { continue }  // in or just after the last flat top
            var isMax = true
            for j in max(0, i - radius)...min(t - 1, i + radius) where logits[j] > logits[i] {
                isMax = false
                break
            }
            guard isMax else { continue }
            var q = i
            while q + 1 < t && logits[q + 1] == logits[i] { q += 1 }
            spans.append((i, q))
        }
        var times: [Double] = [], probs: [Double] = []
        for (p, q) in spans {
            var centre = Double(p + q) / 2
            if p == q && p > 0 && p < t - 1 {
                let a = logits[p - 1], b = logits[p], c = logits[p + 1]
                let den = a - 2 * b + c
                if den < 0 { centre = Double(p) + Double(min(max(0.5 * (a - c) / den, -0.5), 0.5)) }
            }
            times.append(centre / fps)
            probs.append(sigmoid(logits[p]))
        }
        return (times, probs)
    }

    func estimateTempo(_ beats: [Double]) -> Double {
        guard beats.count >= 2 else { return 0 }
        let gaps = zip(beats.dropFirst(), beats).map { $0 - $1 }
        let m = median(gaps)
        return m > 0 ? 60 / m : 0
    }

    /// The beats at the metrical level of a tempo the user gives: as they are,
    /// every other one (the phase holding more downbeat probability), or with
    /// midpoints added, whichever lands nearest `bpm` on a log scale.
    func applyTempoHint(_ beats: [Double], downbeatLogits: [Float], bpm: Double) -> [Double] {
        guard beats.count >= 4 else { return beats }
        let estimate = estimateTempo(beats)
        let factor = [0.5, 1.0, 2.0].min { abs(log(estimate * $0 / bpm)) < abs(log(estimate * $1 / bpm)) }!
        if factor == 1 { return beats }
        if factor == 0.5 {
            let p = beats.map { sigmoid(downbeatLogits[frameIndex($0, count: downbeatLogits.count)]) }
            let even = stride(from: 0, to: p.count, by: 2).map { p[$0] }
            let odd = stride(from: 1, to: p.count, by: 2).map { p[$0] }
            let phase = mean(even) >= mean(odd) ? 0 : 1
            return stride(from: phase, to: beats.count, by: 2).map { beats[$0] }
        }
        var out = beats
        for i in 0..<(beats.count - 1) { out.append((beats[i] + beats[i + 1]) / 2) }
        return out.sorted()
    }

    // MARK: - Bars

    /// Regular bars over the beats: a hidden Markov model over (meter, position
    /// in the bar) that steps one position per beat and leaves the cycle with
    /// probability `switch`. Returns the indices of the downbeats.
    func decodeBars(_ beats: [Double], downbeatLogits: [Float], meters: [Int]) -> [Int] {
        guard !beats.isEmpty else { return [] }
        let t = downbeatLogits.count
        let w = settings.bars.window
        let p: [Double] = beats.map { time in
            let f = frameIndex(time, count: t)
            let peak = downbeatLogits[max(f - w, 0)..<min(f + w + 1, t)].max() ?? -30
            return min(max(pow(sigmoid(peak), settings.bars.sharpness), 1e-4), 1 - 1e-4)
        }
        var states: [(meter: Int, pos: Int)] = []
        for m in meters { for k in 0..<m { states.append((m, k)) } }
        let n = states.count
        let next = states.map { s in states.firstIndex { $0.meter == s.meter && $0.pos == (s.pos + 1) % s.meter }! }
        let isDownbeat = states.map { $0.pos == 0 }
        let logStay = log(1 - settings.bars.switch_)
        let logJump = log(settings.bars.switch_ / Double(max(n - 1, 1)))
        let logPrior = -log(Double(n))

        var score = (0..<n).map { (isDownbeat[$0] ? log(p[0]) : log(1 - p[0])) + logPrior }
        var back = [[Int]](repeating: [Int](repeating: 0, count: n), count: beats.count)
        for i in 1..<beats.count {
            // Every state can be reached by a jump from the best previous state,
            // or by the regular step from its predecessor.
            let best = argmax(score)
            var new = [Double](repeating: score[best] + logJump, count: n)
            var from = [Int](repeating: best, count: n)
            for s in 0..<n {
                let stay = score[s] + logStay
                if stay > score[best] + logJump {
                    new[next[s]] = stay
                    from[next[s]] = s
                }
            }
            let on = log(p[i]), off = log(1 - p[i])
            for s in 0..<n { score[s] = new[s] + (isDownbeat[s] ? on : off) }
            back[i] = from
        }
        var s = argmax(score)
        var path = [Int](repeating: 0, count: beats.count)
        path[beats.count - 1] = s
        for i in stride(from: beats.count - 1, to: 0, by: -1) {
            s = back[i][s]
            path[i - 1] = s
        }
        return path.indices.filter { isDownbeat[path[$0]] }
    }

    /// Each beat's number in its bar, and the meter: `hint` when given,
    /// otherwise the most common bar length.
    func barPositions(beatCount: Int, downbeats: [Int], meter hint: Int? = nil) -> (positions: [Int], meter: Int) {
        guard beatCount > 0 else { return ([], hint ?? 4) }
        var meter = 4
        if let hint {
            meter = hint
        } else {
            if downbeats.count >= 2 {
                var counts: [Int: Int] = [:]
                for (a, b) in zip(downbeats, downbeats.dropFirst()) { counts[b - a, default: 0] += 1 }
                // the most common length; the shortest wins a tie, as numpy's argmax over sorted values
                meter = counts.max { $0.value == $1.value ? $0.key > $1.key : $0.value < $1.value }!.key
            }
            if !(2...7).contains(meter) { meter = 4 }
        }
        let isDownbeat = Set(downbeats)
        var positions = [Int](repeating: 0, count: beatCount)
        var current: Int? = nil
        for i in 0..<beatCount {
            if isDownbeat.contains(i) { current = 1 } else if let c = current { current = c + 1 }
            positions[i] = current ?? 0
        }
        if let first = downbeats.first {
            for i in stride(from: first - 1, through: 0, by: -1) {
                positions[i] = ((positions[i + 1] - 2) % meter + meter) % meter + 1
            }
        }
        return (positions, meter)
    }

    // MARK: - Energy

    func energyCurves(_ frames: Frames) -> Energy {
        let t = frames.count, m = frames.mels
        let e = settings.energy
        var overall = [Float](repeating: 0, count: t), low = overall, mid = overall, high = overall
        for f in 0..<t {
            var sums: (Float, Float, Float, Float) = (0, 0, 0, 0)
            for b in 0..<m {
                let lin = expm1f(frames.logmel[f * m + b]) / 1000
                sums.0 += lin
                if b < e.low_bands { sums.1 += lin } else if b < e.high_from_band { sums.2 += lin } else { sums.3 += lin }
            }
            overall[f] = decibels(sums.0)
            low[f] = decibels(sums.1)
            mid[f] = decibels(sums.2)
            high[f] = decibels(sums.3)
        }
        return Energy(fps: fps, overall: normalize(overall), low: normalize(low),
                      mid: normalize(mid), high: normalize(high))
    }

    private func decibels(_ x: Float) -> Float { 10 * log10f(x + 1e-10) }

    /// Moving average over the frames that exist (so the edges aren't pulled
    /// toward 0), then scaled so the 2nd and 99.5th percentiles map to 0 and 1.
    func normalize(_ x: [Float]) -> [Float] {
        let k = settings.energy.smooth, half = k / 2
        var smooth = [Float](repeating: 0, count: x.count)
        for i in x.indices {
            let window = max(0, i - half)...min(x.count - 1, i + (k - 1 - half))
            var s: Float = 0
            for j in window { s += x[j] }
            smooth[i] = s / Float(window.count)
        }
        let lo = percentile(smooth, settings.energy.percentiles[0])
        let hi = percentile(smooth, settings.energy.percentiles[1])
        let span = max(hi - lo, 1e-9)
        return smooth.map { Float(min(max((Double($0) - lo) / span, 0), 1)) }
    }

    // MARK: - Sections

    /// Bar edges in seconds (0 and the end included) and one unit-length
    /// descriptor per bar: pooled log-mel bands, their spread within the bar,
    /// and the mean section-class probabilities.
    func barDescriptors(_ frames: Frames, downbeats: [Double], duration: Double) -> (edges: [Double], rows: [[Double]]) {
        var edges = [0.0] + downbeats.filter { $0 > 0.5 && $0 < duration - 0.5 } + [duration]
        edges = Array(Set(edges)).sorted()
        let t = frames.count, m = frames.mels
        let bands = settings.sections.pooled_bands
        let width = m / bands
        let probs = softmaxRows(frames.sections, rows: t, columns: frames.classes)
        var rows: [[Double]] = []
        for (a, b) in zip(edges, edges.dropFirst()) {
            var fb = min(max(Int(b * fps), Int(a * fps) + 1), t)
            let fa = min(Int(a * fps), fb - 1)
            fb = max(fb, fa + 1)
            let n = Double(fb - fa)
            var means = [Double](repeating: 0, count: bands), squares = means
            var classMeans = [Double](repeating: 0, count: frames.classes)
            for f in fa..<fb {
                for band in 0..<bands {
                    var s: Float = 0
                    for k in 0..<width { s += frames.logmel[f * m + band * width + k] }
                    let v = Double(s / Float(width))
                    means[band] += v
                    squares[band] += v * v
                }
                for c in 0..<frames.classes { classMeans[c] += probs[f * frames.classes + c] }
            }
            var row = means.map { $0 / n }
            row += zip(squares, row).map { (max($0 / n - $1 * $1, 0)).squareRoot() }
            row += classMeans.map { $0 / n }
            rows.append(row)
        }
        guard !rows.isEmpty else { return (edges, rows) }
        // z-score each column over the song, then scale each row to unit length
        let columns = rows[0].count
        for c in 0..<columns {
            let column = rows.map { $0[c] }
            let mu = mean(column)
            let sd = (column.map { ($0 - mu) * ($0 - mu) }.reduce(0, +) / Double(column.count)).squareRoot()
            for r in rows.indices { rows[r][c] = (rows[r][c] - mu) / (sd + 1e-6) }
        }
        for r in rows.indices {
            let norm = rows[r].map { $0 * $0 }.reduce(0, +).squareRoot() + 1e-9
            rows[r] = rows[r].map { $0 / norm }
        }
        return (edges, rows)
    }

    /// Every bar line scored by how much the music changes there: the boundary
    /// probability within half a second, mixed with the novelty of the bars
    /// after against the bars before. Local maxima over two bars each side.
    func changePoints(_ boundary: [Float], descriptors: [[Double]], edges: [Double]) -> [(time: Double, strength: Double)] {
        let n = descriptors.count
        guard n >= 2 else { return [] }
        let t = boundary.count
        let s = settings.sections
        let context = s.context_bars
        var novelty = [Double](repeating: 0, count: n)
        for i in 1..<n {
            let a = meanRows(descriptors[max(0, i - context)..<i])
            let b = meanRows(descriptors[i..<min(n, i + context)])
            let dot = zip(a, b).map { $0 * $1 }.reduce(0, +)
            let na = a.map { $0 * $0 }.reduce(0, +).squareRoot(), nb = b.map { $0 * $0 }.reduce(0, +).squareRoot()
            novelty[i] = 1 - dot / (na * nb + 1e-9)
        }
        if let top = novelty.max(), top > 0 { novelty = novelty.map { $0 / top } }
        let reach = Int(s.boundary_window_seconds * fps)
        var strength = [Double](repeating: 0, count: n)
        for i in 1..<n {
            let f = Int(edges[i] * fps)
            let peak = boundary[max(0, f - reach)..<min(t, f + reach + 1)].max() ?? -30
            strength[i] = s.boundary_weight * sigmoid(peak) + (1 - s.boundary_weight) * novelty[i]
        }
        var points: [(Double, Double)] = []
        for i in 1..<n {
            let lo = max(1, i - 2), hi = min(n, i + 3)
            if strength[i] >= strength[lo..<hi].max()! {
                points.append((round3(edges[i]), round3(strength[i])))
            }
        }
        return points
    }

    /// Sections between the strongest change points, numbered, with repeats
    /// grouped by the network's most likely section class (never shown).
    func sectionsFrom(_ points: [(time: Double, strength: Double)], frames: Frames, edges: [Double],
                      energy: [Float]) -> [Section] {
        let s = settings.sections
        let bars = edges.count - 1
        guard bars >= 1 else { return [] }
        var barOf: [Double: Int] = [:]
        for (i, e) in edges.enumerated() { barOf[round3(e)] = i }
        var cuts: [(bar: Int, strength: Double)] = []
        // strongest first; a stable sort keeps equal strengths in time order
        let ranked = points.enumerated().sorted { $0.element.strength == $1.element.strength
            ? $0.offset < $1.offset : $0.element.strength > $1.element.strength }.map(\.element)
        for p in ranked {
            if p.strength < s.threshold { break }
            guard let i = barOf[p.time], i >= s.min_bars, i <= bars - s.min_bars else { continue }
            if cuts.allSatisfy({ abs(i - $0.bar) >= s.min_bars }) { cuts.append((i, p.strength)) }
        }
        cuts.sort { $0.bar < $1.bar }
        let starts = [(bar: 0, strength: 1.0)] + cuts
        let bounds = starts.map(\.bar) + [bars]
        let t = frames.count
        let probs = softmaxRows(frames.sections, rows: t, columns: frames.classes)
        var groupOf: [Int: Int] = [:]
        var out: [Section] = []
        for (k, start) in starts.enumerated() {
            let a = edges[start.bar], b = edges[bounds[k + 1]]
            let fa = Int(a * fps)
            let fb = max(Int(b * fps), fa + 1)
            var cls = 0
            var meanEnergy = 0.0
            if fa < t {
                let hi = min(fb, t)
                var acc = [Double](repeating: 0, count: frames.classes)
                for f in fa..<hi { for c in 0..<frames.classes { acc[c] += probs[f * frames.classes + c] } }
                cls = argmax(acc)
                meanEnergy = mean((fa..<min(fb, energy.count)).map { Double(energy[$0]) })
            } else {
                cls = argmax(Array(probs[((t - 1) * frames.classes)..<(t * frames.classes)]))
                meanEnergy = Double(energy.last ?? 0)
            }
            let group: Int
            if let g = groupOf[cls] { group = g } else { group = groupOf.count; groupOf[cls] = group }
            out.append(Section(start: round3(a), end: round3(b), index: k, group: group,
                               strength: round3(start.strength), energy: round3(meanEnergy)))
        }
        return out
    }

    // MARK: - Helpers

    /// numpy's `np.round` (half to even) of a time in frames, clipped to the song.
    func frameIndex(_ time: Double, count: Int) -> Int {
        min(max(Int((time * fps).rounded(.toNearestOrEven)), 0), count - 1)
    }
}

func sigmoid(_ x: Float) -> Double { 1 / (1 + exp(-Double(x))) }

func round3(_ x: Double) -> Double { (x * 1000).rounded(.toNearestOrEven) / 1000 }

func mean(_ x: [Double]) -> Double { x.isEmpty ? 0 : x.reduce(0, +) / Double(x.count) }

func median(_ x: [Double]) -> Double {
    let s = x.sorted()
    guard !s.isEmpty else { return 0 }
    return s.count % 2 == 1 ? s[s.count / 2] : (s[s.count / 2 - 1] + s[s.count / 2]) / 2
}

/// numpy's default (linear) percentile.
func percentile(_ x: [Float], _ q: Double) -> Double {
    let s = x.map(Double.init).sorted()
    guard !s.isEmpty else { return 0 }
    let pos = q / 100 * Double(s.count - 1)
    let i = Int(pos), j = min(i + 1, s.count - 1)
    return s[i] + (s[j] - s[i]) * (pos - Double(i))
}

func argmax(_ x: [Double]) -> Int {
    var best = 0
    for i in x.indices where x[i] > x[best] { best = i }
    return best
}

func meanRows(_ rows: ArraySlice<[Double]>) -> [Double] {
    guard let first = rows.first else { return [] }
    var acc = [Double](repeating: 0, count: first.count)
    for r in rows { for c in acc.indices { acc[c] += r[c] } }
    return acc.map { $0 / Double(rows.count) }
}

func softmaxRows(_ logits: [Float], rows: Int, columns: Int) -> [Double] {
    var out = [Double](repeating: 0, count: rows * columns)
    for r in 0..<rows {
        let row = logits[(r * columns)..<((r + 1) * columns)]
        let peak = Double(row.max() ?? 0)
        var total = 0.0
        for c in 0..<columns {
            let e = exp(Double(logits[r * columns + c]) - peak)
            out[r * columns + c] = e
            total += e
        }
        for c in 0..<columns { out[r * columns + c] /= total }
    }
    return out
}
