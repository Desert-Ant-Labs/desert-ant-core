#if os(Android) || os(WASI)
// Do not import Foundation on Android: it pulls in the full ICU payload.
// Use FoundationEssentials to keep ICU out of the SDK.
import FoundationEssentials
#if os(Android)
import CHostBridge
#endif
#else
import Foundation
#endif

/// A word and when it starts, in seconds from the beginning of the audio.
public struct Word: Sendable, Equatable, Codable {
    public let text: String
    public let start: TimeInterval
    /// When the word stops sounding. Never before ``start``.
    public let end: TimeInterval

    public init(text: String, start: TimeInterval, end: TimeInterval) {
        self.text = text
        self.start = start
        self.end = Swift.max(start, end)
    }

    /// How long the word sounds for.
    public var duration: TimeInterval { end - start }
}

/// Group sentencepiece pieces into words, timed by the frame that emitted the
/// first piece of each word.
///
/// TDT states how far to advance after every emission, so the frame a token came
/// from is known exactly rather than inferred. Accuracy is bounded by the frame
/// period: one encoder frame is 80 ms, so a word time can only land on a frame
/// boundary. Measured against an independent forced aligner over 300 utterances,
/// word starts are within 80 ms of the reference 63% of the time and within
/// 200 ms 94% of the time (MAE 76 ms), and about half of that residual is the
/// frame grid rather than the model.
/// What timedWords needs of each vocabulary piece, worked out once: whether it is a control piece such as a language
/// tag, whether it starts a word, and its text without the word marker.
struct VocabularyPieces: Sendable {
    let control: [Bool], startsWord: [Bool], text: [String]
    init(_ vocabulary: [String]) {
        control = vocabulary.map { $0.hasPrefix("<") && $0.hasSuffix(">") }
        startsWord = vocabulary.map { $0.hasPrefix("\u{2581}") }
        text = vocabulary.map { String($0.unicodeScalars.filter { $0 != "\u{2581}" }) }
    }
}

/// timedWords with each piece's facts from `pieces` instead of worked out a token at a time: the same words.
func timedWords(tokens: [Int], frames: [Int], ends: [Int], pieces: VocabularyPieces,
                secondsPerFrame: Double, timeOffset: Double) -> [Word] {
    var out: [Word] = []
    var current = ""
    var currentFrame = 0
    var currentEnd = 0
    func flush() {
        guard !current.isEmpty else { return }
        out.append(Word(text: current,
                        start: Double(currentFrame) * secondsPerFrame + timeOffset,
                        end: Double(currentEnd) * secondsPerFrame + timeOffset))
        current = ""
    }
    let n = pieces.text.count
    for (i, token) in tokens.enumerated() where token >= 0 && token < n {
        if pieces.control[token] { continue }
        if pieces.startsWord[token] { flush() }
        if current.isEmpty { currentFrame = i < frames.count ? frames[i] : 0 }
        if i < ends.count { currentEnd = Swift.max(currentEnd, ends[i]) }
        current += pieces.text[token]
    }
    flush()
    return out
}

func timedWords(tokens: [Int], frames: [Int], ends: [Int], vocabulary: [String],
                secondsPerFrame: Double, timeOffset: Double) -> [Word] {
    var out: [Word] = []
    var current = ""
    var currentFrame = 0
    var currentEnd = 0

    func flush() {
        guard !current.isEmpty else { return }
        out.append(Word(text: current,
                        start: Double(currentFrame) * secondsPerFrame + timeOffset,
                        end: Double(currentEnd) * secondsPerFrame + timeOffset))
        current = ""
    }

    for (i, token) in tokens.enumerated() where token >= 0 && token < vocabulary.count {
        let piece = vocabulary[token]
        // Control pieces such as a language tag are not words.
        if piece.hasPrefix("<") && piece.hasSuffix(">") { continue }
        if piece.hasPrefix("\u{2581}") { flush() }
        if current.isEmpty { currentFrame = i < frames.count ? frames[i] : 0 }
        // The word ends where its last piece ends.
        if i < ends.count { currentEnd = Swift.max(currentEnd, ends[i]) }
        current += String(piece.unicodeScalars.filter { $0 != "\u{2581}" })
    }
    flush()
    return out
}

/// Join two windows that overlap in time.
///
/// Consecutive windows share up to `boundarySearch` seconds of audio, so both
/// transcribe the speech around the seam. Cutting purely on time duplicates any
/// word whose two estimates straddle the boundary - the emission times differ
/// by a frame or two between windows - which is where "they they walked" comes
/// from.
///
/// Instead the overlap is aligned: the longest run of words both windows agree
/// on becomes the splice point, so each word survives exactly once and the
/// transition happens where the two transcripts actually meet. When they agree
/// on nothing, fall back to cutting at the boundary.
func spliceOverlap(_ previous: [Word], _ next: [Word], boundary: TimeInterval,
                   overlap: TimeInterval) -> [Word] {
    guard !previous.isEmpty, !next.isEmpty else { return previous + next }
    let from = boundary - overlap
    let tail = previous.enumerated().filter { $0.element.start >= from }
    let head = next.enumerated().filter { $0.element.start < boundary + overlap }
    guard !tail.isEmpty, !head.isEmpty else {
        return previous.filter { $0.start < boundary } + next.filter { $0.start >= boundary }
    }

    // Longest run of words the two windows agree on. Two measured constraints:
    // a single matching word is not evidence ("the" appears everywhere, and
    // splicing on one dropped 181 words over half an hour), and the time
    // tolerance has to be tight enough that a word cannot match a different
    // occurrence of itself seconds away.
    var best = (length: 0, tailAt: 0, headAt: 0, drift: Double.greatestFiniteMagnitude)
    // Each word folded once, not once a comparison (folding is most of a seam's cost).
    let tailFolded = tail.map { fold($0.element.text) }, headFolded = head.map { fold($0.element.text) }
    for ti in tail.indices {
        for hi in head.indices {
            var length = 0
            while ti + length < tail.count, hi + length < head.count,
                  abs(tail[ti + length].element.start - head[hi + length].element.start) <= matchTolerance,
                  tailFolded[ti + length] == headFolded[hi + length] {
                length += 1
            }
            guard length >= minimumRun else { continue }
            let drift = abs(tail[ti].element.start - head[hi].element.start)
            if length > best.length || (length == best.length && drift < best.drift) {
                best = (length, ti, hi, drift)
            }
        }
    }

    guard best.length >= minimumRun else {
        return repairJoin(previous.filter { $0.start < boundary },
                          next.filter { $0.start >= boundary })
    }
    // Keep the earlier window's copy of the agreed run: it has real left
    // context, where the later window began cold at the seam.
    let cut = tail[best.tailAt].offset
    let resume = head[best.headAt].offset + best.length
    let agreed = Array(tail[best.tailAt..<min(tail.count, best.tailAt + best.length)].map(\.element))
    return repairJoin(Array(previous[..<cut]) + agreed, Array(next[resume...]))
}

/// Clean up the two artifacts a seam leaves even when the windows are aligned.
///
/// Both are one word wide, so neither is caught by matching runs of words, and
/// both are obvious on sight in a transcript.
private func repairJoin(_ left: [Word], _ right: [Word]) -> [Word] {
    var right = right
    guard let last = left.last, let first = right.first else { return left + right }

    // A window beginning mid-sentence capitalises its first word as a false
    // sentence start, so the seam word appears twice differing only in case:
    // "your first episode. Episode. The most". The earlier window's copy has
    // real left context, so that is the one kept. A same-case repeat is left
    // alone, because people do say "that that" and "yeah yeah".
    if fold(last.text) == fold(first.text), last.text != first.text {
        right.removeFirst()
    } else if fold(last.text) == fold(first.text), first.start < last.end {
        // The same word in the same case, twice, and the two spans overlap in
        // time. A speaker saying "that that" says it twice, one after the
        // other; these two occupy the same moment, so they are one word timed
        // by two windows.
        right.removeFirst()
    }

    // The earlier window ends where its audio ends, so it punctuates as though
    // the sentence ended there, and the later window carries on in lower case:
    // "we made the bet to build for iOS. because we got stuck". A lower-case
    // continuation means the sentence did not end.
    //
    // ".!?" is the model's entire stock of sentence-ending punctuation - it has
    // no token containing a semicolon, an ellipsis or a Greek question mark - so
    // this covers every terminator that can actually arrive. The test is weaker
    // in languages that capitalise nouns: a German window resuming on a noun
    // reads as a sentence start and the false break is left in place. That is a
    // repair missed rather than a wrong repair made, which is the right way for
    // it to fail when the language is unknown.
    if let head = right.first, let tail = left.last,
       head.text.first?.isLowercase == true,
       let terminator = tail.text.last, ".!?".contains(terminator) {
        var fixed = left
        fixed[fixed.count - 1] = Word(text: String(tail.text.dropLast()),
                                      start: tail.start, end: tail.end)
        return fixed + right
    }
    return left + right
}

/// Words this far apart are different utterances, not two readings of one.
private let matchTolerance: TimeInterval = 1.0
/// A run shorter than this is coincidence rather than alignment.
private let minimumRun = 2

/// Compare words the way a reader would, ignoring case and punctuation, so a
/// window that starts mid-sentence and capitalises its first word still aligns.
///
/// Unicode case folding rather than lowercasing, so that German "STRASSE" and
/// "straße" are recognised as the same word. Folding stops at case: making it
/// diacritic-insensitive as well would merge five of the five genuinely
/// distinct pairs it was tested against, including "résumé" against "resume",
/// and this comparison deletes a word when it matches. Turkish dotted and
/// dotless i and accented Greek capitals still fail to match, because both need
/// a locale this code does not have.
///
/// On Android the host folds when it answers (the JVM's ICU, registered by the
/// Kotlin SDK); a process without that host (a native tool, NDK code, another
/// language's bindings) folds with ``portableCaseFold(_:)``. Both paths keep
/// only letters, marks, numbers and the apostrophe.
func fold(_ s: String) -> String {
    String(caseFolded(s).unicodeScalars.filter {
        if $0 == "'" { return true }
        switch $0.properties.generalCategory {
        case .uppercaseLetter, .lowercaseLetter, .titlecaseLetter, .modifierLetter, .otherLetter,
             .nonspacingMark, .spacingMark, .enclosingMark,
             .decimalNumber, .letterNumber, .otherNumber: return true
        default: return false
        }
    })
}

/// Tests: fold as a process with no host does.
enum WordFolding {
    @TaskLocal static var withoutHost = false
}

private func caseFolded(_ s: String) -> String {
    if WordFolding.withoutHost { return portableCaseFold(s) }
#if os(Android)
    return hostCaseFold(s) ?? portableCaseFold(s)
#elseif os(WASI)
    // No ICU in the web core (exp/web-no-icu): the portable fold.
    return portableCaseFold(s)
#else
    return s.folding(options: [.caseInsensitive], locale: nil)
#endif
}

#if os(Android)
/// The host's full case folding, or nil when no host registered one.
private func hostCaseFold(_ s: String) -> String? {
    let bytes = Array(s.utf8)
    var length: Int32 = 0
    guard bytes.count <= Int(Int32.max), let pointer = bytes.withUnsafeBytes({ raw in
        host_case_fold(raw.baseAddress?.assumingMemoryBound(to: CChar.self), Int32(bytes.count), &length)
    }) else { return nil }
    defer { host_free(pointer) }
    return String(decoding: UnsafeRawBufferPointer(start: pointer, count: Int(length)), as: UTF8.self)
}
#endif

/// Full Unicode case folding (CaseFolding.txt's C and F mappings) from the standard library alone: each scalar's
/// lowercase of its uppercase, except the three places that rule misses. Dotless i has no folding; capital sharp s
/// folds to "ss"; Cherokee folds to its capitals. It gives CaseFolding 16.0's mapping for every scalar that version
/// assigns, which is what the Android host's ICU folding gives.
func portableCaseFold(_ s: String) -> String {
    var out = String.UnicodeScalarView()
    for u in s.unicodeScalars {
        switch u.value {
        case 0x41...0x5A: out.append(Unicode.Scalar(u.value + 0x20)!)
        case 0...0x7F: out.append(u)
        case 0x0131: out.append(u)
        case 0x1E9E: out.append(contentsOf: "ss".unicodeScalars)
        case 0x13A0...0x13FF, 0xAB70...0xABBF: out.append(contentsOf: String(u).uppercased().unicodeScalars)
        default: out.append(contentsOf: String(u).uppercased().lowercased().unicodeScalars)
        }
    }
    return String(out)
}

/// Force word times to be non-decreasing without reordering the words.
///
/// The splice chooses which window each word comes from, and the two windows
/// time the same speech a frame or two apart, so a word can legitimately follow
/// another in the text while carrying a slightly earlier timestamp. Sorting by
/// time to fix that would be wrong: it reorders subwords of the same word and
/// scrambles the seam. The text order is what the splice established and is
/// authoritative, so a backward step is raised to the running maximum instead.
func clampMonotonic(_ words: [Word]) -> [Word] {
    var out: [Word] = []
    out.reserveCapacity(words.count)
    var highest = -Double.greatestFiniteMagnitude
    for word in words {
        let start = Swift.max(word.start, highest)
        highest = start
        out.append(start == word.start ? word : Word(text: word.text, start: start, end: word.end))
    }
    // Then pull each end back to where the next word begins. Two windows time
    // the same speech a frame or two apart, so a word spliced from the earlier
    // one can be credited with sound that the later one has already given to
    // the next word. An end that overruns the next start is unusable for
    // cutting, which is most of what an end time is for.
    for i in out.indices.dropLast() {
        let limit = out[i + 1].start
        if out[i].end > limit {
            out[i] = Word(text: out[i].text, start: out[i].start,
                          end: Swift.max(out[i].start, limit))
        }
    }
    return out
}

/// Trim word ends back to where the sound actually stops.
///
/// The recogniser predicts, for each token, how many frames to skip before
/// looking for the next one. That is the only evidence it offers about where a
/// word ends, but it overshoots: the skip runs to wherever the next token is
/// picked up, so a word followed by a pause is credited with the pause. Against
/// a forced aligner the ends came out 86 ms late on average and words measured
/// 341 ms against the aligner's 223 ms.
///
/// The audio settles this without a fitted constant. Within the span the model
/// claims, the end is taken to be the last point still sounding at a tenth of
/// the loudest part of that word, which is a threshold relative to the speaker
/// and so survives a change of level, language or recording.
///
/// `energies`, when given, are FrameEnergies of the same samples: a word that starts on one of their grids reads its
/// frames there instead of summing them again, the same floats either way.
func refineEnds(_ words: [Word], samples: ArraySlice<Float>, windowStart: TimeInterval,
                sampleRate: Double, frame: TimeInterval = 0.01, energies grids: FrameEnergies? = nil) -> [Word] {
    guard !words.isEmpty, !samples.isEmpty else { return words }
    let step = Swift.max(1, Int(frame * sampleRate))
    let base = samples.startIndex
    // Each frame's energy once a word, read in place (the same sums in the same order as one frame at a time).
    return samples.withUnsafeBufferPointer { buffer -> [Word] in
        let x = buffer.baseAddress!, n = buffer.count
        func energy(at index: Int) -> Float {
            let low = Swift.max(0, index), high = Swift.min(n, low + step)
            guard low < high else { return 0 }
            var sum: Float = 0
            for i in low..<high { sum += x[i] * x[i] }
            return sum / Float(high - low)
        }
        var energies: [Float] = []
        return words.map { word in
            let from = Int((word.start - windowStart) * sampleRate)
            let to = Int((word.end - windowStart) * sampleRate)
            guard to > from, from >= 0, to - base <= samples.count else { return word }
            energies.removeAll(keepingCapacity: true)
            var peak: Float = 0
            var index = from
            // On a grid: frame from + k * step is the grid's frame (from - phase) / step + k; past the samples it is 0, as
            // below.
            if let grids, grids.step == step, let g = grids.grids.first(where: { from % step == $0.phase }) {
                var j = (from - g.phase) / step
                while index < to {
                    let e = j < g.energies.count ? g.energies[j] : 0
                    energies.append(e); peak = Swift.max(peak, e); index += step; j += 1
                }
            }
            // Four whole frames at a time, one lane each: every frame still sums its own samples in order (the same
            // floats as one frame at a time), but four sums advance together instead of waiting on one another.
            while index + 4 * step <= to, index >= 0, index + 4 * step <= n {
                var sum = SIMD4<Float>(repeating: 0)
                for i in 0..<step {
                    let v = SIMD4<Float>(x[index + i], x[index + step + i], x[index + 2 * step + i], x[index + 3 * step + i])
                    sum += v * v
                }
                let e = sum / Float(step)
                for k in 0..<4 { energies.append(e[k]); peak = Swift.max(peak, e[k]) }
                index += 4 * step
            }
            while index < to { let e = energy(at: index); energies.append(e); peak = Swift.max(peak, e); index += step }
            guard peak > 0 else { return word }
            // Swept against the aligner over 6295 words: 0.02 through 0.10 all land
            // within 2 ms of the same error, so this is a shallow choice rather than
            // a fitted one. The lower end wins narrowly and errs late, which is the
            // safe direction: an end that runs a little long falls in the gap
            // after the word, where a short one clips the word itself.
            let floorEnergy = peak * 0.05
            var last = from
            for (k, e) in energies.enumerated() where e >= floorEnergy { last = from + k * step }
            // Keep the frame that was still sounding, not the one after it.
            let refined = windowStart + Double(last + step) / sampleRate
            return Word(text: word.text, start: word.start,
                        end: Swift.max(word.start, Swift.min(word.end, refined)))
        }
    }
}

/// A window's frame energies as refineEnds sums them, worked out ahead: on the grid of whole frames from the window's
/// start, and on the grid one sample earlier, where a word lands when its start in seconds rounds down a sample.
struct FrameEnergies: Sendable {
    let step: Int
    let grids: [(phase: Int, energies: [Float])]

    init(_ samples: ArraySlice<Float>, sampleRate: Double, frame: TimeInterval = 0.01) {
        let step = Swift.max(1, Int(frame * sampleRate))
        self.step = step
        grids = Set([0, step - 1]).sorted().map { ($0, frameEnergies(samples, step: step, phase: $0)) }
    }
}

/// Each frame's mean square from sample `phase` of `samples` on, as refineEnds sums them: frame j over samples
/// [phase + j * step, min(count, phase + j * step + step)), in order, four frames at a time in four lanes.
func frameEnergies(_ samples: ArraySlice<Float>, step: Int, phase: Int) -> [Float] {
    samples.withUnsafeBufferPointer { buffer -> [Float] in
        guard let x = buffer.baseAddress, phase < buffer.count else { return [] }
        let n = buffer.count, frames = (n - phase + step - 1) / step
        var out = [Float](); out.reserveCapacity(frames)
        var index = phase
        while index + 4 * step <= n {
            var sum = SIMD4<Float>(repeating: 0)
            for i in 0..<step {
                let v = SIMD4<Float>(x[index + i], x[index + step + i], x[index + 2 * step + i], x[index + 3 * step + i])
                sum += v * v
            }
            let e = sum / Float(step)
            for k in 0..<4 { out.append(e[k]) }
            index += 4 * step
        }
        while index < n {
            let high = Swift.min(n, index + step)
            var sum: Float = 0
            for i in index..<high { sum += x[i] * x[i] }
            out.append(sum / Float(high - index))
            index += step
        }
        return out
    }
}

func detokenize(_ pieces: [String]) -> String {
    let scalars = pieces.joined().unicodeScalars.map { $0 == "\u{2581}" ? Unicode.Scalar(" ") : $0 }
    var view = scalars[...]
    // Foundation's whitespaces excludes newlines.
    func isSpace(_ scalar: Unicode.Scalar) -> Bool {
        scalar == "\t" || scalar.properties.generalCategory == .spaceSeparator
    }
    while let first = view.first, isSpace(first) { view.removeFirst() }
    while let last = view.last, isSpace(last) { view.removeLast() }
    return String(String.UnicodeScalarView(view))
}
