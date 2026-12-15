import AudioIO
import DesertAnt
import Foundation
import Testing
import TestSupport
#if canImport(CoreML)
import AntCompile
#endif

@testable import Voz

// The model is a download, so these cover what can be checked without it: the
// catalog declaration, the geometry contract, and the token-to-word grouping
// that produces timestamps. Anything needing the weights lives in the
// parakeet-ane repo's evaluation harness, which scores WER against a manifest.

/// manifest.json lists the runtimes Voz's catalog downloads and runs (the rest of the catalog is ModelCatalogTests').
@Test func manifestListsTheRuntimesVozRuns() throws {
    guard let listed = try ManifestRuntimes.listed(VozModel.id) else { return }
    let derived = ManifestRuntimes.derived(VozModel.self)
    #expect(listed == derived, "manifest.json lists \(listed.sorted()), the catalog runs \(derived.sorted())")
}

@Test func catalogDeclaresItsPlatforms() {
    #expect(VozModel.id == "voz")
    #expect(VozModel.repo == "desert-ant-labs/voz")
    #expect(VozModel.supports(.apple))
    // The browser runs the same pipeline compiled to wasm, over ONNX Runtime
    // Web, from a separate export: a Neural Engine wants 1x1 convolutions and a
    // GPU wants matmuls.
    #expect(VozModel.supports(.web))
    // Android, Linux and Windows run the whole pipeline on the Ant Kernels (mel, encoder, decode step) from the
    // runtime files: the Ant Kernels' file and the shared geometry and sidecars. Nothing of LiteRT or ONNX Runtime.
    for platform in [ModelPlatform.android, .linux, .windows] {
        #expect(VozModel.supports(platform))
        #expect(VozModel.files[platform] == nil)
        #expect(VozModel.artifact(for: platform) == VozModel.encoderCPU)
    }
    #expect(VozModel.runtimeFiles == [.antKernels: ["ant/encoder.antk", "meta.json", "vocab.json", "embedding.f16"]])
}

#if canImport(CoreML)
@Test func recipesCoverTheAppleFiles() throws {
    let recipes = try #require(AntRecipes.all[VozModel.id])
    let files = try #require(VozModel.files[.apple])
    #expect(Set(recipes.values.compactMap(\.antk)) == [VozModel.encoderCPU])
    let prepared = Array(recipes.keys) + files.filter { !$0.hasSuffix(".antk") }
    #expect(Set(prepared) == Set(ModelLayout.coreML.required()))
    #expect(!VozModel.distribution.hasFallback)
}
#endif

/// No Ant Kernels target downloads a file of LiteRT's or ONNX Runtime's: Voz runs the Ant Kernels alone off Apple.
@Test func theAntKernelsTargetsDownloadNoOtherRuntimesFiles() {
    let targets: [AntKernelsTargets] = [.linuxArm64, .linuxX86_64, .androidArm64, .androidX86_64, .windowsX86_64, .windowsArm64]
    for t in targets {
        #expect(VozModel.distribution.preferredRuntime(on: t) == .antKernels, "\(t)")
    }
    let files = VozModel.runtimeFiles.values.joined()
    for f in files {
        #expect(!f.hasSuffix(".tflite") && !f.hasSuffix(".onnx") && !f.hasSuffix(".weights") && !f.contains("litert")
                && !f.hasPrefix("onnx"), "\(f)")
    }
    #if (os(Linux) || os(Android) || os(Windows)) && (arch(arm64) || arch(x86_64))
    #expect(VozModel.distribution.currentFiles == VozModel.runtimeFiles[.antKernels])
    #endif
}

/// The browser runs the Ant Kernels' file and its sidecars, the set ant-web pins, and no ONNX Runtime export.
@Test func theBrowserRunsTheAntKernelsFile() {
    let files = VozModel.files[.web] ?? []
    #expect(files == ["ant/encoder.antk", "meta.web.json", "vocab.json", "embedding.f16"])
    #expect(!files.contains { $0.hasSuffix(".onnx") || $0.hasPrefix("web/") })
    #expect(VozModel.artifact(for: .web) == VozModel.encoderCPU)
}

/// Linux, Android and Windows download the Ant Kernels' set only, with no runtime to stand in for it.
@Test func theAntKernelsSetHasNoFallback() {
    #if (os(Linux) || os(Android) || os(Windows)) && (arch(arm64) || arch(x86_64))
    #expect(VozModel.distribution.currentFiles == VozModel.runtimeFiles[.antKernels])
    #expect(!VozModel.distribution.hasFallback)
    #endif
}

@Test func appleDownloadsTheSameWeightsAndSidecarsAsTheNativeKernels() {
    #expect(VozModel.files[.apple] == ["ant/encoder.antk", "meta.json", "vocab.json", "embedding.f16"])
    #expect(VozModel.files[.apple] == VozModel.runtimeFiles[.antKernels])
}

#if canImport(CoreML) || (canImport(AntKernels) && (os(Linux) || os(Android) || os(Windows)) && (arch(arm64) || arch(x86_64)))
/// A model folder that isn't there, or isn't Voz's, throws a VozError saying what is missing, not the file system's
/// error, and the load creates nothing. The file it names marks the loader the bare initializer binds: Core ML's
/// geometry on Apple, the Ant Kernels' file on Linux, Android and Windows.
@Test func aMissingOrWrongModelFolderThrowsAVozError() throws {
    #if canImport(CoreML)
    let meta = "meta.json"
    #else
    let meta = VozModel.encoderCPU
    #endif
    let fm = FileManager.default
    let wrong = fm.temporaryDirectory.appendingPathComponent("voz-wrong-\(UInt32.random(in: 0...UInt32.max))")
    try fm.createDirectory(at: wrong, withIntermediateDirectories: true)
    defer { try? fm.removeItem(at: wrong) }
    let missing = wrong.appendingPathComponent("no-such-folder")
    for (folder, says) in [(missing, "no folder at \(missing.path)"), (wrong, "\(wrong.path) has no \(meta),")] {
        do {
            _ = try Voz(modelDirectory: folder)
            Issue.record("loaded \(folder.path)")
        } catch VozError.invalidModel(let message) {
            #expect(message.hasPrefix(says))
        } catch {
            Issue.record("threw \(type(of: error)): \(error)")
        }
    }
    #expect(!fm.fileExists(atPath: missing.path))
}
#endif

/// A model version the Hub doesn't have yet, as before a release's model sync, throws a VozError naming the version;
/// any other download failure passes through as it was.
@Test func aModelVersionNotOnTheHubYetThrowsAVozError() async throws {
    await #expect {
        try await VozModel.downloading { throw ModelStoreError.notInRepo("tree: 404") }
    } throws: { error in
        guard case .modelUnavailable(let message) = error as? VozError else { return false }
        return message == "Voz \(VozModel.revision) isn't available to download yet"
    }
    await #expect {
        try await VozModel.downloading { throw ModelStoreError.io("offline") }
    } throws: { error in
        guard case .io("offline") = error as? ModelStoreError else { return false }
        return true
    }
}

#if canImport(CoreML)

private let geometry = """
{"sample_rate":16000,"hop_length":160,"n_samples":240000,"n_rows":1503,"n_mels":128,
 "n_fft":512,"preemph":0.97,"n_padded_samples":240480,"valid_frames":1500,
 "enc_frames":188,"joint_hidden":640,"pred_hidden":640,"pred_layers":2,
 "vocab_size":8192,"blank_idx":8192,"durations":[0,1,2,3,4],"decode_width":8}
"""

@Test func configurationDecodesAndValidates() throws {
    let c = try JSONDecoder().decode(Configuration.self, from: Data(geometry.utf8))
    try c.validate()
    // One encoder frame is 80 ms: the resolution of every word time.
    #expect(abs(c.secondsPerFrame - 0.08) < 1e-9)
}

@Test func configurationRejectsImpossibleGeometry() throws {
    let broken = geometry.replacingOccurrences(of: "\"enc_frames\":188", with: "\"enc_frames\":0")
    let c = try JSONDecoder().decode(Configuration.self, from: Data(broken.utf8))
    #expect(throws: VozError.self) { try c.validate() }
}

@Test func exactMultipleDecodesAFinalFrameItDoesNotAttend() throws {
    let c = try JSONDecoder().decode(Configuration.self, from: Data(geometry.utf8))
    // An exact multiple of 1,280 samples gets one more mel frame from the
    // centered STFT, so the decoder gains an encoder frame that attention still
    // masks. 239,360 is the last multiple below a full window, where the
    // decoded count already reaches `enc_frames`.
    let cases = [(88_319, 69, 69), (88_320, 70, 69), (88_321, 70, 70),
                 (239_360, 188, 187), (240_000, 188, 188)]
    for (samples, decoded, attended) in cases {
        #expect(Pipeline.validEncoderFrames(sampleCount: samples, configuration: c) == decoded)
        #expect(Pipeline.attendedEncoderFrames(sampleCount: samples, configuration: c) == attended)
    }
}

/// Under one hop of audio a window would have one mel frame, whose per-feature deviation the mel graph computes as
/// 0/0. It is staged as two frames of silence instead, which normalize to zeros; from one hop on, as the audio.
@Test func underOneHopIsStagedAsTwoFramesOfSilence() throws {
    let c = try JSONDecoder().decode(Configuration.self, from: Data(geometry.utf8))
    let cases = [(0, 2, true), (1, 2, true), (80, 2, true), (159, 2, true), (160, 2, false), (161, 2, false),
                 (319, 2, false), (320, 3, false), (240_000, 1500, false)]
    for (samples, frames, silent) in cases {
        let staged = Pipeline.stagedMelFrames(sampleCount: samples, configuration: c)
        #expect(staged.frames == frames && staged.silent == silent, "\(samples) samples: \(staged)")
        #expect(staged.frames >= 2)
    }
    // The encoder still sees the one frame the audio has.
    #expect(Pipeline.validEncoderFrames(sampleCount: 1, configuration: c) == 1)
    #expect(Pipeline.attendedEncoderFrames(sampleCount: 1, configuration: c) == 1)
}

@Test func wordsGroupOnSentencepieceBoundaries() {
    let vocab = ["\u{2581}hello", "\u{2581}wor", "ld", "<en-US>"]
    let words = timedWords(tokens: [0, 1, 2], frames: [1, 5, 7], ends: [4, 7, 9],
                           vocabulary: vocab, secondsPerFrame: 0.08, timeOffset: 0)
    #expect(words.map(\.text) == ["hello", "world"])
    // A word takes the time of the frame that emitted its first piece, and runs
    // to where its last piece ends - "world" is two pieces, so it ends where
    // "ld" does and not where "wor" does.
    #expect(abs(words[0].start - 0.08) < 1e-9)
    #expect(abs(words[0].end - 0.32) < 1e-9)
    #expect(abs(words[1].start - 0.40) < 1e-9)
    #expect(abs(words[1].end - 0.72) < 1e-9)
}

@Test func wordsSkipControlPiecesAndApplyOffset() {
    let vocab = ["\u{2581}hello", "\u{2581}wor", "ld", "<en-US>"]
    let words = timedWords(tokens: [3, 0], frames: [0, 2], ends: [0, 5],
                           vocabulary: vocab, secondsPerFrame: 0.08, timeOffset: 15.04)
    #expect(words.map(\.text) == ["hello"])
    // The offset carries the window's position in the file, on both ends.
    #expect(abs(words[0].start - (15.04 + 0.16)) < 1e-9)
    #expect(abs(words[0].end - (15.04 + 0.40)) < 1e-9)
}

@Test func wordEndsAreTrimmedToWhereTheSoundStops() {
    // A word sounding for 200 ms, then silence, inside a span the recogniser
    // claims runs for a full second. The claim is what its duration head
    // predicts; it runs to wherever the next token was picked up, so it
    // includes the pause.
    let rate = 16000.0
    var samples = [Float](repeating: 0, count: Int(rate))
    for i in 0..<Int(0.2 * rate) { samples[i] = i % 2 == 0 ? 0.5 : -0.5 }
    let claimed = [Word(text: "hello", start: 0, end: 1.0)]
    let refined = refineEnds(claimed, samples: samples[...], windowStart: 0, sampleRate: rate)
    #expect(abs(refined[0].end - 0.21) < 0.02,
            "the end should land where the sound stops, not where the model stopped looking")
    #expect(refined[0].start == 0)

    // Nothing to trim: a word sounding for its whole claimed span keeps it.
    for i in 0..<Int(rate) { samples[i] = i % 2 == 0 ? 0.5 : -0.5 }
    let full = refineEnds([Word(text: "hello", start: 0, end: 0.5)],
                          samples: samples[...], windowStart: 0, sampleRate: rate)
    #expect(abs(full[0].end - 0.5) < 0.02)

    // Silence carries no evidence, so the claim stands rather than collapsing
    // the word to zero length.
    let quiet = refineEnds([Word(text: "hello", start: 0, end: 0.5)],
                           samples: [Float](repeating: 0, count: Int(rate))[...],
                           windowStart: 0, sampleRate: rate)
    #expect(quiet[0].end == 0.5)
}

#if canImport(AVFoundation)
@Test func fileStreamMixesStereoToMono() async throws {
    // Unless told to downmix, AVAudioConverter makes stereo mono by keeping the
    // left channel. L = 0.5 and R = 0.1 must read back as 0.3.
    let interleaved = (0..<32000).map { $0 % 2 == 0 ? Float(0.5) : Float(0.1) }
    let url = FileManager.default.temporaryDirectory.appendingPathComponent("voz-stereo-\(UUID().uuidString).wav")
    FileManager.default.createFile(atPath: url.path,
                                   contents: Data(AudioIO.encodeWAV(interleaved, sampleRate: 16000, channels: 2)))
    defer { try? FileManager.default.removeItem(at: url) }
    let stream = try FileAudioStream(url: url, sampleRate: 16000)
    var mono: [Float] = []
    while try await stream.read(4096, into: &mono) > 0 {}
    #expect(mono.count > 1000)
    #expect(mono.dropFirst(100).dropLast(100).allSatisfy { abs($0 - 0.3) < 1e-2 })
}
#endif

@Test func detokenizationRestoresSpacing() {
    #expect(detokenize(["\u{2581}a", "\u{2581}b", "c"]) == "a bc")
}

#endif

#if canImport(CoreML)
@Test("seam repair works in every language the model transcribes")
func seamRepairAcrossLanguages() {
    // Every language here is written in a bicameral script, which is what the
    // seam repairs depend on: a window resuming mid-sentence capitalises its
    // first word, and that is the signal. The model's other languages are all
    // bicameral too, so there is no supported language where these go blind.
    let duplicatesAtASeam = [
        ("en", "Episode", "episode"), ("de", "Folge", "folge"),
        ("fr", "Épisode", "épisode"), ("es", "Episodio", "episodio"),
        ("pl", "Odcinek", "odcinek"), ("cs", "Epizoda", "epizoda"),
        ("sv", "Avsnitt", "avsnitt"), ("hu", "Epizód", "epizód"),
        ("ru", "Эпизод", "эпизод"), ("uk", "Епізод", "епізод"),
        ("bg", "Епизод", "епизод"), ("el", "Επεισόδιο", "επεισόδιο"),
        ("de-ß", "STRASSE", "straße"),
    ]
    for (language, upper, lower) in duplicatesAtASeam {
        #expect(fold(upper) == fold(lower),
                "\(language): a window's capitalised restart must match the earlier copy")
    }

    // Folding must not go so far that it merges words that merely look alike.
    // This comparison deletes a word when it matches, so a false match at a
    // seam loses real speech.
    let distinctWords = [("fr", "résumé", "resume"), ("fr", "père", "pere"),
                         ("de", "schön", "schon"), ("el", "ή", "η"),
                         ("fr", "côte", "cote")]
    for (language, one, other) in distinctWords {
        #expect(fold(one) != fold(other),
                "\(language): distinct words must not be folded together")
    }
}
#endif

/// A device call's audio: overlapping windows share one slice of the buffer; windows far apart are packed, never a span
/// over the gap; either way each offset gives back the window's own samples.
@Test func deviceSpanSharesOverlapsAndPacksGaps() {
    let buffer = (0..<2_000_000).map { Float($0) }
    let cover = { (r: Range<Int>) in buffer[r] }
    let near: [ArraySlice<Float>] = [buffer[0..<240_000], buffer[200_000..<440_000], buffer[400_000..<500_000]]
    let (a, sa) = Pipeline.deviceSpan(near[...], cover: cover)
    #expect(a.count == 500_000 && sa == [0, 200_000, 400_000])
    let far: [ArraySlice<Float>] = [buffer[100_000..<340_000], buffer[1_500_000..<1_700_000], buffer[900_000..<901_000]]
    let (b, sb) = Pipeline.deviceSpan(far[...], cover: cover)
    #expect(b.count == 441_000 && sb == [0, 240_000, 440_000])
    for (windows, (span, starts)) in [(near, (a, sa)), (far, (b, sb))] {
        for (w, s) in zip(windows, starts) {
            #expect(Array(span[(span.startIndex + s)..<(span.startIndex + s + w.count)]) == Array(w))
        }
    }
}

@Test func wordEndsFromPrecomputedEnergiesAreTheSameFloats() {
    // A window that isn't a whole number of frames, offset into its buffer as the pipeline's are, with words on the
    // frame grid, off it, at the window's start and running past its end.
    var state: UInt64 = 0x77
    func unit() -> Double {
        state = state &* 6_364_136_223_846_793_005 &+ 1_442_695_040_888_963_407
        // UInt64: wasm32's Int is 32 bits, where 1 << 53 is 0.
        return Double(state >> 11) / Double(UInt64(1) << 53)
    }
    let rate = 16000.0, buffer = (0..<(7_919 + 240_000)).map { _ in Float(unit() * 2 - 1) * Float(unit()) }
    let window = buffer[7_919..<(7_919 + 239_937)], start = 12.5
    var words: [Word] = []
    var at = 0.0
    while at < 15.2 {
        let length = 0.05 + unit() * 0.9
        words.append(Word(text: "w", start: start + at, end: start + at + length))
        at += unit() < 0.5 ? 0.08 * Double(Int(length / 0.08) + 1) : length + unit() * 0.013
    }
    words.append(Word(text: "w", start: start, end: start + 15.0))
    // Exactly on the grid: half seconds from an exact window start are whole frames.
    for k in 0..<31 { words.append(Word(text: "w", start: start + Double(k) * 0.5, end: start + Double(k) * 0.5 + 0.37)) }
    let energies = FrameEnergies(window, sampleRate: rate)
    #expect(energies.grids.map(\.phase) == [0, 159])
    #expect(energies.grids[0].energies.count == (window.count + 159) / 160)
    let plain = refineEnds(words, samples: window, windowStart: start, sampleRate: rate)
    let grid = refineEnds(words, samples: window, windowStart: start, sampleRate: rate, energies: energies)
    #expect(plain.map(\.end) == grid.map(\.end))
    #expect(plain.map(\.start) == grid.map(\.start))

    // Words timed as timedWords times them, from a window start that isn't a whole number of samples in seconds: their
    // starts land on the grid or a sample before it, and both grids are read.
    let offset = 77.1604375
    let timed = (0..<187).map { f in Word(text: "w", start: Double(f) * 0.08 + offset, end: Double(f + 3) * 0.08 + offset) }
    let phases = Set(timed.map { Int(($0.start - offset) * rate) % 160 })
    #expect(phases == [0, 159])
    #expect(refineEnds(timed, samples: window, windowStart: offset, sampleRate: rate).map(\.end)
        == refineEnds(timed, samples: window, windowStart: offset, sampleRate: rate, energies: energies).map(\.end))
}
