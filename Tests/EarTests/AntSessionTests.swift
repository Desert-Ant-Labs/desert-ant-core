#if canImport(AntKernels) && (arch(arm64) || arch(x86_64)) && (os(Linux) || os(Android) || os(Windows))
import DesertAnt
import Foundation
import Testing
import AntKernels
@testable import Inference
@testable import ModelStore
@_spi(EarBindings) @testable import Ear

/// Ear through its public API on a device the Ant Kernels serve: `Ear(directory:)` opens the folder's Ant Kernels file
/// through `AntSession`, `identify` runs it, and the run is recorded as the Ant Kernels'. The file is ml-core's
/// `tiny_vit_audio_antk.py` (8 x 12 log-mel, 8 logits) with a frontend shrunk to match, so the test needs no download.
/// Loading a folder without the file, or with only the LiteRT file, is `EarError.unsupported`: no other runtime stands in.
@Suite(.serialized) struct AntSessionTests {
    static let languages = ["de", "en", "es", "fr", "it", "nl", "pl", "pt"]

    @Test func identifyRunsTheAntKernelsFile() async throws {
        #expect(EarModel.antKernelsTargets.includesCurrent)
        let dir = try Self.directory(ant: true)
        let files = try StoredModel.platformLocal(rootPath: dir)
        let ear = try Ear(assets: try await ModelAssets.ear(files: files))
        let recorder = RunRecorder()
        let detection = try await InferenceContext.$runRecorder.withValue(recorder) {
            try await ear.identify(samples: Self.samples, sampleRate: 16000, windows: 1)
        }
        #expect(detection.windows == 1)
        #expect(!detection.candidates.isEmpty)
        #expect(detection.candidates.allSatisfy { Self.languages.contains($0.language) })
        #expect(recorder.recorded == [.antKernels(graph: "ear.antk", backend: "CPU, \(CPUProfile.current.kind.rawValue)")])
        #expect(try await ear.supportedLanguages().sorted() == Self.languages)
    }

    @Test func aFileWithOtherBytesIsRefused() async throws {
        let dir = try Self.directory(ant: true)
        await #expect {
            _ = try await Ear(directory: dir).identify(samples: Self.samples, sampleRate: 16000, windows: 1)
        } throws: { error in
            String(describing: error).contains("not the pinned \(EarModel.sha256[EarModel.antKernels]!)")
        }
    }

    @Test func aFolderWithoutTheAntFileIsUnsupported() async throws {
        for litert in [false, true] {
            let dir = try Self.directory(ant: false, litert: litert)
            // Loaded as found: Ear(directory:) would fetch the missing file from the pinned revision.
            let files = try StoredModel.platformLocal(rootPath: dir)
            await #expect("LiteRT file present: \(litert)") {
                _ = try await ModelAssets.ear(files: files)
            } throws: { error in
                guard case EarError.unsupported(let why) = error else { return false }
                return why.contains(EarModel.antKernels)
            }
        }
    }

    /// 48 samples, one window of 12 frames of 4.
    static let samples: [Float] = (0..<48).map { Float(sin(Double($0) * 0.37)) * 0.3 }

    /// The sidecars for the fixture's 8 x 12 input: n_fft 16 (9 bins), hop 4, a triangular 8-mel filterbank.
    static func directory(ant: Bool, litert: Bool = false) throws -> String {
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent("ear-ant-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: dir.appendingPathComponent("ant"), withIntermediateDirectories: true)
        let meta = """
        {"audio": {"sample_rate": 16000},
         "frontend": {"n_fft": 16, "hop_length": 4, "n_mels": 8, "frames": 12, "clamp_min": 1e-10,
                      "floor_below_peak_db": 8, "affine": {"add": 4.0, "divide": 4.0}},
         "artifacts": {"coreml": {"input": "mel", "output": "logits"}, "litert": {"input": "mel", "output": "output_0"}}}
        """
        try meta.write(to: dir.appendingPathComponent(EarModel.meta), atomically: true, encoding: .utf8)
        try JSONEncoder().encode(languages).write(to: dir.appendingPathComponent(EarModel.languages))
        var table: [UInt8] = []
        for v in [UInt32(8), UInt32(9)] { withUnsafeBytes(of: v.littleEndian) { table += $0 } }
        for m in 0..<8 {
            for b in 0..<9 {
                let w = Float(max(0, 1 - abs(Double(b) - Double(m + 1)) / 1.5))
                withUnsafeBytes(of: w.bitPattern.littleEndian) { table += $0 }
            }
        }
        try Data(table).write(to: dir.appendingPathComponent(EarModel.melFilters))
        if ant {
            let fixture = try #require(Bundle.module.url(forResource: "tiny_ear", withExtension: "antk"))
            try FileManager.default.copyItem(at: fixture, to: dir.appendingPathComponent(EarModel.antKernels))
        }
        if litert { try Data([0x18, 0, 0, 0]).write(to: dir.appendingPathComponent("ear.tflite")) }
        return dir.path
    }
}
#endif
