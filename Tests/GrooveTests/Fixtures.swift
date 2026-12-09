#if !os(WASI)
import DesertAnt
import Foundation

@testable import Groove

/// The reference outputs and the sidecars the model ships, as test resources.
enum GrooveFixtures {
    static func data(_ name: String, _ ext: String) throws -> Data {
        guard let url = Bundle.module.url(forResource: name, withExtension: ext) else {
            throw GrooveError.modelNotFound
        }
        return try Data(contentsOf: url)
    }

    static func floats(base64: String) -> [Float] {
        let bytes = [UInt8](Data(base64Encoded: base64)!)
        // One sub-expression per byte: as a single expression, Xcode 26's type
        // checker gives up on it.
        return (0..<(bytes.count / 4)).map { i -> Float in
            let b0 = UInt32(bytes[4 * i])
            let b1 = UInt32(bytes[4 * i + 1]) << 8
            let b2 = UInt32(bytes[4 * i + 2]) << 16
            let b3 = UInt32(bytes[4 * i + 3]) << 24
            return Float(bitPattern: b0 | b1 | b2 | b3)
        }
    }

    static func frontend() throws -> Frontend {
        try Frontend(geometry: .init(sampleRate: 22050, nFFT: 1024, hop: 441, mels: 128, logMultiplier: 1000),
                     filterTable: [UInt8](try data("mel_filters", "f32")))
    }

    struct Meta: Decodable { let analysis: AnalysisSettings; let outputs: Outputs
        struct Outputs: Decodable { let events: [String] }
    }

    static func analysis() throws -> Analysis {
        let meta = try JSONDecoder().decode(Meta.self, from: try data("groove_meta", "json"))
        return Analysis(settings: meta.analysis, fps: 50, heads: meta.outputs.events)
    }

    /// A directory holding this platform's model files, for the end-to-end test.
    static var modelDirectory: String? {
        guard let path = ProcessInfo.processInfo.environment["GROOVE_MODEL_DIR"] else { return nil }
        let expanded = NSString(string: path).expandingTildeInPath
        return FileManager.default.fileExists(atPath: expanded + "/" + GrooveModel.artifact(for: .current))
            ? expanded : nil
    }

    /// The audio file `groove_pipeline_golden.json` was made from.
    static var pipelineAudio: String? {
        guard let path = ProcessInfo.processInfo.environment["GROOVE_AUDIO"] else { return nil }
        return FileManager.default.fileExists(atPath: path) ? path : nil
    }
}
#endif
