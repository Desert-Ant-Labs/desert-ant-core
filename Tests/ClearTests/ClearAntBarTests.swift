#if canImport(AntKernels) && (os(Linux) || os(Android) || os(Windows))
import AntKernels
@_spi(ClearBindings) @testable import Clear
import DesertAnt
import Foundation
import Testing

/// Clear's bar on the Ant Kernels, opt-in: DAL_CLEAR_BAR_ANTK names an enhance file, DAL_CLEAR_BAR_CLIPS a directory of
/// mono 48kHz float32 clips (NN.f32), DAL_CLEAR_BAR_OUT where each clip's model inputs and outputs go. Every model run
/// of Clear's own pipeline goes through the Ant network and is written as NN/<key>.in.f32 (spec, feat_erb, feat_spec)
/// and NN/<key>.ant.f32 (spec_enhanced), keyed by the inputs' FNV-1a; NN.result.txt holds the output's loudness and true
/// peak. With DAL_CLEAR_BAR_REPLAY, a run returns <replay>/NN/<key>.ref.f32 instead (the shipped LiteRT's output for
/// the same inputs), so the same pipeline gives the reference's loudness and true peak.
@Suite struct ClearAntBarTests {
    static let env = ProcessInfo.processInfo.environment

    final class Recorder: InferenceSession, @unchecked Sendable {
        let net: EnhanceNet, out: URL, replay: URL?
        var clip = ""
        init(net: EnhanceNet, out: URL, replay: URL?) { self.net = net; self.out = out; self.replay = replay }
        var runsConcurrently: Bool { false }
        func inputWidth(_ name: String) -> Int? { nil }

        func run(inputs: [String: Tensor], outputs: [String], deviceId: String?) async throws -> [Tensor] {
            guard let spec = inputs["spec"], let erb = inputs["feat_erb"], let dfs = inputs["feat_spec"],
                  let s = spec.float32Values, let e = erb.float32Values, let d = dfs.float32Values else {
                throw InferenceError.invalidTensor("spec, feat_erb and feat_spec, float32")
            }
            guard spec.shape.count == 4, spec.shape[1] == 2 else { throw InferenceError.invalidTensor("planar spec, got \(spec.shape)") }
            let n = spec.shape[0]
            var h: UInt64 = 0xcbf2_9ce4_8422_2325
            for v in s + e + d { h = (h ^ UInt64(v.bitPattern)) &* 0x100_0000_01b3 }
            let key = String(h, radix: 16)
            let dir = out.appendingPathComponent(clip)
            try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
            try Data(floats: s + e + d).write(to: dir.appendingPathComponent("\(key).in.f32"))
            var y = [Float](repeating: 0, count: s.count)
            net.run(n: n, spec: s, featErb: e, featSpec: d, into: &y)
            try Data(floats: y).write(to: dir.appendingPathComponent("\(key).ant.f32"))
            if let replay {
                let ref = try Data(contentsOf: replay.appendingPathComponent(clip).appendingPathComponent("\(key).ref.f32"))
                y = ref.withUnsafeBytes { Array($0.bindMemory(to: Float.self)) }
                guard y.count == s.count else { throw InferenceError.invalidTensor("\(clip)/\(key).ref.f32 has \(y.count) floats") }
            }
            return [Tensor(float32: y, shape: spec.shape)]
        }
    }

    @Test(.enabled(if: env["DAL_CLEAR_BAR_ANTK"] != nil))
    func recordsClearsPipelineOnTheAntNetwork() async throws {
        let clips = URL(fileURLWithPath: Self.env["DAL_CLEAR_BAR_CLIPS"]!), out = URL(fileURLWithPath: Self.env["DAL_CLEAR_BAR_OUT"]!)
        let session = Recorder(net: try EnhanceNet(path: Self.env["DAL_CLEAR_BAR_ANTK"]!, threads: 4), out: out,
                               replay: Self.env["DAL_CLEAR_BAR_REPLAY"].map { URL(fileURLWithPath: $0) })
        let clear = Clear(assets: ModelAssets(sessions: [session], runtime: .antKernels, chunkBatch: 4))
        let names = try FileManager.default.contentsOfDirectory(atPath: clips.path).filter { $0.hasSuffix(".f32") }.sorted()
        try #require(!names.isEmpty)
        var lines: [String] = []
        for name in names {
            let clip = String(name.dropLast(4))
            session.clip = clip
            let data = try Data(contentsOf: clips.appendingPathComponent(name))
            let samples = data.withUnsafeBytes { Array($0.bindMemory(to: Float.self)) }
            let r = try await clear.enhance(samples: samples, sampleRate: 48_000)
            try Data(floats: r.samples).write(to: out.appendingPathComponent("\(clip).out.f32"))
            lines.append("\(clip) \(r.measuredLUFS ?? .nan) \(r.measuredTruePeakDBFS ?? .nan)")
        }
        try (lines.joined(separator: "\n") + "\n").write(to: out.appendingPathComponent("results.txt"), atomically: true, encoding: .utf8)
    }
}

private extension Data {
    init(floats: [Float]) { self = floats.withUnsafeBufferPointer { Data(buffer: $0) } }
}
#endif
