#if canImport(AntKernels) && canImport(CAntGPU) && (os(Linux) || os(Android) || os(Windows)) && (arch(arm64) || arch(x86_64))
import AntKernels
import Foundation
import Testing
@testable import Inference
@testable import Voz

/// The GPU self-test holds a device's decode to the CPU kernels' decode of the device's own projections: an encoder that
/// is right with a decode that is wrong, here one that gives only blanks, fails the self-test.
@Suite struct GPUSelfTestDecodeTests {
    static let width = 4, mels = 128

    /// Projections that follow the features, and a decode that gives fixed tokens: the CPU kernels' side.
    final class Reference: GPUSelfTestReference {
        let tokens: [Int]
        init(tokens: [Int]) { self.tokens = tokens }
        func project(feats: [Float], n: Int, mels: Int, keys: Int) throws -> [Float] {
            let k = ConformerGPU.frames(melFrames: n)
            return (0..<(k * GPUSelfTestDecodeTests.width)).map { i in
                let t = i / GPUSelfTestDecodeTests.width
                return feats[min(t * 8, n - 1) * mels + i % GPUSelfTestDecodeTests.width] + Float(keys)
            }
        }
        func decodeTokens(projections: [Float], width: Int, valid: Int) throws -> [Int] { tokens }
    }

    /// A transcribing GPU whose encoder and mel give the reference's projections bit for bit, and whose decode gives
    /// `decoded`, or the reference's decode of those projections when nil.
    final class Device: AntGPUEncoding, AntGPUTranscribing, @unchecked Sendable {
        let reference: GPUSelfTestReference, decoded: [Int]?, outWidth: Int
        init(reference: GPUSelfTestReference, width: Int = GPUSelfTestDecodeTests.width, decoded: [Int]?) {
            self.reference = reference; self.decoded = decoded; outWidth = width
        }
        let exact = true, maxWindows = 4, streamCount = 1
        let numerics = "test"
        func progress(stream: Int) -> (count: UInt64, stage: String) { (0, "") }
        func close() {}
        func encodeBatch(features: UnsafePointer<Float>, melFrames: Int, n: [Int], keys: [Int], out: UnsafeMutablePointer<Float>,
                         started: ((Int) -> Void)?) throws {
            started?(0)
            let mels = GPUSelfTestDecodeTests.mels, k = ConformerGPU.frames(melFrames: melFrames)
            for w in 0..<n.count {
                let feats = Array(UnsafeBufferPointer(start: features + w * melFrames * mels, count: n[w] * mels))
                let p = try reference.project(feats: feats, n: n[w], mels: mels, keys: keys[w])
                (out + w * k * outWidth).update(from: p, count: p.count)
            }
        }
        func encodeAudioBatch(audio: UnsafePointer<Float>, count: Int, starts: [Int], samples: [Int], out: UnsafeMutablePointer<Float>) throws {
            let (feats, n) = ReferenceMel.features(Array(UnsafeBufferPointer(start: audio + starts[0], count: samples[0])))
            let keys = min((samples[0] + 1279) / 1280, ConformerGPU.frames(melFrames: n))
            let p = try reference.project(feats: feats, n: n, mels: GPUSelfTestDecodeTests.mels, keys: keys)
            out.update(from: p, count: p.count)
        }
        func transcribeBatch(audio: UnsafePointer<Float>, count: Int, starts: [Int], samples: [Int], started: ((Int) -> Void)?) throws
            -> [AntGPUTokens] {
            var tokens = decoded
            if tokens == nil {
                let (_, n) = ReferenceMel.features(Array(UnsafeBufferPointer(start: audio + starts[0], count: samples[0])))
                var p = [Float](repeating: 0, count: ConformerGPU.frames(melFrames: n) * outWidth)
                try p.withUnsafeMutableBufferPointer { try encodeAudioBatch(audio: audio, count: count, starts: starts, samples: samples, out: $0.baseAddress!) }
                tokens = try reference.decodeTokens(projections: p, width: outWidth, valid: min(188, (n + 7) / 8))
            }
            let t = tokens!
            return [AntGPUTokens(tokens: t, frames: t.indices.map { $0 }, durations: t.map { _ in 1 })]
        }
        func transcribeWindows(_ windows: [UnsafePointer<Float>], samples: [Int], started: ((Int) -> Void)?) throws -> [AntGPUTokens] { [] }
        func decodeBatch(projections: UnsafePointer<Float>, valid: [Int]) throws -> [AntGPUTokens] { [] }
    }

    static func verdict(cpu: [Int], device: [Int], numerics: RuntimePolicy.Numerics = .exact) throws -> RuntimeCheck {
        let reference = Reference(tokens: cpu)
        let d = RuntimeDevice(backend: "cuda", vendor: 0x10de, computeCapability: [12, 0], name: "test GPU", driverName: "NVIDIA",
                              driverVersion: 12090, uuid: Array(0..<16))
        let g = try GPUEncoder(gpu: Device(reference: reference, decoded: device), device: d, path: "/models/voz/ant/encoder.antk",
                               numerics: numerics, tolerance: 0.98, batch: 1, cpuSlots: 0, decode: "gpu", melFrames: 1500, mels: mels,
                               width: width, vocabSize: 1024)
        #expect(g.transcriber != nil)
        return try g.selfTestCheck(against: reference)
    }

    @Test func aDecodeThatGivesTheCPUKernelsTokensPasses() throws {
        #expect(try Self.verdict(cpu: [5, 9, 3], device: [5, 9, 3]) == .passed)
    }

    @Test func aBlankOnlyDecodeFailsTheSelfTest() throws {
        guard case .mismatch(let m) = try Self.verdict(cpu: [5, 9, 3], device: []) else {
            Issue.record("a decode that gives only blanks passed the self-test")
            return
        }
        #expect(m.contains("decode"), "\(m)")
        // Approximate numerics allow a token or so; a decode that gives nothing is never within that.
        guard case .mismatch = try Self.verdict(cpu: [5], device: [], numerics: .approximate) else {
            Issue.record("a decode that gives only blanks passed an approximate self-test")
            return
        }
    }

    @Test func exactEntriesNeedTheSameTokensApproximateOnesAreHeldToADistance() throws {
        let cpu = Array(0..<10)
        var close = cpu
        close[4] = 77
        #expect(try Self.verdict(cpu: cpu, device: close, numerics: .exact) != .passed)
        #expect(try Self.verdict(cpu: cpu, device: close, numerics: .approximate) == .passed)
        #expect(try Self.verdict(cpu: cpu, device: [0, 1, 2, 70, 71, 72, 6], numerics: .approximate) != .passed)
    }

    /// On the model's own files: the CPU kernels' decode of the self-test's signal gives tokens, so a GPU whose decode
    /// gives only blanks fails, and one whose decode is the CPU kernels' passes. Needs VOZ_MODEL_DIR.
    @Test(.enabled(if: ProcessInfo.processInfo.environment["VOZ_MODEL_DIR"] != nil))
    func onTheModelABlankOnlyDecodeFailsAndTheCPUKernelsDecodePasses() throws {
        let dir = URL(fileURLWithPath: ProcessInfo.processInfo.environment["VOZ_MODEL_DIR"]!)
        let assets = try ModelLayout.antKernels.assets(dir)
        let c = assets.configuration
        let cpu = try CPUEncoder(path: dir.appendingPathComponent(VozModel.encoderCPU).path, configuration: c, slot: 0, sharing: nil)
        let reference = CPUSelfTestReference(cpu: cpu) { assets }
        let (audio, samples) = GPUEncoder.voicedSignal()
        let (feats, n) = ReferenceMel.features(audio)
        let keys = min((samples + 1279) / 1280, ConformerGPU.frames(melFrames: n))
        let projections = try reference.project(feats: feats, n: n, mels: c.nMels, keys: keys)
        let tokens = try reference.decodeTokens(projections: projections, width: c.jointHidden, valid: min(188, (n + 7) / 8))
        print("self-test signal: the CPU kernels decode \(tokens.count) tokens: \(tokens)")
        #expect(!tokens.isEmpty, "the self-test's signal decodes to nothing, so a blank-only decode can't fail")
        let d = RuntimeDevice(backend: "cuda", vendor: 0x10de, computeCapability: [12, 0], name: "test GPU", driverName: "NVIDIA",
                              driverVersion: 12090, uuid: Array(0..<16))
        for (decoded, passes) in [([Int](), false), (nil, true)] {
            let g = try GPUEncoder(gpu: Device(reference: reference, width: c.jointHidden, decoded: decoded), device: d,
                                   path: dir.appendingPathComponent(VozModel.encoderCPU).path, numerics: .exact, batch: 1, cpuSlots: 0,
                                   decode: "gpu", melFrames: c.validFrames, mels: c.nMels, width: c.jointHidden, vocabSize: c.vocabSize)
            let verdict = try g.selfTestCheck(against: reference)
            #expect((verdict == .passed) == passes, "decode \(decoded.map { "\($0)" } ?? "the CPU kernels'"): \(verdict)")
        }
    }

    @Test func tokenDistanceIsTheEditDistance() {
        #expect(GPUEncoder.tokenDistance([], []) == 0)
        #expect(GPUEncoder.tokenDistance([1, 2, 3], []) == 3)
        #expect(GPUEncoder.tokenDistance([1, 2, 3], [1, 3]) == 1)
        #expect(GPUEncoder.tokenDistance([1, 2, 3], [1, 4, 3]) == 1)
        #expect(GPUEncoder.tokenDistance([1, 2, 3, 4], [2, 1, 3, 4]) == 2)
    }
}
#endif
