#if canImport(AntKernels) && (os(Linux) || os(Android) || os(Windows)) && (arch(arm64) || arch(x86_64))
import AntKernels
import CAntKernels
import AudioIO
import Foundation
import Testing
@testable import Inference
@testable import Voz

/// Voz on Android, Linux and Windows has no runtime but the Ant Kernels for its encoder: a value that isn't finite from their
/// encoder is `VozError.unsupported`, every time, and a failed self-test stops the load the same way. Needs the Ant
/// set in VOZ_MODEL_DIR and a speech clip in VOZ_CLIP.
@Suite(.serialized) struct AntKernelsFaultTests {
    final class NaNRunner: AntRunner {
        let inner: any AntRunner
        nonisolated(unsafe) static var encodes = 0
        init(_ inner: any AntRunner) { self.inner = inner }
        func run(inputs: [String: Tensor], outputs: [String]) throws -> [Tensor] {
            var out = try inner.run(inputs: inputs, outputs: outputs)
            if outputs == ["frames"], var v = out[0].float32Values {
                Self.encodes += 1
                v[0] = .nan
                out[0] = Tensor(float32: v, shape: out[0].shape)
            }
            return out
        }
        func inputWidth(_ name: String) -> Int? { inner.inputWidth(name) }
        var dimensions: [String: Int] { inner.dimensions }
        func pinned<T>(_ body: () throws -> T) rethrows -> T { try inner.pinned(body) }
    }

    static let env = ProcessInfo.processInfo.environment

    static func unsupported(_ error: any Error, containing text: String) -> Bool {
        guard case VozError.unsupported(let m) = error else { return false }
        return text.isEmpty || m.contains(text)
    }

    @Test(.enabled(if: env["VOZ_MODEL_DIR"] != nil && env["VOZ_CLIP"] != nil))
    func aNonFiniteEncoderOutputIsUnsupported() async throws {
        let directory = URL(fileURLWithPath: Self.env["VOZ_MODEL_DIR"]!)
        let samples = Array(try await AudioIO.decode(path: Self.env["VOZ_CLIP"]!, sampleRate: 16_000).prefix(16_000 * 30))
        // The NaN runner for this test's sessions alone: suites running beside it open the real one.
        // CPU only, so the CPU runner encodes even on a host where a GPU backend would be selected.
        let voz = try await AntSession.with(AntFamily.conformer.rawValue, { NaNRunner(try ConformerRunner(path: $0, options: $1)) }) {
            try Voz(modelDirectory: directory, computeUnits: .cpuOnly)
        }
        for _ in 0..<2 {
            await #expect { _ = try await voz.transcribe(samples: samples) } throws: {
                Self.unsupported($0, containing: "the Ant Kernels' encoder computed a value that isn't finite from finite input")
            }
        }
        #expect(NaNRunner.encodes >= 2)
    }

    @Test(.enabled(if: env["VOZ_MODEL_DIR"] != nil))
    func aFailedSelfTestIsUnsupported() throws {
        var broken = ant_kernels_for(ant_cpu_isa())!.pointee
        broken.silu = { _, _ in }
        SelfTestKernels.with(broken) {
            #expect { _ = try Voz(modelDirectory: URL(fileURLWithPath: Self.env["VOZ_MODEL_DIR"]!)) } throws: {
                Self.unsupported($0, containing: "self-test failed")
            }
        }
    }
}
#endif
