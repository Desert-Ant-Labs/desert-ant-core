import DesertAnt
import Testing
@testable import Redact

/// Off Apple, Redact runs the Ant Kernels' file and nothing else: its download list, its artifact and its loader read
/// one declaration, and no platform names a LiteRT file.
struct RedactAntKernelsTargetsTests {
    static let all: [AntKernelsTargets] = [.linuxArm64, .linuxX86_64, .androidArm64, .androidX86_64, .windowsX86_64, .windowsArm64]

    @Test func everyTargetRunsTheAntKernels() {
        for t in Self.all {
            #expect(RedactModel.antKernelsTargets.contains(t), "\(t)")
            #expect(RedactModel.distribution.preferredRuntime(on: t) == .antKernels, "\(t)")
        }
        #expect(RedactModel.runtimeFiles[.antKernels] == [RedactModel.antKernels] + RedactModel.sidecars)
    }

    @Test func onlyAppleHasAnotherRuntime() {
        #expect(RedactModel.files == [.apple: [RedactModel.antKernels] + RedactModel.sidecars])
        #expect(RedactModel.artifact(for: .apple) == RedactModel.coreML)
        for p: ModelPlatform in [.linux, .android, .windows, .web] {
            #expect(RedactModel.artifact(for: p) == RedactModel.antKernels, "\(p)")
        }
        let named = Array(RedactModel.files.values.joined()) + Array(RedactModel.runtimeFiles.values.joined())
        #expect(!named.contains { $0.hasSuffix(".tflite") || $0.hasSuffix(".onnx") })
    }
}
