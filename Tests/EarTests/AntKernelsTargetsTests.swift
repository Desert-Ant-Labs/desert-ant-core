import Testing
import DesertAnt
@testable import Ear

/// Ear's Ant path runs on arm64 and x86-64 Linux, Android and Windows, so nowhere else does its distribution fetch the
/// Ant file, and there it is the only model file. Apple fetches Core ML; no platform lists the LiteRT export, the browser
/// included. The sidecars come with each, since the frontend reads them on every runtime.
struct AntKernelsTargetsTests {
    @Test func earTakesTheAntKernelsEverywhereButApple() {
        #expect(EarModel.antKernelsTargets == [.linuxArm64, .androidArm64, .linuxX86_64, .androidX86_64, .windowsX86_64, .windowsArm64])
        #expect(Array(EarModel.files.keys) == [.apple])
        #expect(!EarModel.files.values.joined().contains("ear.tflite"))
        #expect(EarModel.artifact(for: .apple) == EarModel.coreML)
        for p: ModelPlatform in [.linux, .android, .windows, .web] { #expect(EarModel.artifact(for: p) == EarModel.antKernels, "\(p)") }
        #expect(EarModel.runtimeFiles[.antKernels] == [EarModel.antKernels, EarModel.languages, EarModel.meta, EarModel.melFilters])
        for t: AntKernelsTargets in [.linuxArm64, .linuxX86_64, .androidArm64, .androidX86_64, .windowsX86_64, .windowsArm64, .appleArm64, .appleX86_64] {
            #expect((EarModel.distribution.preferredRuntime(on: t) == .antKernels) == EarModel.antKernelsTargets.contains(t), "\(t)")
        }
    }

    /// A device the Ant path can't serve hears why, as a typed failure the bindings report as unsupported.
    @Test func unsupportedCrossesTheBindingsTyped() {
        let f = Ear(directory: nil).failure(for: EarError.unsupported("the CPU's self-test failed"))
        #expect(f?.kind == .unsupported)
        #expect(f?.message == "Ear can't run on this device: the CPU's self-test failed")
    }
}
