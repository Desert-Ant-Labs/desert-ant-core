import DesertAnt
import Testing
@testable import Groove

/// Groove runs on the Ant Kernels on Linux, Android and Windows, arm64 and x86-64, and there it downloads the Ant file
/// and the sidecars and nothing else: no LiteRT export stands in. Apple platforms keep Core ML.
struct AntKernelsTargetsTests {
    @Test func grooveTakesTheAntKernelsOffApple() {
        #expect(GrooveModel.antKernelsTargets == [.linuxArm64, .linuxX86_64, .androidArm64, .androidX86_64, .windowsX86_64, .windowsArm64])
        for platform in [ModelPlatform.linux, .android, .windows] {
            #expect(GrooveModel.files[platform] == nil, "\(platform)")
            #expect(GrooveModel.artifact(for: platform) == GrooveModel.antKernels, "\(platform)")
        }
        #expect(GrooveModel.artifact(for: .apple) == GrooveModel.coreML)
        for t: AntKernelsTargets in [.linuxArm64, .linuxX86_64, .androidArm64, .androidX86_64, .windowsX86_64, .windowsArm64, .appleArm64, .appleX86_64] {
            #expect((GrooveModel.distribution.preferredRuntime(on: t) == .antKernels) == GrooveModel.antKernelsTargets.contains(t), "\(t)")
        }
        #if arch(arm64) || arch(x86_64)
        #expect(GrooveModel.runtimeFiles[.antKernels] == [GrooveModel.antKernels, GrooveModel.meta, GrooveModel.melFilters])
        #endif
    }
}
