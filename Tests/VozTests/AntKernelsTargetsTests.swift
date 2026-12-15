import Testing
import DesertAnt
@testable import Voz

/// Voz downloads its Ant Kernels file through the distribution on Linux, Android and Windows.
struct AntKernelsTargetsTests {
    @Test func vozTakesTheAntKernelsThroughItsDistributionOffApple() {
        #expect(VozModel.antKernelsTargets == [.linuxAndAndroid, .windowsX86_64, .windowsArm64])
        for t: AntKernelsTargets in [.linuxArm64, .linuxX86_64, .androidArm64, .androidX86_64, .windowsX86_64, .windowsArm64, .appleArm64, .appleX86_64] {
            #expect((VozModel.distribution.preferredRuntime(on: t) == .antKernels) == VozModel.antKernelsTargets.contains(t), "\(t)")
        }
    }
}
