import Testing
import DesertAnt
@testable import Clips

/// Where Clips runs the Ant Kernels: its download list and its loader read one declaration, so on every platform and
/// architecture the distribution fetches the Ant file exactly where the loader opens it.
struct AntKernelsTargetsTests {
    static let all: [AntKernelsTargets] = [.linuxArm64, .linuxX86_64, .androidArm64, .androidX86_64, .windowsX86_64, .windowsArm64, .appleArm64, .appleX86_64]

    @Test func clipsRunsTheAntKernelsOnLinuxAndroidAndWindowsX86() {
        #expect(ClipModel.antKernelsTargets == [.linuxAndAndroid, .windowsX86_64])
        for t in Self.all {
            #expect((ClipModel.distribution.preferredRuntime(on: t) == .antKernels) == ClipModel.antKernelsTargets.contains(t), "\(t)")
        }
        #expect(ClipModel.distribution.platformDefault.antKernelsTargets == ClipModel.antKernelsTargets)
    }
}
