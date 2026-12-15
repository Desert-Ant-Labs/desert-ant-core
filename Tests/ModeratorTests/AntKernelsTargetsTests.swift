import Testing
import DesertAnt
@testable import Moderator

/// Moderator's Ant path runs on arm64 and x86-64 Linux, Android and Windows, so nowhere else does its
/// distribution fetch the Ant file, and there it is the only file: no LiteRT export is listed to stand in.
struct AntKernelsTargetsTests {
    @Test func moderatorTakesTheAntKernelsOnLinuxAndroidAndWindows() {
        #expect(ModeratorModel.antKernelsTargets == [.linuxArm64, .androidArm64, .linuxX86_64, .androidX86_64, .windowsX86_64, .windowsArm64])
        #expect(ModeratorModel.files[.linux] == nil && ModeratorModel.files[.android] == nil)
        #expect(ModeratorModel.files[.windows] == nil)
        for t: AntKernelsTargets in [.linuxArm64, .linuxX86_64, .androidArm64, .androidX86_64, .windowsX86_64, .windowsArm64, .appleArm64, .appleX86_64] {
            #expect((ModeratorModel.distribution.preferredRuntime(on: t) == .antKernels) == ModeratorModel.antKernelsTargets.contains(t), "\(t)")
        }
    }
}
