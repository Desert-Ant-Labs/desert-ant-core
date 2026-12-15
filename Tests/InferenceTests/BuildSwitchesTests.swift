import Testing
@testable import Inference

/// A debug-only switch set on a release build is named in one line, not ignored without a word.
@Suite struct BuildSwitchesTests {
    @Test func aDebugOnlySwitchOnAReleaseBuildIsNamed() {
        let env = ["DESERTANT_ANT_GPU": "0", "VOZ_CUDA_TEST_FAIL_AFTER": "8", "VOZ_GPU_OPEN_SECONDS": "5", "HOME": "/h", "VOZ_GPU_POLICY": "{}"]
        #expect(BuildSwitches.ignored(in: env, reads: false) == ["DESERTANT_ANT_GPU", "VOZ_CUDA_TEST_FAIL_AFTER"])
        #expect(BuildSwitches.ignored(in: env, reads: true).isEmpty)
        let line = BuildSwitches.line(for: env, reads: false) ?? ""
        #expect(line.contains("DESERTANT_ANT_GPU, VOZ_CUDA_TEST_FAIL_AFTER are set but ignored") && line.contains("VOZ_GPU_POLICY only turns"), "\(line)")
        #expect(BuildSwitches.line(for: env, reads: true) == nil)
        #expect(BuildSwitches.line(for: ["VOZ_GPU_OPEN_SECONDS": "5"], reads: false) == nil)
    }
}
