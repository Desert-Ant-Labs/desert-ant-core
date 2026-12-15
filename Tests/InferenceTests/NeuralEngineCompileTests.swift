#if canImport(CoreML)
import Testing
@testable import Inference
import Usage

import Foundation

private func os(_ major: Int, _ minor: Int, _ patch: Int = 0) -> OperatingSystemVersion {
    OperatingSystemVersion(majorVersion: major, minorVersion: minor, patchVersion: patch)
}

@Test func compileOptionsApplyToTheM6AndA20ProOnly() {
    for name in ["Apple M6", "Apple M6 Pro", "Apple M6 Max", "Apple A20 Pro GPU"] {
        #expect(NeuralEngineCompile.appliesTo(gpuName: name, os: os(27, 0, 1)))
    }
    for name in ["Apple M5", "Apple M3 Ultra", "Apple M1 Ultra", "Apple M60", "Apple A19 Pro GPU", "Apple A20 GPU", nil] {
        #expect(!NeuralEngineCompile.appliesTo(gpuName: name, os: os(27, 0, 1)))
    }
}

@Test func compileOptionsApplyBefore27Point2Only() {
    for version in [os(27, 0), os(27, 0, 1), os(27, 1)] {
        #expect(NeuralEngineCompile.appliesTo(gpuName: "Apple A20 Pro GPU", os: version))
    }
    for version in [os(27, 2), os(27, 2, 1), os(27, 3), os(28, 0)] {
        #expect(!NeuralEngineCompile.appliesTo(gpuName: "Apple A20 Pro GPU", os: version))
        #expect(!NeuralEngineCompile.appliesTo(gpuName: "Apple M6", os: version))
    }
}

@Test func fasterNeuralEngineCompileIsOnByDefault() {
    #expect(DesertAnt.fasterNeuralEngineCompile)
}

@Test func compileOptionsKeyIsCoreMLs() {
    #expect(NeuralEngineCompile.key == "e5rtCustomANECompilerOptions")
}
#endif
