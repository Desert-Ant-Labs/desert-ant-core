import Testing
import DesertAnt
@testable import FaceCore

/// Where Face runs the Ant Kernels: each graph's download list and the loader read one declaration, so the detector's
/// and the embedder's Ant files download exactly where the loader opens them, and each graph keeps its own.
struct FaceAntKernelsTargetsTests {
    static let all: [AntKernelsTargets] = [.linuxArm64, .linuxX86_64, .androidArm64, .androidX86_64, .windowsX86_64, .windowsArm64, .appleArm64, .appleX86_64]

    @Test func faceRunsTheAntKernelsOnLinuxAndroidAndWindows() {
        #expect(FaceModel.antKernelsTargets == [.linuxArm64, .linuxX86_64, .androidArm64, .androidX86_64, .windowsX86_64, .windowsArm64])
        for d in [FaceModel.detectorFiles, FaceModel.embedderFiles] {
            for t in Self.all {
                #expect((d.preferredRuntime(on: t) == .antKernels) == FaceModel.antKernelsTargets.contains(t), "\(t)")
            }
            #expect(d.platformDefault.antKernelsTargets == FaceModel.antKernelsTargets)
            #expect(d.platformDefault.runtimeFiles.isEmpty)
        }
    }

    @Test func eachGraphDownloadsOnlyItsOwnAntFile() {
        #if arch(arm64) || arch(x86_64)
        #expect(FaceModel.detectorFiles.runtimeFiles == [.antKernels: [FaceModel.antDetector]])
        #expect(FaceModel.embedderFiles.runtimeFiles == [.antKernels: [FaceModel.antEmbedder]])
        #else
        #expect(FaceModel.detectorFiles.runtimeFiles.isEmpty)
        #expect(FaceModel.embedderFiles.runtimeFiles.isEmpty)
        #endif
        #expect(FaceModel.antDetectorGraph.outputs == FaceModel.detectorGraph(for: .apple).outputs)
        #expect(FaceModel.antEmbedderGraph.outputs == ["scores"])
        #expect(FaceModel.antDetectorGraph.pixels && FaceModel.antEmbedderGraph.pixels)
        #expect(!FaceModel.detectorGraph(for: .apple).pixels && !FaceModel.embedderGraph(for: .apple).pixels)
    }

    /// An Ant file's input is the plane's bytes as floats, NHWC; Core ML's is NCHW in 0...1.
    @Test func pixelsKeepTheBytesInOrder() {
        let plane = Pillow.Plane(width: 2, height: 1, channels: 3, bytes: [0, 1, 2, 253, 254, 255])
        let t = Preprocess.tensor(plane, for: FaceModel.antDetectorGraph)
        #expect(t.shape == [1, 1, 2, 3])
        #expect(t.float32Values == [0, 1, 2, 253, 254, 255])
        let coreML = Preprocess.tensor(plane, for: FaceModel.detectorGraph(for: .apple))
        #expect(coreML.shape == [1, 3, 1, 2])
        let expected: [Float] = [0, 253, 1, 254, 2, 255].map { $0 / 255 }
        #expect(coreML.float32Values == expected)
    }
}
