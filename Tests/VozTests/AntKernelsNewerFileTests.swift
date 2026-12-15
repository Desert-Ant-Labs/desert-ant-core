#if canImport(AntKernels) && (os(Linux) || os(Android) || os(Windows)) && (arch(arm64) || arch(x86_64))
import AntKernels
import Foundation
import Testing
@testable import Inference
@testable import Voz

/// A Voz folder whose Ant Kernels file is too new for this SDK says so, rather than being unsupported: the app's fix is
/// an SDK update.
@Suite(.serialized) struct AntKernelsNewerFileTests {
    /// A Voz folder whose Ant Kernels file is one container version newer refuses to load with the message naming Voz, the file's version and the app's SDK. Needs the sidecars in VOZ_MODEL_DIR.
    @Test(.enabled(if: ProcessInfo.processInfo.environment["VOZ_MODEL_DIR"] != nil))
    func aNewerFileNeedsANewerSDK() throws {
        let source = URL(fileURLWithPath: ProcessInfo.processInfo.environment["VOZ_MODEL_DIR"]!)
        let directory = FileManager.default.temporaryDirectory.appendingPathComponent("voz-newer-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: directory.appendingPathComponent("ant"), withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: directory) }
        for name in ["meta.json", "vocab.json", "embedding.f16"] {
            try FileManager.default.createSymbolicLink(at: directory.appendingPathComponent(name),
                                                       withDestinationURL: source.appendingPathComponent(name))
        }
        let newer = AntContainer.versions.upperBound + 1
        let header = [0x4B54_4E41, newer, AntFamily.conformer.rawValue, 64, 0, 0].flatMap { withUnsafeBytes(of: $0.littleEndian) { Array($0) } }
        try Data(header).write(to: directory.appendingPathComponent(VozModel.encoderCPU))
        let message = try #require(antKernelsNeedNewerSDK(AntKernelsError.newer(version: newer, family: AntFamily.conformer.rawValue),
                                                          model: VozModel.product, file: VozModel.encoderCPU, sdk: VozModel.sdkVersion))
        #expect(message.hasPrefix("Voz's ant/encoder.antk needs a newer Desert Ant SDK: the file is version \(newer)"))
        #expect {
            _ = try Voz(modelDirectory: directory)
        } throws: { error in
            guard case VozError.invalidModel(let shown) = error else { return false }
            return shown == message
        }
    }
}
#endif
