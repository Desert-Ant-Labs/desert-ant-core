#if canImport(AntKernels) && (os(Linux) || os(Android) || os(Windows)) && (arch(arm64) || arch(x86_64))
import Foundation
import Testing
@testable import Inference
@testable import Redact

/// Redact through its public API on a folder that holds the Ant Kernels' file and the sidecars and no other model
/// file, so nothing but an AntSession can have run it. Needs REDACT_MODEL_DIR with `ant/redact.antk`,
/// `redact_tokenizer.bin` and `labels.json`.
@Suite(.serialized) struct AntRedactTests {
    static let source = ProcessInfo.processInfo.environment["REDACT_MODEL_DIR"]

    /// A folder with only the Ant file and the sidecars, copied from REDACT_MODEL_DIR.
    static func antOnly() throws -> URL {
        let src = URL(fileURLWithPath: source!)
        let root = FileManager.default.temporaryDirectory.appendingPathComponent("redact-ant-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: root.appendingPathComponent("ant"), withIntermediateDirectories: true)
        for f in RedactModel.runtimeFiles[.antKernels]! {
            try FileManager.default.copyItem(at: src.appendingPathComponent(f), to: root.appendingPathComponent(f))
        }
        return root
    }

    @Test(.enabled(if: source != nil)) func thePublicAPIRunsTheAntFile() async throws {
        let root = try Self.antOnly()
        defer { try? FileManager.default.removeItem(at: root) }
        let redact = Redact(directory: root.path)
        let r = try await redact.redaction(of: "Email Anna Müller at anna@example.com or call +49 30 1234567.")
        #expect(r.redactedText == "Email [GIVEN_NAME_1] [SURNAME_1] at [EMAIL_1] or call [PHONE_1].", "\(r.redactedText)")
    }

    @Test(.enabled(if: source != nil)) func theAssetsAreAnAntSession() async throws {
        let root = try Self.antOnly()
        defer { try? FileManager.default.removeItem(at: root) }
        let session = try AntSession(modelPath: root.appendingPathComponent(RedactModel.antKernels).path)
        #expect(session.inputWidth("ids") == 256)
        let out = try session.runSync(inputs: ["ids": Tensor(int32: [0, 9145, 2], shape: [1, 3]), "mask": Tensor(int32: [1, 1, 1], shape: [1, 3])],
                                      outputs: ["logits"])
        #expect(out[0].shape == [1, 3, 89] && out[0].float32Values!.allSatisfy(\.isFinite))
    }

    @Test(.enabled(if: source != nil)) func aCorruptFileIsUnsupported() async throws {
        let root = try Self.antOnly()
        defer { try? FileManager.default.removeItem(at: root) }
        let path = root.appendingPathComponent(RedactModel.antKernels).path
        var bytes = [UInt8](try Data(contentsOf: URL(fileURLWithPath: path)))
        bytes[0] = 0
        try Data(bytes).write(to: URL(fileURLWithPath: path))
        await #expect { _ = try await Redact(directory: root.path).redaction(of: "Anna") } throws: { error in
            guard case RedactError.unsupported = error else { return false }
            return true
        }
    }
}
#endif
