#if !os(WASI)
import Foundation
import Testing
import DesertAnt
@_spi(ToxicBindings) @testable import Toxic

/// Off Apple, the Ant Kernels are Toxic's only runtime: no LiteRT file is declared or downloaded anywhere, a file that
/// isn't the pinned one is refused with `ToxicError.invalidModel` before it opens, and a device off the targets or a
/// missing file is refused with `ToxicError.unsupported`.
@Suite struct ToxicAntOnlyTests {
    static func folder(_ files: [String: [UInt8]]) throws -> StoredModel {
        let root = FileManager.default.temporaryDirectory.appendingPathComponent("toxic-ant-only-\(UUID().uuidString)")
        for (name, bytes) in files {
            let url = root.appendingPathComponent(name)
            try FileManager.default.createDirectory(at: url.deletingLastPathComponent(), withIntermediateDirectories: true)
            try Data(bytes).write(to: url)
        }
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        return try StoredModel.platformLocal(rootPath: root.path)
    }

    static let notAModel = [UInt8]("not a model file".utf8)

    static func says(_ error: any Error, _ kind: (ToxicError) -> Bool, _ text: String) -> Bool {
        guard let e = error as? ToxicError, kind(e) else { return false }
        return e.message.contains(text)
    }

    static func isUnsupported(_ e: ToxicError) -> Bool { if case .unsupported = e { true } else { false } }
    static func isInvalid(_ e: ToxicError) -> Bool { if case .invalidModel = e { true } else { false } }

    @Test func noPlatformDeclaresALiteRTFile() {
        let declared = ToxicModel.files.values.flatMap { $0 } + ToxicModel.runtimeFiles.values.flatMap { $0 }
        #expect(!declared.contains { $0.hasSuffix(".tflite") || $0.hasSuffix(".onnx") })
        #expect(Set(ToxicModel.files.keys) == [.apple])
        for platform in ModelPlatform.allCases where platform != .apple {
            #expect(ToxicModel.artifact(for: platform) == ToxicModel.antKernels)
        }
        #expect(ToxicModel.runtimeFiles[.antKernels] == [ToxicModel.antKernels, "toxic_meta.json", ToxicModel.tokenizer])
        #expect(ToxicModel.antKernelsTargets.isSuperset(of: [.linuxAndAndroid, .windowsX86_64, .windowsArm64]))
    }

    /// The distribution carries the pin, so the store and the load check it (ModelDistribution.checkPins).
    @Test func theAntFileIsPinned() throws {
        let pin = try #require(ToxicModel.sha256[ToxicModel.antKernels])
        #expect(pin.count == 64 && pin.allSatisfy(\.isHexDigit) && pin == pin.lowercased())
        #expect(ToxicModel.distribution.sha256 == [ToxicModel.antKernels: pin])
        #expect(Self.says(ToxicModel.refusal("x"), Self.isUnsupported, "x"))
    }

    /// Off the Ant targets Toxic has no runtime, whatever the folder holds.
    @Test func offTheTargetsToxicIsUnsupported() async throws {
        let files = try Self.folder([ToxicModel.antKernels: Self.notAModel, "toxic.tflite": Self.notAModel])
        await #expect {
            _ = try await ModelAssets.toxicAnt(files: files, targets: [])
        } throws: { Self.says($0, Self.isUnsupported, "Toxic has no runtime on this device") }
    }

    #if os(Linux) || os(Android) || os(Windows)
    @Test func aMissingAntFileIsRefusedThoughLiteRTsIsThere() async throws {
        let files = try Self.folder(["toxic.tflite": Self.notAModel])
        await #expect {
            _ = try await ModelAssets.toxicAnt(files: files, targets: .current)
        } throws: { Self.says($0, Self.isUnsupported, "\(ToxicModel.antKernels) is not in the model's folder") }
    }

    /// Through the public API: a directory whose Ant Kernels' file isn't the pinned bytes is refused before the file
    /// opens, naming the pin.
    @Test func aFileWithOtherBytesIsRefusedThroughThePublicAPI() async throws {
        let files: [String: [UInt8]] = [ToxicModel.antKernels: Self.notAModel,
                                        ToxicModel.meta(for: .linux): Array(ToxicTests.sampleMeta.utf8),
                                        ToxicModel.tokenizer: Self.notAModel]
        let root = try Self.folder(files).rootPath
        let pin = try #require(ToxicModel.sha256[ToxicModel.antKernels])
        await #expect {
            _ = try await Toxic(directory: root).analyze("hello")
        } throws: { Self.says($0, Self.isUnsupported, "not the pinned \(pin)") }
    }
    #endif

    @Test func theMessageIsTheError() {
        #expect(ToxicError.unsupported("Toxic doesn't run here").message == "Toxic doesn't run here.")
    }
}
#endif
