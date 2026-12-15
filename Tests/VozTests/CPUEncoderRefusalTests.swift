#if canImport(AntKernels) && (os(Linux) || os(Android) || os(Windows)) && (arch(arm64) || arch(x86_64))
import AntKernels
import CAntKernels
import Foundation
import Testing
@testable import Inference
@testable import Voz

/// The Ant Kernels' encoder refuses a file whose geometry isn't the bundle's, and an output it can't read, with a
/// message naming each; features that aren't finite are the audio's, refused before the kernels run. A runner of a
/// family of its own stands in for the conformer, so no weights are needed.
@Suite(.serialized) struct CPUEncoderRefusalTests {
    static let family: UInt32 = 0x7E51

    final class Fake: AntRunner {
        nonisolated(unsafe) static var dimensions: [String: Int] = [:]
        nonisolated(unsafe) static var frames: (Int) -> Tensor = { _ in Tensor(float32: [0, 0], shape: [1, 2]) }
        nonisolated(unsafe) static var runs = 0
        let dimensions: [String: Int]
        init() { dimensions = Self.dimensions }
        func run(inputs: [String: Tensor], outputs: [String]) throws -> [Tensor] {
            Self.runs += 1
            return [Self.frames(inputs["mels"]!.shape[0])]
        }
        func inputWidth(_ name: String) -> Int? { nil }
    }

    static let configuration = try! Assets(meta: Data(NonFiniteAudioTests.geometry.utf8), vocab: Data("[\"word\"]".utf8),
                                           embeddingBytes: Data(repeating: 0, count: 8)).configuration

    /// A file whose header names `family` and holds nothing else.
    static func file() throws -> String {
        var b: [UInt8] = []
        for v in [UInt32(0x4B54_4E41), 3, family, 64, 0, 0] { withUnsafeBytes(of: v.littleEndian) { b += $0 } }
        let path = NSTemporaryDirectory() + "voz-fake-\(UUID().uuidString).antk"
        try Data(b).write(to: URL(fileURLWithPath: path))
        return path
    }

    static func encoder(_ dimensions: [String: Int]) throws -> CPUEncoder {
        AntSession.register(family) { _, _ in Fake() }
        Fake.dimensions = dimensions
        return try CPUEncoder(path: try file(), configuration: configuration, slot: 0, sharing: nil)
    }

    static func refuses(_ dimensions: [String: Int], _ message: String) {
        #expect("\(dimensions)") { _ = try encoder(dimensions) } throws: { error in
            guard case VozError.invalidModel(let m) = error else { return false }
            return m.hasSuffix(message)
        }
    }

    static let sound = ["width": 2, "mels": 2, "maxFrames": 2, "lanes": 1]

    @Test func aFileOfAnotherGeometryIsRefused() throws {
        _ = try Self.encoder(Self.sound)
        Self.refuses(["width": 3, "mels": 2, "maxFrames": 2, "lanes": 1], ": 3 outputs over 2 mels, the bundle has 2 over 2")
        Self.refuses(["width": 2, "mels": 2, "maxFrames": 2], ": 2 outputs over 2 mels, the bundle has 2 over 2")
        Self.refuses(Self.sound.merging(["hidden": 2, "logits": 4]) { $1 }, ": the decode step's shapes are not the bundle's")
        Self.refuses(Self.sound.merging(["maxFrames": 1]) { $1 }, ": a window is 2 frames, the file's tables hold 1")
    }

    static func slot() throws -> PipelineBuffers.Frontend {
        let slot = try PipelineBuffers(configuration: configuration, lanes: 1).slots[0]
        slot.melMask.ptr.update(repeating: 1, count: configuration.validFrames)
        for i in 0..<slot.melOut.count { slot.melOut.ptr[i] = 0.5 }
        return slot
    }

    @Test func anOutputOfAnotherShapeIsRefused() throws {
        let encoder = try Self.encoder(Self.sound)
        Fake.frames = { _ in Tensor(float32: [0, 0, 0], shape: [1, 3]) }
        defer { Fake.frames = { _ in Tensor(float32: [0, 0], shape: [1, 2]) } }
        #expect { try encoder.encode(try Self.slot()) } throws: { error in
            guard case VozError.invalidModel(let m) = error else { return false }
            return m == "the CPU encoder refused 11 mel frames"
        }
    }

    /// Features that aren't finite never reach the kernels, and are no fault of theirs: invalid audio. Output that isn't
    /// finite from finite features is the kernels' fault, and Voz has no other runtime for it: unsupported.
    @Test(arguments: [Float.nan, .infinity]) func featuresThatAreNotFiniteAreTheAudios(_ bad: Float) throws {
        let encoder = try Self.encoder(Self.sound)
        let slot = try Self.slot()
        slot.melOut.ptr[3] = Element(bad)
        Fake.runs = 0
        #expect { try encoder.encode(slot) } throws: { error in
            guard case VozError.invalidAudio(let m) = error else { return false }
            return m == "a window's mel features aren't finite numbers"
        }
        #expect(Fake.runs == 0)
        Fake.frames = { _ in Tensor(float32: [bad, 0], shape: [1, 2]) }
        defer { Fake.frames = { _ in Tensor(float32: [0, 0], shape: [1, 2]) } }
        #expect { try encoder.encode(try Self.slot()) } throws: { error in
            guard case VozError.unsupported(let m) = error else { return false }
            return m == "the Ant Kernels' encoder computed a value that isn't finite from finite input"
        }
        #expect(Fake.runs == 1)
    }

    /// A model folder whose Ant Kernels file won't load, or on a CPU where their self-test fails, is unsupported: no
    /// other runtime stands in. The other files are stubs, never reached.
    static func folder(_ ant: [UInt8]) throws -> URL {
        let root = FileManager.default.temporaryDirectory.appendingPathComponent("voz-ant-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: root.appendingPathComponent("ant"), withIntermediateDirectories: true)
        for file in VozModel.runtimeFiles[.antKernels]! {
            let bytes: [UInt8] = switch file {
            case VozModel.encoderCPU: ant
            case "meta.json": Array(NonFiniteAudioTests.geometry.utf8)
            case "vocab.json": Array("[\"word\"]".utf8)
            case "embedding.f16": [UInt8](repeating: 0, count: 8)
            default: Array("stub".utf8)
            }
            try Data(bytes).write(to: root.appendingPathComponent(file))
        }
        return root
    }

    static func unsupported(_ error: any Error, containing text: String) -> Bool {
        guard case VozError.unsupported(let m) = error else { return false }
        return text.isEmpty || m.contains(text)
    }

    @Test func aFileThatDoesNotLoadIsUnsupported() throws {
        let root = try Self.folder(Array("not the kernels' file".utf8))
        defer { try? FileManager.default.removeItem(at: root) }
        #expect { _ = try Voz(modelDirectory: root) } throws: { Self.unsupported($0, containing: "is not an Ant Kernels file") }
    }

    @Test func aFailedSelfTestIsUnsupported() throws {
        var header: [UInt8] = []
        for v in [UInt32(0x4B54_4E41), 3, Self.family, 64, 0, 0] { withUnsafeBytes(of: v.littleEndian) { header += $0 } }
        AntSession.register(Self.family) { _, _ in Fake() }
        Fake.dimensions = Self.sound
        let root = try Self.folder(header)
        defer { try? FileManager.default.removeItem(at: root) }
        var broken = ant_kernels_for(ant_cpu_isa())!.pointee
        broken.silu = { _, _ in }
        SelfTestKernels.with(broken) {
            #expect { _ = try Voz(modelDirectory: root) } throws: { Self.unsupported($0, containing: "self-test failed") }
        }
    }

    /// A file without a decode step is refused, naming it: Voz runs no other decode step off Apple.
    @Test func aFileWithoutADecodeStepIsRefused() throws {
        var header: [UInt8] = []
        for v in [UInt32(0x4B54_4E41), 3, Self.family, 64, 0, 0] { withUnsafeBytes(of: v.littleEndian) { header += $0 } }
        AntSession.register(Self.family) { _, _ in Fake() }
        Fake.dimensions = Self.sound
        let root = try Self.folder(header)
        defer { try? FileManager.default.removeItem(at: root) }
        #expect { _ = try Voz(modelDirectory: root, computeUnits: .cpuOnly) } throws: { error in
            guard case VozError.invalidModel(let m) = error else { return false }
            return m == "\(VozModel.encoderCPU) has no decode step, and Voz runs no other decode step here"
        }
    }
}
#endif
