#if canImport(AntKernels) && (((os(Linux) || os(Android)) && (arch(arm64) || arch(x86_64))) || (os(Windows) && arch(x86_64)) || ((os(macOS) || os(iOS) || os(tvOS) || os(visionOS)) && arch(arm64)))
#if canImport(CAntKernels)
@testable import AntKernels
import CAntKernels
#else
import AntKernels
#endif
import DesertAnt
import Foundation
import Testing
@testable import Inference
@testable import Title

/// Title on the Ant Kernels, with ml-core's tiny decoder file standing in for Title's (its positions raised, which no
/// weight depends on): it writes a card through the Granite prompt, cut to Title's context or the file's or the memory
/// budget's when smaller; a failed self-test, a corrupt file or non-finite logits are errors. On Apple platforms the
/// Metal decoder refuses the tiny file's shapes, so the CPU kernels write every card here.
@Suite(.serialized) struct AntTitleTests {
    static let tiny = URL(fileURLWithPath: #filePath).deletingLastPathComponent().deletingLastPathComponent()
        .appendingPathComponent("Fixtures/ant/tiny_decoder.antk")
    static let tinyQ8C = tiny.deletingLastPathComponent().appendingPathComponent("tiny_decoder_q8c.antk")

    /// The bytes of `name`'s entry.
    static func entry(_ bytes: [UInt8], _ name: String) -> Range<Int> {
        func u(_ o: Int, _ n: Int) -> Int { (0..<n).reduce(0) { $0 | Int(bytes[o + $1]) << (8 * $1) } }
        var o = 24
        for _ in 0..<u(16, 4) {
            let len = u(o, 2), key = String(decoding: bytes[(o + 2)..<(o + 2 + len)], as: UTF8.self)
            let at = u(o + 2 + len, 8), size = u(o + 10 + len, 8)
            if key == name { return at..<(at + size) }
            o += 18 + len
        }
        return 0..<0
    }

    static func set(_ bytes: inout [UInt8], _ at: Int, _ v: UInt32) { withUnsafeBytes(of: v.littleEndian) { for i in 0..<4 { bytes[at + i] = $0[i] } } }

    /// A model folder with the tiny file as `ant/title.antk`, its positions 4096 unless given, a NaN in a norm when asked.
    static func directory(nan: Bool = false, cut: Int = 0, positions: UInt32 = 4096, q8c: Bool = false) throws -> URL {
        var bytes = [UInt8](try Data(contentsOf: q8c ? tinyQ8C : tiny))
        set(&bytes, entry(bytes, "shape").lowerBound + 7 * 4, positions)
        if nan { set(&bytes, entry(bytes, "l1.norm_mlp").lowerBound + 8, Float.nan.bitPattern) }
        bytes.removeLast(cut)
        let root = FileManager.default.temporaryDirectory.appendingPathComponent("title-ant-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: root.appendingPathComponent("ant"), withIntermediateDirectories: true)
        try Data(bytes).write(to: root.appendingPathComponent(TitleModel.antKernels))
        return root
    }

    /// Whether `error` is `expected`, case and message.
    static func `is`(_ error: any Error, _ expected: InferenceError) -> Bool {
        guard let e = error as? InferenceError else { return false }
        switch (e, expected) {
        case let (.invalidTensor(a), .invalidTensor(b)), let (.sessionUnavailable(a), .sessionUnavailable(b)), let (.runFailed(a), .runFailed(b)): return a == b
        default: return false
        }
    }

    #if os(Linux) || os(Android) || os(Windows)
    // The session and its runner are Android, Linux and Windows types.
    /// AntSession refuses a file it can't open by saying why: not an Ant Kernels file, a version past this SDK's, or a
    /// family with no runner.
    @Test func aSessionSaysWhyItRefusesAFile() throws {
        let root = try Self.directory()
        defer { try? FileManager.default.removeItem(at: root) }
        let path = root.appendingPathComponent(TitleModel.antKernels).path
        var bytes = [UInt8](try Data(contentsOf: URL(fileURLWithPath: path)))
        func refused(_ change: (inout [UInt8]) -> Void, _ message: String) throws {
            var b = bytes
            change(&b)
            try Data(b).write(to: URL(fileURLWithPath: path))
            #expect { try AntSession(modelPath: path) } throws: { Self.is($0, .sessionUnavailable(message)) }
        }
        try refused({ $0[0] = 0 }, "\(path) is not an Ant Kernels file")
        // A version or family past this SDK's is the app's to fix by updating the SDK, so it gets its own error.
        func newer(_ change: (inout [UInt8]) -> Void, version: UInt32, family: UInt32) throws {
            var b = bytes
            change(&b)
            try Data(b).write(to: URL(fileURLWithPath: path))
            #expect(throws: AntKernelsError.newer(version: version, family: family)) { try AntSession(modelPath: path) }
        }
        try newer({ Self.set(&$0, 4, 6) }, version: 6, family: AntFamily.decoder.rawValue)
        try newer({ Self.set(&$0, 8, 0x7E53) }, version: 3, family: 0x7E53)
        bytes.removeAll()
        try refused({ _ in }, "\(path) is not an Ant Kernels file")
    }

    /// A decoder's run continues the cache it holds or starts a new text at position 0, and refuses any other position.
    @Test func aDecoderRunAtAnotherPositionIsRefused() throws {
        let root = try Self.directory()
        defer { try? FileManager.default.removeItem(at: root) }
        let session = try AntSession(modelPath: root.appendingPathComponent(TitleModel.antKernels).path)
        func run(_ ids: [Int32], at position: Int32) throws -> [Tensor] {
            try session.runSync(inputs: ["ids": Tensor(int32: ids, shape: [ids.count]), "position": Tensor(int32: [position], shape: [1])],
                                outputs: ["logits"])
        }
        _ = try run([1, 2, 3], at: 0)
        #expect { try run([4], at: 2) } throws: { Self.is($0, .invalidTensor("position 2, the cache holds 3")) }
        #expect { try run([4], at: 4) } throws: { Self.is($0, .invalidTensor("position 4, the cache holds 3")) }
        _ = try run([4], at: 3)
        _ = try run([5], at: 0)
        #expect { try run([4], at: 3) } throws: { Self.is($0, .invalidTensor("position 3, the cache holds 1")) }
    }

    /// The runner refuses a reply that can't fit the file's positions, `Int.max` tokens included, as a failed run.
    @Test func aReplyPastThePositionsIsAFailedRun() throws {
        let root = try Self.directory(positions: 64)
        defer { try? FileManager.default.removeItem(at: root) }
        let runner = try #require(try AntSession(modelPath: root.appendingPathComponent(TitleModel.antKernels).path).runner as? AntDecoderRunner)
        for maxTokens in [64, Int.max] {
            #expect { try runner.generate(prompt: [1], maxTokens: maxTokens) } throws: {
                Self.is($0, .runFailed("1 prompt tokens and \(maxTokens) to write, past the file's 64 positions"))
            }
        }
    }
    #endif

    @Test func theAntKernelsWriteACardAndRecordTheirRun() async throws {
        let engine = try AntTitle(path: try Self.directory().appendingPathComponent(TitleModel.antKernels).path, maxTokens: 8)
        let recorder = RunRecorder()
        _ = try InferenceContext.$runRecorder.withValue(recorder) { try engine.describe("hello world, " + String(repeating: "he ll ", count: 2000)) }
        #expect(recorder.recorded.ranOnAntKernels("title.antk"), "\(recorder.recorded)")
    }

    @Test func titlesRunsTheAntKernels() async throws {
        let titles = try await Titles(directory: try Self.directory(), maxTokens: 8)
        let recorder = RunRecorder()
        _ = try await InferenceContext.$runRecorder.withValue(recorder) { try await titles.describe("hello world") }
        #expect(recorder.recorded == [.antKernels(graph: "title.antk")])
        let cards = try await titles.cards(for: [])
        #expect(cards.isEmpty)
    }

    /// A folder without Title's file is an error at load, not a crash.
    @Test func aFolderWithoutTheFileStopsTheLoad() async throws {
        let empty = FileManager.default.temporaryDirectory.appendingPathComponent("title-empty-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: empty, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: empty) }
        await #expect(throws: (any Error).self) { _ = try await Titles(directory: empty) }
    }

    #if canImport(CAntKernels)
    @Test func aFailedSelfTestStopsTheLoad() throws {
        var broken = ant_kernels_for(ant_cpu_isa())!.pointee
        broken.swiglu = { _, y, _, _ in y?.pointee = 1 }
        try SelfTestKernels.with(broken) {
            #expect(kernelSelfTest()?.contains("decoder") == true)
            let path = try Self.directory().appendingPathComponent(TitleModel.antKernels).path
            #if os(Linux) || os(Android) || os(Windows)
            #expect { try AntTitle(path: path) } throws: { Self.unsupported($0, containing: "self-test failed") }
            #else
            #expect { try AntTitle(path: path) } throws: { "\($0)".contains("self-test failed") }
            #endif
        }
    }
    #endif

    /// Whether `error` is Title's typed `unsupported`, its message holding `text`.
    static func unsupported(_ error: any Error, containing text: String) -> Bool {
        guard case TitleError.unsupported(let m) = error else { return false }
        return text.isEmpty || m.contains(text)
    }

    #if os(Linux) || os(Android) || os(Windows)
    // Apple runs Title on its own CPU path and Metal, which these refusals don't go through.
    @Test func aCorruptFileIsUnsupported() throws {
        let path = try Self.directory(cut: 1000).appendingPathComponent(TitleModel.antKernels).path
        #expect { try AntTitle(path: path) } throws: { Self.unsupported($0, containing: "stop lies outside the file") }
        let missing = FileManager.default.temporaryDirectory.appendingPathComponent("title-missing-\(UUID().uuidString).antk").path
        #expect { try AntTitle(path: missing) } throws: { Self.unsupported($0, containing: "not an Ant Kernels file") }
    }

    #if (os(Linux) || os(Windows)) && !MLX
    @Test func titlesThrowsUnsupportedWhenTheFileDoesNotLoad() async throws {
        await #expect { _ = try await Titles(directory: try Self.directory(cut: 1000)) } throws: { Self.unsupported($0, containing: "stop lies outside the file") }
    }
    #endif

    /// Q8C matrices run on Arm and on x86 with AVX2 or newer: on x86_64 with the scalar set (ANT_ISA=scalar stands in for
    /// a CPU without AVX2) Title is unsupported, and loads on every other set.
    @Test func aCPUThatCannotRunTheMatricesIsUnsupported() throws {
        let path = try Self.directory(q8c: true).appendingPathComponent(TitleModel.antKernels).path
        #if arch(x86_64)
        if CPUProfile.current.isa == ANT_ISA_SCALAR {
            #expect { try AntTitle(path: path) } throws: { Self.unsupported($0, containing: "x86 with AVX2") }
            return
        }
        #endif
        _ = try AntTitle(path: path, maxTokens: 4)
    }

    /// A file of another family is unsupported, named as no text decoder.
    @Test func aFileOfAnotherFamilyIsUnsupported() throws {
        final class Other: AntRunner {
            func run(inputs: [String: Tensor], outputs: [String]) throws -> [Tensor] { [] }
            func inputWidth(_ name: String) -> Int? { nil }
        }
        let family: UInt32 = 0x7E52
        AntSession.register(family) { _, _ in Other() }
        var b: [UInt8] = []
        for v in [UInt32(0x4B54_4E41), 3, family, 64, 0, 0] { withUnsafeBytes(of: v.littleEndian) { b += $0 } }
        let path = FileManager.default.temporaryDirectory.appendingPathComponent("title-other-\(UUID().uuidString).antk").path
        try Data(b).write(to: URL(fileURLWithPath: path))
        defer { try? FileManager.default.removeItem(atPath: path) }
        #expect { try AntTitle(path: path) } throws: { Self.unsupported($0, containing: "\(path) is not a text decoder") }
    }
    #endif

    /// A context too small for Title's instructions and its reply is refused, saying so: at load where the load's
    /// self-test writes a card (Android, Linux, Windows), else at the first passage.
    @Test func aContextBelowTheInstructionsIsRefused() throws {
        let path = try Self.directory(positions: 128).appendingPathComponent(TitleModel.antKernels).path
        #expect {
            let engine = try AntTitle(path: path)
            #expect(engine.context == 128)
            try engine.describe("hello")
        } throws: { error in
            guard case InferenceError.runFailed(let m) = error else { return false }
            return m == "Title's instructions exceed the context budget"
        }
    }

    @Test func nonFiniteLogitsAreAnError() throws {
        let engine = try AntTitle(path: try Self.directory(nan: true).appendingPathComponent(TitleModel.antKernels).path, maxTokens: 8)
        #expect { try engine.describe("hello world") } throws: { "\($0)".contains("non-finite logits at step 0") }
    }

    /// The passage, as tokens of the tiny file's tokenizer: `count` of them.
    static func passage(tokens count: Int, _ tokenizer: BPETokenizer) -> String {
        var text = "", n = 0
        while n < count {
            text += ["river ", "stone ", "lamp ", "orbit "][n % 4]
            n = tokenizer.encode(text).count
        }
        while tokenizer.encode(text).count > count { text.removeLast() }
        return text
    }

    /// A passage whose prompt fills Title's 2,048-token context (less the reply's 96 and the start token) reaches the
    /// model whole; one past it is cut to the context.
    @Test func aPassageUpToTheContextReachesTheModelUncut() throws {
        let path = try Self.directory().appendingPathComponent(TitleModel.antKernels).path
        let engine = try AntTitle(path: path)
        let tokenizer = try TextDecoder(path: path).tokenizer
        #expect(engine.context == 2048)
        let budget = 2048 - 96 - 1, frame = tokenizer.encode(Titles.androidPrompt("")).count
        let fits = Self.passage(tokens: budget - frame, tokenizer)
        let prompt = try engine.prompt(for: fits)
        #expect(prompt == Titles.androidPrompt(fits))
        #expect(tokenizer.encode(prompt).count <= budget)
        let long = Self.passage(tokens: budget, tokenizer)
        let cut = try engine.prompt(for: long)
        let frame2 = Titles.androidPrompt("\u{1}").split(separator: "\u{1}", omittingEmptySubsequences: false)
        let kept = cut.dropFirst(frame2[0].count).dropLast(frame2[1].count)
        #expect(cut == Titles.androidPrompt(String(kept)) && kept.count < long.count && long.hasPrefix(kept))
        #expect(tokenizer.encode(cut).count <= budget && tokenizer.encode(cut).count > budget - 8)
        _ = try engine.describe(fits)
    }

    /// The file's positions or the cache's memory budget, when fewer than Title's context, set it.
    @Test func theFileOrTheMemoryBudgetCapsTheContext() throws {
        let small = try AntTitle(path: try Self.directory(positions: 1024).appendingPathComponent(TitleModel.antKernels).path)
        #expect(small.context == 1024)
        let path = try Self.directory().appendingPathComponent(TitleModel.antKernels).path
        let d = try TextDecoder(path: path)
        let perPosition = (d.layers * d.kvHeads * d.headDim * 2 + 2 * d.headDim) * 4
        Self.setEnv("ANT_KV_BUDGET", "\(700 * perPosition)")
        defer { Self.setEnv("ANT_KV_BUDGET", nil) }
        let budgeted = try AntTitle(path: path)
        #expect(budgeted.context == 700)
        _ = try budgeted.describe(String(repeating: "river stone ", count: 400))
    }

    /// Sets or, with nil, removes an environment variable. Windows has no setenv; its _putenv_s removes a variable set
    /// to "", which the settings read as unset either way.
    static func setEnv(_ name: String, _ value: String?) {
        #if os(Windows)
        _ = _putenv_s(name, value ?? "")
        #else
        if let value { setenv(name, value, 1) } else { unsetenv(name) }
        #endif
    }

    /// `unsupported` reaches a binding's host as its own failure kind, which the Kotlin SDK turns into
    /// TitleUnsupportedException; any other error is left to the shared mapping.
    @Test func unsupportedIsItsOwnFailureKind() {
        #expect(TitleError.failure(for: TitleError.unsupported("no AVX2")) == ModelFailure(.unsupported, "Title can't run on this device: no AVX2"))
        #expect(TitleError.failure(for: InferenceError.runFailed("x")) == nil)
        #expect(ModelFailure.Kind.unsupported.rawValue == 6)
    }

    @Test func titleSupportsThePlatformsItsAntKernelsFileRunsOn() {
        #expect(TitleModel.supports(.apple) && TitleModel.supports(.android) && TitleModel.supports(.linux) && TitleModel.supports(.windows))
        #expect(!TitleModel.supports(.web))
    }

    @Test func theAntKernelsFileIsTheRuntimeWhereTitleRunsThem() {
        #expect(TitleModel.runtimeFiles == [.antKernels: ["ant/title.antk"]])
        #expect(TitleModel.distribution.currentFiles == ["ant/title.antk"])
        #expect(!TitleModel.distribution.hasFallback)
    }
}
#endif
