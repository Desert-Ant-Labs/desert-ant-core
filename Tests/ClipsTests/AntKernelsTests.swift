#if canImport(AntKernels) && (os(Linux) || os(Android) || (os(Windows) && arch(x86_64))) && (arch(arm64) || arch(x86_64))
import AntKernels
import CAntKernels
import Foundation
import Testing
@testable import Inference
@testable import ModelStore
@_spi(ClipBindings) @testable import Clips

/// One Ant Kernels session runs both halves of Clips, with no other runtime beside it: a failed self-test, a corrupt
/// file or a value that isn't finite is `ClipError.unsupported`.
@Suite(.serialized) struct AntKernelsTests {
    final class NaNRunner: AntRunner {
        let inner: any AntRunner
        nonisolated(unsafe) static var runs = 0
        init(_ inner: any AntRunner) { self.inner = inner }
        func run(inputs: [String: Tensor], outputs: [String]) throws -> [Tensor] {
            var out = try inner.run(inputs: inputs, outputs: outputs)
            if outputs == ["score"], var v = out[0].float32Values {
                Self.runs += 1
                v[0] = .nan
                out[0] = Tensor(float32: v, shape: out[0].shape)
            }
            return out
        }
        func inputWidth(_ name: String) -> Int? { inner.inputWidth(name) }
        var dimensions: [String: Int] { inner.dimensions }
        func pinned<T>(_ body: () throws -> T) rethrows -> T { try inner.pinned(body) }
    }

    @Test func oneSessionRunsBothHalves() async throws {
        let assets = try await ModelAssets.clip(files: try Self.directory(file: Self.encoder()), computeUnits: .cpuOnly)
        #expect(assets.selector is LicensedSession && assets.select == ClipModel.antSelector && assets.score == ClipModel.antScorer)
        #expect(assets.selector.inputWidth("ids") == 14, "the file's 16 positions start at 2")
        let ids = Tensor(int32: [Int32](repeating: 5, count: 16 * 16), shape: [16, 16])
        let mask = Tensor(int32: (0..<(16 * 16)).map { $0 % 16 < 6 ? 1 : 0 }, shape: [16, 16])
        let selected = try await assets.selector.run(inputs: ["ids": ids, "mask": mask, "disc": Tensor(float32: [Float](repeating: 0.5, count: 80),
                                                                                                        shape: [16, 5])],
                                                     outputs: ["saliency", "start_p", "end_p"], deviceId: nil)
        #expect(selected.map(\.shape) == [[16], [16], [16]])
        let scored = try await assets.scorer.run(inputs: ["ids": ids, "mask": mask], outputs: ["score"], deviceId: nil)
        #expect(scored.first?.shape == [16] && scored[0].float32Values!.allSatisfy(\.isFinite))
    }

    static func unsupported(_ error: any Error, containing text: String) -> Bool {
        guard case ClipError.unsupported(let m) = error else { return false }
        return text.isEmpty || m.contains(text)
    }

    @Test func aFailedSelfTestIsUnsupported() async throws {
        var broken = ant_kernels_for(ant_cpu_isa())!.pointee
        broken.gelu = { _, _ in }
        try await SelfTestKernels.with(broken) {
            #expect(kernelSelfTest()?.contains("gelu") == true)
            let files = try Self.directory(file: Self.encoder())
            await #expect { _ = try await ModelAssets.clip(files: files, computeUnits: .cpuOnly) } throws: {
                Self.unsupported($0, containing: "self-test failed")
            }
        }
    }

    @Test func aCorruptFileIsUnsupported() async throws {
        var bytes = Self.encoder()
        bytes.removeLast(100)
        let files = try Self.directory(file: bytes)
        await #expect { _ = try await ModelAssets.clip(files: files, computeUnits: .cpuOnly) } throws: {
            Self.unsupported($0, containing: "lies outside the file")
        }
    }

    @Test func noFileIsModelNotFound() async throws {
        let files = try Self.directory(file: Self.encoder())
        try FileManager.default.removeItem(atPath: files.path(ClipModel.antKernels))
        await #expect(throws: ClipError.modelNotFound) { _ = try await ModelAssets.clip(files: files, computeUnits: .cpuOnly) }
    }

    /// The Ant Kernels' file is the only one Clips downloads on the platforms they run it on.
    @Test func theAntKernelsFileHasNoFallback() {
        #expect(ClipModel.files[.linux] == nil && ClipModel.files[.android] == nil)
        #expect(ClipModel.distribution.currentFiles == ClipModel.runtimeFiles[.antKernels])
        #expect(!ClipModel.distribution.hasFallback)
        #expect(ClipModel.supports(.linux) && ClipModel.supports(.android) && ClipModel.supports(.windows))
    }

    /// A score that isn't finite is unsupported, on every call: the sessions' inputs are token ids, so the kernels are
    /// what's wrong.
    @Test func aNonFiniteScoreIsUnsupported() async throws {
        let files = try Self.directory(file: Self.encoder())
        let assets = try await AntSession.with(AntFamily.text.rawValue, { NaNRunner(try TextRunner(path: $0, options: $1)) }) {
            try await ModelAssets.clip(files: files, computeUnits: .cpuOnly)
        }
        let model = try Model(assets: assets)
        NaNRunner.runs = 0
        for _ in 0..<2 {
            await #expect { _ = try await model.clips(in: Self.transcript, limit: 4) } throws: {
                Self.unsupported($0, containing: "the Ant Kernels' scorer computed a value that isn't finite")
            }
        }
        #expect(NaNRunner.runs == 2)
    }

    /// Callers sharing one text session get each run's own outputs: the runner serializes runs over its buffers.
    @Test func concurrentRunsOnOneSessionGetTheirOwnOutputs() async throws {
        let session = try AntSession(modelPath: try Self.directory(file: Self.encoder()).path(ClipModel.antKernels))
        @Sendable func inputs(_ seed: Int) -> [String: Tensor] {
            let ids = (0..<(16 * 16)).map { Int32(($0 * 7 + seed) % 8) }
            let mask = (0..<(16 * 16)).map { Int32($0 % 16 < 4 + (seed + $0 / 16) % 12 ? 1 : 0) }
            return ["ids": Tensor(int32: ids, shape: [16, 16]), "mask": Tensor(int32: mask, shape: [16, 16])]
        }
        let seeds = Array(0..<8)
        var want: [Int: [Float]] = [:]
        for seed in seeds { want[seed] = try session.runSync(inputs: inputs(seed), outputs: ["score"])[0].float32Values }
        try await withThrowingTaskGroup(of: (Int, [Float]?).self) { group in
            for round in 0..<12 {
                for seed in seeds {
                    group.addTask { (seed, try session.runSync(inputs: inputs(seed), outputs: ["score"])[0].float32Values) }
                }
                _ = round
            }
            for try await (seed, got) in group { #expect(got == want[seed], "seed \(seed)") }
        }
    }

    /// A batch whose every mask value is 0 computes no token, on a fresh model too: each output is the heads over
    /// zeros, and nothing reads the hidden states never written.
    @Test func aFullyMaskedBatchOnAFreshModelGivesTheHeadsOfZeros() async throws {
        let session = try AntSession(modelPath: try Self.directory(file: Self.encoder()).path(ClipModel.antKernels))
        let ids = Tensor(int32: [Int32](repeating: 5, count: 16 * 16), shape: [16, 16])
        let none = Tensor(int32: [Int32](repeating: 0, count: 16 * 16), shape: [16, 16])
        let empty = try session.runSync(inputs: ["ids": ids, "mask": none], outputs: ["score"])[0].float32Values!
        #expect(empty.count == 16 && empty.allSatisfy { $0 == empty[0] && $0.isFinite })
        let oneEmpty = (0..<(16 * 16)).map { Int32($0 >= 16 && $0 % 16 < 6 ? 1 : 0) }
        let mixed = try session.runSync(inputs: ["ids": ids, "mask": Tensor(int32: oneEmpty, shape: [16, 16])], outputs: ["score"])[0]
        #expect(mixed.float32Values![0] == empty[0])
    }

    /// Synthetic: a talk about keeping bees, written for this test.
    static let transcript = [
        "Welcome back to the show, today we are talking about keeping bees in a city.",
        "I started with one hive on a flat roof about six years ago.",
        "Most people think you need a garden, but you really need flowers within three kilometres.",
        "The first summer I lost the whole colony to mites.",
        "That was the moment I learned that inspections matter more than equipment.",
        "So what does an inspection actually look like?",
        "You open the hive, you lift each frame, and you look for eggs, larvae and the queen.",
        "If you see eggs, the queen was there in the last three days.",
        "Here is the thing nobody tells you: the bees are calmer on warm afternoons.",
        "My neighbours were worried at first, and now they ask for honey every autumn.",
        "We harvested twenty kilograms last year from two hives.",
        "The biggest mistake is taking too much honey before winter.",
        "Leave them at least fifteen kilograms, or feed them sugar syrup.",
        "If you remember one thing from today, check for mites every month.",
        "Thanks for listening, and see you next week.",
    ]

    static func directory(file: [UInt8]) throws -> StoredModel {
        let root = FileManager.default.temporaryDirectory.appendingPathComponent("clips-ant-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: root.appendingPathComponent("ant"), withIntermediateDirectories: true)
        try Data(file).write(to: root.appendingPathComponent(ClipModel.antKernels))
        try Data(syntheticVocab()).write(to: root.appendingPathComponent(ClipModel.tokenizer))
        return try StoredModel.platformLocal(rootPath: root.path)
    }

    /// A text file Clips' sessions take: one layer of width 32 (two heads) over 8 token ids, `select` (ids, mask and
    /// disc [5] to saliency, start_p and end_p) and `score` (ids and mask to score), every matrix int8 at one scale.
    static func encoder() -> [UInt8] {
        func le<T: FixedWidthInteger>(_ v: T) -> [UInt8] { withUnsafeBytes(of: v.littleEndian) { Array($0) } }
        func floats(_ n: Int, _ v: Float) -> [UInt8] { (0..<n).flatMap { _ in le(v.bitPattern) } }
        func ints(_ v: [Int]) -> [UInt8] { v.flatMap { le(Int32($0)) } }
        let W = 32, FF = 32, P = 16
        var entries: [(String, [UInt8])] = []
        func matrix(_ name: String, _ rows: Int, _ cols: Int) {
            entries.append((name + ".codes", (0..<(rows * cols)).map { UInt8(truncatingIfNeeded: $0 % 7 - 3) }))
            entries.append((name + ".scales", (0..<(rows * cols / 32)).flatMap { _ in le(UInt16(0x2000)) }))
        }
        func norm(_ name: String) { entries += [(name + ".w", floats(W, 1)), (name + ".b", floats(W, 0))] }
        entries.append(("shape", [1, W, 2, FF, 8, P, 1, 2, 0, 0, 6, 2, 4].flatMap { le(UInt32($0)) }))
        entries.append(("params", floats(1, 1e-5) + floats(1, 0.25)))
        entries.append(("names", Array("select\ndisc\nsaliency\nstart_p\nend_p\nscore\nscore".utf8)))
        matrix("embed.tokens", 8, W)
        entries.append(("embed.positions", (0..<(P * W)).flatMap { le((Float($0 % 5) * 0.1).bitPattern) }))
        norm("embed.norm")
        for (n, r, c) in [("qkv", 3 * W, W), ("o", W, W), ("up", FF, W), ("down", W, FF)] {
            matrix("l0." + n, r, c)
            entries.append(("l0.\(n).b", floats(r, 0.01)))
        }
        norm("l0.norm1"); norm("l0.norm2")
        entries.append(("functions", ints([0, 16, 0, 4, 1, 5, 0, 3, 5, 16, 4, 2, -1, 0, 3, 1])))
        entries.append(("ops", ints([1, 0, 1, 0, W + 5, 0, 0, 0, 2, 1, 2, 0, 1, W + 5, 0, 0, 2, 1, 3, 2, 1, W + 5, 0, 0, 2, 1, 4, 2, 1, W + 5, 0, 0,
                                     1, 0, 1, 0, W, 0, 0, 0, 2, 1, 2, 0, 1, W, 0, 0])))
        entries.append(("outputs", ints([2, 2, 0, 0, 3, 3, 0, 0, 4, 4, 0, 0, 6, 2, 0, 0])))
        for (i, cols) in [(1, 64), (2, 64), (3, 64), (5, 32)] {
            matrix("op\(i)", 4, cols)
            entries.append(("op\(i).b", floats(1, 0.1)))
        }
        let tableEnd = 24 + entries.reduce(0) { $0 + 2 + $1.0.utf8.count + 16 }
        var at = (tableEnd + 63) / 64 * 64, offsets: [Int] = []
        for (_, b) in entries { offsets.append(at); at = (at + b.count + 63) / 64 * 64 }
        var out = [0x4B54_4E41, 3, 3, 64, entries.count, 0].flatMap { le(UInt32($0)) }
        for ((name, b), o) in zip(entries, offsets) { out += le(UInt16(name.utf8.count)) + Array(name.utf8) + le(UInt64(o)) + le(UInt64(b.count)) }
        out += [UInt8](repeating: 0, count: at - out.count)
        for ((_, b), o) in zip(entries, offsets) { out.replaceSubrange(o..<(o + b.count), with: b) }
        return out
    }
}
#endif
