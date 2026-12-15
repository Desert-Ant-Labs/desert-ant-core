#if canImport(AntKernels) && (os(Linux) || os(Android)) && (arch(arm64) || arch(x86_64))
import AntKernels
import Foundation
import Synchronization
import Testing
@testable import Inference
@testable import Voz

/// Tiny and full inputs run at the same time, on one session and on sessions opened meanwhile, give what each gives
/// alone, while another task opens sessions whose runner breaks every result: a runner swapped in for one task's
/// sessions reaches no other session. Needs `ant/encoder.antk` and the Voz bundle in VOZ_MODEL_DIR.
@Suite(.serialized) struct ConcurrentEncodesTests {
    static let directory = ProcessInfo.processInfo.environment["VOZ_MODEL_DIR"]
    static let rounds = 8

    final class NaNRunner: AntRunner {
        let inner: any AntRunner
        init(_ inner: any AntRunner) { self.inner = inner }
        func run(inputs: [String: Tensor], outputs: [String]) throws -> [Tensor] {
            var out = try inner.run(inputs: inputs, outputs: outputs)
            if outputs == ["frames"], var v = out[0].float32Values {
                v[0] = .nan
                out[0] = Tensor(float32: v, shape: out[0].shape)
            }
            return out
        }
        func inputWidth(_ name: String) -> Int? { inner.inputWidth(name) }
        var dimensions: [String: Int] { inner.dimensions }
    }

    final class Stop: Sendable {
        let flag = Atomic<Bool>(false), broken = Atomic<Int>(0)
        var stopped: Bool { flag.load(ordering: .acquiring) }
        func stop() { flag.store(true, ordering: .releasing) }
        /// Returns once the broken runner has opened a session, so a session opened after it is opened beside the swap.
        func swapIsLive() async { while broken.load(ordering: .acquiring) == 0, !Task.isCancelled { await Task.yield() } }
    }

    static func mels(_ n: Int, _ width: Int) -> Tensor {
        Tensor(float32: (0..<(n * width)).map { Float(($0 * 31 + n * 17) % 97) / 97 - 0.5 }, shape: [n, width])
    }

    static func encode(_ session: AntSession, _ n: Int, _ width: Int) throws -> [Float] {
        try session.runSync(inputs: ["mels": mels(n, width), "keys": Tensor(int32: [1 << 20], shape: [1])], outputs: ["frames"])[0].float32Values!
    }

    /// Opens sessions on the broken runner until `stop` or cancellation, and checks each one is broken, so the swap is live
    /// throughout. They share `base`'s weights: a session of its own holds them all, and a loop of those runs out of memory.
    static func breakSessions(sharing base: AntSession, path: String, width: Int, until stop: Stop) async throws {
        try await AntSession.with(AntFamily.conformer.rawValue, { NaNRunner(try ConformerRunner(path: $0, options: $1)) }) {
            var opened = 0
            while (!stop.stopped && !Task.isCancelled) || opened == 0 {
                let broken = try AntSession(modelPath: path, options: AntOptions(sharing: base))
                let frames = try encode(broken, 1, width)
                #expect(!frames.allSatisfy { $0.isFinite })
                opened += 1
                stop.broken.add(1, ordering: .releasing)
                await Task.yield()
            }
        }
    }

    /// Mel lengths from one frame (a single sample) up past a 15s window, alone and then all at once.
    @Test(.enabled(if: directory != nil)) func encodesAtTheSameTimeGetWhatTheyGetAlone() async throws {
        let path = Self.directory! + "/ant/encoder.antk"
        let base = try AntSession(modelPath: path)
        let M = try #require(base.inputWidth("mels"))
        let lengths = [1, 2, 3, 8, 9, 17, 400, 1501]
        let alone = try lengths.map { try Self.encode(base, $0, M) }
        for (n, frames) in zip(lengths, alone) { #expect(frames.allSatisfy { $0.isFinite }, "\(n) mel frames alone") }
        let stop = Stop()
        try await withThrowingTaskGroup(of: Void.self) { group in
            group.addTask {
                for _ in 0..<Self.rounds {
                    try await withThrowingTaskGroup(of: (Int, [Float]).self) { callers in
                        for i in lengths.indices { callers.addTask { (i, try Self.encode(base, lengths[i], M)) } }
                        for try await (i, frames) in callers { #expect(frames == alone[i], "\(lengths[i]) mel frames on the shared session") }
                    }
                }
            }
            group.addTask {
                await stop.swapIsLive()
                for _ in 0..<Self.rounds {
                    let sessions = try (0..<2).map { _ in try AntSession(modelPath: path, options: AntOptions(sharing: base)) }
                    try await withThrowingTaskGroup(of: (Int, [Float]).self) { callers in
                        for session in sessions { for i in lengths.indices { callers.addTask { (i, try Self.encode(session, lengths[i], M)) } } }
                        for try await (i, frames) in callers { #expect(frames == alone[i], "\(lengths[i]) mel frames on a session opened meanwhile") }
                    }
                }
            }
            group.addTask { try await Self.breakSessions(sharing: base, path: path, width: M, until: stop) }
            try await group.next()
            try await group.next()
            stop.stop()
            try await group.waitForAll()
        }
    }

    /// Voz on 1, 2, 80, 159 and 161 samples and on 3s of audio, alone and then from several callers at once, on a Voz
    /// opened beside the swap. One Voz: each holds its own weights, and the sessions above cover several.
    @Test(.enabled(if: directory != nil)) func transcriptionsAtTheSameTimeGetWhatTheyGetAlone() async throws {
        let model = URL(fileURLWithPath: Self.directory!)
        let path = Self.directory! + "/ant/encoder.antk"
        let base = try AntSession(modelPath: path)
        let M = try #require(base.inputWidth("mels"))
        let counts = [1, 2, 80, 159, 161, 48_000]
        @Sendable func audio(_ count: Int) -> [Float] {
            var seed: UInt64 = 0x9E37_79B9_7F4A_7C15 &+ UInt64(count)
            return (0..<count).map { i in
                seed = seed &* 6_364_136_223_846_793_005 &+ 1_442_695_040_888_963_407
                return 0.1 * sin(Float(i) * 0.07) + Float(Int64(bitPattern: seed >> 11) % 1000) * 1e-5
            }
        }
        let stop = Stop()
        try await withThrowingTaskGroup(of: Void.self) { group in
            group.addTask {
                await stop.swapIsLive()
                let voz = try Voz(modelDirectory: model)
                var results: [(String, [Word])] = []
                for count in counts {
                    let r = try await voz.transcribe(samples: audio(count))
                    results.append((r.text, r.words))
                }
                let alone = results
                for _ in 0..<Self.rounds {
                    try await withThrowingTaskGroup(of: (Int, String, [Word]).self) { callers in
                        for i in counts.indices { callers.addTask { let r = try await voz.transcribe(samples: audio(counts[i])); return (i, r.text, r.words) } }
                        for try await (i, text, words) in callers {
                            #expect(text == alone[i].0 && words == alone[i].1, "\(counts[i]) samples, several callers at once")
                        }
                    }
                }
            }
            group.addTask { try await Self.breakSessions(sharing: base, path: path, width: M, until: stop) }
            try await group.next()
            stop.stop()
            try await group.waitForAll()
        }
    }
}
#endif
