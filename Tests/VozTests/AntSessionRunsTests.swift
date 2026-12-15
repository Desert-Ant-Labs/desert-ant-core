#if canImport(AntKernels) && (os(Linux) || os(Android)) && (arch(arm64) || arch(x86_64))
import AntKernels
import Foundation
import Testing
@testable import Inference

/// One session shared by several callers gives each the result it would get alone, mels with no frames are refused,
/// and a decode step refuses lanes its buffers can't hold. Needs `ant/encoder.antk` in VOZ_MODEL_DIR.
@Suite(.serialized) struct AntSessionRunsTests {
    static var path: String? {
        ProcessInfo.processInfo.environment["VOZ_MODEL_DIR"].map { $0 + "/ant/encoder.antk" }
    }

    @Test(.enabled(if: path != nil)) func callersSharingASessionGetTheirOwnFrames() async throws {
        let session = try AntSession(modelPath: Self.path!)
        let M = try #require(session.inputWidth("mels"))
        func mels(_ seed: Int) -> Tensor {
            Tensor(float32: (0..<(400 * M)).map { Float(($0 * 31 + seed * 17) % 97) / 97 - 0.5 }, shape: [400, M])
        }
        func encode(_ seed: Int) throws -> [Float] {
            try session.runSync(inputs: ["mels": mels(seed), "keys": Tensor(int32: [1 << 20], shape: [1])], outputs: ["frames"])[0].float32Values!
        }
        let alone = try (0..<4).map(encode)
        let together = try await withThrowingTaskGroup(of: (Int, [Float]).self) { group in
            for seed in 0..<4 { group.addTask { (seed, try encode(seed)) } }
            var out = [[Float]](repeating: [], count: 4)
            for try await (seed, frames) in group { out[seed] = frames }
            return out
        }
        #expect(together == alone)
    }

    @Test(.enabled(if: path != nil)) func aFreshSessionRefusesMelsWithNoFrames() throws {
        let session = try AntSession(modelPath: Self.path!)
        let M = try #require(session.inputWidth("mels"))
        #expect {
            try session.runSync(inputs: ["mels": Tensor(float32: [], shape: [0, M]), "keys": Tensor(int32: [1], shape: [1])], outputs: ["frames"])
        } throws: { error in
            guard case InferenceError.invalidTensor = error else { return false }
            return true
        }
    }

    @Test(.enabled(if: path != nil)) func aDecodeStepDoesNotDependOnAnotherCallersStep() throws {
        let session = try AntSession(modelPath: Self.path!)
        let H = try #require(session.dimensions["hidden"])
        let L = min(12, try #require(session.dimensions["lanes"]))
        func values(_ shape: [Int], _ seed: Int) -> Tensor {
            Tensor(float32: (0..<shape.reduce(1, *)).map { Float(($0 * 37 + seed * 11) % 89) / 89 - 0.5 }, shape: shape)
        }
        func step(_ seed: Int, firstLane: Int) throws -> [[Float]] {
            let embed = values([L, H], seed), first = values([L, H], firstLane)
            var e = embed.float32Values!
            e.replaceSubrange(0..<H, with: first.float32Values![0..<H])
            return try session.runSync(inputs: ["lanes": Tensor(int32: (0..<Int32(L)).map { $0 }, shape: [L]), "embed": Tensor(float32: e, shape: [L, H]),
                                                "enc": values([L, H], seed + 1), "h": values([L, 2, H], seed + 2), "c": values([L, 2, H], seed + 3)],
                                       outputs: ["logits", "h", "c"]).map { $0.float32Values! }
        }
        _ = try step(1, firstLane: 1)
        let alone = try step(1, firstLane: 5)
        _ = try step(1, firstLane: 1)
        _ = try step(9, firstLane: 9)
        let afterAnother = try step(1, firstLane: 5)
        #expect(afterAnother == alone)
    }

    @Test(.enabled(if: path != nil), arguments: [[0, 0], [0, 1, 2], [2]])
    func aDecodeStepRefusesLanesItCannotHold(_ lanes: [Int32]) throws {
        let session = try AntSession(modelPath: Self.path!)
        let H = try #require(session.dimensions["hidden"])
        let L = 2
        func zeros(_ shape: [Int]) -> Tensor { Tensor(float32: [Float](repeating: 0, count: shape.reduce(1, *)), shape: shape) }
        #expect(throws: InferenceError.self) {
            try session.runSync(inputs: ["lanes": Tensor(int32: lanes, shape: [lanes.count]), "embed": zeros([L, H]), "enc": zeros([L, H]),
                                         "h": zeros([L, 2, H]), "c": zeros([L, 2, H])],
                                outputs: ["logits", "h", "c"])
        }
    }
}
#endif
