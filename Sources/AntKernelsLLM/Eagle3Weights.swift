import AntKernels
import CAntKernels

public enum Eagle3SpeculativeMode: Sendable, Equatable {
    case auto
    case off
    case chain(Int)
    case tree(Int)
}

public struct Eagle3Stats: Sendable, Equatable {
    public let verifyRounds: Int
    public let draftProposed: Int
    public let draftAccepted: Int
    public let totalEmitted: Int

    public var meanAcceptedPerRound: Double {
        verifyRounds > 0 ? Double(totalEmitted) / Double(verifyRounds) : 0.0
    }

    public init(verifyRounds: Int, draftProposed: Int, draftAccepted: Int, totalEmitted: Int) {
        self.verifyRounds = verifyRounds
        self.draftProposed = draftProposed
        self.draftAccepted = draftAccepted
        self.totalEmitted = totalEmitted
    }
}

public struct Eagle3Shape: Sendable, Equatable {
    public let width: Int
    public let heads: Int
    public let kvHeads: Int
    public let headDim: Int
    public let ff: Int
    public let draftVocab: Int
    public let targetVocab: Int
    public let maxPositions: Int
    public let auxLayer0: Int
    public let auxLayer1: Int
    public let auxLayer2: Int
    public let flags: UInt32

    public var normBeforeFC: Bool { (flags & 1) != 0 }
    public var normBeforeResidual: Bool { (flags & 2) != 0 }
    public var hasD2T: Bool { (flags & 4) != 0 }
    public var normOutput: Bool { (flags & 8) != 0 }
    public var auxLayers: [Int] { [auxLayer0, auxLayer1, auxLayer2] }
}

public final class Eagle3Weights: @unchecked Sendable {
    public static let familyID: UInt32 = 0x8000_00E3

    public let shape: Eagle3Shape
    public let eps: Float
    public let ropeTheta: Float
    public let ropeMscale: Float
    package let inputNorm: UnsafePointer<Float>?
    package let inNorm: UnsafePointer<Float>
    package let hiddenNorm: UnsafePointer<Float>
    package let postNorm: UnsafePointer<Float>
    package let norm: UnsafePointer<Float>
    package let d2t: UnsafePointer<Int32>?
    public let fc: AntLLMMatrix
    public let qkv: AntLLMMatrix
    public let o: AntLLMMatrix
    public let gateUp: AntLLMMatrix
    public let down: AntLLMMatrix
    public let lmHead: AntLLMMatrix
    package let entryOffsets: [Int]
    package let fileBase: UnsafeRawPointer
    package let fileSize: Int
    private let map: UnsafeMutableRawPointer?

    public init(path: String) throws {
        var size = 0
        guard let m = ant_map(path, &size) else { throw AntKernelsError.open(path) }
        var ok = false
        defer { if !ok { ant_unmap(m, size) } }

        let c = try Container(base: UnsafeRawPointer(m), size: size)
        guard c.family == Self.familyID else {
            throw AntKernelsError.format("\(path) is family 0x\(String(c.family, radix: 16)), expected eagle3 (0x800000e3)")
        }
        let parsed = try Self.parse(table: c.table)
        self.shape = parsed.shape
        self.eps = parsed.eps
        self.ropeTheta = parsed.ropeTheta
        self.ropeMscale = parsed.ropeMscale
        self.inputNorm = parsed.inputNorm
        self.inNorm = parsed.inNorm
        self.hiddenNorm = parsed.hiddenNorm
        self.postNorm = parsed.postNorm
        self.norm = parsed.norm
        self.d2t = parsed.d2t
        self.fc = parsed.fc
        self.qkv = parsed.qkv
        self.o = parsed.o
        self.gateUp = parsed.gateUp
        self.down = parsed.down
        self.lmHead = parsed.lmHead
        self.entryOffsets = c.table.entryOffsets
        self.fileBase = UnsafeRawPointer(m)
        self.fileSize = size
        self.map = m
        ok = true
    }

    init?(bakedIn table: WeightTable, fileBase: UnsafeRawPointer, fileSize: Int) throws {
        guard table.has("eagle3.shape") else { return nil }
        let parsed = try Self.parse(table: table)
        self.shape = parsed.shape
        self.eps = parsed.eps
        self.ropeTheta = parsed.ropeTheta
        self.ropeMscale = parsed.ropeMscale
        self.inputNorm = parsed.inputNorm
        self.inNorm = parsed.inNorm
        self.hiddenNorm = parsed.hiddenNorm
        self.postNorm = parsed.postNorm
        self.norm = parsed.norm
        self.d2t = parsed.d2t
        self.fc = parsed.fc
        self.qkv = parsed.qkv
        self.o = parsed.o
        self.gateUp = parsed.gateUp
        self.down = parsed.down
        self.lmHead = parsed.lmHead
        self.entryOffsets = table.entryOffsets
        self.fileBase = fileBase
        self.fileSize = fileSize
        self.map = nil
    }

    deinit {
        if let map {
            ant_unmap(map, fileSize)
        }
    }

    private struct Parsed {
        let shape: Eagle3Shape
        let eps: Float
        let ropeTheta: Float
        let ropeMscale: Float
        let inputNorm: UnsafePointer<Float>?
        let inNorm: UnsafePointer<Float>
        let hiddenNorm: UnsafePointer<Float>
        let postNorm: UnsafePointer<Float>
        let norm: UnsafePointer<Float>
        let d2t: UnsafePointer<Int32>?
        let fc, qkv, o, gateUp, down, lmHead: AntLLMMatrix
    }

    private static func parse(table t: WeightTable) throws -> Parsed {
        let shRaw = try t.raw("eagle3.shape", bytes: 16 * 4, alignment: 4).assumingMemoryBound(to: UInt32.self)
        let s = Eagle3Shape(
            width: Int(shRaw[0]),
            heads: Int(shRaw[1]),
            kvHeads: Int(shRaw[2]),
            headDim: Int(shRaw[3]),
            ff: Int(shRaw[4]),
            draftVocab: Int(shRaw[5]),
            targetVocab: Int(shRaw[6]),
            maxPositions: Int(shRaw[7]),
            auxLayer0: Int(shRaw[8]),
            auxLayer1: Int(shRaw[9]),
            auxLayer2: Int(shRaw[10]),
            flags: shRaw[11]
        )
        guard s.width > 0, s.width % 32 == 0,
              s.heads > 0, s.kvHeads > 0, s.heads % s.kvHeads == 0,
              s.headDim > 0, s.headDim % 2 == 0, s.headDim <= 256,
              s.ff > 0, s.ff % 32 == 0,
              s.draftVocab > 0, s.draftVocab % 4 == 0,
              s.targetVocab > 0 else {
            throw AntKernelsError.format("invalid eagle3 shape \(s)")
        }

        let sc = try t.floats("eagle3.scalars", 4)
        let eps = sc[0] > 0 ? sc[0] : 1e-5
        let ropeTheta = sc[1] > 0 ? sc[1] : 500000.0
        let ropeMscale = sc[2] > 0 ? sc[2] : 1.0

        let inputNorm: UnsafePointer<Float>? = s.normBeforeFC ? try t.floats("eagle3.input_norm", 3 * s.width) : nil
        let inNorm = try t.floats("eagle3.l0.in_norm", s.width)
        let hiddenNorm = try t.floats("eagle3.l0.hidden_norm", s.width)
        let postNorm = try t.floats("eagle3.l0.post_norm", s.width)
        let norm = try t.floats("eagle3.norm", s.width)
        let d2t: UnsafePointer<Int32>? = s.hasD2T
            ? try t.raw("eagle3.d2t", bytes: s.draftVocab * 4, alignment: 4).assumingMemoryBound(to: Int32.self)
            : nil

        let qkvRows = (s.heads + 2 * s.kvHeads) * s.headDim
        let qDim = s.heads * s.headDim
        let fc = try t.llmMatrix("eagle3.fc", rows: s.width, cols: 3 * s.width)
        let qkv = try t.llmMatrix("eagle3.l0.qkv", rows: qkvRows, cols: 2 * s.width)
        let o = try t.llmMatrix("eagle3.l0.o", rows: s.width, cols: qDim)
        let gateUp = try t.llmMatrix("eagle3.l0.gate_up", rows: 2 * s.ff, cols: s.width)
        let down = try t.llmMatrix("eagle3.l0.down", rows: s.width, cols: s.ff)
        let lmHead = try t.llmMatrix("eagle3.lm_head", rows: s.draftVocab, cols: s.width)

        return Parsed(
            shape: s, eps: eps, ropeTheta: ropeTheta, ropeMscale: ropeMscale,
            inputNorm: inputNorm, inNorm: inNorm, hiddenNorm: hiddenNorm,
            postNorm: postNorm, norm: norm, d2t: d2t,
            fc: fc, qkv: qkv, o: o, gateUp: gateUp, down: down, lmHead: lmHead
        )
    }
}
