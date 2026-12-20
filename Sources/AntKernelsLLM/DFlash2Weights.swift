import AntKernels
import CAntKernels

public struct DFlash2Shape: Sendable, Equatable {
    public let layers: Int
    public let hidden: Int
    public let heads: Int
    public let kvHeads: Int
    public let headDim: Int
    public let ff: Int
    public let block: Int
    public let nTaps: Int
    public let maskToken: Int
    public let convKernel: Int
    public let convGroup: Int
    public let selRank: Int
    public let selTopK: Int
    public let window: Int
    public let vocab: Int
    public let flags: UInt32

    public var isDFlash2: Bool { (flags & 1) != 0 }
    public var softcapMode: Int { Int((flags >> 1) & 3) }
    public var tapsDirect: Bool { (flags & 8) != 0 }
    public var inputNorm: Bool { (flags & 16) != 0 }
    public func isCausal(_ layer: Int) -> Bool {
        guard layer >= 0 && layer < 8 else { return false }
        return ((flags >> (8 + layer)) & 1) != 0
    }
    public func isSliding(_ layer: Int) -> Bool {
        guard layer >= 0 && layer < 8 else { return false }
        return ((flags >> (16 + layer)) & 1) != 0
    }
}

public final class DFlash2Weights: @unchecked Sendable {
    public static let familyID: UInt32 = 0x8000_00E5

    package struct Layer: @unchecked Sendable {
        package let inNorm: UnsafePointer<Float>
        package let postNorm: UnsafePointer<Float>
        package let qNorm: UnsafePointer<Float>
        package let kNorm: UnsafePointer<Float>
        package let q: AntLLMMatrix
        package let k: AntLLMMatrix
        package let v: AntLLMMatrix
        package let o: AntLLMMatrix
        package let gate: AntLLMMatrix
        package let up: AntLLMMatrix
        package let down: AntLLMMatrix
        package let aconvBase: UnsafePointer<Float>?
        package let aconvProj: AntLLMMatrix?
        package let mconvBase: UnsafePointer<Float>?
        package let mconvProj: AntLLMMatrix?
    }

    public let shape: DFlash2Shape
    public let taps: [Int]
    public let eps: Float
    public let ropeTheta: Float
    public let embedScale: Float
    public let outputMultiplier: Float
    public let softcap: Float
    public let codebookRows: Int
    package let fc: AntLLMMatrix
    package let hiddenNorm: UnsafePointer<Float>
    package let norm: UnsafePointer<Float>
    package let layers: [Layer]
    package let selProj: AntLLMMatrix?
    package let selPred: UnsafePointer<UInt16>?
    package let selSucc: UnsafePointer<UInt16>?
    package let entryOffsets: [Int]
    package let fileBase: UnsafeRawPointer
    package let fileSize: Int
    private let map: UnsafeMutableRawPointer?
    private let owner: AnyObject?

    public init(path: String) throws {
        var size = 0
        guard let m = ant_map(path, &size) else { throw AntKernelsError.open(path) }
        var ok = false
        defer { if !ok { ant_unmap(m, size) } }

        let c = try Container(base: UnsafeRawPointer(m), size: size)
        guard c.family == Self.familyID else {
            throw AntKernelsError.format("\(path) is family 0x\(String(c.family, radix: 16)), expected dflash (0x800000e5)")
        }
        let parsed = try Self.parse(table: c.table)
        self.shape = parsed.shape
        self.taps = parsed.taps
        self.eps = parsed.eps
        self.ropeTheta = parsed.ropeTheta
        self.embedScale = parsed.embedScale
        self.outputMultiplier = parsed.outputMultiplier
        self.softcap = parsed.softcap
        self.codebookRows = parsed.codebookRows
        self.fc = parsed.fc
        self.hiddenNorm = parsed.hiddenNorm
        self.norm = parsed.norm
        self.layers = parsed.layers
        self.selProj = parsed.selProj
        self.selPred = parsed.selPred
        self.selSucc = parsed.selSucc
        self.entryOffsets = c.table.entryOffsets
        self.fileBase = UnsafeRawPointer(m)
        self.fileSize = size
        self.map = m
        self.owner = nil
        ok = true
    }

    init?(bakedIn table: WeightTable, fileBase: UnsafeRawPointer, fileSize: Int, owner: AnyObject) throws {
        guard table.has("dflash.shape") else { return nil }
        let parsed = try Self.parse(table: table)
        self.shape = parsed.shape
        self.taps = parsed.taps
        self.eps = parsed.eps
        self.ropeTheta = parsed.ropeTheta
        self.embedScale = parsed.embedScale
        self.outputMultiplier = parsed.outputMultiplier
        self.softcap = parsed.softcap
        self.codebookRows = parsed.codebookRows
        self.fc = parsed.fc
        self.hiddenNorm = parsed.hiddenNorm
        self.norm = parsed.norm
        self.layers = parsed.layers
        self.selProj = parsed.selProj
        self.selPred = parsed.selPred
        self.selSucc = parsed.selSucc
        self.entryOffsets = table.entryOffsets
        self.fileBase = fileBase
        self.fileSize = fileSize
        self.map = nil
        self.owner = owner
    }

    deinit {
        if let m = map { ant_unmap(m, fileSize) }
    }

    private struct Parsed {
        let shape: DFlash2Shape
        let taps: [Int]
        let eps, ropeTheta, embedScale, outputMultiplier, softcap: Float
        let codebookRows: Int
        let fc: AntLLMMatrix
        let hiddenNorm, norm: UnsafePointer<Float>
        let layers: [Layer]
        let selProj: AntLLMMatrix?
        let selPred, selSucc: UnsafePointer<UInt16>?
    }

    private static func parse(table t: WeightTable) throws -> Parsed {
        let shRaw = try t.raw("dflash.shape", bytes: 16 * 4, alignment: 4).assumingMemoryBound(to: UInt32.self)
        let s = DFlash2Shape(
            layers: Int(shRaw[0]), hidden: Int(shRaw[1]), heads: Int(shRaw[2]), kvHeads: Int(shRaw[3]),
            headDim: Int(shRaw[4]), ff: Int(shRaw[5]), block: Int(shRaw[6]), nTaps: Int(shRaw[7]),
            maskToken: Int(shRaw[8]), convKernel: Int(shRaw[9]), convGroup: Int(shRaw[10]),
            selRank: Int(shRaw[11]), selTopK: Int(shRaw[12]), window: Int(shRaw[13]),
            vocab: Int(shRaw[14]), flags: shRaw[15]
        )
        guard s.layers >= 1, s.layers <= 8, s.hidden > 0, s.hidden % 32 == 0,
              s.heads > 0, s.kvHeads > 0, s.heads % s.kvHeads == 0,
              s.headDim > 0, s.headDim <= 128, s.headDim % 2 == 0, s.ff > 0, s.ff % 32 == 0,
              s.block >= 2, s.block <= 64, s.nTaps >= 1, s.vocab > 0,
              s.maskToken >= 0, s.maskToken < s.vocab, s.window >= 0 else {
            throw AntKernelsError.format("invalid dflash.shape \(s)")
        }
        if s.isDFlash2 {
            guard s.convKernel >= 1, s.convKernel <= s.block,
                  s.convGroup >= 1, s.hidden % s.convGroup == 0,
                  s.selRank >= 1, s.selTopK >= 1, s.selTopK <= 16, s.selTopK <= s.vocab else {
                throw AntKernelsError.format("invalid dflash2 conv/selector shape \(s)")
            }
        }

        let tapsPtr = try t.raw("dflash.taps", bytes: s.nTaps * 4, alignment: 4).assumingMemoryBound(to: UInt32.self)
        let taps = (0..<s.nTaps).map { Int(tapsPtr[$0]) }
        let sc = try t.floats("dflash.scalars", 5)

        let fc = try t.llmMatrix("dflash.fc", rows: s.hidden, cols: s.nTaps * s.hidden)
        let hiddenNorm = try t.floats("dflash.hidden_norm", s.hidden)
        let norm = try t.floats("dflash.norm", s.hidden)

        let qDim = s.heads * s.headDim
        let kvDim = s.kvHeads * s.headDim
        let convRows = s.isDFlash2 ? (2 * s.convKernel * (s.hidden / s.convGroup)) : 0
        var layers: [Layer] = []
        layers.reserveCapacity(s.layers)
        for i in 0..<s.layers {
            let p = "dflash.l\(i)."
            let aBase: UnsafePointer<Float>? = s.isDFlash2 ? try t.floats(p + "aconv.base", 2 * s.convKernel * s.hidden) : nil
            let aProj: AntLLMMatrix? = s.isDFlash2 ? try t.llmMatrix(p + "aconv.proj", rows: convRows, cols: s.hidden) : nil
            let mBase: UnsafePointer<Float>? = s.isDFlash2 ? try t.floats(p + "mconv.base", 2 * s.convKernel * s.hidden) : nil
            let mProj: AntLLMMatrix? = s.isDFlash2 ? try t.llmMatrix(p + "mconv.proj", rows: convRows, cols: s.hidden) : nil
            layers.append(Layer(
                inNorm: try t.floats(p + "in_norm", s.hidden),
                postNorm: try t.floats(p + "post_norm", s.hidden),
                qNorm: try t.floats(p + "q_norm", s.headDim),
                kNorm: try t.floats(p + "k_norm", s.headDim),
                q: try t.llmMatrix(p + "q", rows: qDim, cols: s.hidden),
                k: try t.llmMatrix(p + "k", rows: kvDim, cols: s.hidden),
                v: try t.llmMatrix(p + "v", rows: kvDim, cols: s.hidden),
                o: try t.llmMatrix(p + "o", rows: s.hidden, cols: qDim),
                gate: try t.llmMatrix(p + "gate", rows: s.ff, cols: s.hidden),
                up: try t.llmMatrix(p + "up", rows: s.ff, cols: s.hidden),
                down: try t.llmMatrix(p + "down", rows: s.hidden, cols: s.ff),
                aconvBase: aBase, aconvProj: aProj, mconvBase: mBase, mconvProj: mProj
            ))
        }

        let selProj: AntLLMMatrix?
        let selPred: UnsafePointer<UInt16>?
        let selSucc: UnsafePointer<UInt16>?
        let cbRows: Int
        if s.isDFlash2 {
            selProj = try t.llmMatrix("dflash.sel.proj", rows: s.selRank, cols: s.hidden)
            guard let predBytes = t.size("dflash.sel.pred"), let succBytes = t.size("dflash.sel.succ"),
                  predBytes == succBytes, predBytes > 0, predBytes % (2 * s.selRank) == 0 else {
                throw AntKernelsError.format("dflash.sel.{pred,succ} missing or mis-sized")
            }
            cbRows = predBytes / (2 * s.selRank)
            guard cbRows >= s.vocab else {
                throw AntKernelsError.format("dflash codebook rows \(cbRows) < vocab \(s.vocab)")
            }
            selPred = try t.raw("dflash.sel.pred", bytes: predBytes, alignment: 2).assumingMemoryBound(to: UInt16.self)
            selSucc = try t.raw("dflash.sel.succ", bytes: succBytes, alignment: 2).assumingMemoryBound(to: UInt16.self)
        } else {
            selProj = nil; selPred = nil; selSucc = nil; cbRows = 0
        }

        return Parsed(
            shape: s, taps: taps,
            eps: sc[0], ropeTheta: sc[1], embedScale: sc[2], outputMultiplier: sc[3], softcap: sc[4],
            codebookRows: cbRows, fc: fc, hiddenNorm: hiddenNorm, norm: norm, layers: layers,
            selProj: selProj, selPred: selPred, selSucc: selSucc
        )
    }
}
