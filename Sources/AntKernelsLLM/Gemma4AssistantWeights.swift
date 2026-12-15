import AntKernels
import CAntKernels

public struct Gemma4AssistantShape: Sendable, Equatable {
    public let layers: Int
    public let width: Int
    public let backboneWidth: Int
    public let vocab: Int
    public let heads: Int
    public let kvHeads: Int
    public let slideHeadDim: Int
    public let globalHeadDim: Int
    public let ff: Int
    public let slideWindow: Int
    public let numCentroids: Int
    public let centroidTopK: Int
    public let flags: UInt32

    public var hasOrderedCentroids: Bool { (flags & 1) != 0 && numCentroids > 0 && centroidTopK > 0 }
}

public final class Gemma4AssistantWeights: @unchecked Sendable {
    public static let familyID: UInt32 = 0x8000_00E4

    package struct Layer: @unchecked Sendable {
        package let isGlobal: Bool
        package let headDim: Int
        package let inNorm: UnsafePointer<Float>
        package let postAttNorm: UnsafePointer<Float>
        package let preFFNorm: UnsafePointer<Float>
        package let postFFNorm: UnsafePointer<Float>
        package let qNorm: UnsafePointer<Float>
        package let scalar: Float
        package let q: AntLLMMatrix
        package let o: AntLLMMatrix
        package let gateUp: AntLLMMatrix
        package let down: AntLLMMatrix
    }

    public let shape: Gemma4AssistantShape
    public let eps: Float
    public let slideTheta: Float
    public let globalTheta: Float
    public let globalPartial: Float
    public let preProj: AntLLMMatrix
    public let postProj: AntLLMMatrix
    package let layers: [Layer]
    package let norm: UnsafePointer<Float>
    public let centroids: AntLLMMatrix?
    package let tokenOrdering: UnsafePointer<Int32>?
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
            throw AntKernelsError.format("\(path) is family 0x\(String(c.family, radix: 16)), expected gemma4 assistant (0x800000e4)")
        }
        let parsed = try Self.parse(table: c.table)
        self.shape = parsed.shape
        self.eps = parsed.eps
        self.slideTheta = parsed.slideTheta
        self.globalTheta = parsed.globalTheta
        self.globalPartial = parsed.globalPartial
        self.preProj = parsed.preProj
        self.postProj = parsed.postProj
        self.layers = parsed.layers
        self.norm = parsed.norm
        self.centroids = parsed.centroids
        self.tokenOrdering = parsed.tokenOrdering
        self.lmHead = parsed.lmHead
        self.entryOffsets = c.table.entryOffsets
        self.fileBase = UnsafeRawPointer(m)
        self.fileSize = size
        self.map = m
        ok = true
    }

    init?(bakedIn table: WeightTable, fileBase: UnsafeRawPointer, fileSize: Int) throws {
        guard table.has("g4a.shape") else { return nil }
        let parsed = try Self.parse(table: table)
        self.shape = parsed.shape
        self.eps = parsed.eps
        self.slideTheta = parsed.slideTheta
        self.globalTheta = parsed.globalTheta
        self.globalPartial = parsed.globalPartial
        self.preProj = parsed.preProj
        self.postProj = parsed.postProj
        self.layers = parsed.layers
        self.norm = parsed.norm
        self.centroids = parsed.centroids
        self.tokenOrdering = parsed.tokenOrdering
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
        let shape: Gemma4AssistantShape
        let eps, slideTheta, globalTheta, globalPartial: Float
        let preProj, postProj: AntLLMMatrix
        let layers: [Layer]
        let norm: UnsafePointer<Float>
        let centroids: AntLLMMatrix?
        let tokenOrdering: UnsafePointer<Int32>?
        let lmHead: AntLLMMatrix
    }

    private static func parse(table t: WeightTable) throws -> Parsed {
        let shRaw = try t.raw("g4a.shape", bytes: 16 * 4, alignment: 4).assumingMemoryBound(to: UInt32.self)
        let s = Gemma4AssistantShape(
            layers: Int(shRaw[0]),
            width: Int(shRaw[1]),
            backboneWidth: Int(shRaw[2]),
            vocab: Int(shRaw[3]),
            heads: Int(shRaw[4]),
            kvHeads: Int(shRaw[5]),
            slideHeadDim: Int(shRaw[6]),
            globalHeadDim: Int(shRaw[7]),
            ff: Int(shRaw[8]),
            slideWindow: Int(shRaw[9]),
            numCentroids: Int(shRaw[10]),
            centroidTopK: Int(shRaw[11]),
            flags: shRaw[12]
        )
        guard s.layers > 0, s.width > 0, s.width % 32 == 0,
              s.backboneWidth > 0, s.backboneWidth % 32 == 0,
              s.vocab > 0, s.vocab % 4 == 0,
              s.heads > 0, s.kvHeads > 0, s.heads % s.kvHeads == 0,
              s.slideHeadDim == 256 || s.slideHeadDim == 512,
              s.globalHeadDim == 256 || s.globalHeadDim == 512,
              s.ff > 0, s.ff % 32 == 0 else {
            throw AntKernelsError.format("invalid gemma4 assistant shape \(s)")
        }
        if s.hasOrderedCentroids {
            guard s.numCentroids <= 4096, s.centroidTopK <= 64,
                  s.vocab % s.numCentroids == 0, (s.vocab / s.numCentroids) % 64 == 0 else {
                throw AntKernelsError.format("invalid gemma4 assistant centroid layout \(s.numCentroids)/\(s.centroidTopK)")
            }
        }

        let sc = try t.floats("g4a.scalars", 6)
        let eps = sc[0] > 0 ? sc[0] : 1e-6
        let slideTheta = sc[1] > 0 ? sc[1] : 10000.0
        let globalTheta = sc[2] > 0 ? sc[2] : 1_000_000.0
        let globalPartial = sc[3] > 0 ? sc[3] : 0.25

        let ltPtr = try t.raw("g4a.layer_types", bytes: s.layers, alignment: 1).assumingMemoryBound(to: UInt8.self)
        let preProj = try t.llmMatrix("g4a.pre_proj", rows: s.width, cols: 2 * s.backboneWidth)
        let postProj = try t.llmMatrix("g4a.post_proj", rows: s.backboneWidth, cols: s.width)

        var layers: [Layer] = []
        layers.reserveCapacity(s.layers)
        for i in 0..<s.layers {
            let isGlobal = ltPtr[i] != 0
            let hd = isGlobal ? s.globalHeadDim : s.slideHeadDim
            let qDim = s.heads * hd
            let scalarPtr = try t.floats("g4a.l\(i).scalar", 1)
            layers.append(Layer(
                isGlobal: isGlobal,
                headDim: hd,
                inNorm: try t.floats("g4a.l\(i).in_norm", s.width),
                postAttNorm: try t.floats("g4a.l\(i).post_att_norm", s.width),
                preFFNorm: try t.floats("g4a.l\(i).pre_ff_norm", s.width),
                postFFNorm: try t.floats("g4a.l\(i).post_ff_norm", s.width),
                qNorm: try t.floats("g4a.l\(i).q_norm", hd),
                scalar: scalarPtr[0],
                q: try t.llmMatrix("g4a.l\(i).q", rows: qDim, cols: s.width),
                o: try t.llmMatrix("g4a.l\(i).o", rows: s.width, cols: qDim),
                gateUp: try t.llmMatrix("g4a.l\(i).gate_up", rows: 2 * s.ff, cols: s.width),
                down: try t.llmMatrix("g4a.l\(i).down", rows: s.width, cols: s.ff)
            ))
        }

        let norm = try t.floats("g4a.norm", s.width)
        let centroids: AntLLMMatrix? = s.hasOrderedCentroids
            ? try t.llmMatrix("g4a.centroids", rows: s.numCentroids, cols: s.width)
            : nil
        let tokenOrdering: UnsafePointer<Int32>? = s.hasOrderedCentroids
            ? try t.raw("g4a.token_ordering", bytes: s.vocab * 4, alignment: 4).assumingMemoryBound(to: Int32.self)
            : nil
        let lmHead = try t.llmMatrix("g4a.lm_head", rows: s.vocab, cols: s.width)

        return Parsed(
            shape: s, eps: eps, slideTheta: slideTheta, globalTheta: globalTheta, globalPartial: globalPartial,
            preProj: preProj, postProj: postProj, layers: layers, norm: norm,
            centroids: centroids, tokenOrdering: tokenOrdering, lmHead: lmHead
        )
    }
}
