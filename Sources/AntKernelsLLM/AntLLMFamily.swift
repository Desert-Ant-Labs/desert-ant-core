import AntKernels
import CAntKernels

public enum AntLLMFamily: UInt32, Sendable, CaseIterable, CustomStringConvertible {
    case hybrid = 0x8000_0006
    case inkling = 0x8000_0007
    case qwen35 = 0x8000_0008
    case gemma4 = 0x8000_0009
    case dense = 0x8000_000A
    case gptoss = 0x8000_000B
    case diffusionGemma = 0x8000_000C
    case museGlimmer = 0x8000_000D

    public var description: String {
        switch self {
        case .hybrid: "hybrid"
        case .inkling: "inkling"
        case .qwen35: "qwen35"
        case .gemma4: "gemma4"
        case .dense: "dense"
        case .gptoss: "gptoss"
        case .diffusionGemma: "diffusion_gemma"
        case .museGlimmer: "muse_glimmer"
        }
    }

    public static func detect(atPath path: String) -> AntLLMFamily? {
        guard let fam = AntContainer.family(atPath: path) else { return nil }
        return AntLLMFamily(rawValue: fam)
    }
}

public enum AntLLMQuant: Int32, Sendable, CaseIterable {
    case q4 = 0
    case q8 = 1
    case f16 = 2
    case f32 = 3
    case q5 = 4
    case nl4 = 5
    case nl3 = 6
    case nl2 = 7
    case nv4 = 8
    case mx8 = 9
}

public struct AntLLMMatrix: @unchecked Sendable {
    public let kind: AntLLMQuant
    public let rows: Int
    public let cols: Int
    package let codes: UnsafeRawPointer
    package let scales: UnsafeRawPointer?
    package let high: UnsafePointer<UInt32>?
    package let outerScales: UnsafePointer<Float>?
    public let expertCount: Int
    /// The matrix's name in its file, for errors; empty for one built in memory.
    public let name: String

    package init(kind: AntLLMQuant, rows: Int, cols: Int, codes: UnsafeRawPointer, scales: UnsafeRawPointer?,
                 high: UnsafePointer<UInt32>?, outerScales: UnsafePointer<Float>?, expertCount: Int, name: String = "") {
        self.kind = kind; self.rows = rows; self.cols = cols; self.codes = codes
        self.scales = scales; self.high = high; self.outerScales = outerScales; self.expertCount = expertCount
        self.name = name
    }

    /// Refuses an NV4 matrix for a Vulkan runner that would read it on the GPU. The dense, DiffusionGemma, Gemma 4,
    /// Hybrid and Qwen3.5 Vulkan shaders read no NV4 matrix and so apply no NV4 outer scale, and their libraries refuse
    /// to open with one; this names the matrix first. Matrices a runner reads on the CPU, such as a separate embedding
    /// table, go through `cMat()`, which applies the outer scale, so a runner checks only what its GPU descriptors take.
    package func requireVulkanReadable(by runner: String) throws {
        guard kind == .nv4 else { return }
        throw AntKernelsError.format("\(name) is an NV4 matrix, which the \(runner) Vulkan runner can't read")
    }

    func cMat(outerScale: Float? = nil) -> ant_llm_mat {
        let outer = outerScale ?? ((kind == .nv4 && outerScales != nil && expertCount > 0) ? outerScales![0] : 1.0)
        return ant_llm_mat(kind: kind.rawValue, rows: Int32(rows), cols: Int32(cols),
                           codes: codes, scales: scales, high: high, outer_scale: outer)
    }

    func slice(rowStart r0: Int, rows sliceRows: Int, expertIndex: Int = 0) -> ant_llm_mat {
        let outer = (kind == .nv4 && outerScales != nil && expertIndex < expertCount) ? outerScales![expertIndex] : 1.0
        var base = cMat(outerScale: outer)
        return ant_llm_mat_slice(&base, Int32(r0), Int32(sliceRows), outer)
    }
}

extension WeightTable {
    func hasLLMMatrix(_ name: String) -> Bool {
        has(name) || has(name + ".codes") || has(name + ".nl") || has(name + ".nl3")
            || has(name + ".nl2") || has(name + ".nv4") || has(name + ".mx8")
    }

    func llmMatrix(_ name: String, rows: Int, cols: Int, experts: Int = 1) throws -> AntLLMMatrix {
        guard rows > 0, cols > 0 else { throw AntKernelsError.format("\(name) has non-positive shape \(rows)x\(cols)") }
        let blockAligned = (rows % 4 == 0) && (cols % 32 == 0)

        if has(name + ".nl") {
            guard blockAligned else { throw AntKernelsError.format("\(name).nl requires rows%4==0 and cols%32==0, got \(rows)x\(cols)") }
            let codes = try raw(name + ".nl", bytes: rows * cols / 2, alignment: 16)
            let scales = try raw(name + ".scales", bytes: rows * (cols / 32) * 2, alignment: 2)
            return AntLLMMatrix(kind: .nl4, rows: rows, cols: cols, codes: codes, scales: scales, high: nil, outerScales: nil, expertCount: experts, name: name)
        }
        if has(name + ".nl3") {
            guard blockAligned else { throw AntKernelsError.format("\(name).nl3 requires rows%4==0 and cols%32==0, got \(rows)x\(cols)") }
            let codes = try raw(name + ".nl3", bytes: rows * cols / 4, alignment: 16)
            let highName = has(name + ".high") ? name + ".high" : name + ".hi"
            let high = try raw(highName, bytes: rows * cols / 8, alignment: 4).assumingMemoryBound(to: UInt32.self)
            let scales = try raw(name + ".scales", bytes: rows * (cols / 32) * 2, alignment: 2)
            return AntLLMMatrix(kind: .nl3, rows: rows, cols: cols, codes: codes, scales: scales, high: high, outerScales: nil, expertCount: experts, name: name)
        }
        if has(name + ".nl2") {
            guard blockAligned else { throw AntKernelsError.format("\(name).nl2 requires rows%4==0 and cols%32==0, got \(rows)x\(cols)") }
            let codes = try raw(name + ".nl2", bytes: rows * cols / 4, alignment: 16)
            let scales = try raw(name + ".scales", bytes: rows * (cols / 32) * 2, alignment: 2)
            return AntLLMMatrix(kind: .nl2, rows: rows, cols: cols, codes: codes, scales: scales, high: nil, outerScales: nil, expertCount: experts, name: name)
        }
        if has(name + ".nv4") {
            guard blockAligned else { throw AntKernelsError.format("\(name).nv4 requires rows%4==0 and cols%32==0, got \(rows)x\(cols)") }
            let codes = try raw(name + ".nv4", bytes: rows * cols / 2, alignment: 16)
            let scales = try raw(name + ".nvs", bytes: rows * (cols / 16), alignment: 4)
            let outer = try floats(name + ".nvo", experts)
            return AntLLMMatrix(kind: .nv4, rows: rows, cols: cols, codes: codes, scales: scales, high: nil, outerScales: outer, expertCount: experts, name: name)
        }
        if has(name + ".mx8") {
            guard blockAligned else { throw AntKernelsError.format("\(name).mx8 requires rows%4==0 and cols%32==0, got \(rows)x\(cols)") }
            let codes = try raw(name + ".mx8", bytes: rows * cols, alignment: 16)
            let scales = try raw(name + ".mxs", bytes: rows * (cols / 32), alignment: 4)
            return AntLLMMatrix(kind: .mx8, rows: rows, cols: cols, codes: codes, scales: scales, high: nil, outerScales: nil, expertCount: experts, name: name)
        }
        if let codeBytes = size(name + ".codes") {
            guard blockAligned else { throw AntKernelsError.format("\(name).codes requires rows%4==0 and cols%32==0, got \(rows)x\(cols)") }
            let scales = try raw(name + ".scales", bytes: rows * (cols / 32) * 2, alignment: 2)
            if codeBytes == rows * cols {
                let codes = try raw(name + ".codes", bytes: rows * cols, alignment: 16)
                return AntLLMMatrix(kind: .q8, rows: rows, cols: cols, codes: codes, scales: scales, high: nil, outerScales: nil, expertCount: experts, name: name)
            }
            if codeBytes == rows * cols / 2 {
                let codes = try raw(name + ".codes", bytes: rows * cols / 2, alignment: 16)
                if has(name + ".high") {
                    let high = try raw(name + ".high", bytes: rows * cols / 8, alignment: 4).assumingMemoryBound(to: UInt32.self)
                    return AntLLMMatrix(kind: .q5, rows: rows, cols: cols, codes: codes, scales: scales, high: high, outerScales: nil, expertCount: experts, name: name)
                }
                return AntLLMMatrix(kind: .q4, rows: rows, cols: cols, codes: codes, scales: scales, high: nil, outerScales: nil, expertCount: experts, name: name)
            }
            throw AntKernelsError.format("\(name).codes holds \(codeBytes) bytes, expected \(rows * cols) (Q8) or \(rows * cols / 2) (Q4/Q5)")
        }
        if let rawBytes = size(name) {
            if rawBytes == rows * cols * 2 {
                let codes = try raw(name, bytes: rawBytes, alignment: 2)
                return AntLLMMatrix(kind: .f16, rows: rows, cols: cols, codes: codes, scales: nil, high: nil, outerScales: nil, expertCount: experts, name: name)
            }
            if rawBytes == rows * cols * 4 {
                let codes = try raw(name, bytes: rawBytes, alignment: 4)
                return AntLLMMatrix(kind: .f32, rows: rows, cols: cols, codes: codes, scales: nil, high: nil, outerScales: nil, expertCount: experts, name: name)
            }
            throw AntKernelsError.format("\(name) holds \(rawBytes) bytes, expected \(rows * cols * 2) (F16) or \(rows * cols * 4) (F32)")
        }
        throw AntKernelsError.format("missing matrix \(name)")
    }
}

public final class Qwen35Weights: @unchecked Sendable {
    public struct Shape: Sendable, Equatable {
        public let layers, width, vocab, maxPositions: Int
        public let heads, kvHeads, headDim, ropeDims: Int
        public let linKHeads, linVHeads, linKDim, linVDim, convKernel: Int
        public let ff, eos: Int
    }

    package struct Layer: @unchecked Sendable {
        package let isFullAttention: Bool
        package let norm1: UnsafePointer<Float>
        package let norm2: UnsafePointer<Float>
        package let qkv: AntLLMMatrix?
        package let z: AntLLMMatrix?
        package let ba: AntLLMMatrix?
        package let conv: UnsafePointer<Float>?
        package let decay: UnsafePointer<Float>?
        package let dtBias: UnsafePointer<Float>?
        package let gnorm: UnsafePointer<Float>?
        package let out: AntLLMMatrix?
        package let q: AntLLMMatrix?
        package let kv: AntLLMMatrix?
        package let qNorm: UnsafePointer<Float>?
        package let kNorm: UnsafePointer<Float>?
        package let o: AntLLMMatrix?
        package let gateUp: AntLLMMatrix
        package let down: AntLLMMatrix
    }

    package struct MTP: @unchecked Sendable {
        package let enorm: UnsafePointer<Float>
        package let hnorm: UnsafePointer<Float>
        package let norm: UnsafePointer<Float>
        package let fc: AntLLMMatrix
        package let layer: Layer
    }

    public let shape: Shape
    public let eps: Float
    public let ropeTheta: Float
    package let invFreq: UnsafePointer<Float>
    package let finalNorm: UnsafePointer<Float>
    public let head: AntLLMMatrix
    public let embed: AntLLMMatrix
    package let layers: [Layer]
    package let mtp: MTP?
    public var hasMTP: Bool { mtp != nil }
    package let entryOffsets: [Int]
    package let fileBase: UnsafeRawPointer
    package let fileSize: Int
    private let map: UnsafeMutableRawPointer

    public init(path: String) throws {
        var size = 0
        guard let m = ant_map(path, &size) else { throw AntKernelsError.open(path) }
        var ok = false
        defer { if !ok { ant_unmap(m, size) } }

        let c = try Container(base: UnsafeRawPointer(m), size: size)
        guard c.family == AntLLMFamily.qwen35.rawValue else {
            throw AntKernelsError.format("\(path) is family 0x\(String(c.family, radix: 16)), expected qwen35 (0x80000008)")
        }
        let sh = try c.shape(15)
        let s = Shape(layers: sh[0], width: sh[1], vocab: sh[2], maxPositions: sh[3],
                      heads: sh[4], kvHeads: sh[5], headDim: sh[6], ropeDims: sh[7],
                      linKHeads: sh[8], linVHeads: sh[9], linKDim: sh[10], linVDim: sh[11], convKernel: sh[12],
                      ff: sh[13], eos: sh[14])
        guard s.layers > 0, s.width > 0, s.width % 32 == 0, s.vocab > 0, s.maxPositions > 0,
              s.heads > 0, s.kvHeads > 0, s.heads % s.kvHeads == 0, s.headDim > 0, s.ropeDims >= 0,
              s.ropeDims <= s.headDim, s.ropeDims % 2 == 0,
              s.linKHeads > 0, s.linVHeads > 0, s.linVHeads % s.linKHeads == 0,
              s.linKDim > 0, s.linVDim > 0, s.convKernel >= 1, s.ff > 0 else {
            throw AntKernelsError.format("invalid qwen35 shape \(sh)")
        }

        let t = c.table
        let scalars = try t.floats("scalars", 2)
        let ltPtr = try t.raw("layer_types", bytes: s.layers, alignment: 1).assumingMemoryBound(to: UInt8.self)
        let invFreq = try t.floats("rope.inv_freq", max(1, s.ropeDims / 2))
        let finalNorm = try t.floats("norm", s.width)
        let head = try t.llmMatrix("head", rows: s.vocab, cols: s.width)
        let embed = t.hasLLMMatrix("embed") ? try t.llmMatrix("embed", rows: s.vocab, cols: s.width) : head

        let kd = s.linKHeads * s.linKDim, vd = s.linVHeads * s.linVDim, qkvr = 2 * kd + vd
        var layers: [Layer] = []
        layers.reserveCapacity(s.layers)
        for i in 0..<s.layers {
            let full = ltPtr[i] != 0
            let norm1 = try t.floats("l\(i).norm1", s.width)
            let norm2 = try t.floats("l\(i).norm2", s.width)
            let gateUp = try t.llmMatrix("l\(i).gate_up", rows: 2 * s.ff, cols: s.width)
            let down = try t.llmMatrix("l\(i).down", rows: s.width, cols: s.ff)
            if !full {
                layers.append(Layer(
                    isFullAttention: false, norm1: norm1, norm2: norm2,
                    qkv: try t.llmMatrix("l\(i).qkv", rows: qkvr, cols: s.width),
                    z: try t.llmMatrix("l\(i).z", rows: vd, cols: s.width),
                    ba: try t.llmMatrix("l\(i).ba", rows: 2 * s.linVHeads, cols: s.width),
                    conv: try t.floats("l\(i).conv", qkvr * s.convKernel),
                    decay: try t.floats("l\(i).decay", s.linVHeads),
                    dtBias: try t.floats("l\(i).dt_bias", s.linVHeads),
                    gnorm: try t.floats("l\(i).gnorm", s.linVDim),
                    out: try t.llmMatrix("l\(i).out", rows: s.width, cols: vd),
                    q: nil, kv: nil, qNorm: nil, kNorm: nil, o: nil,
                    gateUp: gateUp, down: down))
            } else {
                layers.append(Layer(
                    isFullAttention: true, norm1: norm1, norm2: norm2,
                    qkv: nil, z: nil, ba: nil, conv: nil, decay: nil, dtBias: nil, gnorm: nil, out: nil,
                    q: try t.llmMatrix("l\(i).q", rows: 2 * s.heads * s.headDim, cols: s.width),
                    kv: try t.llmMatrix("l\(i).kv", rows: 2 * s.kvHeads * s.headDim, cols: s.width),
                    qNorm: try t.floats("l\(i).q_norm", s.headDim),
                    kNorm: try t.floats("l\(i).k_norm", s.headDim),
                    o: try t.llmMatrix("l\(i).o", rows: s.width, cols: s.heads * s.headDim),
                    gateUp: gateUp, down: down))
            }
        }

        var mtp: MTP? = nil
        if t.has("mtp.enorm") {
            let mtpLayer = Layer(
                isFullAttention: true,
                norm1: try t.floats("mtp.l0.norm1", s.width),
                norm2: try t.floats("mtp.l0.norm2", s.width),
                qkv: nil, z: nil, ba: nil, conv: nil, decay: nil, dtBias: nil, gnorm: nil, out: nil,
                q: try t.llmMatrix("mtp.l0.q", rows: 2 * s.heads * s.headDim, cols: s.width),
                kv: try t.llmMatrix("mtp.l0.kv", rows: 2 * s.kvHeads * s.headDim, cols: s.width),
                qNorm: try t.floats("mtp.l0.q_norm", s.headDim),
                kNorm: try t.floats("mtp.l0.k_norm", s.headDim),
                o: try t.llmMatrix("mtp.l0.o", rows: s.width, cols: s.heads * s.headDim),
                gateUp: try t.llmMatrix("mtp.l0.gate_up", rows: 2 * s.ff, cols: s.width),
                down: try t.llmMatrix("mtp.l0.down", rows: s.width, cols: s.ff))
            mtp = MTP(
                enorm: try t.floats("mtp.enorm", s.width),
                hnorm: try t.floats("mtp.hnorm", s.width),
                norm: try t.floats("mtp.norm", s.width),
                fc: try t.llmMatrix("mtp.fc", rows: s.width, cols: 2 * s.width),
                layer: mtpLayer)
        }

        self.shape = s
        self.eps = scalars[0]
        self.ropeTheta = scalars[1]
        self.invFreq = invFreq
        self.finalNorm = finalNorm
        self.head = head
        self.embed = embed
        self.layers = layers
        self.mtp = mtp
        self.map = m
        self.fileBase = UnsafeRawPointer(m)
        self.fileSize = size
        self.entryOffsets = t.entryOffsets
        ok = true
    }

    deinit { ant_unmap(map, fileSize) }
}

public final class Gemma4Weights: @unchecked Sendable {
    public struct Shape: Sendable, Equatable {
        public let layers, width, vocab, maxPositions: Int
        public let heads, kvHeads, slideHeadDim, globalHeadDim: Int
        public let ff, doubleWide, numKVShared, slideWindow, pleDim, eos: Int
        public var firstKVShared: Int { layers - numKVShared }
    }

    package struct Layer: @unchecked Sendable {
        package let isGlobal: Bool
        package let hasKV: Bool
        package let prevKV: Int
        package let headDim: Int
        package let layerFF: Int
        package let inNorm: UnsafePointer<Float>
        package let postAttNorm: UnsafePointer<Float>
        package let preFFNorm: UnsafePointer<Float>
        package let postFFNorm: UnsafePointer<Float>
        package let postPLENorm: UnsafePointer<Float>
        package let qNorm: UnsafePointer<Float>
        package let kNorm: UnsafePointer<Float>?
        package let scalar: Float
        package let qkv: AntLLMMatrix?
        package let q: AntLLMMatrix?
        package let o: AntLLMMatrix
        package let gateUp: AntLLMMatrix
        package let down: AntLLMMatrix
        package let pleGate: AntLLMMatrix
        package let pleProj: AntLLMMatrix
    }

    public let shape: Shape
    public let eps: Float
    public let slideTheta: Float
    public let globalTheta: Float
    public let globalPartial: Float
    public let softcap: Float
    package let invSlide: UnsafePointer<Float>
    package let invGlobal: UnsafePointer<Float>
    package let pleProj: AntLLMMatrix
    package let pleNorm: UnsafePointer<Float>
    package let finalNorm: UnsafePointer<Float>
    public let head: AntLLMMatrix
    package let pleEmbedQ8: UnsafePointer<Int8>
    package let pleEmbedScales: UnsafePointer<UInt16>
    package let layers: [Layer]
    public let eagle3: Eagle3Weights?
    public let assistant: Gemma4AssistantWeights?
    public let gpuPrefixSize: Int
    package let entryOffsets: [Int]
    package let fileBase: UnsafeRawPointer
    package let fileSize: Int
    private let map: UnsafeMutableRawPointer

    public init(path: String) throws {
        var size = 0
        guard let m = ant_map(path, &size) else { throw AntKernelsError.open(path) }
        var ok = false
        defer { if !ok { ant_unmap(m, size) } }

        let c = try Container(base: UnsafeRawPointer(m), size: size)
        guard c.family == AntLLMFamily.gemma4.rawValue else {
            throw AntKernelsError.format("\(path) is family 0x\(String(c.family, radix: 16)), expected gemma4 (0x80000009)")
        }
        let sh = try c.shape(14)
        let s = Shape(layers: sh[0], width: sh[1], vocab: sh[2], maxPositions: sh[3],
                      heads: sh[4], kvHeads: sh[5], slideHeadDim: sh[6], globalHeadDim: sh[7],
                      ff: sh[8], doubleWide: sh[9], numKVShared: sh[10], slideWindow: sh[11], pleDim: sh[12], eos: sh[13])
        guard s.layers > 0, s.width > 0, s.width % 32 == 0, s.vocab > 0, s.maxPositions > 0,
              s.heads > 0, s.kvHeads > 0, s.heads % s.kvHeads == 0,
              s.slideHeadDim > 0, s.slideHeadDim % 2 == 0, s.globalHeadDim > 0, s.globalHeadDim % 2 == 0,
              s.ff > 0, s.numKVShared >= 0, s.numKVShared < s.layers, s.pleDim > 0, s.pleDim % 32 == 0 else {
            throw AntKernelsError.format("invalid gemma4 shape \(sh)")
        }

        let t = c.table
        let scalars = try t.floats("scalars", 6)
        let ltPtr = try t.raw("layer_types", bytes: s.layers, alignment: 1).assumingMemoryBound(to: UInt8.self)
        let pkvPtr = try t.raw("prev_kv", bytes: s.layers * 4, alignment: 4).assumingMemoryBound(to: UInt32.self)
        let invSlide = try t.floats("rope.slide", s.slideHeadDim / 2)
        let invGlobal = try t.floats("rope.global", s.globalHeadDim / 2)
        let pleProj = try t.llmMatrix("ple.proj", rows: s.layers * s.pleDim, cols: s.width)
        let pleNorm = try t.floats("ple.norm", s.pleDim)
        let finalNorm = try t.floats("norm", s.width)
        let head = try t.llmMatrix("head", rows: s.vocab, cols: s.width)
        let pleTot = s.layers * s.pleDim
        let pleEmbedQ8 = try t.raw("ple_embed.q8", bytes: s.vocab * pleTot, alignment: 1).assumingMemoryBound(to: Int8.self)
        let pleEmbedScales = try t.raw("ple_embed.scales", bytes: s.vocab * (pleTot / 32) * 2, alignment: 2).assumingMemoryBound(to: UInt16.self)

        let firstShared = s.firstKVShared
        var layers: [Layer] = []
        layers.reserveCapacity(s.layers)
        for i in 0..<s.layers {
            let isGlobal = ltPtr[i] != 0
            let hasKV = i < firstShared
            let prevKV = Int(pkvPtr[i])
            guard prevKV >= 0, prevKV < firstShared else {
                throw AntKernelsError.format("gemma4 layer \(i) prev_kv \(prevKV) out of range 0..<\(firstShared)")
            }
            let hd = isGlobal ? s.globalHeadDim : s.slideHeadDim
            let lff = (!hasKV && s.doubleWide != 0) ? s.ff * 2 : s.ff
            let scalarPtr = try t.floats("l\(i).scalar", 1)
            let qkv: AntLLMMatrix? = hasKV ? try t.llmMatrix("l\(i).qkv", rows: (s.heads + 2 * s.kvHeads) * hd, cols: s.width) : nil
            let q: AntLLMMatrix? = hasKV ? nil : try t.llmMatrix("l\(i).q", rows: s.heads * hd, cols: s.width)
            let kNorm: UnsafePointer<Float>? = hasKV ? try t.floats("l\(i).k_norm", hd) : nil
            layers.append(Layer(
                isGlobal: isGlobal, hasKV: hasKV, prevKV: prevKV, headDim: hd, layerFF: lff,
                inNorm: try t.floats("l\(i).in_norm", s.width),
                postAttNorm: try t.floats("l\(i).post_att_norm", s.width),
                preFFNorm: try t.floats("l\(i).pre_ff_norm", s.width),
                postFFNorm: try t.floats("l\(i).post_ff_norm", s.width),
                postPLENorm: try t.floats("l\(i).post_ple_norm", s.width),
                qNorm: try t.floats("l\(i).q_norm", hd),
                kNorm: kNorm,
                scalar: scalarPtr[0],
                qkv: qkv, q: q,
                o: try t.llmMatrix("l\(i).o", rows: s.width, cols: s.heads * hd),
                gateUp: try t.llmMatrix("l\(i).gate_up", rows: 2 * lff, cols: s.width),
                down: try t.llmMatrix("l\(i).down", rows: s.width, cols: lff),
                pleGate: try t.llmMatrix("l\(i).ple_gate", rows: s.pleDim, cols: s.width),
                pleProj: try t.llmMatrix("l\(i).ple_proj", rows: s.width, cols: s.pleDim)))
        }

        self.shape = s
        self.eps = scalars[0]
        self.slideTheta = scalars[1]
        self.globalTheta = scalars[2]
        self.globalPartial = scalars[3]
        self.softcap = scalars[4]
        self.invSlide = invSlide
        self.invGlobal = invGlobal
        self.pleProj = pleProj
        self.pleNorm = pleNorm
        self.finalNorm = finalNorm
        self.head = head
        self.pleEmbedQ8 = pleEmbedQ8
        self.pleEmbedScales = pleEmbedScales
        self.layers = layers
        self.eagle3 = try Eagle3Weights(bakedIn: t, fileBase: UnsafeRawPointer(m), fileSize: size)
        self.assistant = try Gemma4AssistantWeights(bakedIn: t, fileBase: UnsafeRawPointer(m), fileSize: size)
        self.gpuPrefixSize = t.offset(of: "ple_embed.q8") ?? size
        self.entryOffsets = t.entryOffsets
        self.map = m
        self.fileBase = UnsafeRawPointer(m)
        self.fileSize = size
        ok = true
    }

    deinit { ant_unmap(map, fileSize) }
}

public final class HybridWeights: @unchecked Sendable {
    public struct Shape: Sendable, Equatable {
        public let layers, width, vocab, maxPositions, tokenizer, hc, hcRank: Int
        public let heads, kvHeads, headDim, ropeDims: Int
        public let linKHeads, linVHeads, linKDim, linVDim, convKernel: Int
        public let experts, topK, expertFF, sharedFF: Int
        public let idxHeads, idxDim, idxBudget, idxGroup: Int
        public let pleLayer, ngram, ngramHeads, ngramDim, ngramRows, pleConv, eos: Int
    }

    package struct Layer: @unchecked Sendable {
        package let isFullAttention: Bool
        package let hcaNorm: UnsafePointer<Float>
        package let hcmNorm: UnsafePointer<Float>
        package let hcaDown, hcaUp, hcaInject: AntLLMMatrix
        package let hcmDown, hcmUp, hcmInject: AntLLMMatrix
        package let qkv, z, ba, out: AntLLMMatrix?
        package let conv, decay, dtBias, gnorm: UnsafePointer<Float>?
        package let q, kv, o: AntLLMMatrix?
        package let qNorm, kNorm: UnsafePointer<Float>?
        package let idxQK: AntLLMMatrix?
        package let idxQNorm, idxKNorm: UnsafePointer<Float>?
        package let router, expertsUp, expertsDown, sharedUp, sharedDown: AntLLMMatrix
        package let sharedGate: UnsafePointer<Float>
    }

    package struct Full: @unchecked Sendable {
        package let eps: Float
        package let invFreq: UnsafePointer<Float>
        package let ngMult, ngSizes, ngOffsets: UnsafePointer<Int64>
        package let embed, mixDown, mixUp, pleKey, pleValue, ngram: AntLLMMatrix
        package let mixNorm, pleNormKey, pleNormQuery, pleNormConv, pleConv: UnsafePointer<Float>
        package let layers: [Layer]
    }

    package struct MTP: @unchecked Sendable {
        package let enorm: UnsafePointer<Float>
        package let hnorm: UnsafePointer<Float>
        package let fcEmb, fcHid: AntLLMMatrix
        package let mixNorm: UnsafePointer<Float>
        package let mixDown, mixUp: AntLLMMatrix
        package let layer: Layer
    }

    public let shape: Shape
    public let layerTypes: [UInt8]
    public let head: AntLLMMatrix
    package let finalNorm: UnsafePointer<Float>
    package let full: Full?
    package let mtp: MTP?
    public var hasMTP: Bool { mtp != nil }
    package let entryOffsets: [Int]
    package let fileBase: UnsafeRawPointer
    package let fileSize: Int
    private let map: UnsafeMutableRawPointer

    public init(path: String) throws {
        var size = 0
        guard let m = ant_map(path, &size) else { throw AntKernelsError.open(path) }
        var ok = false
        defer { if !ok { ant_unmap(m, size) } }

        let c = try Container(base: UnsafeRawPointer(m), size: size)
        guard c.family == AntLLMFamily.hybrid.rawValue else {
            throw AntKernelsError.format("\(path) is family 0x\(String(c.family, radix: 16)), expected hybrid (0x80000006)")
        }
        let sh = try c.shape(31)
        let s = Shape(layers: sh[0], width: sh[1], vocab: sh[2], maxPositions: sh[3], tokenizer: sh[4], hc: sh[5], hcRank: sh[6],
                      heads: sh[7], kvHeads: sh[8], headDim: sh[9], ropeDims: sh[10],
                      linKHeads: sh[11], linVHeads: sh[12], linKDim: sh[13], linVDim: sh[14], convKernel: sh[15],
                      experts: sh[16], topK: sh[17], expertFF: sh[18], sharedFF: sh[19],
                      idxHeads: sh[20], idxDim: sh[21], idxBudget: sh[22], idxGroup: sh[23],
                      pleLayer: sh[24], ngram: sh[25], ngramHeads: sh[26], ngramDim: sh[27], ngramRows: sh[28], pleConv: sh[29], eos: sh[30])
        guard s.layers > 0, s.width > 0, s.vocab > 0, s.maxPositions > 0, s.experts > 0, s.topK > 0, s.topK <= s.experts else {
            throw AntKernelsError.format("invalid hybrid shape \(sh)")
        }
        let t = c.table
        let ltPtr = try t.raw("layer_types", bytes: s.layers, alignment: 1).assumingMemoryBound(to: UInt8.self)
        let head = try t.llmMatrix("head", rows: s.vocab, cols: s.width)

        let W = s.width, HW = s.hc * W, R = s.hcRank
        let finalNorm: UnsafePointer<Float>
        let full: Full?
        if t.has("mix.norm") {
            if s.idxHeads > 0 {
                guard s.idxDim > 0, s.ropeDims >= 0, s.ropeDims % 2 == 0, s.idxDim >= s.ropeDims,
                      s.idxBudget > 0, s.idxGroup > 0, s.idxBudget % s.idxGroup == 0 else {
                    throw AntKernelsError.format("invalid hybrid sparse indexer shape \(sh)")
                }
            }
            let mixNorm = try t.floats("mix.norm", HW)
            finalNorm = mixNorm
            let scalars = try t.floats("scalars", 2)
            let invFreq = try t.floats("rope.inv_freq", max(1, s.ropeDims / 2))
            let ngMult = try t.raw("ngram.mult", bytes: s.ngram * 8, alignment: 8).assumingMemoryBound(to: Int64.self)
            let ngSizes = try t.raw("ngram.sizes", bytes: s.ngramHeads * 8, alignment: 8).assumingMemoryBound(to: Int64.self)
            let ngOffsets = try t.raw("ngram.offsets", bytes: s.ngramHeads * 8, alignment: 8).assumingMemoryBound(to: Int64.self)
            let kd = s.linKHeads * s.linKDim, vd = s.linVHeads * s.linVDim, qkvr = 2 * kd + vd
            let ngEmbDim = s.ngramHeads * s.ngramDim
            let embed = try t.llmMatrix("embed", rows: s.vocab, cols: W)
            let mixDown = try t.llmMatrix("mix.down", rows: R, cols: HW)
            let mixUp = try t.llmMatrix("mix.up", rows: HW, cols: R)
            let pleKey = try t.llmMatrix("ple.key", rows: HW, cols: ngEmbDim)
            let pleValue = try t.llmMatrix("ple.value", rows: W, cols: ngEmbDim)
            let pleNormKey = try t.floats("ple.norm_key", HW)
            let pleNormQuery = try t.floats("ple.norm_query", HW)
            let pleNormConv = try t.floats("ple.norm_conv", HW)
            let pleConv = try t.floats("ple.conv", HW * s.pleConv)
            let ngram = try t.llmMatrix("ngram", rows: s.ngramRows, cols: s.ngramDim)
            var layers: [Layer] = []
            layers.reserveCapacity(s.layers)
            for i in 0..<s.layers {
                let isFull = ltPtr[i] != 0
                let hcaNorm = try t.floats("l\(i).hca.norm", HW)
                let hcmNorm = try t.floats("l\(i).hcm.norm", HW)
                let hcaDown = try t.llmMatrix("l\(i).hca.down", rows: R, cols: HW)
                let hcaUp = try t.llmMatrix("l\(i).hca.up", rows: HW, cols: R)
                let hcaInject = try t.llmMatrix("l\(i).hca.inject", rows: s.hc, cols: HW)
                let hcmDown = try t.llmMatrix("l\(i).hcm.down", rows: R, cols: HW)
                let hcmUp = try t.llmMatrix("l\(i).hcm.up", rows: HW, cols: R)
                let hcmInject = try t.llmMatrix("l\(i).hcm.inject", rows: s.hc, cols: HW)
                let router = try t.llmMatrix("l\(i).router", rows: s.experts, cols: W)
                let expertsUp = try t.llmMatrix("l\(i).experts.up", rows: s.experts * 2 * s.expertFF, cols: W, experts: s.experts)
                let expertsDown = try t.llmMatrix("l\(i).experts.down", rows: s.experts * W, cols: s.expertFF, experts: s.experts)
                let sharedUp = try t.llmMatrix("l\(i).shared.up", rows: 2 * s.sharedFF, cols: W)
                let sharedDown = try t.llmMatrix("l\(i).shared.down", rows: W, cols: s.sharedFF)
                let sharedGate = try t.floats("l\(i).shared.gate", W)
                if !isFull {
                    layers.append(Layer(
                        isFullAttention: false, hcaNorm: hcaNorm, hcmNorm: hcmNorm,
                        hcaDown: hcaDown, hcaUp: hcaUp, hcaInject: hcaInject,
                        hcmDown: hcmDown, hcmUp: hcmUp, hcmInject: hcmInject,
                        qkv: try t.llmMatrix("l\(i).qkv", rows: qkvr, cols: W),
                        z: try t.llmMatrix("l\(i).z", rows: vd, cols: W),
                        ba: try t.llmMatrix("l\(i).ba", rows: 2 * s.linVHeads, cols: W),
                        out: try t.llmMatrix("l\(i).out", rows: W, cols: vd),
                        conv: try t.floats("l\(i).conv", qkvr * s.convKernel),
                        decay: try t.floats("l\(i).decay", s.linVHeads),
                        dtBias: try t.floats("l\(i).dt_bias", s.linVHeads),
                        gnorm: try t.floats("l\(i).gnorm", s.linVDim),
                        q: nil, kv: nil, o: nil, qNorm: nil, kNorm: nil,
                        idxQK: nil, idxQNorm: nil, idxKNorm: nil,
                        router: router, expertsUp: expertsUp, expertsDown: expertsDown,
                        sharedUp: sharedUp, sharedDown: sharedDown, sharedGate: sharedGate))
                } else {
                    let hasIdx = s.idxHeads > 0
                    layers.append(Layer(
                        isFullAttention: true, hcaNorm: hcaNorm, hcmNorm: hcmNorm,
                        hcaDown: hcaDown, hcaUp: hcaUp, hcaInject: hcaInject,
                        hcmDown: hcmDown, hcmUp: hcmUp, hcmInject: hcmInject,
                        qkv: nil, z: nil, ba: nil, out: nil, conv: nil, decay: nil, dtBias: nil, gnorm: nil,
                        q: try t.llmMatrix("l\(i).q", rows: s.heads * 2 * s.headDim, cols: W),
                        kv: try t.llmMatrix("l\(i).kv", rows: 2 * s.kvHeads * s.headDim, cols: W),
                        o: try t.llmMatrix("l\(i).o", rows: W, cols: s.heads * s.headDim),
                        qNorm: try t.floats("l\(i).q_norm", s.headDim),
                        kNorm: try t.floats("l\(i).k_norm", s.headDim),
                        idxQK: hasIdx ? try t.llmMatrix("l\(i).idx.qk", rows: (s.idxHeads + 1) * s.idxDim, cols: W) : nil,
                        idxQNorm: hasIdx ? try t.floats("l\(i).idx.q_norm", s.idxDim) : nil,
                        idxKNorm: hasIdx ? try t.floats("l\(i).idx.k_norm", s.idxDim) : nil,
                        router: router, expertsUp: expertsUp, expertsDown: expertsDown,
                        sharedUp: sharedUp, sharedDown: sharedDown, sharedGate: sharedGate))
                }
            }
            full = Full(eps: scalars[0], invFreq: invFreq, ngMult: ngMult, ngSizes: ngSizes, ngOffsets: ngOffsets,
                        embed: embed, mixDown: mixDown, mixUp: mixUp, pleKey: pleKey, pleValue: pleValue, ngram: ngram,
                        mixNorm: mixNorm, pleNormKey: pleNormKey, pleNormQuery: pleNormQuery,
                        pleNormConv: pleNormConv, pleConv: pleConv, layers: layers)
        } else {
            finalNorm = try t.floats("norm", W)
            full = nil
        }

        let mtp: MTP?
        if full != nil && t.has("mtp.enorm") {
            let mtpHasIdx = s.idxHeads > 0 && t.hasLLMMatrix("mtp.l0.idx.qk")
            let mLayer = Layer(
                isFullAttention: true,
                hcaNorm: try t.floats("mtp.l0.hca.norm", HW),
                hcmNorm: try t.floats("mtp.l0.hcm.norm", HW),
                hcaDown: try t.llmMatrix("mtp.l0.hca.down", rows: R, cols: HW),
                hcaUp: try t.llmMatrix("mtp.l0.hca.up", rows: HW, cols: R),
                hcaInject: try t.llmMatrix("mtp.l0.hca.inject", rows: s.hc, cols: HW),
                hcmDown: try t.llmMatrix("mtp.l0.hcm.down", rows: R, cols: HW),
                hcmUp: try t.llmMatrix("mtp.l0.hcm.up", rows: HW, cols: R),
                hcmInject: try t.llmMatrix("mtp.l0.hcm.inject", rows: s.hc, cols: HW),
                qkv: nil, z: nil, ba: nil, out: nil, conv: nil, decay: nil, dtBias: nil, gnorm: nil,
                q: try t.llmMatrix("mtp.l0.q", rows: s.heads * 2 * s.headDim, cols: W),
                kv: try t.llmMatrix("mtp.l0.kv", rows: 2 * s.kvHeads * s.headDim, cols: W),
                o: try t.llmMatrix("mtp.l0.o", rows: W, cols: s.heads * s.headDim),
                qNorm: try t.floats("mtp.l0.q_norm", s.headDim),
                kNorm: try t.floats("mtp.l0.k_norm", s.headDim),
                idxQK: mtpHasIdx ? try t.llmMatrix("mtp.l0.idx.qk", rows: (s.idxHeads + 1) * s.idxDim, cols: W) : nil,
                idxQNorm: mtpHasIdx ? try t.floats("mtp.l0.idx.q_norm", s.idxDim) : nil,
                idxKNorm: mtpHasIdx ? try t.floats("mtp.l0.idx.k_norm", s.idxDim) : nil,
                router: try t.llmMatrix("mtp.l0.router", rows: s.experts, cols: W),
                expertsUp: try t.llmMatrix("mtp.l0.experts.up", rows: s.experts * 2 * s.expertFF, cols: W, experts: s.experts),
                expertsDown: try t.llmMatrix("mtp.l0.experts.down", rows: s.experts * W, cols: s.expertFF, experts: s.experts),
                sharedUp: try t.llmMatrix("mtp.l0.shared.up", rows: 2 * s.sharedFF, cols: W),
                sharedDown: try t.llmMatrix("mtp.l0.shared.down", rows: W, cols: s.sharedFF),
                sharedGate: try t.floats("mtp.l0.shared.gate", W))
            mtp = MTP(
                enorm: try t.floats("mtp.enorm", W),
                hnorm: try t.floats("mtp.hnorm", HW),
                fcEmb: try t.llmMatrix("mtp.fc_emb", rows: W, cols: W),
                fcHid: try t.llmMatrix("mtp.fc_hid", rows: W, cols: W),
                mixNorm: try t.floats("mtp.mix.norm", HW),
                mixDown: try t.llmMatrix("mtp.mix.down", rows: R, cols: HW),
                mixUp: try t.llmMatrix("mtp.mix.up", rows: HW, cols: R),
                layer: mLayer)
        } else {
            mtp = nil
        }

        self.shape = s
        self.layerTypes = Array(UnsafeBufferPointer(start: ltPtr, count: s.layers))
        self.finalNorm = finalNorm
        self.head = head
        self.full = full
        self.mtp = mtp
        self.entryOffsets = t.entryOffsets
        self.map = m
        self.fileBase = UnsafeRawPointer(m)
        self.fileSize = size
        ok = true
    }

    deinit { ant_unmap(map, fileSize) }
}

public final class InklingWeights: @unchecked Sendable {
    public struct Shape: Sendable, Equatable {
        public let layers, width, vocabPad, vocabUnpad, maxPositions: Int
        public let heads, kvHeads, headDim, dRel, relExtent, swaWindow: Int
        public let sconvK, attnResBlock, experts, topK, expertFF: Int
        public let coreStart, coreEnd, numPasses, gateRank, eos, pad: Int
        public var visits: Int { layers + (numPasses - 1) * (coreEnd - coreStart) }
    }

    package struct LoopCtrl: @unchecked Sendable {
        package let down, gain, forget: AntLLMMatrix
    }

    package struct Layer: @unchecked Sendable {
        package let isSwa: Bool
        package let attnResQ: UnsafePointer<Float>?
        package let mlpResQ: UnsafePointer<Float>
        package let attnNorm, qNorm, kNorm, vNorm: UnsafePointer<Float>?
        package let kConvProj, vConvProj: AntLLMMatrix?
        package let kConv, vConv, attnConv, mlpConv: UnsafePointer<Float>
        package let wqgr, wk, wv, wo, wsink: AntLLMMatrix
        package let qClip, relClip, relBias: UnsafePointer<Float>
        package let mlpNorm: UnsafePointer<Float>
        package let router: AntLLMMatrix
        package let routerBias: UnsafePointer<Float>
        package let eup, edown: AntLLMMatrix
        package let msgQ: UnsafePointer<Float>?
        package let ctrl: [LoopCtrl]
    }

    package struct MTPLayer: @unchecked Sendable {
        package let isLocal: Bool
        package let dflareNorm, inNorm, postNorm, qNorm, kNorm, kNormCtx: UnsafePointer<Float>
        package let wq, wk, wv, wkCtx, wvCtx, wo, wg, wu, wd: AntLLMMatrix
    }

    package struct MTP: @unchecked Sendable {
        package let layers, width, heads, kvHeads, headDim, interDim: Int
        package let blockSize, swaWindow, rank, nTaps: Int
        package let taps: (Int, Int, Int, Int)
        package let rmsEps, ropeTheta: Float
        package let fuseAlpha, maskEmbed, norm: UnsafePointer<Float>
        package let layerWeights: [MTPLayer]
        package let mhDflareNorm: UnsafePointer<Float>
        package let mhW1Codes: UnsafeRawPointer
        package let mhW1CodesBytes: Int
        package let mhW1Scales: UnsafeRawPointer
        package let mhW1ScalesBytes: Int
        package let mhRnnW: AntLLMMatrix
        package let mhRnnB: UnsafePointer<Float>
        package let mhFoldW: AntLLMMatrix
        package let mhFoldB: UnsafePointer<Float>
    }

    public let shape: Shape
    public let rmsEps: Float
    public let qkClip: Float
    public let relClip: Float
    public let logFloor: Float
    public let logAlpha: Float
    public let routeScale: Float
    public let gateSoftcap: Float
    public let upSoftcap: Float
    public let logitSoftcap: Float
    public let layerTypes: [UInt8]
    package let embed: UnsafePointer<UInt16>
    package let embedIsQ8: Bool
    package let embedQ8Codes: UnsafePointer<Int8>?
    package let embedQ8Scales: UnsafePointer<UInt16>?
    package let embedNorm: UnsafePointer<Float>
    package let outResQuery: UnsafePointer<Float>
    package let outNorm: UnsafePointer<Float>
    public let unembed: AntLLMMatrix
    package let layers: [Layer]
    package let mtp: MTP?
    package let entryOffsets: [Int]
    package let fileBase: UnsafeRawPointer
    package let fileSize: Int
    private let map: UnsafeMutableRawPointer

    package func fillEmbedding(_ tokenId: Int, into dst: UnsafeMutablePointer<Float>) {
        let W = shape.width
        if embedIsQ8, let qPtr = embedQ8Codes, let sPtr = embedQ8Scales {
            let nb = W / 32
            let q = qPtr + tokenId * W
            let sc = sPtr + tokenId * nb
            for b in 0..<nb {
                let d = ant_half(sc[b])
                let base = b * 32
                for j in 0..<32 { dst[base + j] = d * Float(q[base + j]) }
            }
        } else {
            let row = embed + tokenId * W
            for d in 0..<W { dst[d] = ant_half(row[d]) }
        }
    }

    public init(path: String) throws {
        var size = 0
        guard let m = ant_map(path, &size) else { throw AntKernelsError.open(path) }
        var ok = false
        defer { if !ok { ant_unmap(m, size) } }

        let c = try Container(base: UnsafeRawPointer(m), size: size)
        guard c.family == AntLLMFamily.inkling.rawValue else {
            throw AntKernelsError.format("\(path) is family 0x\(String(c.family, radix: 16)), expected inkling (0x80000007)")
        }
        let sh = try c.shape(22)
        let s = Shape(layers: sh[0], width: sh[1], vocabPad: sh[2], vocabUnpad: sh[3], maxPositions: sh[4],
                      heads: sh[5], kvHeads: sh[6], headDim: sh[7], dRel: sh[8], relExtent: sh[9], swaWindow: sh[10],
                      sconvK: sh[11], attnResBlock: sh[12], experts: sh[13], topK: sh[14], expertFF: sh[15],
                      coreStart: sh[16], coreEnd: sh[17], numPasses: sh[18], gateRank: sh[19], eos: sh[20], pad: sh[21])
        guard s.layers > 0, s.width > 0, s.vocabPad > 0, s.vocabUnpad > 0, s.vocabUnpad <= s.vocabPad,
              s.maxPositions > 0, s.experts > 0, s.topK > 0, s.topK <= s.experts,
              s.coreStart >= 0, s.coreEnd <= s.layers, s.coreStart <= s.coreEnd, s.numPasses >= 1 else {
            throw AntKernelsError.format("invalid inkling shape \(sh)")
        }
        let t = c.table
        let sc = try t.floats("scalars", 9)
        let ltPtr = try t.raw("layer_types", bytes: s.layers, alignment: 1).assumingMemoryBound(to: UInt8.self)
        let embed: UnsafePointer<UInt16>
        let embedIsQ8: Bool
        let embedQ8Codes: UnsafePointer<Int8>?
        let embedQ8Scales: UnsafePointer<UInt16>?
        if t.has("embed.codes") {
            let qc = try t.raw("embed.codes", bytes: s.vocabPad * s.width, alignment: 16).assumingMemoryBound(to: Int8.self)
            let qs = try t.raw("embed.scales", bytes: s.vocabPad * (s.width / 32) * 2, alignment: 2).assumingMemoryBound(to: UInt16.self)
            embed = qs
            embedIsQ8 = true
            embedQ8Codes = qc
            embedQ8Scales = qs
        } else {
            embed = try t.raw("embed", bytes: s.vocabPad * s.width * 2, alignment: 2).assumingMemoryBound(to: UInt16.self)
            embedIsQ8 = false
            embedQ8Codes = nil
            embedQ8Scales = nil
        }
        let embedNorm = try t.floats("embed_norm", s.width)
        let outResQuery = try t.floats("out_res_query", s.width)
        let outNorm = try t.floats("out_norm", s.width)
        let unembed = try t.llmMatrix("unembed", rows: s.vocabPad, cols: s.width)

        var layers: [Layer] = []
        if t.hasLLMMatrix("l0.wqgr") {
            let W = s.width, qD = s.heads * s.headDim, kvD = s.kvHeads * s.headDim, rD = s.heads * s.dRel
            layers.reserveCapacity(s.layers)
            for i in 0..<s.layers {
                let isSwa = ltPtr[i] != 0
                let attnResQ = i > 0 ? try t.floats("l\(i).attn_res_q", (isSwa ? 1 : 3) * W) : nil
                let mlpResQ = try t.floats("l\(i).mlp_res_q", W)
                let attnNorm = isSwa ? try t.floats("l\(i).attn_norm", W) : nil
                let qNorm = isSwa ? nil : try t.floats("l\(i).q_norm", W)
                let kNorm = isSwa ? nil : try t.floats("l\(i).k_norm", W)
                let vNorm = isSwa ? nil : try t.floats("l\(i).v_norm", W)
                let kConvProj = isSwa ? nil : try t.llmMatrix("l\(i).k_conv_proj", rows: s.kvHeads * s.sconvK, cols: W)
                let vConvProj = isSwa ? nil : try t.llmMatrix("l\(i).v_conv_proj", rows: s.kvHeads * s.sconvK, cols: W)
                var ctrls: [LoopCtrl] = []
                let msgQ: UnsafePointer<Float>?
                if i >= s.coreStart && i < s.coreEnd {
                    msgQ = try t.floats("l\(i).msg_q", 4 * W)
                    for ci in 0..<4 {
                        ctrls.append(LoopCtrl(
                            down: try t.llmMatrix("l\(i).c\(ci).down", rows: s.gateRank, cols: 2 * W),
                            gain: try t.llmMatrix("l\(i).c\(ci).gain", rows: W, cols: s.gateRank),
                            forget: try t.llmMatrix("l\(i).c\(ci).forget", rows: W, cols: s.gateRank)))
                    }
                } else {
                    msgQ = nil
                }
                layers.append(Layer(
                    isSwa: isSwa, attnResQ: attnResQ, mlpResQ: mlpResQ,
                    attnNorm: attnNorm, qNorm: qNorm, kNorm: kNorm, vNorm: vNorm,
                    kConvProj: kConvProj, vConvProj: vConvProj,
                    kConv: try t.floats("l\(i).k_conv", kvD * s.sconvK),
                    vConv: try t.floats("l\(i).v_conv", kvD * s.sconvK),
                    attnConv: try t.floats("l\(i).attn_conv", W * s.sconvK),
                    mlpConv: try t.floats("l\(i).mlp_conv", W * s.sconvK),
                    wqgr: try t.llmMatrix("l\(i).wqgr", rows: qD + qD + rD, cols: W),
                    wk: try t.llmMatrix("l\(i).wk", rows: kvD, cols: W),
                    wv: try t.llmMatrix("l\(i).wv", rows: kvD, cols: W),
                    wo: try t.llmMatrix("l\(i).wo", rows: W, cols: qD),
                    wsink: try t.llmMatrix("l\(i).wsink", rows: s.heads, cols: W),
                    qClip: try t.floats("l\(i).q_clip", qD),
                    relClip: try t.floats("l\(i).rel_clip", rD),
                    relBias: try t.floats("l\(i).rel_bias", s.relExtent * s.dRel),
                    mlpNorm: try t.floats("l\(i).mlp_norm", W),
                    router: try t.llmMatrix("l\(i).router", rows: s.experts, cols: W),
                    routerBias: try t.floats("l\(i).router_bias", s.experts),
                    eup: try t.llmMatrix("l\(i).eup", rows: s.experts * 2 * s.expertFF, cols: W, experts: s.experts),
                    edown: try t.llmMatrix("l\(i).edown", rows: s.experts * W, cols: s.expertFF, experts: s.experts),
                    msgQ: msgQ, ctrl: ctrls))
            }
        }

        var mtpWeights: MTP? = nil
        if t.has("mtp.shape") {
            let mshPtr = try t.raw("mtp.shape", bytes: 16 * 4, alignment: 4).assumingMemoryBound(to: UInt32.self)
            let mL = Int(mshPtr[0]), mD = Int(mshPtr[1]), mH = Int(mshPtr[2]), mKV = Int(mshPtr[3])
            let mHd = Int(mshPtr[4]), mI = Int(mshPtr[5]), mBlk = Int(mshPtr[6]), mWin = Int(mshPtr[7])
            let mR = Int(mshPtr[8]), mNTaps = Int(mshPtr[9])
            let mTaps = (Int(mshPtr[10]), Int(mshPtr[11]), Int(mshPtr[12]), Int(mshPtr[13]))
            let localMask = Int(mshPtr[14])
            let msc = try t.floats("mtp.scalars", 4)
            let fuseAlpha = try t.floats("mtp.fuse_alpha", (mL + 1) * mNTaps)
            let maskEmbed = try t.floats("mtp.mask_embed", mD)
            let mNorm = try t.floats("mtp.norm", mD)
            let mqD = mH * mHd, mkvD = mKV * mHd
            var mLayers: [MTPLayer] = []
            mLayers.reserveCapacity(mL)
            for i in 0..<mL {
                mLayers.append(MTPLayer(
                    isLocal: ((localMask >> i) & 1) != 0,
                    dflareNorm: try t.floats("mtp.l\(i).dflare_norm", mD),
                    inNorm: try t.floats("mtp.l\(i).in_norm", mD),
                    postNorm: try t.floats("mtp.l\(i).post_norm", mD),
                    qNorm: try t.floats("mtp.l\(i).q_norm", mHd),
                    kNorm: try t.floats("mtp.l\(i).k_norm", mHd),
                    kNormCtx: try t.floats("mtp.l\(i).k_norm_ctx", mHd),
                    wq: try t.llmMatrix("mtp.l\(i).wq", rows: mqD, cols: mD),
                    wk: try t.llmMatrix("mtp.l\(i).wk", rows: mkvD, cols: mD),
                    wv: try t.llmMatrix("mtp.l\(i).wv", rows: mkvD, cols: mD),
                    wkCtx: try t.llmMatrix("mtp.l\(i).wk_ctx", rows: mkvD, cols: mD),
                    wvCtx: try t.llmMatrix("mtp.l\(i).wv_ctx", rows: mkvD, cols: mD),
                    wo: try t.llmMatrix("mtp.l\(i).wo", rows: mD, cols: mqD),
                    wg: try t.llmMatrix("mtp.l\(i).wg", rows: mI, cols: mD),
                    wu: try t.llmMatrix("mtp.l\(i).wu", rows: mI, cols: mD),
                    wd: try t.llmMatrix("mtp.l\(i).wd", rows: mD, cols: mI)))
            }
            let w1CBytes = s.vocabPad * mR
            let w1SBytes = s.vocabPad * (mR / 32) * 2
            mtpWeights = MTP(
                layers: mL, width: mD, heads: mH, kvHeads: mKV, headDim: mHd, interDim: mI,
                blockSize: mBlk, swaWindow: mWin, rank: mR, nTaps: mNTaps, taps: mTaps,
                rmsEps: msc[0], ropeTheta: msc[1],
                fuseAlpha: fuseAlpha, maskEmbed: maskEmbed, norm: mNorm,
                layerWeights: mLayers,
                mhDflareNorm: try t.floats("mtp.mh.dflare_norm", mD),
                mhW1Codes: try t.raw("mtp.mh.w1.codes", bytes: w1CBytes, alignment: 16),
                mhW1CodesBytes: w1CBytes,
                mhW1Scales: try t.raw("mtp.mh.w1.scales", bytes: w1SBytes, alignment: 2),
                mhW1ScalesBytes: w1SBytes,
                mhRnnW: try t.llmMatrix("mtp.mh.rnn_w", rows: 3 * mR, cols: 2 * mR + 2 * mD),
                mhRnnB: try t.floats("mtp.mh.rnn_b", 3 * mR),
                mhFoldW: try t.llmMatrix("mtp.mh.fold_w", rows: s.vocabPad, cols: mR),
                mhFoldB: try t.floats("mtp.mh.fold_b", s.vocabPad))
        }

        self.shape = s
        self.rmsEps = sc[0]
        self.qkClip = sc[1]
        self.relClip = sc[2]
        self.logFloor = sc[3]
        self.logAlpha = sc[4]
        self.routeScale = sc[5]
        self.gateSoftcap = sc[6]
        self.upSoftcap = sc[7]
        self.logitSoftcap = sc[8]
        self.layerTypes = Array(UnsafeBufferPointer(start: ltPtr, count: s.layers))
        self.embed = embed
        self.embedIsQ8 = embedIsQ8
        self.embedQ8Codes = embedQ8Codes
        self.embedQ8Scales = embedQ8Scales
        self.embedNorm = embedNorm
        self.outResQuery = outResQuery
        self.outNorm = outNorm
        self.unembed = unembed
        self.layers = layers
        self.mtp = mtpWeights
        self.entryOffsets = t.entryOffsets
        self.map = m
        self.fileBase = UnsafeRawPointer(m)
        self.fileSize = size
        ok = true
    }

    deinit { ant_unmap(map, fileSize) }
}

public struct DenseLLMShape: Sendable, Equatable {
    public let layers: Int
    public let width: Int
    public let vocab: Int
    public let maxPositions: Int
    public let heads: Int
    public let kvHeads: Int
    public let headDim: Int
    public let ropeDims: Int
    public let ff: Int
    public let tiedEmbed: Bool
    public let eos: Int
    public let flags: Int

    public var hasLogAttnScale: Bool { (flags & 1) != 0 }
}

public final class DenseLLMWeights: @unchecked Sendable {
    public struct Layer: @unchecked Sendable {
        package let inNorm: UnsafePointer<Float>
        public let qkv: AntLLMMatrix
        public let o: AntLLMMatrix
        package let ffNorm: UnsafePointer<Float>
        public let gateUp: AntLLMMatrix
        public let down: AntLLMMatrix
    }

    public let shape: DenseLLMShape
    public let eps: Float
    public let attnScaleBeta: Float
    public let attnScaleFloor: Float
    public let ropeMscale: Float
    package let invFreq: UnsafePointer<Float>
    package let finalNorm: UnsafePointer<Float>
    public let embed: AntLLMMatrix
    public let head: AntLLMMatrix
    public let layers: [Layer]
    public let eagle3: Eagle3Weights?
    package let entryOffsets: [Int]
    package let fileBase: UnsafeRawPointer
    package let fileSize: Int

    private let map: UnsafeMutableRawPointer

    public init(path: String) throws {
        var size = 0
        guard let m = ant_map(path, &size) else { throw AntKernelsError.open(path) }
        var ok = false
        defer { if !ok { ant_unmap(m, size) } }

        let c = try Container(base: UnsafeRawPointer(m), size: size)
        guard c.family == AntLLMFamily.dense.rawValue else {
            throw AntKernelsError.format("expected Dense family, got 0x\(String(c.family, radix: 16))")
        }
        let words = try c.shape(12)
        let t = c.table
        let s = DenseLLMShape(
            layers: words[0], width: words[1], vocab: words[2], maxPositions: words[3],
            heads: words[4], kvHeads: words[5], headDim: words[6], ropeDims: words[7],
            ff: words[8], tiedEmbed: words[9] != 0, eos: words[10], flags: words[11])
        guard s.layers > 0, s.width > 0, s.width % 32 == 0, s.vocab > 0, s.vocab % 4 == 0,
              s.maxPositions > 0, s.heads > 0, s.kvHeads > 0, s.heads % s.kvHeads == 0,
              s.headDim > 0, s.headDim % 2 == 0, s.ropeDims > 0, s.ropeDims <= s.headDim,
              s.ropeDims % 2 == 0, s.ff > 0, s.ff % 32 == 0, s.eos >= 0, s.eos < s.vocab else {
            throw AntKernelsError.format("invalid Dense shape \(s)")
        }

        let sc = try t.floats("scalars", 4)
        let invFreq = try t.floats("rope.inv_freq", s.ropeDims / 2)
        let finalNorm = try t.floats("final_norm", s.width)
        let head = try t.llmMatrix("head", rows: s.vocab, cols: s.width)
        let embed = s.tiedEmbed ? head : try t.llmMatrix("embed", rows: s.vocab, cols: s.width)

        var layers: [Layer] = []
        layers.reserveCapacity(s.layers)
        let qkvRows = (s.heads + 2 * s.kvHeads) * s.headDim
        for i in 0..<s.layers {
            layers.append(Layer(
                inNorm: try t.floats("l\(i).in_norm", s.width),
                qkv: try t.llmMatrix("l\(i).qkv", rows: qkvRows, cols: s.width),
                o: try t.llmMatrix("l\(i).o", rows: s.width, cols: s.heads * s.headDim),
                ffNorm: try t.floats("l\(i).ff_norm", s.width),
                gateUp: try t.llmMatrix("l\(i).gate_up", rows: 2 * s.ff, cols: s.width),
                down: try t.llmMatrix("l\(i).down", rows: s.width, cols: s.ff)))
        }

        self.shape = s
        self.eps = sc[0]
        self.attnScaleBeta = sc[1]
        self.attnScaleFloor = sc[2]
        self.ropeMscale = sc[3] > 0 ? sc[3] : 1.0
        self.invFreq = invFreq
        self.finalNorm = finalNorm
        self.embed = embed
        self.head = head
        self.layers = layers
        self.eagle3 = try Eagle3Weights(bakedIn: t, fileBase: UnsafeRawPointer(m), fileSize: size)
        self.entryOffsets = t.entryOffsets
        self.fileBase = UnsafeRawPointer(m)
        self.map = m
        self.fileSize = size
        ok = true
    }

    deinit { ant_unmap(map, fileSize) }
}

public struct GptOssShape: Sendable, Equatable {
    public let layers: Int
    public let width: Int
    public let vocab: Int
    public let maxPositions: Int
    public let heads: Int
    public let kvHeads: Int
    public let headDim: Int
    public let ff: Int
    public let experts: Int
    public let topK: Int
    public let slideWindow: Int
    public let eos: Int
    public let padId: Int
    public let flags: Int
}

public final class GptOssWeights: @unchecked Sendable {
    public struct Layer: @unchecked Sendable {
        public let isGlobal: Bool
        package let inNorm: UnsafePointer<Float>
        public let qkv: AntLLMMatrix
        package let qkvBias: UnsafePointer<Float>
        package let sinks: UnsafePointer<Float>
        public let o: AntLLMMatrix
        package let oBias: UnsafePointer<Float>
        package let ffNorm: UnsafePointer<Float>
        public let router: AntLLMMatrix
        package let routerBias: UnsafePointer<Float>
        public let gateUp: AntLLMMatrix
        package let gateUpBias: UnsafePointer<Float>
        public let down: AntLLMMatrix
        package let downBias: UnsafePointer<Float>
    }

    public let shape: GptOssShape
    public let eps: Float
    public let swigluAlpha: Float
    public let swigluLimit: Float
    public let ropeMscale: Float
    package let invFreq: UnsafePointer<Float>
    package let finalNorm: UnsafePointer<Float>
    public let embed: AntLLMMatrix
    public let head: AntLLMMatrix
    public let layers: [Layer]
    public let eagle3: Eagle3Weights?
    package let entryOffsets: [Int]
    package let fileBase: UnsafeRawPointer
    package let fileSize: Int

    private let map: UnsafeMutableRawPointer

    public init(path: String) throws {
        var size = 0
        guard let m = ant_map(path, &size) else { throw AntKernelsError.open(path) }
        var ok = false
        defer { if !ok { ant_unmap(m, size) } }

        let c = try Container(base: UnsafeRawPointer(m), size: size)
        guard c.family == AntLLMFamily.gptoss.rawValue else {
            throw AntKernelsError.format("expected GptOss family, got 0x\(String(c.family, radix: 16))")
        }
        let words = try c.shape(14)
        let t = c.table
        let s = GptOssShape(
            layers: words[0], width: words[1], vocab: words[2], maxPositions: words[3],
            heads: words[4], kvHeads: words[5], headDim: words[6], ff: words[7],
            experts: words[8], topK: words[9], slideWindow: words[10],
            eos: words[11], padId: words[12], flags: words[13])
        guard s.layers > 0, s.width > 0, s.width % 32 == 0, s.vocab > 0, s.vocab % 4 == 0,
              s.maxPositions > 0, s.heads > 0, s.kvHeads > 0, s.heads % s.kvHeads == 0,
              s.headDim > 0, s.headDim % 2 == 0, s.ff > 0, s.ff % 32 == 0,
              s.experts > 0, s.topK > 0, s.topK <= s.experts, s.eos >= 0, s.eos < s.vocab else {
            throw AntKernelsError.format("invalid GptOss shape \(s)")
        }

        let sc = try t.floats("scalars", 4)
        let ltPtr = try t.raw("layer_types", bytes: s.layers, alignment: 1).assumingMemoryBound(to: UInt8.self)
        let invFreq = try t.floats("rope.inv_freq", s.headDim / 2)
        let finalNorm = try t.floats("final_norm", s.width)
        let embed = try t.llmMatrix("embed", rows: s.vocab, cols: s.width)
        let head = try t.llmMatrix("head", rows: s.vocab, cols: s.width)

        var layers: [Layer] = []
        layers.reserveCapacity(s.layers)
        let qkvRows = (s.heads + 2 * s.kvHeads) * s.headDim
        for i in 0..<s.layers {
            layers.append(Layer(
                isGlobal: ltPtr[i] != 0,
                inNorm: try t.floats("l\(i).in_norm", s.width),
                qkv: try t.llmMatrix("l\(i).qkv", rows: qkvRows, cols: s.width),
                qkvBias: try t.floats("l\(i).qkv_bias", qkvRows),
                sinks: try t.floats("l\(i).sinks", s.heads),
                o: try t.llmMatrix("l\(i).o", rows: s.width, cols: s.heads * s.headDim),
                oBias: try t.floats("l\(i).o_bias", s.width),
                ffNorm: try t.floats("l\(i).ff_norm", s.width),
                router: try t.llmMatrix("l\(i).router", rows: s.experts, cols: s.width),
                routerBias: try t.floats("l\(i).router_bias", s.experts),
                gateUp: try t.llmMatrix("l\(i).gate_up", rows: s.experts * 2 * s.ff, cols: s.width, experts: s.experts),
                gateUpBias: try t.floats("l\(i).gate_up_bias", s.experts * 2 * s.ff),
                down: try t.llmMatrix("l\(i).down", rows: s.experts * s.width, cols: s.ff, experts: s.experts),
                downBias: try t.floats("l\(i).down_bias", s.experts * s.width)))
        }

        self.shape = s
        self.eps = sc[0]
        self.swigluAlpha = sc[1]
        self.swigluLimit = sc[2]
        self.ropeMscale = sc[3] > 0 ? sc[3] : 1.0
        self.invFreq = invFreq
        self.finalNorm = finalNorm
        self.embed = embed
        self.head = head
        self.layers = layers
        self.eagle3 = try Eagle3Weights(bakedIn: t, fileBase: UnsafeRawPointer(m), fileSize: size)
        self.entryOffsets = t.entryOffsets
        self.fileBase = UnsafeRawPointer(m)
        self.map = m
        self.fileSize = size
        ok = true
    }

    deinit { ant_unmap(map, fileSize) }
}

public struct DiffusionGemmaShape: Sendable, Equatable {
    public let layers: Int
    public let width: Int
    public let vocab: Int
    public let maxPositions: Int
    public let heads: Int
    public let slideKVHeads: Int
    public let fullKVHeads: Int
    public let slideHeadDim: Int
    public let fullHeadDim: Int
    public let sharedFF: Int
    public let moeFF: Int
    public let experts: Int
    public let topK: Int
    public let slideWindow: Int
    public let canvasLength: Int
    public let eos: Int
}

public final class DiffusionGemmaWeights: @unchecked Sendable {
    public struct Layer: @unchecked Sendable {
        public let isGlobal: Bool
        public let headDim: Int
        public let kvHeads: Int
        package let inNorm: UnsafePointer<Float>
        package let postAttNorm: UnsafePointer<Float>
        package let preFFNorm: UnsafePointer<Float>
        package let postFFNorm1: UnsafePointer<Float>
        package let preFFNorm2: UnsafePointer<Float>
        package let postFFNorm2: UnsafePointer<Float>
        package let postFFNorm: UnsafePointer<Float>
        public let scalar: Float
        package let qNorm: UnsafePointer<Float>
        package let kNorm: UnsafePointer<Float>
        public let qkv: AntLLMMatrix
        public let o: AntLLMMatrix
        public let mlpGateUp: AntLLMMatrix
        public let mlpDown: AntLLMMatrix
        package let routerScale: UnsafePointer<Float>
        package let routerPerExpertScale: UnsafePointer<Float>
        public let routerProj: AntLLMMatrix
        public let expertsGateUp: AntLLMMatrix
        public let expertsDown: AntLLMMatrix
    }

    public let shape: DiffusionGemmaShape
    public let eps: Float
    public let slideRopeTheta: Float
    public let fullRopeTheta: Float
    public let fullPartialRotary: Float
    public let softcap: Float
    public let embedScale: Float
    package let invSlide: UnsafePointer<Float>
    package let invGlobal: UnsafePointer<Float>
    public let head: AntLLMMatrix
    package let finalNorm: UnsafePointer<Float>
    package let scPreNorm: UnsafePointer<Float>
    public let scGateUp: AntLLMMatrix
    public let scDown: AntLLMMatrix
    public let layers: [Layer]
    package let entryOffsets: [Int]
    package let fileBase: UnsafeRawPointer
    package let fileSize: Int
    private let map: UnsafeMutableRawPointer

    public init(path: String) throws {
        var size = 0
        guard let m = ant_map(path, &size) else { throw AntKernelsError.open(path) }
        var ok = false
        defer { if !ok { ant_unmap(m, size) } }

        let c = try Container(base: UnsafeRawPointer(m), size: size)
        guard c.family == AntLLMFamily.diffusionGemma.rawValue else {
            throw AntKernelsError.format("expected DiffusionGemma family 0x8000000C, got 0x\(String(c.family, radix: 16))")
        }
        let sh = try c.shape(16)
        let s = DiffusionGemmaShape(
            layers: sh[0], width: sh[1], vocab: sh[2], maxPositions: sh[3],
            heads: sh[4], slideKVHeads: sh[5], fullKVHeads: sh[6],
            slideHeadDim: sh[7], fullHeadDim: sh[8],
            sharedFF: sh[9], moeFF: sh[10], experts: sh[11], topK: sh[12],
            slideWindow: sh[13], canvasLength: sh[14], eos: sh[15]
        )
        guard s.layers > 0, s.width > 0, s.width % 32 == 0,
              s.vocab > 0, s.vocab % 4 == 0, s.maxPositions > 0,
              s.heads > 0, s.slideKVHeads > 0, s.fullKVHeads > 0,
              s.heads % s.slideKVHeads == 0, s.heads % s.fullKVHeads == 0,
              s.slideHeadDim > 0, s.slideHeadDim % 2 == 0,
              s.fullHeadDim > 0, s.fullHeadDim % 2 == 0,
              s.sharedFF > 0, s.sharedFF % 32 == 0,
              s.moeFF > 0, s.moeFF % 32 == 0,
              s.experts > 0, s.experts <= 256,
              s.topK > 0, s.topK <= s.experts, s.topK <= 16,
              s.canvasLength > 0, s.eos >= 0, s.eos < s.vocab else {
            throw AntKernelsError.format("invalid DiffusionGemma shape \(s)")
        }

        let t = c.table
        let ltPtr = try t.raw("layer_types", bytes: s.layers, alignment: 1).assumingMemoryBound(to: UInt8.self)
        let sc = try t.floats("scalars", 6)
        let invSlide = try t.floats("rope.slide", s.slideHeadDim / 2)
        let invGlobal = try t.floats("rope.global", s.fullHeadDim / 2)
        let head = try t.llmMatrix("head", rows: s.vocab, cols: s.width)
        let finalNorm = try t.floats("norm", s.width)
        let scPreNorm = try t.floats("sc.pre_norm", s.width)
        let scGateUp = try t.llmMatrix("sc.gate_up", rows: 2 * s.sharedFF, cols: s.width)
        let scDown = try t.llmMatrix("sc.down", rows: s.width, cols: s.sharedFF)

        var layers: [Layer] = []
        layers.reserveCapacity(s.layers)
        for i in 0..<s.layers {
            let isGlobal = ltPtr[i] != 0
            let hd = isGlobal ? s.fullHeadDim : s.slideHeadDim
            let kvh = isGlobal ? s.fullKVHeads : s.slideKVHeads
            let qkvRows = (s.heads + (isGlobal ? 1 : 2) * kvh) * hd
            let scalarPtr = try t.floats("l\(i).scalar", 1)
            layers.append(Layer(
                isGlobal: isGlobal, headDim: hd, kvHeads: kvh,
                inNorm: try t.floats("l\(i).in_norm", s.width),
                postAttNorm: try t.floats("l\(i).post_att_norm", s.width),
                preFFNorm: try t.floats("l\(i).pre_ff_norm", s.width),
                postFFNorm1: try t.floats("l\(i).post_ff_norm_1", s.width),
                preFFNorm2: try t.floats("l\(i).pre_ff_norm_2", s.width),
                postFFNorm2: try t.floats("l\(i).post_ff_norm_2", s.width),
                postFFNorm: try t.floats("l\(i).post_ff_norm", s.width),
                scalar: scalarPtr[0],
                qNorm: try t.floats("l\(i).q_norm", hd),
                kNorm: try t.floats("l\(i).k_norm", hd),
                qkv: try t.llmMatrix("l\(i).qkv", rows: qkvRows, cols: s.width),
                o: try t.llmMatrix("l\(i).o", rows: s.width, cols: s.heads * hd),
                mlpGateUp: try t.llmMatrix("l\(i).mlp.gate_up", rows: 2 * s.sharedFF, cols: s.width),
                mlpDown: try t.llmMatrix("l\(i).mlp.down", rows: s.width, cols: s.sharedFF),
                routerScale: try t.floats("l\(i).router.scale", s.width),
                routerPerExpertScale: try t.floats("l\(i).router.per_expert_scale", s.experts),
                routerProj: try t.llmMatrix("l\(i).router.proj", rows: s.experts, cols: s.width),
                expertsGateUp: try t.llmMatrix("l\(i).experts.gate_up", rows: s.experts * 2 * s.moeFF, cols: s.width, experts: s.experts),
                expertsDown: try t.llmMatrix("l\(i).experts.down", rows: s.experts * s.width, cols: s.moeFF, experts: s.experts)
            ))
        }

        self.shape = s
        self.eps = sc[0]
        self.slideRopeTheta = sc[1]
        self.fullRopeTheta = sc[2]
        self.fullPartialRotary = sc[3]
        self.softcap = sc[4]
        self.embedScale = sc[5]
        self.invSlide = invSlide
        self.invGlobal = invGlobal
        self.head = head
        self.finalNorm = finalNorm
        self.scPreNorm = scPreNorm
        self.scGateUp = scGateUp
        self.scDown = scDown
        self.layers = layers
        self.entryOffsets = t.entryOffsets
        self.fileBase = UnsafeRawPointer(m)
        self.fileSize = size
        self.map = m
        ok = true
    }

    deinit { ant_unmap(map, fileSize) }
}

public struct MuseGlimmerShape: Sendable, Equatable {
    public let layers: Int
    public let width: Int
    public let vocab: Int
    public let maxPositions: Int
    public let heads: Int
    public let kvHeads: Int
    public let headDim: Int
    public let ropeDims: Int
    public let ff: Int
    public let slideWindow: Int
    public let eos: Int
    public let pad: Int
    public let flags: Int
}

public final class MuseGlimmerWeights: @unchecked Sendable {
    public struct Layer: @unchecked Sendable {
        public let isGlobal: Bool
        package let inNorm: UnsafePointer<Float>
        package let postAttNorm: UnsafePointer<Float>
        package let preFFNorm: UnsafePointer<Float>
        package let postFFNorm: UnsafePointer<Float>
        public let qkv: AntLLMMatrix
        public let o: AntLLMMatrix
        public let gateUp: AntLLMMatrix
        public let down: AntLLMMatrix
    }

    public let shape: MuseGlimmerShape
    public let rmsEps: Float
    public let postNormEps: Float
    public let ropeTheta: Float
    public let qkScaleFactor: Float
    public let outputMultiplier: Float
    public let softcap: Float
    package let invFreq: UnsafePointer<Float>
    package let finalNorm: UnsafePointer<Float>
    public let embed: AntLLMMatrix
    public let head: AntLLMMatrix
    public let layers: [Layer]
    public let dflash: DFlash2Weights?
    package let entryOffsets: [Int]
    package let fileBase: UnsafeRawPointer
    package let fileSize: Int
    private final class MappedBacking: @unchecked Sendable {
        let ptr: UnsafeMutableRawPointer
        let size: Int
        init(ptr: UnsafeMutableRawPointer, size: Int) { self.ptr = ptr; self.size = size }
        deinit { ant_unmap(ptr, size) }
    }
    private let backing: MappedBacking

    public init(path: String) throws {
        var size = 0
        guard let m = ant_map(path, &size) else { throw AntKernelsError.open(path) }
        var ok = false
        defer { if !ok { ant_unmap(m, size) } }

        let c = try Container(base: UnsafeRawPointer(m), size: size)
        guard c.family == AntLLMFamily.museGlimmer.rawValue else {
            throw AntKernelsError.format("expected MuseGlimmer family 0x8000000D, got 0x\(String(c.family, radix: 16))")
        }
        let sh = try c.shape(13)
        let s = MuseGlimmerShape(
            layers: sh[0], width: sh[1], vocab: sh[2], maxPositions: sh[3],
            heads: sh[4], kvHeads: sh[5], headDim: sh[6], ropeDims: sh[7],
            ff: sh[8], slideWindow: sh[9], eos: sh[10], pad: sh[11], flags: sh[12]
        )
        guard s.layers > 0, s.width > 0, s.width % 32 == 0,
              s.vocab > 0, s.vocab % 4 == 0, s.maxPositions > 0,
              s.heads > 0, s.kvHeads > 0, s.heads % s.kvHeads == 0,
              s.headDim > 0, s.headDim <= 128, s.headDim % 2 == 0,
              s.ropeDims > 0, s.ropeDims <= s.headDim, s.ropeDims % 2 == 0,
              s.ff > 0, s.ff % 32 == 0, s.slideWindow > 0,
              s.eos >= 0, s.eos < s.vocab, s.pad >= 0, s.pad < s.vocab else {
            throw AntKernelsError.format("invalid MuseGlimmer shape \(s)")
        }

        let t = c.table
        let sc = try t.floats("scalars", 6)
        let ltPtr = try t.raw("layer_types", bytes: s.layers, alignment: 1).assumingMemoryBound(to: UInt8.self)
        let invFreq = try t.floats("rope.inv_freq", s.ropeDims / 2)
        let finalNorm = try t.floats("norm", s.width)
        let embed = try t.llmMatrix("embed", rows: s.vocab, cols: s.width)
        let head = try t.llmMatrix("head", rows: s.vocab, cols: s.width)

        let qDim = s.heads * s.headDim
        let kvDim = s.kvHeads * s.headDim
        let qkvRows = 2 * qDim + 2 * kvDim
        var layers: [Layer] = []
        layers.reserveCapacity(s.layers)
        for i in 0..<s.layers {
            layers.append(Layer(
                isGlobal: ltPtr[i] != 0,
                inNorm: try t.floats("l\(i).in_norm", s.width),
                postAttNorm: try t.floats("l\(i).post_att_norm", s.width),
                preFFNorm: try t.floats("l\(i).pre_ff_norm", s.width),
                postFFNorm: try t.floats("l\(i).post_ff_norm", s.width),
                qkv: try t.llmMatrix("l\(i).qkv", rows: qkvRows, cols: s.width),
                o: try t.llmMatrix("l\(i).o", rows: s.width, cols: qDim),
                gateUp: try t.llmMatrix("l\(i).gate_up", rows: 2 * s.ff, cols: s.width),
                down: try t.llmMatrix("l\(i).down", rows: s.width, cols: s.ff)
            ))
        }

        let backing = MappedBacking(ptr: m, size: size)
        ok = true  // MappedBacking now owns the unmap on any subsequent throw.
        let df = try DFlash2Weights(bakedIn: t, fileBase: UnsafeRawPointer(m), fileSize: size, owner: backing)
        if let df {
            guard df.shape.hidden == s.width, df.shape.vocab <= s.vocab else {
                throw AntKernelsError.format("baked dflash shape mismatch: hidden \(df.shape.hidden) vs \(s.width), vocab \(df.shape.vocab) vs \(s.vocab)")
            }
            for tid in df.taps {
                guard tid >= 0 && tid < s.layers else {
                    throw AntKernelsError.format("baked dflash tap layer \(tid) out of range 0..<\(s.layers)")
                }
            }
        }
        self.shape = s
        self.rmsEps = sc[0]
        self.postNormEps = sc[1]
        self.ropeTheta = sc[2]
        self.qkScaleFactor = sc[3]
        self.outputMultiplier = sc[4]
        self.softcap = sc[5]
        self.invFreq = invFreq
        self.finalNorm = finalNorm
        self.embed = embed
        self.head = head
        self.layers = layers
        self.dflash = df
        self.entryOffsets = t.entryOffsets
        self.fileBase = UnsafeRawPointer(m)
        self.fileSize = size
        self.backing = backing
    }
}
