import AntKernels
import CAntKernels
#if canImport(Glibc)
import Glibc
#elseif canImport(Android)
import Android
#elseif canImport(ucrt)
import ucrt
#elseif canImport(WASILibc)
import WASILibc
#else
import Darwin
#endif

/// Vision encoder container family (`0x800000E6`), matching `ml_core.export.ant.container.Family.VISION_ENCODER`.
public let antVisionEncoderFamilyID: UInt32 = 0x8000_00E6

public enum AntVisionArch: UInt32, Sendable, Equatable, CaseIterable, CustomStringConvertible {
    case qwenVL = 1
    case inkling2 = 2
    case gemma4 = 3
    case pixtral = 4

    public var description: String {
        switch self {
        case .qwenVL: "qwen_vl"
        case .inkling2: "inkling2"
        case .gemma4: "gemma4"
        case .pixtral: "pixtral"
        }
    }
}

public struct AntVisionFlags: OptionSet, Sendable, Equatable {
    public let rawValue: UInt32
    public init(rawValue: UInt32) { self.rawValue = rawValue }

    public static let hasClsToken     = AntVisionFlags(rawValue: 1 << 0)
    public static let hasLnPre        = AntVisionFlags(rawValue: 1 << 1)
    public static let hasLayerScale   = AntVisionFlags(rawValue: 1 << 2)
    public static let hasQkvBias      = AntVisionFlags(rawValue: 1 << 3)
    public static let hasMlpBias      = AntVisionFlags(rawValue: 1 << 4)
    public static let geluTanh        = AntVisionFlags(rawValue: 1 << 5)
    public static let rmsNorm         = AntVisionFlags(rawValue: 1 << 6)
    public static let gatedMlp        = AntVisionFlags(rawValue: 1 << 7)
    public static let qkNorm          = AntVisionFlags(rawValue: 1 << 8)
    public static let vNorm           = AntVisionFlags(rawValue: 1 << 9)
    public static let clippedLinears  = AntVisionFlags(rawValue: 1 << 10)
    public static let standardize     = AntVisionFlags(rawValue: 1 << 11)
    public static let hasProjBias     = AntVisionFlags(rawValue: 1 << 12)
    public static let hasMergerNorm   = AntVisionFlags(rawValue: 1 << 13)
    public static let hasPatchBias    = AntVisionFlags(rawValue: 1 << 14)

    public static let knownMask: UInt32 = (1 << 15) - 1
}

/// A contiguous span of precomputed multimodal embeddings spliced into LLM prefill at `tokenOffset`.
public struct AntLLMEmbeddingSpan: Sendable, Equatable {
    public let tokenOffset: Int
    public let tokenCount: Int
    public let embeddings: [Float]
    /// True for Gemma 4 local sliding-window layers, which attend bidirectionally inside an image/video block.
    public let bidirectional: Bool

    public init(tokenOffset: Int, tokenCount: Int, embeddings: [Float], bidirectional: Bool = false) {
        self.tokenOffset = tokenOffset
        self.tokenCount = tokenCount
        self.embeddings = embeddings
        self.bidirectional = bidirectional
    }
}

/// Multimodal prefill payload combining prompt token IDs with vision/audio embedding spans and optional 3D M-RoPE IDs.
public struct AntLLMMultimodalInput: Sendable, Equatable {
    public let tokens: [Int]
    public let spans: [AntLLMEmbeddingSpan]
    /// Optional absolute 3D M-RoPE position IDs laid out as `[T_0..T_{N-1}, H_0..H_{N-1}, W_0..W_{N-1}]`
    /// (count == 3 * tokens.count). Each entry is the exact rotary position used for that token across all backends.
    /// When nil, prompt tokens use the prior conversation delta (`position + mropeDelta`).
    public let mropePositionIDs: [Int32]?
    /// Absolute offset added to subsequent 1D cache positions (`effectivePos = position + mropePositionDelta`) after
    /// this prefill completes. Replaces any prior conversation delta across all backends.
    public let mropePositionDelta: Int

    public init(
        tokens: [Int],
        spans: [AntLLMEmbeddingSpan] = [],
        mropePositionIDs: [Int32]? = nil,
        mropePositionDelta: Int = 0
    ) {
        self.tokens = tokens
        self.spans = spans
        self.mropePositionIDs = mropePositionIDs
        self.mropePositionDelta = mropePositionDelta
    }
}

/// Applies interleaved 3D M-RoPE (`mrope_section = [11, 11, 10]` for `ropeDims = 64`) in place.
/// When `posT == posH && posH == posW`, delegates directly to `ant_llm_rope_apply` for exact 1D bit-parity.
package func antApplyInterleavedMRoPE(
    _ vec: UnsafeMutablePointer<Float>,
    headDim: Int,
    ropeDims: Int,
    invFreq: UnsafePointer<Float>,
    posT: Int,
    posH: Int,
    posW: Int,
    sectionH: Int = 11,
    sectionW: Int = 10
) {
    guard ropeDims > 0 else { return }
    if posT == posH && posH == posW {
        ant_llm_rope_apply(vec, Int32(headDim), Int32(ropeDims), invFreq, Int32(posT))
        return
    }
    let half = ropeDims / 2
    let limitH = sectionH * 3
    let limitW = sectionW * 3
    for i in 0..<half {
        let pos: Int
        if i < limitH && i % 3 == 1 {
            pos = posH
        } else if i < limitW && i % 3 == 2 {
            pos = posW
        } else {
            pos = posT
        }
        let angle = Float(pos) * invFreq[i]
        let c = cosf(angle)
        let s = sinf(angle)
        let x0 = vec[i]
        let x1 = vec[i + half]
        vec[i] = x0 * c - x1 * s
        vec[i + half] = x1 * c + x0 * s
    }
}

/// Builds a lookup table mapping prompt token index -> (spanIndex, offsetInSpan) for multimodal prefill.
package func antBuildMultimodalSpanLookup(
    _ input: AntLLMMultimodalInput,
    width: Int
) throws -> [(spanIndex: Int, rowInSpan: Int)?] {
    var map = [(spanIndex: Int, rowInSpan: Int)?](repeating: nil, count: input.tokens.count)
    for (si, sp) in input.spans.enumerated() {
        guard sp.tokenOffset >= 0, sp.tokenCount > 0, sp.tokenOffset + sp.tokenCount <= input.tokens.count else {
            throw AntKernelsError.format("multimodal span \(si) range \(sp.tokenOffset)..<\(sp.tokenOffset + sp.tokenCount) outside \(input.tokens.count) tokens")
        }
        guard sp.embeddings.count == sp.tokenCount * width else {
            throw AntKernelsError.format("multimodal span \(si) has \(sp.embeddings.count) floats, expected \(sp.tokenCount * width)")
        }
        for r in 0..<sp.tokenCount {
            guard map[sp.tokenOffset + r] == nil else {
                throw AntKernelsError.format("overlapping multimodal spans at token \(sp.tokenOffset + r)")
            }
            map[sp.tokenOffset + r] = (si, r)
        }
    }
    if let mrope = input.mropePositionIDs, mrope.count != 3 * input.tokens.count {
        throw AntKernelsError.format("mropePositionIDs count \(mrope.count) != 3 * \(input.tokens.count)")
    }
    return map
}

public final class AntVisionWeights: @unchecked Sendable {
    public struct Shape: Sendable, Equatable {
        public let arch: AntVisionArch
        public let layers: Int
        public let width: Int
        public let heads: Int
        public let headDim: Int
        public let ff: Int
        public let ffPad: Int
        public let outWidth: Int
        public let patchSize: Int
        public let temporalPatchSize: Int
        public let spatialMergeSize: Int
        public let inChannels: Int
        public let posGridH: Int
        public let posGridW: Int
        public let posTableLen: Int
        public let projHidden: Int
        public let imageTokenID: UInt32
        public let videoTokenID: UInt32
        public let visionStartID: UInt32
        public let flags: AntVisionFlags

        public var patchCols: Int { inChannels * temporalPatchSize * patchSize * patchSize }
        public var mergerInDim: Int { width * spatialMergeSize * spatialMergeSize }
    }

    public struct Scalars: Sendable, Equatable {
        public let normEps: Float
        public let ropeTheta: Float
        public let attnScale: Float
        public let mean: (Float, Float, Float)
        public let std: (Float, Float, Float)
        public let rescaleFactor: Float

        public static func == (lhs: Scalars, rhs: Scalars) -> Bool {
            lhs.normEps == rhs.normEps && lhs.ropeTheta == rhs.ropeTheta && lhs.attnScale == rhs.attnScale
                && lhs.mean == rhs.mean && lhs.std == rhs.std && lhs.rescaleFactor == rhs.rescaleFactor
        }
    }

    public struct SpecialIDs: Sendable, Equatable {
        public let visionEndID: UInt32
        public let imageBreakID: UInt32
        public let imageEndID: UInt32
        public let padTokenID: UInt32
    }

    package struct Layer: @unchecked Sendable {
        package let norm1W: UnsafePointer<Float>
        package let norm1B: UnsafePointer<Float>?
        package let norm2W: UnsafePointer<Float>
        package let norm2B: UnsafePointer<Float>?
        package let norm1PostW: UnsafePointer<Float>?
        package let norm2PostW: UnsafePointer<Float>?
        package let qNormW: UnsafePointer<Float>?
        package let kNormW: UnsafePointer<Float>?
        package let ls1: UnsafePointer<Float>?
        package let ls2: UnsafePointer<Float>?
        package let qkv: AntLLMMatrix
        package let qkvB: UnsafePointer<Float>?
        package let o: AntLLMMatrix
        package let oB: UnsafePointer<Float>?
        package let fc1: AntLLMMatrix?
        package let fc1B: UnsafePointer<Float>?
        package let fc2: AntLLMMatrix?
        package let fc2B: UnsafePointer<Float>?
        package let gateUp: AntLLMMatrix?
        package let down: AntLLMMatrix?
    }

    public let shape: Shape
    public let scalars: Scalars
    public let specialIDs: SpecialIDs
    public let source: String

    package let patchW: UnsafeRawPointer
    package let patchIsF16: Bool
    package let patchB: UnsafePointer<Float>?
    package let posEmbed: UnsafeRawPointer?
    package let posIsF16: Bool
    package let clsEmbed: UnsafePointer<Float>?
    package let clsPosEmbed: UnsafePointer<Float>?
    package let lnPreW: UnsafePointer<Float>?
    package let lnPreB: UnsafePointer<Float>?

    package let layers: [Layer]

    package let mergerNormW: UnsafePointer<Float>?
    package let mergerNormB: UnsafePointer<Float>?
    package let mergerMerge: AntLLMMatrix?
    package let mergerFc1: AntLLMMatrix?
    package let mergerFc1B: UnsafePointer<Float>?
    package let mergerFc2: AntLLMMatrix
    package let mergerFc2B: UnsafePointer<Float>?
    package let stdBias: UnsafePointer<Float>?
    package let stdScale: UnsafePointer<Float>?

    package let entryOffsets: [Int]
    package let fileBase: UnsafeRawPointer
    package let fileSize: Int
    private let map: UnsafeMutableRawPointer

    /// Fast header/table check for whether `path` is a standalone vision encoder or an LLM container with embedded `vis.*`.
    public static func hasVisionEncoder(atPath path: String) -> Bool {
        var size = 0
        guard let m = ant_map(path, &size) else { return false }
        defer { ant_unmap(m, size) }
        guard let c = try? Container(base: UnsafeRawPointer(m), size: size) else { return false }
        return c.table.has("vis.shape")
    }

    public init(path: String) throws {
        var size = 0
        guard let m = ant_map(path, &size) else { throw AntKernelsError.open(path) }
        var ok = false
        defer { if !ok { ant_unmap(m, size) } }

        let c = try Container(base: UnsafeRawPointer(m), size: size)
        let t = c.table
        guard t.has("vis.shape") else {
            throw AntKernelsError.format("\(path) does not contain vis.shape")
        }
        let shapePtr = try t.raw("vis.shape", bytes: 20 * 4, alignment: 4).assumingMemoryBound(to: UInt32.self)
        let rawShape = (0..<20).map { shapePtr[$0] }
        guard let arch = AntVisionArch(rawValue: rawShape[0]) else {
            throw AntKernelsError.format("unknown vision encoder arch \(rawShape[0])")
        }
        let flagsRaw = rawShape[19]
        guard (flagsRaw & ~AntVisionFlags.knownMask) == 0 else {
            throw AntKernelsError.format("unknown vision encoder flags 0x\(String(flagsRaw, radix: 16))")
        }
        let flags = AntVisionFlags(rawValue: flagsRaw)
        let s = Shape(
            arch: arch,
            layers: Int(rawShape[1]),
            width: Int(rawShape[2]),
            heads: Int(rawShape[3]),
            headDim: Int(rawShape[4]),
            ff: Int(rawShape[5]),
            ffPad: Int(rawShape[6]),
            outWidth: Int(rawShape[7]),
            patchSize: Int(rawShape[8]),
            temporalPatchSize: Int(rawShape[9]),
            spatialMergeSize: Int(rawShape[10]),
            inChannels: Int(rawShape[11]),
            posGridH: Int(rawShape[12]),
            posGridW: Int(rawShape[13]),
            posTableLen: Int(rawShape[14]),
            projHidden: Int(rawShape[15]),
            imageTokenID: rawShape[16],
            videoTokenID: rawShape[17],
            visionStartID: rawShape[18],
            flags: flags
        )
        guard (1...128).contains(s.layers), s.width > 0, s.width % 32 == 0,
              s.heads > 0, s.headDim > 0, s.heads * s.headDim == s.width, s.headDim % 4 == 0,
              s.ff > 0, s.ffPad >= s.ff, s.ffPad % 32 == 0,
              s.outWidth > 0, s.outWidth % 32 == 0,
              (1...64).contains(s.patchSize), (1...8).contains(s.temporalPatchSize),
              (1...8).contains(s.spatialMergeSize), (1...4).contains(s.inChannels) else {
            throw AntKernelsError.format("invalid vis.shape dimensions")
        }
        switch arch {
        case .qwenVL:
            guard s.posGridH > 0, s.posGridW > 0, s.posGridH * s.posGridW == s.posTableLen else {
                throw AntKernelsError.format("qwen_vl pos grid \(s.posGridH)x\(s.posGridW) != posTableLen \(s.posTableLen)")
            }
            guard !flags.contains(.rmsNorm), flags.contains(.hasMergerNorm), !flags.contains(.gatedMlp) else {
                throw AntKernelsError.format("qwen_vl missing required vision flags")
            }
        case .inkling2:
            guard s.posGridH > 0, s.posGridW > 0, s.posGridH * s.posGridW == s.posTableLen else {
                throw AntKernelsError.format("inkling2 pos grid \(s.posGridH)x\(s.posGridW) != posTableLen \(s.posTableLen)")
            }
            guard !flags.contains(.rmsNorm), flags.contains(.hasClsToken), flags.contains(.hasLnPre),
                  flags.contains(.hasLayerScale), !flags.contains(.gatedMlp) else {
                throw AntKernelsError.format("inkling2 missing required vision flags")
            }
        case .gemma4:
            guard s.posTableLen > 0 else {
                throw AntKernelsError.format("gemma4 requires non-zero posTableLen")
            }
        case .pixtral:
            break
        }

        let sc = try t.floats("vis.scalars", 10)
        guard sc[0] > 0 && sc[0].isFinite && sc[1] > 0 && sc[1].isFinite && sc[2] > 0 && sc[2].isFinite else {
            throw AntKernelsError.format("invalid vis.scalars eps/theta/scale")
        }
        let scalars = Scalars(
            normEps: sc[0], ropeTheta: sc[1], attnScale: sc[2],
            mean: (sc[3], sc[4], sc[5]), std: (sc[6], sc[7], sc[8]),
            rescaleFactor: sc[9]
        )

        let sp = try t.raw("vis.special_ids", bytes: 4 * 4, alignment: 4).assumingMemoryBound(to: UInt32.self)
        let specialIDs = SpecialIDs(visionEndID: sp[0], imageBreakID: sp[1], imageEndID: sp[2], padTokenID: sp[3])

        guard let srcSize = t.size("vis.source"), srcSize > 0 else {
            throw AntKernelsError.format("missing vis.source")
        }
        let srcPtr = try t.raw("vis.source", bytes: srcSize, alignment: 1)
        let source = String(decoding: UnsafeRawBufferPointer(start: srcPtr, count: srcSize), as: UTF8.self)

        // Patch weights (f16 or f32)
        let patchElems = s.width * s.patchCols
        let pwSize = t.size("vis.patch.w") ?? -1
        let patchW: UnsafeRawPointer
        let patchIsF16: Bool
        if pwSize == patchElems * 2 {
            patchW = try t.raw("vis.patch.w", bytes: patchElems * 2, alignment: 2)
            patchIsF16 = true
        } else if pwSize == patchElems * 4 {
            patchW = try t.raw("vis.patch.w", bytes: patchElems * 4, alignment: 4)
            patchIsF16 = false
        } else {
            throw AntKernelsError.format("vis.patch.w size \(pwSize) does not match f16 or f32 for \(patchElems) elements")
        }
        let patchB = flags.contains(.hasPatchBias) ? try t.floats("vis.patch.b", s.width) : nil

        // Position embeddings
        let posCount: Int
        switch arch {
        case .qwenVL, .inkling2: posCount = s.posTableLen * s.width
        case .gemma4: posCount = 2 * s.posTableLen * s.width
        case .pixtral: posCount = 0
        }
        var posEmbed: UnsafeRawPointer? = nil
        var posIsF16 = true
        if posCount > 0 {
            let peSize = t.size("vis.pos_embed") ?? -1
            if peSize == posCount * 2 {
                posEmbed = try t.raw("vis.pos_embed", bytes: posCount * 2, alignment: 2)
                posIsF16 = true
            } else if peSize == posCount * 4 {
                posEmbed = try t.raw("vis.pos_embed", bytes: posCount * 4, alignment: 4)
                posIsF16 = false
            } else {
                throw AntKernelsError.format("vis.pos_embed size \(peSize) does not match f16 or f32 for \(posCount) elements")
            }
        }

        let clsEmbed = flags.contains(.hasClsToken) ? try t.floats("vis.cls_embed", s.width) : nil
        let clsPosEmbed = flags.contains(.hasClsToken) ? try t.floats("vis.cls_pos_embed", s.width) : nil
        let isRMS = flags.contains(.rmsNorm)
        let lnPreW = flags.contains(.hasLnPre) ? try t.floats("vis.ln_pre.w", s.width) : nil
        let lnPreB = (flags.contains(.hasLnPre) && !isRMS) ? try t.floats("vis.ln_pre.b", s.width) : nil

        var layers: [Layer] = []
        layers.reserveCapacity(s.layers)
        for i in 0..<s.layers {
            let p = "vis.l\(i)."
            let norm1W = try t.floats(p + "norm1.w", s.width)
            let norm1B = isRMS ? nil : try t.floats(p + "norm1.b", s.width)
            let norm2W = try t.floats(p + "norm2.w", s.width)
            let norm2B = isRMS ? nil : try t.floats(p + "norm2.b", s.width)
            let norm1PostW = arch == .gemma4 ? try t.floats(p + "norm1_post.w", s.width) : nil
            let norm2PostW = arch == .gemma4 ? try t.floats(p + "norm2_post.w", s.width) : nil
            let qNormW = flags.contains(.qkNorm) ? try t.floats(p + "q_norm.w", s.headDim) : nil
            let kNormW = flags.contains(.qkNorm) ? try t.floats(p + "k_norm.w", s.headDim) : nil
            let ls1 = flags.contains(.hasLayerScale) ? try t.floats(p + "ls1", s.width) : nil
            let ls2 = flags.contains(.hasLayerScale) ? try t.floats(p + "ls2", s.width) : nil
            let qkv = try t.llmMatrix(p + "qkv", rows: 3 * s.width, cols: s.width)
            let qkvB = flags.contains(.hasQkvBias) ? try t.floats(p + "qkv.b", 3 * s.width) : nil
            let o = try t.llmMatrix(p + "o", rows: s.width, cols: s.width)
            let oB = flags.contains(.hasQkvBias) ? try t.floats(p + "o.b", s.width) : nil

            let fc1: AntLLMMatrix?
            let fc1B: UnsafePointer<Float>?
            let fc2: AntLLMMatrix?
            let fc2B: UnsafePointer<Float>?
            let gateUp: AntLLMMatrix?
            let down: AntLLMMatrix?
            if flags.contains(.gatedMlp) {
                fc1 = nil; fc1B = nil; fc2 = nil; fc2B = nil
                gateUp = try t.llmMatrix(p + "gate_up", rows: 2 * s.ffPad, cols: s.width)
                down = try t.llmMatrix(p + "down", rows: s.width, cols: s.ffPad)
            } else {
                fc1 = try t.llmMatrix(p + "fc1", rows: s.ffPad, cols: s.width)
                fc1B = flags.contains(.hasMlpBias) ? try t.floats(p + "fc1.b", s.ffPad) : nil
                fc2 = try t.llmMatrix(p + "fc2", rows: s.width, cols: s.ffPad)
                fc2B = flags.contains(.hasMlpBias) ? try t.floats(p + "fc2.b", s.width) : nil
                gateUp = nil; down = nil
            }
            layers.append(Layer(
                norm1W: norm1W, norm1B: norm1B, norm2W: norm2W, norm2B: norm2B,
                norm1PostW: norm1PostW, norm2PostW: norm2PostW,
                qNormW: qNormW, kNormW: kNormW, ls1: ls1, ls2: ls2,
                qkv: qkv, qkvB: qkvB, o: o, oB: oB,
                fc1: fc1, fc1B: fc1B, fc2: fc2, fc2B: fc2B,
                gateUp: gateUp, down: down
            ))
        }

        let mergerNormW = flags.contains(.hasMergerNorm) ? try t.floats("vis.merger.norm.w", s.width) : nil
        let mergerNormB = (flags.contains(.hasMergerNorm) && !isRMS) ? try t.floats("vis.merger.norm.b", s.width) : nil
        let mergerMerge: AntLLMMatrix?
        let mergerFc1: AntLLMMatrix?
        let mergerFc1B: UnsafePointer<Float>?
        let mergerFc2: AntLLMMatrix
        let mergerFc2B: UnsafePointer<Float>?
        switch arch {
        case .qwenVL, .inkling2:
            mergerMerge = nil
            mergerFc1 = try t.llmMatrix("vis.merger.fc1", rows: s.projHidden, cols: s.mergerInDim)
            mergerFc1B = flags.contains(.hasProjBias) ? try t.floats("vis.merger.fc1.b", s.projHidden) : nil
            mergerFc2 = try t.llmMatrix("vis.merger.fc2", rows: s.outWidth, cols: s.projHidden)
            mergerFc2B = flags.contains(.hasProjBias) ? try t.floats("vis.merger.fc2.b", s.outWidth) : nil
        case .gemma4:
            mergerMerge = nil; mergerFc1 = nil; mergerFc1B = nil
            mergerFc2 = try t.llmMatrix("vis.merger.fc2", rows: s.outWidth, cols: s.width)
            mergerFc2B = flags.contains(.hasProjBias) ? try t.floats("vis.merger.fc2.b", s.outWidth) : nil
        case .pixtral:
            mergerMerge = try t.llmMatrix("vis.merger.merge", rows: s.width, cols: s.mergerInDim)
            mergerFc1 = try t.llmMatrix("vis.merger.fc1", rows: s.projHidden, cols: s.width)
            mergerFc1B = flags.contains(.hasProjBias) ? try t.floats("vis.merger.fc1.b", s.projHidden) : nil
            mergerFc2 = try t.llmMatrix("vis.merger.fc2", rows: s.outWidth, cols: s.projHidden)
            mergerFc2B = flags.contains(.hasProjBias) ? try t.floats("vis.merger.fc2.b", s.outWidth) : nil
        }

        let stdBias = flags.contains(.standardize) ? try t.floats("vis.std_bias", s.width) : nil
        let stdScale = flags.contains(.standardize) ? try t.floats("vis.std_scale", s.width) : nil

        self.shape = s
        self.scalars = scalars
        self.specialIDs = specialIDs
        self.source = source
        self.patchW = patchW
        self.patchIsF16 = patchIsF16
        self.patchB = patchB
        self.posEmbed = posEmbed
        self.posIsF16 = posIsF16
        self.clsEmbed = clsEmbed
        self.clsPosEmbed = clsPosEmbed
        self.lnPreW = lnPreW
        self.lnPreB = lnPreB
        self.layers = layers
        self.mergerNormW = mergerNormW
        self.mergerNormB = mergerNormB
        self.mergerMerge = mergerMerge
        self.mergerFc1 = mergerFc1
        self.mergerFc1B = mergerFc1B
        self.mergerFc2 = mergerFc2
        self.mergerFc2B = mergerFc2B
        self.stdBias = stdBias
        self.stdScale = stdScale
        self.entryOffsets = t.entryOffsets
        self.fileBase = UnsafeRawPointer(m)
        self.fileSize = size
        self.map = m
        ok = true
    }

    deinit {
        ant_unmap(map, fileSize)
    }
}
