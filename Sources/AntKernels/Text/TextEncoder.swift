// A text encoder's weights from a text file (family 3 of the container): token and position embeddings, post-LN
// transformer layers, and per function the ops after the trunk (a masked mean or an attention pool then linear heads, a
// linear over every kept token, or an n-gram bag beside the trunk). Shape word 8 picks the layers: 0 post-LN (BERT,
// RoBERTa), 1 pre-LN (ModernBERT: rotary positions, a window per layer, a gated GELU, norms without biases and a final
// norm; `Pre`). Layout in ml-core's
// `ml_core/export/ant/text.py`.
import CAntKernels

public final class TextEncoder: @unchecked Sendable {
    public struct Layer {
        let qkv: Q4Matrix, o: Q4Matrix, up: Q4Matrix, down: Q4Matrix
        let qkvB: UnsafePointer<Float>, oB: UnsafePointer<Float>, upB: UnsafePointer<Float>, downB: UnsafePointer<Float>
        let norm1: Norm, norm2: Norm
        var matrices: [Q4Matrix] { [qkv, o, up, down] }
    }

    /// A pre-LN layer: `norm1` nil where the attention reads the residual itself (ModernBERT's first layer); `up` holds
    /// the GELU's rows, then the gate's [2 ff][width]; `window` 0 for a global layer, else the keys a query reaches on
    /// each side.
    public struct PreLayer {
        let qkv: Q4Matrix, o: Q4Matrix, up: Q4Matrix, down: Q4Matrix
        let norm1: UnsafePointer<Float>?, norm2: UnsafePointer<Float>
        let window: Int
        var matrices: [Q4Matrix] { [qkv, o, up, down] }
    }
    /// The pre-LN trunk's own weights. The token table is 4-bit palettes (`codes` two a byte, low nibble first, row
    /// after row; `palette` 16 fp16 values per 16 rows) when `codes` is set, else the Q8 or Q4 `tokens` matrix.
    public struct Pre {
        let layers: [PreLayer]
        let final: UnsafePointer<Float>
        let invFreq: UnsafePointer<Float>
        let codes: UnsafePointer<UInt8>?, palette: UnsafePointer<UInt16>?
        /// Zeros the width long: the bias of every norm, which these layers hold none of.
        let zeros: UnsafeMutablePointer<Float>
    }
    /// The first value of shape word 8 the pre-LN arrangement takes.
    static let preLN = 1

    /// 7 normalizes a tensor to unit length; 8 appends the function's float input to a tensor (Gist).
    public enum OpKind: Int32, Sendable { case pool = 1, linear = 2, tokens = 3, bag = 5, attentionPool = 6, l2 = 7, concat = 8 }
    /// Op types a file needs container version 4 for.
    static let newerKinds: Set<OpKind> = [.tokens, .bag, .attentionPool, .l2, .concat]
    /// The first container version whose text files may hold a per-token head.
    static let tokensVersion: UInt32 = 4
    /// An op record of a type these kernels don't run, or one the file's container version doesn't allow.
    public struct UnknownOp: Error, Equatable, CustomStringConvertible {
        public let function: String, index: Int, op: Int, version: UInt32
        public var description: String {
            let need = OpKind(rawValue: Int32(op)).map(TextEncoder.newerKinds.contains) == true ? "container version \(TextEncoder.tokensVersion)" : "a newer SDK"
            return "\(function) op \(index): op type \(op) needs \(need), the file is version \(version)"
        }
    }
    /// 3, softmax, and 4, ReLU, only after a linear in a version 4 file.
    public enum Activation: Int32 { case none = 0, gelu = 1, sigmoid = 2, softmax = 3, relu = 4 }
    /// An n-gram bag's table and how it reads the session's ngram inputs (op 5).
    public struct Bag {
        let table: Q4Matrix
        public let buckets: Int, dim: Int, hashes: Int, features: Int, signed: Bool
        /// f32 [rows][hashes], each feature's weight per hash by its ngram_importance row; nil: every weight 1.
        let importance: UnsafePointer<Float>?
        public let importanceRows: Int
    }
    /// An attention pool's query and LayerNorm (op 6); its projection is the op's matrix and bias.
    public struct AttentionPool {
        /// The tensor written before the pooled vector, or nil.
        public let prefix: Int?
        let q: UnsafePointer<Float>, norm: Norm
    }
    public struct Op {
        public let kind: OpKind, src: Int, out: Int, act: Activation, rows: Int, cols: Int
        let w: Q4Matrix?, b: UnsafePointer<Float>?
        /// The weights dequantized to f32 [rows][cols], when the file keeps this linear's input f32 (op field 6).
        let wf: [Float]?
        public var bag: Bag? = nil
        public var pool: AttentionPool? = nil
    }
    public struct Output { public let name: String; public let tensor: Int }
    public struct Function {
        public let name: String, maxTokens: Int
        /// The float input appended to the pooled states, and its width (0: none).
        public let extra: String?, extraWidth: Int
        public let ops: [Op], outputs: [Output]
        /// Each tensor's width (0 for tensor 0, the trunk's states).
        public let widths: [Int]
        /// The tensors that hold a row per token, [sequences][tokens][width], written by a per-token head.
        public let tokenTensors: Set<Int>
    }

    public let layers: Int, width: Int, heads: Int, ff: Int, vocab: Int, positions: Int
    /// RoBERTa's padding id and first position, or pad nil for BERT's positions (first + index).
    public let pad: Int?, first: Int
    public let eps: Float, scale: Float
    public let functions: [Function]
    /// Shape word 8: 0 post-LN, 1 pre-LN.
    public let norm: Int
    /// nil in a pre-LN file whose token table is 4-bit palettes (`Pre.codes`).
    let tokens: Q4Matrix?
    /// nil in a version 4 file with has_positions 0 or has_embed_norm 0, and in every pre-LN file's positions.
    let positionTable: UnsafePointer<Float>?, embedNorm: Norm?
    let L: [Layer]
    let pre: Pre?
    let map: UnsafeMutableRawPointer, mapSize: Int
    /// The rows of the pre-LN trunk's RoPE angle tables: a position for each of the widest function's tokens.
    var ropeRows: Int { functions.map(\.maxTokens).max()! }
    /// The rows of every table a kept token's position indexes, the fewest of them: the positions table's and the RoPE
    /// angle tables'. Nil when no table is read by position (no layers, or a post-LN file without positions).
    var positionRows: Int? {
        if layers == 0 { return nil }
        if pre != nil { return ropeRows }
        return positionTable != nil ? positions : nil
    }

    /// The pad word that means no pad id, as `Container.shape` reads it on any Int width.
    static let noPad = Container.noneWord

    public init(path: String) throws {
        var size = 0
        guard let m = ant_map(path, &size) else { throw AntKernelsError.open(path) }
        var parsed = false
        var owned: UnsafeMutablePointer<Float>? = nil
        defer { if !parsed { ant_unmap(m, size); owned?.deallocate() } }
        let c = try Container(base: UnsafeRawPointer(m), size: size)
        guard c.family == AntFamily.text.rawValue else { throw AntKernelsError.format("not a text file") }
        let t = c.table
        // Version 4 adds has_positions and has_embed_norm (0 or 1); version 3's 13 words read as 1, 1.
        let s = try c.shape(c.version >= TextEncoder.tokensVersion ? 15 : 13)
        if s.count == 15 {
            guard (0...1).contains(s[13]), (0...1).contains(s[14]) else {
                throw AntKernelsError.format("has_positions \(s[13]) and has_embed_norm \(s[14]), each must be 0 or 1")
            }
            guard s[8] != TextEncoder.preLN || (s[13] == 0 && s[6] == TextEncoder.noPad && s[7] == 0) else {
                throw AntKernelsError.format("a pre-LN trunk with a positions table, a padding id or a first position: its positions are rotary")
            }
        }
        let hasPositions = s.count < 15 || s[13] == 1, hasEmbedNorm = s.count < 15 || s[14] == 1
        guard hasPositions || s[7] == 0 else { throw AntKernelsError.format("first position \(s[7]) in a file without positions") }
        guard s[8] == 0 || (s[8] == TextEncoder.preLN && s.count == 15) else {
            throw AntKernelsError.format("norm arrangement \(s[8]), which this runner doesn't run")
        }
        let arrangement = s[8]
        self.norm = arrangement
        let (nLayers, W, nHeads, FF, V, P) = (s[0], s[1], s[2], s[3], s[4], s[5])
        let padId = s[6] == TextEncoder.noPad ? nil : s[6], firstPosition = s[7]
        let nOps = s[10], nFunctions = s[11], nOutputs = s[12]
        // A version 4 file may have no layers (Gist): no heads, ff, positions or embedding norm, and only ops 1, 2, 7 and 8.
        let static_ = nLayers == 0 && c.version >= TextEncoder.tokensVersion && arrangement == 0
        if static_ {
            guard nHeads == 0, FF == 0, !hasPositions, !hasEmbedNorm else {
                throw AntKernelsError.format("a file with no layers holds \(nHeads) heads, ff \(FF), a positions table or an embedding norm")
            }
            if let n = t.entries.keys.sorted().first(where: TextEncoder.isLayerEntry) {
                throw AntKernelsError.format("\(n), a layer entry in a file with no layers")
            }
        }
        guard static_ || (1...256).contains(nLayers) && (1...256).contains(nHeads) && W % nHeads == 0 && (W / nHeads) % 16 == 0
                && (32...65536).contains(FF) && FF % 32 == 0,
              (32...16384).contains(W), W % 32 == 0, (1...(1 << 24)).contains(V), (2...65536).contains(P),
              (1...4096).contains(nOps), (1...64).contains(nFunctions), (1...1024).contains(nOutputs),
              padId.map({ (0..<V).contains($0) }) ?? true, (0..<P).contains(firstPosition) else {
            throw AntKernelsError.format("the shape's dimensions")
        }
        layers = nLayers; width = W; heads = nHeads; ff = FF; vocab = V; positions = P; pad = padId; first = firstPosition
        // Every float the trunk and heads read must be finite: the int8 quantizers take a NaN as 0 and their maximum
        // skips it, so a non-finite scale, bias, norm or position could give finite, wrong outputs instead of failing.
        func floats(_ name: String, _ count: Int) throws -> UnsafePointer<Float> {
            let p = try t.floats(name, count)
            guard UnsafeBufferPointer(start: p, count: count).allSatisfy({ $0.isFinite }) else {
                throw AntKernelsError.format("\(name) holds a value that is not finite")
            }
            return p
        }
        let params = try floats("params", 2)
        let e = params[0], sc = params[1]
        guard static_ ? e == 0 && sc == 0 : e > 0 && e < 0.1 && abs(sc * Float(W / nHeads).squareRoot() - 1) < 1e-5 else {
            throw AntKernelsError.format("epsilon \(e) or an attention scale \(sc) other than 1 / sqrt(head width)")
        }
        eps = e; scale = sc
        guard let namesBytes = t.size("names") else { throw AntKernelsError.format("missing names") }
        let namesRaw = try t.raw("names", bytes: namesBytes, alignment: 1)
        let names = String(decoding: UnsafeRawBufferPointer(start: namesRaw, count: namesBytes), as: UTF8.self)
            .split(separator: "\n", omittingEmptySubsequences: false).map(String.init)

        func q8(_ name: String, _ rows: Int, _ cols: Int) throws -> Bool {
            guard let n = t.size(name + ".codes") else { throw AntKernelsError.format("missing \(name).codes") }
            guard n == rows * cols || n == rows * cols / 2 else { throw AntKernelsError.format("\(name) holds \(n) code bytes for \(rows)x\(cols)") }
            return n == rows * cols
        }
        /// A matrix with one scale per row, or one per block of 32 inputs. The backend packs a row-scaled matrix for
        /// its per-row product; a block-scaled one stays on the block-scaled product (x86_b8_mul, or the block kernels
        /// on Arm), which applies the weight and activation scales once per block, so neither is quantized again.
        func matrix(_ name: String, _ rows: Int, _ cols: Int) throws -> Q4Matrix {
            let m = try t.matrix(name, rows: rows, cols: cols, q8: try q8(name, rows, cols))
            guard UnsafeBufferPointer(start: m.scales, count: m.rows * m.blocks).allSatisfy({ $0 & 0x7C00 != 0x7C00 }) else {
                throw AntKernelsError.format("\(name).scales holds a value that is not finite")
            }
            return m
        }
        func norm(_ name: String) throws -> Norm { (try floats(name + ".w", W), try floats(name + ".b", W)) }

        if arrangement == TextEncoder.preLN {
            let D = W / nHeads
            let zeros = UnsafeMutablePointer<Float>.allocate(capacity: W)
            zeros.initialize(repeating: 0, count: W)
            owned = zeros
            var codes: UnsafePointer<UInt8>? = nil, palette: UnsafePointer<UInt16>? = nil
            if t.has("embed.tokens.palette") {
                guard V % 16 == 0, t.size("embed.tokens.codes") == V * W / 2, t.size("embed.tokens.palette") == V / 16 * 16 * 2 else {
                    throw AntKernelsError.format("embed.tokens' palettes for \(V)x\(W): \(V * W / 2) code bytes and \(V / 16) palettes of 16")
                }
                codes = try t.raw("embed.tokens.codes", bytes: V * W / 2, alignment: 1).assumingMemoryBound(to: UInt8.self)
                let pal = try t.raw("embed.tokens.palette", bytes: V * 2, alignment: 2).assumingMemoryBound(to: UInt16.self)
                guard UnsafeBufferPointer(start: pal, count: V).allSatisfy({ $0 & 0x7C00 != 0x7C00 }) else {
                    throw AntKernelsError.format("embed.tokens.palette holds a value that is not finite")
                }
                palette = pal
                tokens = nil
            } else {
                tokens = try matrix("embed.tokens", (V + 3) / 4 * 4, W)
            }
            positionTable = nil
            embedNorm = s[14] == 1 ? (try floats("embed.norm.w", W), UnsafePointer(zeros)) : nil
            let invFreq = try floats("rope.inv_freq", D / 2)
            guard UnsafeBufferPointer(start: invFreq, count: D / 2).allSatisfy({ $0 > 0 }) else {
                throw AntKernelsError.format("rope.inv_freq holds a frequency that is not positive")
            }
            let windows = try t.raw("layers.window", bytes: nLayers * 4, alignment: 4)
            var layers: [PreLayer] = []
            for i in 0..<nLayers {
                let p = "l\(i).", w = windows.loadUnaligned(fromByteOffset: i * 4, as: UInt32.self)
                guard let window = Int(exactly: w), window < P else { throw AntKernelsError.format("l\(i)'s window \(w) reaches past the \(P) tokens a sequence may hold") }
                layers.append(PreLayer(qkv: try matrix(p + "qkv", 3 * W, W), o: try matrix(p + "o", W, W), up: try matrix(p + "up", 2 * FF, W),
                                       down: try matrix(p + "down", W, FF), norm1: t.has(p + "norm1.w") ? try floats(p + "norm1.w", W) : nil,
                                       norm2: try floats(p + "norm2.w", W), window: window))
            }
            pre = Pre(layers: layers, final: try floats("final.norm.w", W), invFreq: invFreq, codes: codes, palette: palette, zeros: zeros)
        } else {
            pre = nil
            tokens = try matrix("embed.tokens", (V + 3) / 4 * 4, W)
            for (has, names) in [(hasPositions, ["embed.positions"]), (hasEmbedNorm, ["embed.norm.w", "embed.norm.b"])] where !has {
                if let n = names.first(where: { t.size($0) != nil }) { throw AntKernelsError.format("\(n) in a file whose shape says it has none") }
            }
            positionTable = hasPositions ? try floats("embed.positions", P * W) : nil
            embedNorm = hasEmbedNorm ? try norm("embed.norm") : nil
        }
        var L: [Layer] = []
        for i in 0..<(arrangement == TextEncoder.preLN ? 0 : nLayers) {
            let p = "l\(i)."
            L.append(Layer(qkv: try matrix(p + "qkv", 3 * W, W), o: try matrix(p + "o", W, W), up: try matrix(p + "up", FF, W),
                           down: try matrix(p + "down", W, FF), qkvB: try floats(p + "qkv.b", 3 * W), oB: try floats(p + "o.b", W),
                           upB: try floats(p + "up.b", FF), downB: try floats(p + "down.b", W), norm1: try norm(p + "norm1"),
                           norm2: try norm(p + "norm2")))
        }
        self.L = L

        func records(_ name: String, _ count: Int, _ fields: Int) throws -> [[Int]] {
            let p = try t.raw(name, bytes: count * fields * 4, alignment: 4)
            return (0..<count).map { r in (0..<fields).map { Int(p.loadUnaligned(fromByteOffset: (r * fields + $0) * 4, as: Int32.self)) } }
        }
        func name(_ i: Int) throws -> String {
            guard names.indices.contains(i), !names[i].isEmpty else { throw AntKernelsError.format("name \(i)") }
            return names[i]
        }
        /// Op 5: [5, -1, out, 0, dim, hashes, max features, signed]; its table's rows come from its scales.
        func bag(_ i: Int, _ r: [Int], _ bad: (String) -> AntKernelsError) throws -> Op {
            let (dim, hashes, features) = (r[4], r[5], r[6])
            guard r[1] == -1, (1...65536).contains(dim), (1...16).contains(hashes), (1...65536).contains(features), (0...1).contains(r[7]) else {
                throw bad("a bag record \(r): input -1, dim 1-65536, hashes 1-16, features 1-65536, signed 0 or 1")
            }
            let cols = (dim + 31) / 32 * 32
            guard let sb = t.size("op\(i).scales"), sb % (2 * (cols / 32) * 4) == 0, sb > 0 else { throw bad("op\(i).scales is not whole groups of four rows") }
            let rows = sb / 2 / (cols / 32)
            let table = try matrix("op\(i)", rows, cols)
            var importance: UnsafePointer<Float>? = nil, importanceRows = 0
            if let n = t.size("op\(i).importance") {
                guard n > 0, n % (4 * hashes) == 0 else { throw bad("op\(i).importance holds \(n) bytes, not rows of \(hashes) floats") }
                importanceRows = n / 4 / hashes
                importance = try floats("op\(i).importance", n / 4)
            }
            return Op(kind: .bag, src: -1, out: r[2], act: .none, rows: dim, cols: hashes, w: nil, b: nil, wf: nil,
                      bag: Bag(table: table, buckets: rows, dim: dim, hashes: hashes, features: features, signed: r[7] == 1,
                               importance: importance, importanceRows: importanceRows))
        }
        /// Op 6: [6, 0, out, 0, rows, width, prefix, 0], rows = width plus the prefix's width.
        func attentionPool(_ i: Int, _ r: [Int], _ widths: [Int], _ tokenTensors: Set<Int>, _ bad: (String) -> AntKernelsError) throws -> Op {
            let prefix = r[6]
            guard r[1] == 0, r[5] == W, r[7] == 0, prefix == -1 || (1..<widths.count).contains(prefix), !tokenTensors.contains(prefix) else {
                throw bad("an attention pool record \(r): input 0, cols \(W), prefix -1 or an earlier tensor")
            }
            guard r[4] == W + (prefix > 0 ? widths[prefix] : 0) else { throw bad("an attention pool of \(r[4]) rows, not \(W) plus its prefix's width") }
            let w = try matrix("op\(i)", W, W)
            guard w.q8 else { throw bad("an attention pool's projection at int4") }
            return Op(kind: .attentionPool, src: 0, out: r[2], act: .none, rows: r[4], cols: W, w: w, b: try floats("op\(i).b", W), wf: nil,
                      pool: AttentionPool(prefix: prefix > 0 ? prefix : nil, q: try floats("op\(i).q", W), norm: try norm("op\(i).norm")))
        }
        let opRows = try records("ops", nOps, 8), fnRows = try records("functions", nFunctions, 8), outRows = try records("outputs", nOutputs, 4)
        var fns: [Function] = []
        for (fi, f) in fnRows.enumerated() {
            let fname = try name(f[0])
            guard (1...P).contains(f[1]), f[2] >= 0, f[3] >= 1, f[2] + f[3] <= nOps, f[6] >= 0, f[7] >= 1, f[6] + f[7] <= nOutputs,
                  f[5] >= 0, (f[4] == -1) == (f[5] == 0) else {
                throw AntKernelsError.format("function \(fi)")
            }
            // A float input may be 65536 wide at version 4 (Gist's n-gram features are 8192), 4096 before.
            let cap = c.version >= TextEncoder.tokensVersion ? 65536 : 4096
            guard f[5] <= cap else {
                throw AntKernelsError.format("function \(fi) (\(fname)): float input width \(f[5]), over \(cap) at version \(c.version)")
            }
            let extra = f[4] >= 0 ? try name(f[4]) : nil
            var widths = [0], ops: [Op] = [], tokenTensors = Set<Int>(), concatSeen = false
            // A function whose float input an op 8 takes pools the mean alone.
            let concats = c.version >= TextEncoder.tokensVersion && opRows[f[2]..<(f[2] + f[3])].contains { $0[0] == Int(OpKind.concat.rawValue) }
            for i in f[2]..<(f[2] + f[3]) {
                let r = opRows[i]
                func bad(_ why: String) -> AntKernelsError { AntKernelsError.format("\(fname) op \(i): \(why)") }
                guard let kind = OpKind(rawValue: Int32(r[0])), !TextEncoder.newerKinds.contains(kind) || c.version >= TextEncoder.tokensVersion else {
                    throw UnknownOp(function: fname, index: i, op: r[0], version: c.version)
                }
                guard !static_ || [.pool, .linear, .l2, .concat].contains(kind) else {
                    throw bad("op type \(r[0]) in a file with no layers, which holds only ops 1, 2, 7 and 8")
                }
                if kind == .bag || kind == .attentionPool {
                    guard r[2] == widths.count else { throw bad("tensors out of order") }
                    guard r[3] == 0 else { throw bad("an activation on op \(r[0])") }
                    let op = kind == .bag ? try bag(i, r, bad) : try attentionPool(i, r, widths, tokenTensors, bad)
                    if kind == .bag {
                        guard !ops.contains(where: { $0.kind == .bag }) else { throw bad("a second bag in one function") }
                    }
                    ops.append(op)
                    widths.append(r[4])
                    continue
                }
                guard let act = Activation(rawValue: Int32(r[3])), (0...1).contains(r[6]), r[7] == 0,
                      act != .softmax && act != .relu || kind == .linear && c.version >= TextEncoder.tokensVersion else { throw bad("bad record") }
                guard r[2] == widths.count, widths.indices.contains(r[1]) else { throw bad("tensors out of order") }
                guard !tokenTensors.contains(r[1]) else { throw bad("reads tensor \(r[1]), a per-token head's output, which only an output may name") }
                switch kind {
                case .pool:
                    guard r[1] == 0, r[4] == W + (concats ? 0 : f[5]), r[5] == 0, act == .none, r[6] == 0 else { throw bad("a pool other than the trunk's mean") }
                    ops.append(Op(kind: .pool, src: 0, out: r[2], act: .none, rows: r[4], cols: 0, w: nil, b: nil, wf: nil))
                case .linear:
                    guard r[1] > 0, r[5] == widths[r[1]], (1...65536).contains(r[4]) else { throw bad("its input is not \(r[5]) wide") }
                    let w = try matrix("op\(i)", (r[4] + 3) / 4 * 4, (r[5] + 31) / 32 * 32)
                    guard r[6] == 0 || w.q8 else { throw bad("an f32 input on a Q4 matrix") }
                    ops.append(Op(kind: .linear, src: r[1], out: r[2], act: act, rows: r[4], cols: r[5], w: w, b: try floats("op\(i).b", r[4]),
                                  wf: r[6] == 1 ? Self.dequantize(w) : nil))
                case .bag, .attentionPool:
                    continue
                case .tokens:
                    guard r[1] == 0, r[5] == W, (1...65536).contains(r[4]) else { throw bad("a per-token head other than a linear over the trunk's \(W) widths") }
                    let w = try matrix("op\(i)", (r[4] + 3) / 4 * 4, W)
                    guard r[6] == 0 || w.q8 else { throw bad("an f32 input on a Q4 matrix") }
                    ops.append(Op(kind: .tokens, src: 0, out: r[2], act: act, rows: r[4], cols: W, w: w, b: try floats("op\(i).b", r[4]),
                                  wf: r[6] == 1 ? Self.dequantize(w) : nil))
                    tokenTensors.insert(r[2])
                case .l2, .concat:
                    guard act == .none, r[6] == 0 else { throw bad("bad record") }
                    guard r[1] >= 1 else { throw bad("tensors out of order") }
                    let w = widths[r[1]]
                    if kind == .l2 {
                        guard r[4] == w, r[5] == w else { throw bad("an L2 normalize of \(r[4]) rows, its input is \(w) wide") }
                    } else {
                        guard f[5] > 0 else { throw bad("a concat in a function without a float input") }
                        guard !concatSeen else { throw bad("a second concat with the float input") }
                        guard r[5] == w, r[4] == w + f[5] else { throw bad("a concat of \(r[4]) rows from \(r[5]), its input is \(w) wide") }
                        concatSeen = true
                    }
                    ops.append(Op(kind: kind, src: r[1], out: r[2], act: .none, rows: r[4], cols: r[5], w: nil, b: nil, wf: nil))
                }
                widths.append(r[4])
            }
            var outputs: [Output] = []
            for o in outRows[f[6]..<(f[6] + f[7])] {
                guard o[2] == 0, o[3] == 0, (1..<widths.count).contains(o[1]) else { throw AntKernelsError.format("\(fname) output \(o)") }
                outputs.append(Output(name: try name(o[0]), tensor: o[1]))
            }
            guard Set(outputs.map(\.name)).count == outputs.count else { throw AntKernelsError.format("\(fname) names an output twice") }
            fns.append(Function(name: fname, maxTokens: f[1], extra: extra, extraWidth: f[5], ops: ops, outputs: outputs, widths: widths,
                                tokenTensors: tokenTensors))
        }
        guard Set(fns.map(\.name)).count == fns.count else { throw AntKernelsError.format("two functions share a name") }
        functions = fns
        map = m; mapSize = size
        parsed = true
    }

    deinit {
        pre?.zeros.deallocate()
        ant_unmap(map, mapSize)
    }

    /// Whether `name` is a layer's entry, `l<i>.<anything>`.
    static func isLayerEntry(_ name: String) -> Bool {
        guard name.hasPrefix("l"), let dot = name.firstIndex(of: ".") else { return false }
        let digits = name[name.index(after: name.startIndex)..<dot]
        return !digits.isEmpty && digits.allSatisfy { $0.isASCII && $0.isNumber }
    }

    /// Every matrix a backend multiplies by many rows.
    var matrices: [Q4Matrix] { L.flatMap(\.matrices) + (pre?.layers.flatMap(\.matrices) ?? []) + functions.flatMap { $0.ops.compactMap(\.w) } }

    /// Row `id` of the token table, as floats, into `out`.
    func token(_ id: Int, into out: UnsafeMutablePointer<Float>) {
        if let codes = pre?.codes, let palette = pre?.palette {
            let lut = palette + id / 16 * 16, row = codes + id * width / 2
            for c in 0..<(width / 2) {
                out[2 * c] = ant_half(lut[Int(row[c] & 0xF)])
                out[2 * c + 1] = ant_half(lut[Int(row[c] >> 4)])
            }
            return
        }
        let m = tokens!, nb = m.blocks, g = id / 4, r = id % 4
        for b in 0..<nb {
            let s = ant_half(m.scales[(g * nb + b) * 4 + r])
            let o = out + b * 32
            if m.q8 {
                let base = UnsafeRawPointer(m.codes).assumingMemoryBound(to: Int8.self) + (g * nb + b) * 128 + r * 4
                for i in 0..<32 { o[i] = Float(base[(i / 4) * 16 + i % 4]) * s }
            } else {
                let base = m.codes + (g * nb + b) * 64 + r * 4
                for i in 0..<32 {
                    let byte = base[((i % 16) / 4) * 16 + i % 4]
                    let nib = Int(i < 16 ? byte & 0xF : byte >> 4)
                    o[i] = Float(nib > 7 ? nib - 16 : nib) * s
                }
            }
        }
    }
}

extension TextEncoder {
    /// A Q8 matrix in the block layout (four rows per group, 32 columns per block, fp16 scales [rows/4][cols/32][4])
    /// as f32 [rows][cols]: each code times its block's scale.
    static func dequantize(_ m: Q4Matrix) -> [Float] {
        let R = m.rows, C = m.cols, nb = m.blocks
        var out = [Float](repeating: 0, count: R * C)
        for g in 0..<m.groups {
            for b in 0..<nb {
                for r in 0..<4 {
                    let d = ant_half(m.scales[(g * nb + b) * 4 + r])
                    let row = g * 4 + r
                    for c in 0..<8 {
                        for j in 0..<4 {
                            let k = b * 32 + c * 4 + j
                            let q = Int8(bitPattern: m.codes[(((g * nb + b) * 8 + c) * 4 + r) * 4 + j])
                            out[row * C + k] = Float(q) * d
                        }
                    }
                }
            }
        }
        return out
    }
}
