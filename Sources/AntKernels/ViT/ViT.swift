// Image transformers with heads (family 5 of the container): a ViT trunk stored once, branch layer sets, and per
// function a list of NHWC ops over f32 tensors. Layout and arithmetic in ml-core's `ml_core/export/ant/vit.py`, whose
// numpy `forward` is the reference these kernels match.
//
// The trunk's matrices run on the CPU backend's int8 product with an activation scale per 32 inputs, as the reference
// rounds them, or in f32 on the dequantized weights where an op keeps its inputs f32 (record word 21). Every other op
// runs in f32: a convolution's int8 or f16 weights (word 19) are widened once at load.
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

/// Everything a run reads is made at load, so the model is safe to share; its thread pool takes one caller at a time,
/// so runs on one model take turns (AntSession's sessions on one file do).
public final class ViTModel: @unchecked Sendable {
    enum Kind: Int {
        case conv = 1, dw, mean, l2, embed, layers, norm, pool, rows, avgpool, resize, shuffle, attend, concat, channels, add, const, mix
        /// Version 4 only: a convolution with its own kernel, stride, pad and dilation per axis; Ear's frame mask; Ear's
        /// masked attentive stats pool.
        case convr = 27, activity, statspool, dwr = 30, rowaffine, reshape
        /// Version 4 only: Shapes' ink tokens (the input linear plus a stroke row and a position row per point), and the
        /// max over every pixel.
        case ink = 25, max
        static let version4: Set<Kind> = [.convr, .activity, .statspool, .dwr, .rowaffine, .reshape, .ink, .max]
    }

    /// A packed record word's (height, width): height in the low 16 bits, width in the high 16 (CONVR's stride, pad and
    /// dilation).
    static func axes(_ v: Int) -> (h: Int, w: Int) { (v & 0xFFFF, (v >> 16) & 0xFFFF) }

    struct Op {
        let kind: Kind, src: Int, second: Int, act: Int
        /// kh (and kw, except on CONVR, whose kw is `kw` and whose stride, pad and dilation pack both axes).
        let k: Int, kw: Int, stride: Int, pad: Int, cin: Int, cout: Int, ih: Int, iw: Int, oh: Int, ow: Int, K: Int, dil: Int, a: Int, b: Int
        /// The op whose weights this one reads (itself when it owns them), as an index into `weights`.
        let owner: Int
        let f32Inputs: Bool
        /// ADD's second input is one pixel, added to every pixel.
        let secondOnePixel: Bool
    }

    /// An op's own weights, widened to f32.
    struct Weights {
        /// CONV: [cout][K] packed (ant_vit_pack); MIX: [ow][K4] rows, zero padded; DW: [K][cout].
        var w: UnsafeMutablePointer<Float>? = nil
        /// A CONV the file keeps at f16, where the CPU has FP16 arithmetic: its weights as f16 panels (ant_vit_pack_h).
        var h: UnsafeMutablePointer<UInt16>? = nil
        /// The largest input magnitude the f16 product takes: 32 products of it and the largest weight stay below
        /// 60000, inside f16's range. A block with a larger input runs on the f32 weights.
        var hLimit: Float = 0
        var b: UnsafePointer<Float>? = nil
        /// NORM's scale, CONST's values.
        var v: UnsafePointer<Float>? = nil
        /// INK's input linear [width][C] (f32 in the file), and its stroke [K][width] and position [S][width] tables,
        /// decoded from palette4 at load.
        var inkW: UnsafePointer<Float>? = nil, strokes: [Float] = [], positions: [Float] = []
    }

    public struct Function {
        public let name: String, height: Int, width: Int, channels: Int
        /// An ink function (version 4): its first op is INK, and it takes `x` [1, height, channels] and `stroke` int32
        /// [1, height] in place of an image.
        public internal(set) var ink = false
        public let outputs: [(name: String, tensor: Int)]
        let mul: [Float], add: [Float]
        let ops: [Op]
        /// Each tensor's (h, w, c), tensor 0 the image.
        let shapes: [(h: Int, w: Int, c: Int)]
        /// The op after which each tensor is read no more.
        let lastUse: [Int]
        /// Each tensor's place in the model's arena, in floats: tensors alive at the same op never share floats.
        let offsets: [Int]
        public func shape(of output: String) -> [Int]? {
            outputs.first { $0.name == output }.map { let s = shapes[$0.tensor]; return [1, s.c, s.h, s.w] }
        }
    }

    /// A trunk matrix: int8 (Q8, a scale per row) for the backend's int8 product, f16 (a layer at f16), which always
    /// runs in f32 or on the FP16 product, or palette4 (a layer at palette4), decoded at load to its exact f32 values,
    /// which runs on the f32 product only: f16 would round the trained values.
    final class Matrix {
        let q: Q4Matrix?, half: UnsafePointer<UInt16>?, values: [Float]?, rows: Int, cols: Int, bias: UnsafePointer<Float>
        /// The matrix widened and packed for the f32 product, made at load when an op runs it in f32 (``prepare``).
        private(set) var f32: UnsafeMutablePointer<Float>? = nil
        /// The same matrix in f16 panels for the FP16 product, and the largest input it takes there (as a CONV's): made
        /// with `f32` where the CPU has FP16 and every weight is inside f16's range.
        private(set) var f16: UnsafeMutablePointer<UInt16>? = nil, hLimit: Float = 0
        init(_ q: Q4Matrix, _ bias: UnsafePointer<Float>) { self.q = q; half = nil; values = nil; rows = q.rows; cols = q.cols; self.bias = bias }
        init(half: UnsafePointer<UInt16>, rows: Int, cols: Int, _ bias: UnsafePointer<Float>) {
            q = nil; self.half = half; values = nil; self.rows = rows; self.cols = cols; self.bias = bias
        }
        init(values: [Float], rows: Int, cols: Int, _ bias: UnsafePointer<Float>) {
            q = nil; half = nil; self.values = values; self.rows = rows; self.cols = cols; self.bias = bias
        }
        deinit { f32?.deallocate(); f16?.deallocate() }
        /// Packs the matrix for the f32 product, and for the FP16 product when `fp16`. Called at load only, so a run
        /// only reads these: an int8 row scale past about 516 widens past 65504 and stays off the FP16 product.
        func prepare(fp16: Bool) {
            guard f32 == nil else { return }
            let dense = values ?? q.map { TextEncoder.dequantize($0) } ?? (0..<(rows * cols)).map { ant_half(half![$0]) }
            let p = UnsafeMutablePointer<Float>.allocate(capacity: ant_vit_packed_floats(Int32(rows), Int32(cols)))
            dense.withUnsafeBufferPointer { ant_vit_pack($0.baseAddress!, cols, 1, Int32(rows), Int32(cols), p, 0, Int32((rows + 7) / 8)) }
            f32 = p
            let top = dense.map(abs).max() ?? 0
            guard fp16, values == nil, top <= 65504 else { return }
            let h = UnsafeMutablePointer<UInt16>.allocate(capacity: ant_vit_packed_halves(Int32(rows), Int32(cols)))
            dense.withUnsafeBufferPointer { ant_vit_pack_h($0.baseAddress!, cols, 1, Int32(rows), Int32(cols), h, 0, Int32((rows + 7) / 8)) }
            hLimit = min(60000, 60000 / (32 * max(top, 1e-6)))
            f16 = h
        }
    }

    struct Layer { let qkv: Matrix, o: Matrix, up: Matrix, down: Matrix, norm1: Norm, norm2: Norm }

    public let layers: Int, width: Int, heads: Int, ff: Int, patch: Int, grid: Int, channels: Int, poolHeads: Int
    /// The trunk's token count: grid^2 + 1 in an image trunk, the shape's 14th word in a version 4 file.
    public let tokens: Int
    /// Per layer, 0 without rotary positions, 1 rotate-half from the table (every layer 1 in a version 3 file).
    public let layerRope: [Int]
    /// The container version: 3, or 4 for a token trunk or Ear's ops.
    public let version: Int
    public let eps: Float, scale: Float
    public let functions: [Function]
    /// When set, each run adds every op's wall time to ``profile`` by op type: for finding what to speed up, off by default.
    public var profiling = false
    /// With ``profiling``, one row per op (index, type, shape) instead of per op type.
    public var profilingByOp = false
    /// Milliseconds and calls by op type (conv and dw with their kernel size), summed over runs while ``profiling``.
    public internal(set) var profile: [String: (ms: Double, calls: Int)] = [:]
    public func resetProfile() { profile = [:] }
    let L: [Layer]
    /// The image front end; nil in a token trunk without one (patch 0), which no EMBED reads.
    let patchW: UnsafeMutablePointer<Float>?, cls: UnsafePointer<Float>?, positions: UnsafePointer<Float>?, embedNorm: Norm?
    /// nil when no layer rotates.
    let rope: UnsafePointer<Float>?
    /// The attention pool; nil when pool heads is 0, and no POOL reads it.
    let poolQ: UnsafePointer<Float>?, poolKV: Matrix?, poolO: Matrix?, poolUp: Matrix?, poolDown: Matrix?, poolNorm: Norm?
    var weights: [Weights]
    let backend: CPUBackend
    let map: UnsafeMutableRawPointer, mapSize: Int
    /// The f32 weights made at load, freed with the model.
    let owned: [UnsafeMutableRawPointer]
    /// Every function's tensors, placed by ``Function/offsets``: sized at load for the largest function.
    let arena: UnsafeMutablePointer<Float>, arenaFloats: Int
    /// The trunk's attention in f16 where the CPU has FP16 arithmetic: inside the accuracy bar on the gate's requests and
    /// 5-6% faster per photo on the Phone (3a) and (4a) Pro.
    /// Tests turn it off to hold the rest of the trunk to ml-core's float64 rounding.
    var attentionHalf: Bool = ant_vit_fp16() != 0

    /// Every trunk op in f32, on its dequantized weights: arm64 without the dot product has only the scalar reference's
    /// block-scaled int8 product, which runs a 577-token layer about 8x slower than the f32 product.
    static let trunkF32: Bool = {
        #if arch(arm64)
        return kernels.isa.rawValue < ANT_ISA_DOTPROD.rawValue
        #else
        return false
        #endif
    }()
    var trunkF32: Bool { ViTModel.trunkF32 }
    /// Runs holding or asking for ``arena`` (0: free). A run that finds it taken places its tensors in its own
    /// allocation of the same size, so runs from several threads never share tensors.
    let arenaTakers: UnsafeMutablePointer<Int32>

    /// First-fit places for tensors 0... of one function, largest first, in floats aligned to 16: tensor t (op t's
    /// output, the image for 0) lives from op t - 1 through op lastUse[t] (just op t - 1 when no op reads it).
    static func plan(sizes: [Int], lastUse: [Int]) -> [Int] {
        let span = sizes.indices.map { t in (t - 1, max(t - 1, lastUse[t])) }
        var placed: [(lo: Int, hi: Int, t: Int)] = [], offsets = [Int](repeating: 0, count: sizes.count)
        for t in sizes.indices.sorted(by: { sizes[$0] > sizes[$1] || (sizes[$0] == sizes[$1] && $0 < $1) }) {
            let n = (max(sizes[t], 1) + 15) / 16 * 16
            let busy = placed.filter { span[$0.t].0 <= span[t].1 && span[t].0 <= span[$0.t].1 }.sorted { $0.lo < $1.lo }
            var at = 0
            for b in busy where at + n > b.lo { at = max(at, b.hi) }
            offsets[t] = at
            placed.append((at, at + n, t))
        }
        return offsets
    }

    static let tensorLimit = 1 << 26

    /// `threads` run every op, `productThreads` (little cores past `threads`) join the int8 products.
    public init(path: String, threads: Int, productThreads: Int = 0, pinBase: Int = 0) throws {
        var size = 0
        guard let m = ant_map(path, &size) else { throw AntKernelsError.open(path) }
        var parsed = false
        var owned: [UnsafeMutableRawPointer] = []
        let half = ant_vit_fp16() != 0
        defer {
            if !parsed {
                ant_unmap(m, size)
                for p in owned { p.deallocate() }
            }
        }
        let c = try Container(base: UnsafeRawPointer(m), size: size)
        guard c.family == AntFamily.vit.rawValue else { throw AntKernelsError.format("not an image transformer file") }
        let t = c.table
        // Version 3 is Eye's image trunk; version 4 adds the token count, may leave out the image front end and the pool,
        // and gives each layer its rotary flag (ml-core's TOKEN_TRUNK), and holds Ear's op types.
        let v = Int(c.version)
        guard v == 3 || v == 4 else { throw AntKernelsError.format("an image transformer file of version \(v); this SDK reads 3 and 4") }
        let words = v == 3 ? 13 : 14
        guard t.size("shape") == words * 4 else { throw AntKernelsError.format("the shape is not \(words) u32s") }
        let s = try c.shape(words)
        let (nLayers, W, H, FF, P, G, C, normKind) = (s[0], s[1], s[2], s[3], s[4], s[5], s[6], s[7])
        let (nTensors, nOps, nFns, nOuts, PH) = (s[8], s[9], s[10], s[11], s[12])
        let image = v == 3 || P != 0 || G != 0 || C != 0
        let S = v == 3 ? G * G + 1 : s[13]
        guard (1...256).contains(nLayers), (32...16384).contains(W), W % 32 == 0, (1...256).contains(H), W % H == 0, (W / H) % 2 == 0,
              (32...65536).contains(FF), FF % 32 == 0, normKind == 1,
              (1...4096).contains(nOps), (1...64).contains(nFns), (1...1024).contains(nOuts),
              !image || ((1...64).contains(P) && (1...256).contains(G) && (1...4).contains(C) && (C * P * P) % 32 == 0 && S == G * G + 1),
              (1...65536).contains(S),
              (v != 3 && PH == 0) || ((1...256).contains(PH) && W % PH == 0) else {
            throw AntKernelsError.format("the shape's dimensions")
        }
        layers = nLayers; width = W; heads = H; ff = FF; patch = P; grid = G; channels = C; poolHeads = PH; tokens = S; version = v
        let D = W / H
        // A run's trunk and pool buffers, sized here so a file asking for more is refused at load rather than ending the
        // process when a run can't have the memory (G 256 and FF 65536 would ask for 17GB).
        let panels = max(ant_vit_packed_floats(Int32(S), Int32(D)), ant_vit_packed_floats(Int32(D), Int32(S)))
        let buffers = [(S, max(FF, 3 * W)), (S, 2 * W), (H, Int(clamping: panels))].map { $0.multipliedReportingOverflow(by: $1) }
        guard buffers.allSatisfy({ !$0.overflow && $0.partialValue <= ViTModel.tensorLimit }) else {
            throw AntKernelsError.format("\(S) tokens of width \(W) and ff \(FF) need buffers past \(ViTModel.tensorLimit) floats")
        }
        func floats(_ name: String, _ count: Int, positive: Bool = false) throws -> UnsafePointer<Float> {
            let p = try t.floats(name, count)
            guard UnsafeBufferPointer(start: p, count: count).allSatisfy({ $0.isFinite && (!positive || $0 > 0) }) else {
                throw AntKernelsError.format("\(name) holds a value that is not finite\(positive ? " or not positive" : "")")
            }
            return p
        }
        let params = try floats("params", 2)
        guard params[0] > 0, params[0] < 0.1, abs(params[1] * Float(D).squareRoot() - 1) < 1e-5 else {
            throw AntKernelsError.format("epsilon \(params[0]) or an attention scale \(params[1]) other than 1 / sqrt(head width)")
        }
        eps = params[0]; scale = params[1]
        guard let namesBytes = t.size("names") else { throw AntKernelsError.format("missing names") }
        let names = String(decoding: UnsafeRawBufferPointer(start: try t.raw("names", bytes: namesBytes, alignment: 1), count: namesBytes),
                           as: UTF8.self).split(separator: "\n", omittingEmptySubsequences: false).map(String.init)
        func name(_ i: Int) throws -> String {
            guard names.indices.contains(i), !names[i].isEmpty else { throw AntKernelsError.format("name \(i)") }
            return names[i]
        }
        /// A trunk matrix: Q8, one scale per row repeated in each block.
        func matrix(_ name: String, _ rows: Int, _ cols: Int) throws -> Q4Matrix {
            guard t.size(name + ".codes") == rows * cols else { throw AntKernelsError.format("\(name) is not a Q8 \(rows)x\(cols) matrix") }
            let q = try t.matrix(name, rows: rows, cols: cols, q8: true)
            let nb = cols / 32
            for g in 0..<(rows / 4) {
                for r in 0..<4 {
                    let first = q.scales[g * nb * 4 + r]
                    guard first & 0x7C00 != 0x7C00 else { throw AntKernelsError.format("\(name).scales holds a value that is not finite") }
                    for b in 1..<max(nb, 1) where q.scales[(g * nb + b) * 4 + r] != first {
                        throw AntKernelsError.format("\(name) scales its blocks apart; a trunk matrix keeps one scale per row")
                    }
                }
            }
            return q
        }
        func norm(_ name: String, _ n: Int) throws -> Norm { (try floats(name + ".w", n), try floats(name + ".b", n)) }
        /// A palette4 matrix as f32 [rows][cols]: each weight its table's value at its 4-bit code. The file holds the codes
        /// two to a byte (the even column low), rows padded to 4 with code 0, and a table of 16 strictly increasing f32s.
        func palette(_ name: String, _ rows: Int, _ cols: Int) throws -> [Float] {
            for other in [".codes", ".scales", ".w"] where t.has(name + other) {
                throw AntKernelsError.format("\(name) holds palette4 codes and other weights")
            }
            let padded = (rows + 3) / 4 * 4, bytes = padded * cols / 2
            guard cols % 32 == 0, t.size(name + ".palette") == bytes else {
                throw AntKernelsError.format("\(name).palette holds \(t.size(name + ".palette") ?? 0) bytes for \(rows) x \(cols), not \(bytes) with columns a multiple of 32")
            }
            guard t.size(name + ".table") == 64 else { throw AntKernelsError.format("\(name).table is not 16 f32s") }
            let table = try floats(name + ".table", 16)
            guard (1..<16).allSatisfy({ table[$0 - 1] < table[$0] }) else { throw AntKernelsError.format("\(name).table is not strictly increasing") }
            let codes = try t.raw(name + ".palette", bytes: bytes, alignment: 1).assumingMemoryBound(to: UInt8.self)
            guard (rows * cols / 2..<bytes).allSatisfy({ codes[$0] == 0 }) else {
                throw AntKernelsError.format("\(name) has a padding row past row \(rows) with a code other than 0")
            }
            var w = [Float](repeating: 0, count: rows * cols)
            for e in 0..<(rows * cols / 2) {
                w[2 * e] = table[Int(codes[e] & 15)]
                w[2 * e + 1] = table[Int(codes[e] >> 4)]
            }
            return w
        }

        /// A part this file leaves out: none of its entries may be present.
        func absent(_ prefix: String, _ why: String) throws {
            if let stray = t.entries.keys.filter({ $0.hasPrefix(prefix) }).sorted().first {
                throw AntKernelsError.format("\(stray) in a file \(why)")
            }
        }
        if image {
            let patchQ = try matrix("embed.patch", W, C * P * P)
            let pw = UnsafeMutablePointer<Float>.allocate(capacity: ant_vit_packed_floats(Int32(W), Int32(C * P * P)))
            owned.append(pw)
            TextEncoder.dequantize(patchQ).withUnsafeBufferPointer {
                ant_vit_pack($0.baseAddress!, C * P * P, 1, Int32(W), Int32(C * P * P), pw, 0, Int32((W + 7) / 8))
            }
            patchW = pw
            cls = try floats("embed.cls", W)
            positions = try floats("embed.positions", S * W)
            embedNorm = try norm("embed.norm", W)
        } else {
            try absent("embed.", "without the image front end")
            patchW = nil; cls = nil; positions = nil; embedNorm = nil
        }
        if v == 3 {
            layerRope = [Int](repeating: 1, count: nLayers)
        } else {
            guard let n = t.size("layers.rope") else { throw AntKernelsError.format("missing layers.rope") }
            guard n == nLayers * 4 else { throw AntKernelsError.format("layers.rope holds \(n) bytes, not \(nLayers) u32s") }
            let r = try t.raw("layers.rope", bytes: n, alignment: 4)
            layerRope = (0..<nLayers).map { Int(r.loadUnaligned(fromByteOffset: $0 * 4, as: UInt32.self)) }
            guard layerRope.allSatisfy({ $0 <= 1 }) else {
                throw AntKernelsError.format("layer ropes \(layerRope), not none (0) or rotate-half (1)")
            }
        }
        if layerRope.contains(1) {
            rope = try floats("rope", S * 2 * D)
        } else {
            guard !t.has("rope") else { throw AntKernelsError.format("a rope table no layer reads") }
            rope = nil
        }
        let lp = try t.raw("layers.precision", bytes: nLayers * 4, alignment: 4)
        let precision = (0..<nLayers).map { Int(lp.loadUnaligned(fromByteOffset: $0 * 4, as: UInt32.self)) }
        guard precision.allSatisfy({ $0 <= (v == 3 ? 1 : 2) }) else {
            throw AntKernelsError.format("layer precisions \(precision), not int8 (0) or f16 (1)\(v == 3 ? "" : " or palette4 (2)")")
        }
        var L: [Layer] = []
        for i in 0..<nLayers {
            let p = "l\(i)."
            func mat(_ k: String, _ rows: Int, _ cols: Int) throws -> Matrix {
                let b = try floats(p + k + ".b", rows)
                if precision[i] == 2 { return Matrix(values: try palette(p + k, rows, cols), rows: rows, cols: cols, b) }
                guard precision[i] == 1 else {
                    guard !t.has(p + k + ".w") else { throw AntKernelsError.format("\(p + k) holds int8 codes and f16 weights") }
                    return Matrix(try matrix(p + k, rows, cols), b)
                }
                guard !t.has(p + k + ".codes"), !t.has(p + k + ".scales") else { throw AntKernelsError.format("\(p + k) holds f16 weights and int8 codes") }
                let h = try t.raw(p + k + ".w", bytes: rows * cols * 2, alignment: 2).assumingMemoryBound(to: UInt16.self)
                guard UnsafeBufferPointer(start: h, count: rows * cols).allSatisfy({ $0 & 0x7C00 != 0x7C00 }) else {
                    throw AntKernelsError.format("\(p + k).w holds a value that is not finite")
                }
                return Matrix(half: h, rows: rows, cols: cols, b)
            }
            L.append(Layer(qkv: try mat("qkv", 3 * W, W), o: try mat("o", W, W), up: try mat("up", FF, W), down: try mat("down", W, FF),
                           norm1: try norm(p + "norm1", W), norm2: try norm(p + "norm2", W)))
        }
        self.L = L
        func poolMat(_ k: String, _ rows: Int, _ cols: Int) throws -> Matrix {
            Matrix(try matrix("pool." + k, rows, cols), try floats("pool." + k + ".b", rows))
        }
        if PH > 0 {
            poolQ = try floats("pool.q", W)
            poolKV = try poolMat("kv", 2 * W, W); poolO = try poolMat("o", W, W); poolUp = try poolMat("up", FF, W); poolDown = try poolMat("down", W, FF)
            poolNorm = try norm("pool.norm", W)
        } else {
            try absent("pool.", "without the pool")
            poolQ = nil; poolKV = nil; poolO = nil; poolUp = nil; poolDown = nil; poolNorm = nil
        }

        func records(_ name: String, _ count: Int, _ fields: Int) throws -> [[Int]] {
            let p = try t.raw(name, bytes: count * fields * 4, alignment: 4)
            return (0..<count).map { r in (0..<fields).map { Int(p.loadUnaligned(fromByteOffset: (r * fields + $0) * 4, as: Int32.self)) } }
        }
        let fnRows = try records("functions", nFns, 8), opRows = try records("ops", nOps, 24), outRows = try records("outputs", nOuts, 4)
        var weights = [Weights](repeating: Weights(), count: nOps)
        var isOwner = [Bool](repeating: false, count: nOps)
        var fns: [Function] = []
        var covered = 0, coveredOut = 0, longest = 0, arenaFloats = 0
        let side = 1...16384
        for (fi, f) in fnRows.enumerated() {
            let fname = try name(f[0])
            let (h0, w0, c0, first, n, fo, no) = (f[1], f[2], f[3], f[4], f[5], f[6], f[7])
            guard first == covered, n >= 1, first + n <= nOps, fo == coveredOut, no >= 1, fo + no <= nOuts else {
                throw AntKernelsError.format("\(fname): its ops or outputs lie outside the tables, or out of order")
            }
            let inked = v != 3 && opRows[first][0] == Kind.ink.rawValue
            if inked {
                guard h0 == S, w0 == 1, (1...8).contains(c0) else { throw AntKernelsError.format("\(fname): points of \(h0)x\(w0)x\(c0), not \(S)x1 with 1-8 channels") }
            } else {
                guard side.contains(h0), side.contains(w0), (1...4).contains(c0), h0 * w0 * c0 <= ViTModel.tensorLimit else {
                    throw AntKernelsError.format("\(fname): an image of \(h0)x\(w0)x\(c0)")
                }
            }
            covered += n; coveredOut += no; longest = max(longest, n)
            let io = try floats("f\(fi).input", 8)
            if inked {
                guard (0..<4).allSatisfy({ io[$0] == 1 && io[4 + $0] == 0 }) else {
                    throw AntKernelsError.format("\(fname): an ink function's input entry is not 1, 1, 1, 1, 0, 0, 0, 0")
                }
            } else {
                guard (c0..<4).allSatisfy({ io[$0] == 0 && io[4 + $0] == 0 }) else { throw AntKernelsError.format("\(fname): input normalization past its channels") }
            }
            var shapes: [(h: Int, w: Int, c: Int)] = [(h0, w0, c0)]
            var ops: [Op] = []
            for j in 0..<n {
                let i = first + j, r = opRows[i]
                func bad(_ why: String) -> AntKernelsError { AntKernelsError.format("\(fname) op \(i): \(why)") }
                guard let kind = Kind(rawValue: r[0]), v != 3 || !Kind.version4.contains(kind) else {
                    throw bad("op type \(r[0]), which a version \(v) reader doesn't know")
                }
                guard (0...(v == 3 ? 6 : 7)).contains(r[4]) else { throw bad("activation \(r[4]), which a version \(v) reader doesn't know") }
                // Weight precision: 0 int8, 1 f16 (CONV, DW, MIX, CONVR, DWR), 2 palette4 (version 4: CONV, and INK, which
                // holds nothing else).
                let wp = r[19]
                let weightPrecision = wp == 0 && kind != .ink || wp == 1 && [.conv, .dw, .mix, .convr, .dwr].contains(kind)
                    || wp == 2 && v != 3 && [.conv, .ink].contains(kind)
                guard r[22] == 0, r[23] == 0, weightPrecision, (0...1).contains(r[21]), r[21] == 0 || [.layers, .pool].contains(kind) else {
                    throw bad("bad record")
                }
                let (src, out, second, act) = (r[1], r[2], r[3], r[4])
                let (k, kw, stride, pad, cin, cout, ih, iw, oh, ow, K, dil, a, b) = (r[5], r[6], r[7], r[8], r[9], r[10], r[11], r[12], r[13], r[14],
                                                                                    r[15], r[16], r[17], r[18])
                guard out == j + 1, (0...j).contains(src), (-1...j).contains(second) else { throw bad("tensors out of order") }
                if inked && j > 0 && (src == 0 || second == 0) || !inked && kind == .ink {
                    throw bad("\(kind) reads the points, which only an ink function's first op, an INK, reads")
                }
                guard shapes[src] == (ih, iw, cin) else { throw bad("its input is not \(ih)x\(iw)x\(cin)") }
                guard [ih, iw, cin, oh, ow, cout].allSatisfy({ side.contains($0) }), oh * ow * cout <= ViTModel.tensorLimit else {
                    throw bad("shape \(oh)x\(ow)x\(cout)")
                }
                let two: [Kind] = [.conv, .dw, .convr, .dwr, .attend, .concat, .add, .statspool]
                guard second < 0 ? ![.attend, .concat, .add, .statspool].contains(kind) : two.contains(kind) else { throw bad("its second input") }
                let sh2 = second >= 0 ? shapes[second] : nil
                func need(_ ok: Bool, _ why: String) throws { if !ok { throw bad("\(kind) \(why)") } }
                func zero(_ idx: Int...) throws { try need(idx.allSatisfy { r[$0] == 0 }, "with words \(idx) not zero") }
                switch kind {
                case .conv, .dw:
                    try need(k == kw && (1...16).contains(k) && (1...16).contains(stride) && (1...16).contains(dil) && (0..<(k * dil)).contains(pad),
                             "kernel, stride, padding or dilation")
                    let ey = ih + 2 * pad - dil * (k - 1) - 1, ex = iw + 2 * pad - dil * (k - 1) - 1
                    try need(ey >= 0 && ex >= 0 && oh == ey / stride + 1 && ow == ex / stride + 1, "output size")
                    try need(K == (kind == .conv ? k * k * cin : k * k), "K \(K)")
                    try need(kind == .conv || cin == cout, "with cin not cout")
                    try need(sh2 == nil || ([0, 1, 4].contains(act) && sh2! == (oh, ow, cout)), "residual")
                    try zero(17, 18)
                case .convr:
                    let (sh, sw) = ViTModel.axes(stride), (ph, pw) = ViTModel.axes(pad), (dh, dw) = ViTModel.axes(dil)
                    let fits = [(k, sh, ph, dh), (kw, sw, pw, dw)].allSatisfy { (1...128).contains($0.0) && (1...16).contains($0.1) && (1...16).contains($0.3) && (0..<($0.0 * $0.3)).contains($0.2) }
                    try need(fits && stride >> 31 == 0 && pad >> 31 == 0 && dil >> 31 == 0, "kernel, stride, padding or dilation")
                    try need(!(k == kw && sh == sw && ph == pw && dh == dw), "the same on both axes, which is a CONV")
                    func span(_ n: Int, _ k: Int, _ st: Int, _ p: Int, _ d: Int) -> Int { n + 2 * p >= d * (k - 1) + 1 ? (n + 2 * p - d * (k - 1) - 1) / st + 1 : 0 }
                    let eh = span(ih, k, sh, ph, dh), ew = span(iw, kw, sw, pw, dw)
                    try need(eh > 0 && ew > 0 && (oh, ow) == (eh, ew), "output size")
                    try need(K == k * kw * cin, "K \(K)")
                    try need(sh2 == nil || ([0, 1, 4].contains(act) && sh2! == (oh, ow, cout)), "residual")
                    try zero(17, 18)
                case .dwr:
                    let (sh, sw) = ViTModel.axes(stride), (ph, pw) = ViTModel.axes(pad), (dh, dw) = ViTModel.axes(dil)
                    let fits = [(k, sh, ph, dh), (kw, sw, pw, dw)].allSatisfy { (1...128).contains($0.0) && (1...16).contains($0.1) && (1...16).contains($0.3) && (0..<($0.0 * $0.3)).contains($0.2) }
                    try need(fits && stride >> 31 == 0 && pad >> 31 == 0 && dil >> 31 == 0, "kernel, stride, padding or dilation")
                    try need(!(k == kw && sh == sw && ph == pw && dh == dw), "the same on both axes, which is a DW")
                    func span(_ n: Int, _ k: Int, _ st: Int, _ p: Int, _ d: Int) -> Int { n + 2 * p >= d * (k - 1) + 1 ? (n + 2 * p - d * (k - 1) - 1) / st + 1 : 0 }
                    let eh = span(ih, k, sh, ph, dh), ew = span(iw, kw, sw, pw, dw)
                    try need(eh > 0 && ew > 0 && (oh, ow) == (eh, ew), "output size")
                    try need(K == k * kw, "K \(K)")
                    try need(cin == cout, "with cin not cout")
                    try need(sh2 == nil || ([0, 1, 4].contains(act) && sh2! == (oh, ow, cout)), "residual")
                    try zero(17, 18)
                case .rowaffine:
                    try need((oh, ow, cout) == (ih, iw, cin), "shape")
                    try zero(5, 6, 7, 8, 15, 16, 17, 18)
                case .reshape:
                    try need(oh * ow * cout == ih * iw * cin, "of \(ih)x\(iw)x\(cin) to \(oh)x\(ow)x\(cout), another element count")
                    try need(act == 0, "with an activation")
                    try zero(5, 6, 7, 8, 15, 16, 17, 18)
                case .activity:
                    try need(src == 0 && cin == 1 && (1...16).contains(a) && iw % a == 0 && (oh, ow, cout) == (1, iw / a, 1) && act == 0,
                             "shape, stride or activation")
                    try zero(5, 6, 7, 8, 15, 16, 18)
                case .statspool:
                    try need(sh2.map { $0 == (ih, iw, cin) } == true && (oh, ow, cout) == (1, 1, 2 * cin) && act == 0, "scores or output")
                    try need((0...j).contains(a) && shapes[a].c == 1 && shapes[a].h * shapes[a].w == ih * iw, "mask")
                    try zero(5, 6, 7, 8, 15, 16, 18)
                case .embed:
                    try need(image, "in a file without the image front end")
                    try need(src == 0 && (ih, iw, cin) == (G * P, G * P, C) && (oh, ow, cout) == (S, 1, W), "shape")
                    try zero(5, 6, 7, 8, 15, 16, 17, 18)
                case .layers:
                    try need((ih, iw, cin) == (S, 1, W) && b >= 1 && a >= 0 && a + b <= nLayers && (oh, ow, cout) == (S, 1, W), "layers")
                    try zero(5, 6, 7, 8, 15, 16)
                case .pool:
                    try need(PH > 0, "in a file without the pool")
                    try need((ih, iw, cin) == (S, 1, W) && (oh, ow, cout) == (1, 1, W), "shape")
                    try zero(5, 6, 7, 8, 15, 16, 17, 18)
                case .norm:
                    try need((oh, ow, cout) == (ih, iw, cin), "shape")
                    try zero(5, 6, 7, 8, 15, 16, 17, 18)
                case .channels:
                    try need(b >= 1 && a >= 0 && a + b <= cin && (oh, ow, cout) == (ih, iw, b), "channels")
                    try zero(5, 6, 7, 8, 15, 16)
                case .mean, .l2:
                    try need((oh, ow, cout) == (1, 1, cin) && (kind == .mean || ih * iw == 1), "shape")
                    try zero(5, 6, 7, 8, 15, 16, 17, 18)
                case .rows:
                    try need(a >= 0 && a + oh * ow <= ih * iw && cout == cin, "rows")
                    try zero(5, 6, 7, 8, 15, 16, 18)
                case .avgpool:
                    try need(k == kw && kw == stride && k >= 1 && pad == 0 && ih % k == 0 && iw % k == 0 && (oh, ow, cout) == (ih / k, iw / k, cin), "window")
                    try zero(15, 16, 17, 18)
                case .resize:
                    try need(cout == cin && (a == 1 && b == 0 || a == 0 && (1...16).contains(b) && oh <= ih * b && ow <= iw * b), "mode, factor or channels")
                    try zero(5, 6, 7, 8, 15, 16)
                case .shuffle:
                    try need(cin == 4 * cout && (oh, ow) == (2 * ih, 2 * iw), "shape")
                    try zero(5, 6, 7, 8, 15, 16, 17, 18)
                case .attend:
                    try need(sh2.map { $0 == (ih, iw, 1) } == true && (oh, ow, cout) == (1, 1, cin), "scores")
                    try zero(5, 6, 7, 8, 15, 16, 17, 18)
                case .concat:
                    try need(sh2.map { ($0.h, $0.w) == (ih, iw) && (oh, ow, cout) == (ih, iw, cin + $0.c) } == true, "shapes")
                    try zero(5, 6, 7, 8, 15, 16, 17, 18)
                case .add:
                    try need((oh, ow, cout) == (ih, iw, cin) && sh2.map { $0 == (ih, iw, cin) || $0 == (1, 1, cin) } == true, "shapes")
                    try zero(5, 6, 7, 8, 15, 16, 17, 18)
                case .const:
                    try need(src == 0, "reading a tensor")
                    try zero(5, 6, 7, 8, 15, 16, 17, 18)
                case .mix:
                    try need(K == ih * iw && oh == 1 && cout == cin && (1...65536).contains(ow), "shape")
                    try zero(5, 6, 7, 8, 16, 17, 18)
                case .ink:
                    try need(j == 0 && src == 0 && act == 0 && K == cin && (oh, ow, cout) == (S, 1, W) && (1...65536).contains(a),
                             "shape, strokes or activation")
                    try zero(5, 6, 7, 8, 16, 18)
                case .max:
                    try need((oh, ow, cout) == (1, 1, cin) && act == 0, "shape or activation")
                    try zero(5, 6, 7, 8, 15, 16, 17, 18)
                }
                guard act != 6 || ![.conv, .dw].contains(kind) || second < 0 else { throw bad("a residual after softmax") }
                let weighted: [Kind] = [.conv, .dw, .norm, .const, .mix, .convr, .activity, .statspool, .dwr, .rowaffine, .ink]
                let shares = r[20]
                var owner = i
                try need(shares == -1 || shares >= 0 && weighted.contains(kind), "with a weights reference")
                if shares >= 0 {
                    try need(shares < i && isOwner[shares], "shares weights it can't")
                    let o = opRows[shares]
                    var same = o[0] == r[0] && o[19] == r[19] && o[9] == cin && o[10] == cout && o[5] == k && o[6] == kw && o[15] == K
                    if kind == .mix { same = same && o[14] == ow }
                    if kind == .const { same = same && o[13] == oh && o[14] == ow }
                    if kind == .convr || kind == .dwr { same = same && o[7] == stride && o[8] == pad && o[16] == dil }
                    if kind == .rowaffine { same = same && o[11] == ih }
                    if kind == .ink { same = same && o[17] == a }
                    try need(same, "shares the weights of an op of another kind or shape")
                    owner = shares
                } else if weighted.contains(kind) {
                    var wt = Weights()
                    switch kind {
                    case .conv, .dw, .mix, .convr, .dwr:
                        let rows = kind == .mix ? ow : cout
                        // The weights must be in the file before anything is allocated for them: a record's sizes
                        // alone can name terabytes.
                        let h: UnsafePointer<UInt16>?, q: UnsafePointer<Int8>?, sc: UnsafePointer<Float>?
                        let pal: [Float]? = try r[19] == 2 ? palette("op\(i)", rows, K) : nil
                        if pal != nil {
                            h = nil; q = nil; sc = nil
                        } else if r[19] == 1 {
                            guard !t.has("op\(i).scales") else { throw bad("f16 weights with scales") }
                            h = UnsafePointer(try t.raw("op\(i).w", bytes: rows * K * 2, alignment: 2).assumingMemoryBound(to: UInt16.self))
                            q = nil; sc = nil
                        } else {
                            h = nil
                            q = UnsafePointer(try t.raw("op\(i).w", bytes: rows * K, alignment: 1).assumingMemoryBound(to: Int8.self))
                            sc = try floats("op\(i).scales", rows, positive: true)
                        }
                        let dense = UnsafeMutablePointer<Float>.allocate(capacity: rows * K)
                        defer { dense.deallocate() }
                        if let pal {
                            pal.withUnsafeBufferPointer { dense.update(from: $0.baseAddress!, count: rows * K) }
                        } else if let h {
                            for e in 0..<(rows * K) {
                                let v = ant_half(h[e])
                                guard v.isFinite else { throw bad("op\(i).w holds a value that is not finite") }
                                dense[e] = v
                            }
                        } else if let q, let sc {
                            // DW and DWR keep [K][cout] with a scale per channel; CONV and MIX [rows][K] with one per row.
                            let depthwise = kind == .dw || kind == .dwr
                            for e in 0..<(rows * K) { dense[e] = Float(q[e]) * (depthwise ? sc[e % rows] : sc[e / K]) }
                        }
                        switch kind {
                        case .conv, .convr:
                            let p = UnsafeMutablePointer<Float>.allocate(capacity: ant_vit_packed_floats(Int32(cout), Int32(K)))
                            ant_vit_pack(dense, K, 1, Int32(cout), Int32(K), p, 0, Int32((cout + 7) / 8))
                            wt.w = p
                            if half && r[19] == 1 {
                                let hp = UnsafeMutablePointer<UInt16>.allocate(capacity: ant_vit_packed_halves(Int32(cout), Int32(K)))
                                ant_vit_pack_h(dense, K, 1, Int32(cout), Int32(K), hp, 0, Int32((cout + 7) / 8))
                                wt.h = hp
                                var top: Float = 0
                                for e in 0..<(cout * K) { top = max(top, abs(dense[e])) }
                                wt.hLimit = min(60000, 60000 / (32 * max(top, 1e-6)))
                                owned.append(hp)
                            }
                        case .dw, .dwr:
                            let p = UnsafeMutablePointer<Float>.allocate(capacity: rows * K)
                            p.update(from: dense, count: rows * K)
                            wt.w = p
                        default:
                            let K4 = (K + 3) / 4 * 4
                            let p = UnsafeMutablePointer<Float>.allocate(capacity: ow * K4)
                            p.initialize(repeating: 0, count: ow * K4)
                            for o in 0..<ow { (p + o * K4).update(from: dense + o * K, count: K) }
                            wt.w = p
                        }
                        owned.append(wt.w!)
                        if kind != .mix { wt.b = try floats("op\(i).b", cout) }
                    case .norm:
                        wt.v = try floats("op\(i).scales", cin); wt.b = try floats("op\(i).b", cin)
                    case .rowaffine:
                        wt.v = try floats("op\(i).scales", ih); wt.b = try floats("op\(i).b", ih)
                    case .ink:
                        wt.inkW = try floats("op\(i).w", W * K); wt.b = try floats("op\(i).b", W)
                        wt.strokes = try palette("op\(i).strokes", a, W)
                        wt.positions = try palette("op\(i).positions", S, W)
                    case .activity, .statspool:
                        let c = try floats("op\(i).c", 2)
                        try need(kind == .activity || c[1] > 0, "with an epsilon that is not positive")
                        wt.v = c
                    default:
                        wt.v = try floats("op\(i).c", oh * ow * cout)
                    }
                    weights[i] = wt
                    isOwner[i] = true
                }
                ops.append(Op(kind: kind, src: src, second: second, act: act, k: k, kw: kw, stride: stride, pad: pad, cin: cin, cout: cout, ih: ih, iw: iw,
                              oh: oh, ow: ow, K: K, dil: dil, a: a, b: b, owner: owner, f32Inputs: r[21] == 1,
                              secondOnePixel: sh2.map { $0.h * $0.w == 1 && ih * iw != 1 } ?? false))
                shapes.append((oh, ow, cout))
            }
            var outputs: [(name: String, tensor: Int)] = []
            for o in outRows[fo..<(fo + no)] {
                guard o[2] == 0, o[3] == 0, (1...n).contains(o[1]) else { throw AntKernelsError.format("\(fname) output \(o)") }
                outputs.append((try name(o[0]), o[1]))
            }
            guard Set(outputs.map(\.name)).count == outputs.count else { throw AntKernelsError.format("\(fname) names an output twice") }
            var last = [Int](repeating: -1, count: n + 1)
            for (j, o) in ops.enumerated() {
                last[o.src] = j
                if o.second >= 0 { last[o.second] = j }
                if o.kind == .statspool { last[o.a] = j }
            }
            for o in outputs { last[o.tensor] = n }
            let offsets = ViTModel.plan(sizes: shapes.map { $0.h * $0.w * $0.c }, lastUse: last)
            arenaFloats = max(arenaFloats, zip(offsets, shapes).map { $0 + $1.h * $1.w * $1.c }.max() ?? 0)
            fns.append(Function(name: fname, height: h0, width: w0, channels: c0, ink: inked, outputs: outputs, mul: (0..<4).map { io[$0] },
                                add: (0..<4).map { io[4 + $0] }, ops: ops, shapes: shapes, lastUse: last, offsets: offsets))
        }
        guard covered == nOps else { throw AntKernelsError.format("ops no function runs") }
        guard coveredOut == nOuts else { throw AntKernelsError.format("outputs no function names") }
        guard nTensors == longest + 1 else { throw AntKernelsError.format("\(nTensors) tensors, not 1 + the longest function's \(longest) ops") }
        guard Set(fns.map(\.name)).count == fns.count else { throw AntKernelsError.format("two functions share a name") }
        // Every trunk matrix an op runs in f32 (f32 inputs, or a layer at f16) is packed now, not on first use.
        let ops = fns.flatMap(\.ops)
        var f32Layers = Set((0..<nLayers).filter { precision[$0] >= 1 })
        for o in ops where o.kind == .layers && o.f32Inputs { f32Layers.formUnion(o.a..<(o.a + o.b)) }
        let trunkF32 = ViTModel.trunkF32
        if trunkF32 { f32Layers = Set(0..<nLayers) }
        for l in f32Layers { for m in [L[l].qkv, L[l].o, L[l].up, L[l].down] { m.prepare(fp16: half) } }
        let poolMats = [poolKV, poolO, poolUp, poolDown].compactMap { $0 }
        if trunkF32 || ops.contains(where: { $0.kind == .pool && $0.f32Inputs }) { for m in poolMats { m.prepare(fp16: half) } }
        functions = fns
        self.weights = weights
        backend = CPUBackend(pool: Pool(threads: max(productThreads, threads), narrow: threads, pinBase: pinBase), gemvThreads: threads)
        backend.activationBlock = 32
        backend.prepare((L.flatMap { [$0.qkv, $0.o, $0.up, $0.down] } + poolMats).compactMap(\.q))
        map = m; mapSize = size
        self.arenaFloats = max(arenaFloats, 1)
        arena = UnsafeMutablePointer<Float>.allocate(capacity: self.arenaFloats)
        arenaTakers = UnsafeMutablePointer<Int32>.allocate(capacity: 1)
        arenaTakers.initialize(to: 0)
        owned.append(arena)
        owned.append(arenaTakers)
        self.owned = owned
        parsed = true
    }

    deinit {
        for p in owned { p.deallocate() }
        ant_unmap(map, mapSize)
    }
}
