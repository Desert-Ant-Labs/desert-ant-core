// The graph every family lowers its Ant Kernels file into, and every backend writes out: a small typed IR whose ops
// are ones Core ML's MIL has, plain enough for another backend to decompose. Each op infers its
// output type as it is added, so a family states only what its file says.
//
// A program holds one or more functions. Weights are `Constant`s, reference types, so functions that read the same
// weights (a multifunction model's) share one copy in what a backend writes.

/// Element types of values. Weights are written at the program's precision, whatever a family builds them from.
public enum DType: Sendable, Hashable {
    case fp16, fp32, int32, bool
}

public struct TensorType: Hashable, Sendable {
    public let shape: [Int]
    public let dtype: DType
    public init(_ shape: [Int], _ dtype: DType) { self.shape = shape; self.dtype = dtype }
    public var count: Int { shape.reduce(1, *) }
    public var rank: Int { shape.count }
}

/// A value of one function: an input, a constant or an op's output.
public struct Value: Hashable, Sendable {
    let id: Int
}

/// Weights and other constants. A float constant is written at its dtype; a quantized or palettized one expands to
/// fp16 (Core ML keeps it compressed in the file and expands it where it chooses).
/// How a family writes quantized weights.
public enum WeightForm: Sendable {
    /// As the Ant Kernels file holds them.
    case file
    /// int8 with one scale per row.
    case perRow
    /// Expanded to fp16.
    case fp16
}

public final class Constant {
    public enum Payload {
        case floats([Float])
        case ints([Int32])
        /// `codes` (int8, or int4 in -8...7) times `scales`, one scale per block: `scaleShape` divides `shape` axis by
        /// axis, each scale covering shape[i] / scaleShape[i] elements of axis i.
        case quantized(codes: [Int8], bits: Int, scales: [Float], scaleShape: [Int])
        /// Each element a `bits`-bit index into a table: `lut` [groups][2^bits] values, group g covering rows
        /// g * shape[0] / groups ..< (g + 1) * shape[0] / groups of axis 0.
        case palette(indices: [UInt8], bits: Int, lut: [Float], groups: Int)
    }
    public let payload: Payload
    public let type: TensorType
    /// Written so a backend multiplies the weights' own values, never their codes then their scales.
    public var exact = false
    public init(_ payload: Payload, _ type: TensorType) {
        switch payload {
        case .floats(let v): precondition(v.count == type.count, "\(v.count) floats for \(type.shape)")
        case .ints(let v): precondition(v.count == type.count && type.dtype == .int32)
        case .quantized(let c, let bits, let s, let ss):
            precondition(c.count == type.count && (bits == 4 || bits == 8) && s.count == ss.reduce(1, *) && ss.count == type.rank)
            precondition(zip(type.shape, ss).allSatisfy { $1 > 0 && $0 % $1 == 0 })
        case .palette(let i, let bits, let lut, let g):
            precondition(i.count == type.count && [1, 2, 4, 6, 8].contains(bits) && lut.count == g << bits && type.shape[0] % g == 0)
        }
        self.payload = payload; self.type = type
    }

    /// The same weights with their elements reordered: element e of the result is element `from(e)` of this one, in a
    /// tensor of `shape` whose first axis is this one's first (so per-row scales and palette groups still apply).
    public func reordered(_ shape: [Int], _ from: (Int) -> Int) -> Constant {
        let n = shape.reduce(1, *), t = TensorType(shape, type.dtype)
        switch payload {
        case .floats(let v): return Constant(.floats((0..<n).map { v[from($0)] }), t)
        case .ints(let v): return Constant(.ints((0..<n).map { v[from($0)] }), t)
        case .quantized(let c, let bits, let s, let ss):
            precondition(ss.dropFirst().allSatisfy { $0 == 1 }, "a block-scaled constant can't be reordered")
            return Constant(.quantized(codes: (0..<n).map { c[from($0)] }, bits: bits, scales: s,
                                       scaleShape: [ss[0]] + [Int](repeating: 1, count: shape.count - 1)), t)
        case .palette(let i, let bits, let lut, let g):
            return Constant(.palette(indices: (0..<n).map { i[from($0)] }, bits: bits, lut: lut, groups: g), t)
        }
    }

    /// Rows `r` of axis 0 (whole scale blocks and palette groups).
    public func rows(_ r: Range<Int>) -> Constant {
        let n0 = type.shape[0]
        let t = TensorType([r.count] + type.shape.dropFirst(), type.dtype)
        func cut<T>(_ v: [T], _ rows: Int) -> [T] {
            let per = v.count / rows, k = n0 / rows
            precondition(r.lowerBound % k == 0 && r.count % k == 0, "rows \(r) split a block of \(k)")
            return Array(v[(r.lowerBound / k * per)..<(r.upperBound / k * per)])
        }
        switch payload {
        case .floats(let v): return Constant(.floats(cut(v, n0)), t)
        case .ints(let v): return Constant(.ints(cut(v, n0)), t)
        case .quantized(let c, let bits, let s, let ss):
            var ss2 = ss; ss2[0] = ss[0] * r.count / n0
            return Constant(.quantized(codes: cut(c, n0), bits: bits, scales: cut(s, ss[0]), scaleShape: ss2), t)
        case .palette(let i, let bits, let lut, let g):
            return Constant(.palette(indices: cut(i, n0), bits: bits, lut: cut(lut, g), groups: g * r.count / n0), t)
        }
    }

    /// Weights quantized in blocks along a row, or fp16, as int8 with one scale per row.
    public func perRow() -> Constant {
        switch payload {
        case .quantized(_, _, _, let ss) where ss.dropFirst().contains(where: { $0 > 1 }): break
        case .floats where type.dtype == .fp16: break
        default: return self
        }
        let d = dense, rows = type.shape[0], cols = type.count / rows
        var q = [Int8](repeating: 0, count: d.count), s = [Float](repeating: 0, count: rows)
        for r in 0..<rows {
            let row = d[(r * cols)..<((r + 1) * cols)], top = row.reduce(Float.zero) { max($0, abs($1)) }
            s[r] = top > 0 ? top / 127 : 1
            for (j, x) in row.enumerated() { q[r * cols + j] = Int8(max(-127, min(127, (x / s[r]).rounded()))) }
        }
        return Constant(.quantized(codes: q, bits: 8, scales: s, scaleShape: [rows] + [Int](repeating: 1, count: type.rank - 1)), type)
    }

    /// This constant in `form`.
    public func `as`(_ form: WeightForm) -> Constant {
        switch form {
        case .file: self
        case .perRow: perRow()
        case .fp16: Constant(.floats(dense), TensorType(type.shape, .fp16))
        }
    }

    /// Columns `r` of a matrix (whole scale blocks).
    public func columns(_ r: Range<Int>) -> Constant {
        precondition(type.rank == 2)
        let (n, m) = (type.shape[0], type.shape[1])
        let t = TensorType([n, r.count], type.dtype)
        func cut<T>(_ v: [T], _ cols: Int) -> [T] {
            let k = m / cols
            precondition(r.lowerBound % k == 0 && r.count % k == 0, "columns \(r) split a block of \(k)")
            return (0..<(v.count / cols)).flatMap { row in v[(row * cols + r.lowerBound / k)..<(row * cols + r.upperBound / k)] }
        }
        switch payload {
        case .floats(let v): return Constant(.floats(cut(v, m)), t)
        case .ints(let v): return Constant(.ints(cut(v, m)), t)
        case .quantized(let c, let bits, let s, let ss):
            if ss[1] == 1 { return Constant(.quantized(codes: cut(c, m), bits: bits, scales: s, scaleShape: ss), t) }
            return Constant(.quantized(codes: cut(c, m), bits: bits, scales: cut(s, ss[1]), scaleShape: [ss[0], ss[1] * r.count / m]), t)
        case .palette(let i, let bits, let lut, let g):
            return Constant(.palette(indices: cut(i, m), bits: bits, lut: lut, groups: g), t)
        }
    }

    /// The same values as another shape (row-major order kept).
    public func reshaped(_ shape: [Int]) -> Constant {
        precondition(shape.reduce(1, *) == type.count)
        let t = TensorType(shape, type.dtype)
        switch payload {
        case .quantized(let c, let bits, let s, let ss):
            // Trailing ones added: the blocks stay. Otherwise one scale per row of the first axis.
            if shape.count > type.rank && Array(shape[..<type.rank]) == type.shape && shape[type.rank...].allSatisfy({ $0 == 1 }) {
                return Constant(.quantized(codes: c, bits: bits, scales: s, scaleShape: ss + [Int](repeating: 1, count: shape.count - type.rank)), t)
            }
            precondition(ss.dropFirst().allSatisfy { $0 == 1 } && shape[0] == type.shape[0], "reshaping a block-scaled constant")
            return Constant(.quantized(codes: c, bits: bits, scales: s, scaleShape: [ss[0]] + [Int](repeating: 1, count: shape.count - 1)), t)
        case .palette:
            precondition(shape[0] == type.shape[0])
            return Constant(payload, t)
        default:
            return Constant(payload, t)
        }
    }

    /// The constant's values, expanded.
    public var dense: [Float] {
        switch payload {
        case .floats(let v): return v
        case .ints(let v): return v.map(Float.init)
        case .quantized(let codes, _, let scales, let ss):
            let shape = type.shape, rank = shape.count
            if ss[0] == shape[0], ss.dropFirst(2).allSatisfy({ $0 == 1 }), !scales.isEmpty {
                // Every scale covers a contiguous block, including when a projection becomes a 1x1 convolution.
                let block = codes.count / scales.count
                var values = [Float](repeating: 0, count: codes.count)
                for (i, scale) in scales.enumerated() {
                    for j in (i * block)..<((i + 1) * block) { values[j] = Float(codes[j]) * scale }
                }
                return values
            }
            var strides = [Int](repeating: 1, count: rank), sstrides = [Int](repeating: 1, count: rank)
            for i in stride(from: rank - 2, through: 0, by: -1) { strides[i] = strides[i + 1] * shape[i + 1]; sstrides[i] = sstrides[i + 1] * ss[i + 1] }
            return (0..<codes.count).map { e in
                var s = 0
                for i in 0..<rank { s += ((e / strides[i]) % shape[i]) / (shape[i] / ss[i]) * sstrides[i] }
                return Float(codes[e]) * scales[s]
            }
        case .palette(let idx, let bits, let lut, let groups):
            let per = type.count / groups
            return (0..<idx.count).map { lut[(($0 / per) << bits) + Int(idx[$0])] }
        }
    }
}

/// Absorb a normalization's channel scale and offset into the following projection, including grouped 1x1 kernels.
func foldAffine(scale: [Float], offset: [Float], into weights: inout [Float], bias: inout [Float], groups: Int = 1) {
    let cols = scale.count / groups, rows = bias.count / groups
    for row in bias.indices {
        let base = row / rows * cols
        for col in 0..<cols {
            let i = row * cols + col
            bias[row] += weights[i] * offset[base + col]
            weights[i] *= scale[base + col]
        }
    }
}

public enum Unary: String, Sendable {
    case relu, sigmoid, tanh, exp, log, sqrt, rsqrt, erf, abs, square, inverse, softplus
    /// x * sigmoid(x); 0.5x(1 + erf(x / sqrt 2)); its tanh approximation; min(max(x, 0), 6).
    case silu, gelu, geluTanh, relu6
}

public enum Binary: String, Sendable {
    case add, sub, mul, div, maximum, minimum, pow
    /// Comparisons give bool.
    case greater, less, equal
}

public enum Reduction: String, Sendable { case sum, mean, max, min }

public indirect enum Op {
    case input(String)
    case constant(Constant)
    case unary(Unary, Value)
    case binary(Binary, Value, Value)
    /// x @ y over the last two axes, leading axes broadcast.
    case matmul(Value, Value, transposeX: Bool, transposeY: Bool)
    case attention(Value, Value, Value, mask: Value?)
    /// A product of two tensors by an equation of one letter per axis ("bkhc,bchq->bkhq"): letters in both inputs and
    /// the output are batch axes, letters in both inputs only are summed over.
    case einsum(String, Value, Value)
    /// x [..., in] times weight [out, in] transposed, plus bias [out].
    case linear(Value, weight: Value, bias: Value?)
    /// NCHW: weight [cout, cin / groups, kh, kw], pads (top, bottom, left, right) of zeros.
    case conv(Value, weight: Value, bias: Value?, strides: [Int], pads: [Int], dilations: [Int], groups: Int)
    case convTranspose(Value, weight: Value, strides: [Int], groups: Int)
    case reshape(Value, [Int])
    case transpose(Value, [Int])
    /// [begin, end) per axis with a stride.
    case slice(Value, begin: [Int], end: [Int], strides: [Int])
    case concat([Value], axis: Int)
    /// Rows of `table` along `axis` by int32 `indices`: the indices' shape replaces that axis.
    case gather(Value, indices: Value, axis: Int)
    case reduce(Reduction, Value, axes: [Int])
    case softmax(Value, axis: Int)
    /// Normalized over `axes`, then times gamma plus beta (each the normalized axes' shape, or nil).
    case layerNorm(Value, axes: [Int], gamma: Value?, beta: Value?, eps: Float)
    /// Constant padding: (before, after) per axis.
    case pad(Value, [(Int, Int)], value: Float)
    /// Nearest neighbour, NCHW, integer factors.
    case upsample(Value, scaleH: Int, scaleW: Int)
    /// Bilinear to a size, NCHW, half-pixel centres (align_corners false).
    case resize(Value, height: Int, width: Int)
    /// NCHW, no padding.
    case avgPool(Value, kernel: [Int], strides: [Int])
    case maxPool(Value, kernel: [Int], strides: [Int])
    case cast(Value, DType)
    case select(Value, Value, Value)
    case clip(Value, Float, Float)
    /// Running sum along the last axis (inclusive).
    case cumsum(Value)
}

public final class Function {
    public let name: String
    public private(set) var ops: [Op] = []
    public private(set) var types: [TensorType] = []
    public private(set) var inputs: [(name: String, value: Value)] = []
    public private(set) var outputs: [(name: String, value: Value)] = []
    /// The dtype activations are computed in.
    public let compute: DType

    public init(_ name: String, compute: DType = .fp16) { self.name = name; self.compute = compute }

    /// Two entry points can share the same graph and weights but return different heads.
    init(_ name: String, from source: Function, omitting output: String) {
        self.name = name
        compute = source.compute
        ops = source.ops
        types = source.types
        inputs = source.inputs
        outputs = source.outputs.filter { $0.name != output }
    }

    public func type(_ v: Value) -> TensorType { types[v.id] }
    public func shape(_ v: Value) -> [Int] { types[v.id].shape }

    @discardableResult
    func append(_ op: Op, _ t: TensorType) -> Value {
        precondition(t.shape.allSatisfy { $0 > 0 }, "\(op): an empty shape \(t.shape)")
        ops.append(op); types.append(t)
        return Value(id: ops.count - 1)
    }

    public func input(_ name: String, _ shape: [Int], _ dtype: DType) -> Value {
        let v = append(.input(name), TensorType(shape, dtype))
        inputs.append((name, v))
        return v
    }

    public func output(_ v: Value, _ name: String) { outputs.append((name, v)) }
}

// MARK: building

public extension Function {
    func constant(_ c: Constant) -> Value { append(.constant(c), c.type) }
    /// Floats at the compute precision.
    func floats(_ v: [Float], _ shape: [Int]) -> Value { constant(Constant(.floats(v), TensorType(shape, compute))) }
    func scalar(_ v: Float) -> Value { floats([v], [1]) }
    func ints(_ v: [Int32], _ shape: [Int]? = nil) -> Value { constant(Constant(.ints(v), TensorType(shape ?? [v.count], .int32))) }

    func unary(_ u: Unary, _ x: Value) -> Value { append(.unary(u, x), type(x)) }
    func relu(_ x: Value) -> Value { unary(.relu, x) }
    func sigmoid(_ x: Value) -> Value { unary(.sigmoid, x) }

    func binary(_ b: Binary, _ x: Value, _ y: Value) -> Value {
        let s = Function.broadcast(shape(x), shape(y))
        let dt: DType = [.greater, .less, .equal].contains(b) ? .bool : type(x).dtype
        return append(.binary(b, x, y), TensorType(s, dt))
    }
    func add(_ x: Value, _ y: Value) -> Value { binary(.add, x, y) }
    func sub(_ x: Value, _ y: Value) -> Value { binary(.sub, x, y) }
    func mul(_ x: Value, _ y: Value) -> Value { binary(.mul, x, y) }
    func div(_ x: Value, _ y: Value) -> Value { binary(.div, x, y) }
    func add(_ x: Value, _ c: Float) -> Value { add(x, scalar(c)) }
    func mul(_ x: Value, _ c: Float) -> Value { mul(x, scalar(c)) }

    static func broadcast(_ a: [Int], _ b: [Int]) -> [Int] {
        let r = max(a.count, b.count)
        let pa = [Int](repeating: 1, count: r - a.count) + a, pb = [Int](repeating: 1, count: r - b.count) + b
        return zip(pa, pb).map { x, y in
            precondition(x == y || x == 1 || y == 1, "can't broadcast \(a) with \(b)")
            return max(x, y)
        }
    }

    func matmul(_ x: Value, _ y: Value, transposeX: Bool = false, transposeY: Bool = false) -> Value {
        var a = shape(x), b = shape(y)
        precondition(a.count >= 2 && b.count >= 2)
        if transposeX { a.swapAt(a.count - 1, a.count - 2) }
        if transposeY { b.swapAt(b.count - 1, b.count - 2) }
        precondition(a.last! == b[b.count - 2], "matmul \(a) x \(b)")
        let lead = Function.broadcast(Array(a.dropLast(2)), Array(b.dropLast(2)))
        return append(.matmul(x, y, transposeX: transposeX, transposeY: transposeY), TensorType(lead + [a[a.count - 2], b.last!], type(x).dtype))
    }

    /// Rotate the halves of each head. The sine table carries the minus sign on the first half.
    func rotary(_ x: Value, cos: Value, sin: Value) -> Value {
        let d = shape(x)[3]
        let halves = concat([slice(x, axis: 3, (d / 2)..<d), slice(x, axis: 3, 0..<(d / 2))], axis: 3)
        return add(mul(x, cos), mul(halves, sin))
    }

    /// Scaled dot product attention on [batch, heads, tokens, width].
    func attention(_ q: Value, _ k: Value, _ v: Value, mask: Value? = nil) -> Value {
        precondition(shape(k) == shape(v) && shape(q).last == shape(k).last)
        return append(.attention(q, k, v, mask: mask), type(q))
    }

    func linear(_ x: Value, _ w: Value, bias: Value? = nil) -> Value {
        let s = shape(x), k = shape(w)
        precondition(k.count == 2 && s.last == k[1], "linear \(s) with \(k)")
        return append(.linear(x, weight: w, bias: bias), TensorType(Array(s.dropLast()) + [k[0]], type(x).dtype))
    }

    func conv(_ x: Value, _ w: Value, bias: Value? = nil, strides: [Int] = [1, 1], pads: [Int] = [0, 0, 0, 0], dilations: [Int] = [1, 1],
              groups: Int = 1) -> Value {
        let s = shape(x), k = shape(w)
        precondition(s.count == 4 && k.count == 4 && s[1] == k[1] * groups && k[0] % groups == 0, "conv \(s) with \(k) groups \(groups)")
        let oh = (s[2] + pads[0] + pads[1] - dilations[0] * (k[2] - 1) - 1) / strides[0] + 1
        let ow = (s[3] + pads[2] + pads[3] - dilations[1] * (k[3] - 1) - 1) / strides[1] + 1
        return append(.conv(x, weight: w, bias: bias, strides: strides, pads: pads, dilations: dilations, groups: groups),
                      TensorType([s[0], k[0], oh, ow], type(x).dtype))
    }

    func convTranspose(_ x: Value, _ w: Value, strides: [Int], pads: [Int] = [0, 0, 0, 0], groups: Int = 1) -> Value {
        let s = shape(x), k = shape(w)
        precondition(s.count == 4 && k.count == 4 && s[1] == k[0] && s[1] % groups == 0)
        // Core ML can trim the wrong end of a strided transposed convolution with asymmetric padding.
        let h = (s[2] - 1) * strides[0] + k[2], width = (s[3] - 1) * strides[1] + k[3]
        let y = append(.convTranspose(x, weight: w, strides: strides, groups: groups),
                       TensorType([s[0], k[1] * groups, h, width], type(x).dtype))
        return slice(y, begin: [0, 0, pads[0], pads[2]], end: [s[0], k[1] * groups, h - pads[1], width - pads[3]])
    }

    func reshape(_ x: Value, _ s: [Int]) -> Value {
        precondition(s.reduce(1, *) == type(x).count, "reshape \(shape(x)) to \(s)")
        if shape(x) == s { return x }
        // Consecutive reshapes can crash the GPU compiler when Core ML validates Eye.
        if case .reshape(let base, _) = ops[x.id] { return reshape(base, s) }
        return append(.reshape(x, s), TensorType(s, type(x).dtype))
    }

    func transpose(_ x: Value, _ perm: [Int]) -> Value {
        perm == Array(0..<perm.count) ? x : append(.transpose(x, perm), TensorType(perm.map { shape(x)[$0] }, type(x).dtype))
    }

    func slice(_ x: Value, begin: [Int], end: [Int], strides: [Int]? = nil) -> Value {
        let st = strides ?? [Int](repeating: 1, count: begin.count), s = shape(x)
        precondition(begin.count == s.count && end.count == s.count && zip(begin, end).allSatisfy { $0 < $1 } && zip(end, s).allSatisfy { $0 <= $1 })
        if begin.allSatisfy({ $0 == 0 }) && end == s && st.allSatisfy({ $0 == 1 }) { return x }
        // Typed and split: Xcode 26's solver times out on the one-line map.
        var out: [Int] = []
        for i in 0..<s.count {
            let span: Int = end[i] - begin[i]
            out.append((span + st[i] - 1) / st[i])
        }
        return append(.slice(x, begin: begin, end: end, strides: st), TensorType(out, type(x).dtype))
    }
    /// `x[..., lo..<hi, ...]` along one axis.
    func slice(_ x: Value, axis: Int, _ r: Range<Int>) -> Value {
        var b = [Int](repeating: 0, count: shape(x).count), e = shape(x)
        b[axis] = r.lowerBound; e[axis] = r.upperBound
        return slice(x, begin: b, end: e)
    }

    func concat(_ xs: [Value], axis: Int) -> Value {
        if xs.count == 1 { return xs[0] }
        var s = shape(xs[0])
        s[axis] = xs.map { shape($0)[axis] }.reduce(0, +)
        return append(.concat(xs, axis: axis), TensorType(s, type(xs[0]).dtype))
    }

    func gather(_ table: Value, _ indices: Value, axis: Int = 0) -> Value {
        let t = shape(table)
        let s = Array(t[..<axis]) + shape(indices) + Array(t[(axis + 1)...])
        return append(.gather(table, indices: indices, axis: axis), TensorType(s, type(table).dtype))
    }

    /// Keeps the reduced axes as size 1.
    func reduce(_ r: Reduction, _ x: Value, axes: [Int]) -> Value {
        var s = shape(x)
        for a in axes { s[a] = 1 }
        return append(.reduce(r, x, axes: axes), TensorType(s, type(x).dtype))
    }

    func softmax(_ x: Value, axis: Int) -> Value { append(.softmax(x, axis: axis), type(x)) }

    func layerNorm(_ x: Value, axes: [Int], gamma: Value? = nil, beta: Value? = nil, eps: Float) -> Value {
        append(.layerNorm(x, axes: axes, gamma: gamma, beta: beta, eps: eps), type(x))
    }

    func pad(_ x: Value, _ p: [(Int, Int)], value: Float = 0) -> Value {
        let s = shape(x)
        precondition(p.count == s.count)
        if p.allSatisfy({ $0 == (0, 0) }) { return x }
        return append(.pad(x, p, value: value), TensorType(zip(s, p).map { $0 + $1.0 + $1.1 }, type(x).dtype))
    }

    func upsample(_ x: Value, _ h: Int, _ w: Int) -> Value {
        let s = shape(x)
        return append(.upsample(x, scaleH: h, scaleW: w), TensorType([s[0], s[1], s[2] * h, s[3] * w], type(x).dtype))
    }

    func resize(_ x: Value, _ h: Int, _ w: Int) -> Value {
        let s = shape(x)
        return append(.resize(x, height: h, width: w), TensorType([s[0], s[1], h, w], type(x).dtype))
    }

    func avgPool(_ x: Value, kernel: [Int], strides: [Int]) -> Value {
        let s = shape(x)
        return append(.avgPool(x, kernel: kernel, strides: strides),
                      TensorType([s[0], s[1], (s[2] - kernel[0]) / strides[0] + 1, (s[3] - kernel[1]) / strides[1] + 1], type(x).dtype))
    }

    func maxPool(_ x: Value, kernel: [Int], strides: [Int]) -> Value {
        let s = shape(x)
        return append(.maxPool(x, kernel: kernel, strides: strides),
                      TensorType([s[0], s[1], (s[2] - kernel[0]) / strides[0] + 1, (s[3] - kernel[1]) / strides[1] + 1], type(x).dtype))
    }

    func cast(_ x: Value, _ d: DType) -> Value { type(x).dtype == d ? x : append(.cast(x, d), TensorType(shape(x), d)) }

    func select(_ c: Value, _ a: Value, _ b: Value) -> Value {
        append(.select(c, a, b), TensorType(Function.broadcast(Function.broadcast(shape(c), shape(a)), shape(b)), type(a).dtype))
    }

    func clip(_ x: Value, _ lo: Float, _ hi: Float) -> Value { append(.clip(x, lo, hi), type(x)) }
    func cumsum(_ x: Value) -> Value { append(.cumsum(x), type(x)) }
    func einsum(_ equation: String, _ x: Value, _ y: Value) -> Value {
        let parts = equation.split(separator: "-").map(String.init)
        let ins = parts[0].split(separator: ",").map(Array.init), out = Array(parts[1].dropFirst())
        var size: [Character: Int] = [:]
        for (letters, v) in zip(ins, [x, y]) { for (c, n) in zip(letters, shape(v)) { size[c] = n } }
        return append(.einsum(equation, x, y), TensorType(out.map { size[$0]! }, type(x).dtype))
    }

}

/// One model: its functions, written together (a multifunction model when there are several).
public final class Program {
    public private(set) var functions: [Function] = []
    public init() {}
    public init(_ f: Function) { functions = [f] }
    public func add(_ f: Function) { functions.append(f) }
    public var isMultifunction: Bool { functions.count > 1 }
}
