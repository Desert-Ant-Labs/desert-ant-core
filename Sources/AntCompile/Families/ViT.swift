// Image and spectrogram transformers (Eye, Shapes, Ear, Groove).
#if canImport(Darwin)
import Foundation

public struct ViTInterface: Sendable {
    public var input: String = "image"
    public var dtype: DType = .fp16
    enum MelLayout { case bandsFirst, framesFirst }
    var mel: MelLayout?
    var preservePrecision: Set<String> = []
    /// An ink function's inputs: points [1, tokens, channels] and their strokes [1, tokens].
    public var points: String = "x", stroke: String = "stroke"
    public var strokeType: DType = .int32
    /// Output shapes by name, where the model's differ from the default (the same values in order).
    public var shapes: [String: [Int]] = [:]
    public init() {}
}

public enum ViTFamily {
    enum Kind: Int {
        case conv = 1, dw, mean, l2, embed, layers, norm, pool, rows, avgpool, resize, shuffle, attend, concat, channels, add, const, mix
        case ink = 25, max
        case convr = 27, activity, statspool, dwr, rowaffine, reshape
    }

    public static func lower(_ a: Antk, interface io: ViTInterface = ViTInterface(), functions only: [String]? = nil) throws -> Program {
        guard a.family == 5 else { throw AntkError("not an image transformer file (family \(a.family))") }
        let m = try Model(a, interface: io)
        let program = Program()
        for (fi, fn) in m.functions.enumerated() where only?.contains(m.names[fn[0]]) ?? true {
            program.add(try m.lower(fi, fn))
        }
        return program
    }

    final class Model {
        let a: Antk
        let io: ViTInterface
        let L: Int, W: Int, H: Int, FF: Int, P: Int, G: Int, C: Int, PH: Int, S: Int
        let eps: Float, scale: Float
        let names: [String], functions: [[Int]], ops: [[Int]], outputs: [[Int]]
        let precision: [Int], ropeLayers: [Int]
        var cache: [String: Constant] = [:]

        init(_ a: Antk, interface: ViTInterface) throws {
            self.a = a
            io = interface
            let s = try a.shape(), v = a.version
            guard s.count >= (v == 3 ? 13 : 14), s[1] > 0 else { throw AntkError("invalid transformer shape") }
            (L, W, H, FF, P, G, C) = (s[0], s[1], s[2], s[3], s[4], s[5], s[6])
            PH = s[12]
            S = v == 3 ? G * G + 1 : s[13]
            let params = try a.floats("params")
            guard params.count >= 2 else { throw AntkError("missing transformer parameters") }
            eps = params[0]; scale = params[1]
            names = try a.names("names")
            functions = try a.records("functions", fields: 8)
            ops = try a.records("ops", fields: 24)
            outputs = try a.records("outputs", fields: 4)
            precision = try a.values("layers.precision", UInt32.self).map(Int.init)
            guard L >= 0, precision.count == L else { throw AntkError("invalid layer count") }
            ropeLayers = v == 3 ? [Int](repeating: 1, count: L) : try a.values("layers.rope", UInt32.self).map(Int.init)
            guard ropeLayers.count == L, functions.allSatisfy({ names.indices.contains($0[0]) }) else {
                throw AntkError("invalid transformer metadata")
            }
        }

        func constant(_ key: String, _ make: () throws -> Constant) rethrows -> Constant {
            if let c = cache[key] { return c }
            let c = try make()
            cache[key] = c
            return c
        }
        func floats(_ f: Function, _ name: String, _ n: Int, shape: [Int]? = nil) throws -> Value {
            f.constant(try constant("\(name)#\(shape ?? [n])") { Constant(.floats(try a.floats(name, n)), TensorType(shape ?? [n], .fp16)) })
        }

        /// A trunk matrix [rows][cols] at its layer's precision: Q8 (a scale per row), f16, or palette4.
        func trunkMatrix(_ name: String, rows: Int, cols: Int, precision p: Int) throws -> Constant {
            try constant(name) {
                switch p {
                case 1: return try a.half(name + ".w", rows: rows, cols: cols)
                case 2: return try a.palette4(name, rows: rows, cols: cols)
                default: return try a.blockMatrix(name, rows: rows, cols: cols)
                }
            }
        }
        func trunkLinear(_ f: Function, _ x: Value, _ name: String, rows: Int, cols: Int, precision p: Int) throws -> Value {
            f.linear(x, f.constant(try trunkMatrix(name, rows: rows, cols: cols, precision: p)), bias: try floats(f, name + ".b", rows))
        }
        func layerNorm(_ f: Function, _ x: Value, _ name: String, axis: Int) throws -> Value {
            f.layerNorm(x, axes: [axis], gamma: try floats(f, name + ".w", W), beta: try floats(f, name + ".b", W), eps: eps)
        }

        /// An op's weights [rows][K] at its precision.
        func opWeights(_ i: Int, rows: Int, K: Int, depthwise: Bool, quantize: Bool) throws -> Constant {
            try constant("op\(i)#\(quantize)") {
                switch ops[i][19] {
                case 1:
                    let h = try a.halves("op\(i).w")
                    guard h.count == rows * K else { throw AntkError("invalid transformer kernel") }
                    let c = Constant(.floats(depthwise ? (0..<(rows * K)).map { h[($0 % K) * rows + $0 / K] } : h), TensorType([rows, K], .fp16))
                    return quantize && rows * K >= 2048 ? c.perRow() : c
                case 2:
                    return try a.palette4("op\(i)", rows: rows, cols: K)
                default:
                    let q = try a.values("op\(i).w", Int8.self), sc = try a.floats("op\(i).scales", rows)
                    guard q.count == rows * K else { throw AntkError("invalid transformer kernel") }
                    let codes = depthwise ? (0..<(rows * K)).map { q[($0 % K) * rows + $0 / K] } : q
                    return Constant(.quantized(codes: codes, bits: 8, scales: sc, scaleShape: [rows, 1]), TensorType([rows, K], .fp16))
                }
            }
        }


        func lower(_ fi: Int, _ fn: [Int]) throws -> Function {
            let name = names[fn[0]]
            let (h0, w0, c0, first, n, fo, no) = (fn[1], fn[2], fn[3], fn[4], fn[5], fn[6], fn[7])
            guard first >= 0, n > 0, first + n <= ops.count, fo >= 0, no > 0, fo + no <= outputs.count else {
                throw AntkError("invalid transformer function")
            }
            let f = Function(name)
            let quantize = io.mel == nil && !io.preservePrecision.contains(name)
            let inked = ops[first][0] == Kind.ink.rawValue
            var t: [Value] = []
            var shapes: [(h: Int, w: Int, c: Int)] = [(h0, w0, c0)]
            var stroke: Value? = nil
            if inked {
                // Points [1, S, C], as tensor 0 of S x 1 x C.
                let x = f.cast(f.input(io.points, [1, h0, c0], io.dtype), f.compute)
                t.append(f.reshape(f.transpose(x, [0, 2, 1]), [1, c0, h0, 1]))
                stroke = f.cast(f.input(io.stroke, [1, h0], io.strokeType), .int32)
            } else if let layout = io.mel {
                guard c0 == 1 else { throw AntkError("expected one channel of mel features") }
                let shape = layout == .bandsFirst ? [1, h0, w0] : [1, w0, h0]
                let mel = f.cast(f.input("mel", shape, io.dtype), f.compute)
                t.append(f.reshape(layout == .bandsFirst ? mel : f.transpose(mel, [0, 2, 1]), [1, 1, h0, w0]))
            } else {
                let norm = try a.floats("f\(fi).input", 8)
                let x = f.cast(f.input(io.input, [1, c0, h0, w0], io.dtype), f.compute)
                t.append(f.add(f.mul(x, f.floats(Array(norm[..<c0]), [1, c0, 1, 1])), f.floats(Array(norm[4..<(4 + c0)]), [1, c0, 1, 1])))
            }
            for j in 0..<n {
                let i = first + j, r = ops[i]
                guard let kind = Kind(rawValue: r[0]) else { throw AntkError("\(name) op \(i): type \(r[0])") }
                let (src, second, act) = (r[1], r[3], r[4])
                let (k, kw, stride, pad, cin, cout, ih, iw, oh, ow, K, dil, oa, ob) = (r[5], r[6], r[7], r[8], r[9], r[10], r[11], r[12], r[13], r[14],
                                                                                    r[15], r[16], r[17], r[18])
                let owner = r[20] >= 0 ? r[20] : i
                guard ops.indices.contains(owner), t.indices.contains(src), second < t.count else {
                    throw AntkError("invalid transformer operation \(i)")
                }
                let x = t[src], x2 = second >= 0 ? t[second] : nil
                // A column of audio tokens stays contiguous on the last axis. The other layout pads every frame
                // to the Neural Engine's row alignment.
                let column = io.mel != nil && iw == 1 && ih > 1
                var y: Value
                var fused = false
                switch kind {
                case .conv where ih * iw == 1 && k == 1 && pad == 0:
                    let w = try opWeights(owner, rows: cout, K: K, depthwise: false, quantize: quantize)
                    y = f.reshape(f.linear(f.reshape(x, [1, cin]), f.constant(w), bias: try floats(f, "op\(owner).b", cout)), [1, cout, 1, 1])
                    fused = true
                case .conv, .convr, .dw, .dwr:
                    let depthwise = kind == .dw || kind == .dwr
                    let square = kind == .conv || kind == .dw
                    let kh = k, kw = square ? k : kw
                    let (sh, sw) = square ? (stride, stride) : (stride & 0xFFFF, stride >> 16)
                    let (ph, pw) = square ? (pad, pad) : (pad & 0xFFFF, pad >> 16)
                    let (dh, dw) = square ? (dil, dil) : (dil & 0xFFFF, dil >> 16)
                    let channels = depthwise ? 1 : cin, groups = depthwise ? cout : 1
                    guard sh > 0, sw > 0, kh > 0, kw > 0, K == channels * kh * kw else {
                        throw AntkError("invalid convolution at op \(i)")
                    }
                    let wc = try constant("op\(owner)#nchw#\(quantize)") {
                        let w = try opWeights(owner, rows: cout, K: K, depthwise: depthwise, quantize: quantize)
                        if depthwise { return w.reshaped([cout, 1, kh, kw]) }
                        return w.reordered([cout, cin, kh, kw]) { e in
                            let tap = e % (kh * kw), c = e / (kh * kw) % cin
                            return e / K * K + tap * cin + c
                        }
                    }
                    let pads = [ph, Self.after(ih, kh, sh, ph, dh), pw, Self.after(iw, kw, sw, pw, dw)]
                    let bias = try floats(f, "op\(owner).b", cout)
                    if io.mel == .bandsFirst && src == 0 && kh == ih {
                        // Ear's first kernel spans all the bands, so the bands can be input channels.
                        let input = f.reshape(x, [1, ih, 1, iw])
                        y = f.conv(input, f.constant(wc.reshaped([cout, ih, 1, kw])), bias: bias,
                                   strides: [1, sw], pads: pads, dilations: [1, dw])
                    } else if column {
                        guard kw == 1 else { throw AntkError("expected a single column of audio tokens") }
                        y = f.conv(x, f.constant(wc.reshaped([cout, channels, 1, kh])), bias: bias,
                                   strides: [1, sh], pads: [0, 0, ph, pads[1]], dilations: [1, dh], groups: groups)
                    } else {
                        y = f.conv(x, f.constant(wc), bias: bias, strides: [sh, sw], pads: pads, dilations: [dh, dw], groups: groups)
                    }
                    fused = true
                case .mean:
                    // On macOS 26, reducing both axes together on the CPU can change Eye's peak and crop scores.
                    let pixels = f.reshape(x, [1, cin, ih * iw])
                    y = f.reshape(f.reduce(.mean, pixels, axes: [2]), [1, cin, 1, 1])
                case .max:
                    y = f.reduce(.max, x, axes: [2, 3])
                case .l2:
                    let s = f.reduce(.sum, f.unary(.square, x), axes: [1])
                    y = f.mul(x, f.unary(.rsqrt, f.binary(.maximum, s, f.scalar(1e-6))))
                case .embed:
                    y = try embed(f, x)
                case .layers:
                    guard oa >= 0, ob > 0, oa + ob <= L, H > 0, W % H == 0 else { throw AntkError("invalid transformer layers") }
                    if let layout = io.mel {
                        y = try audioLayers(f, x, first: oa, count: ob, layout: layout)
                    } else {
                        y = try trunk(f, x, first: oa, count: ob)
                    }
                case .pool:
                    y = try attentionPool(f, x)
                case .norm:
                    let g = try floats(f, "op\(owner).scales", cin), b = try floats(f, "op\(owner).b", cin)
                    y = column ? f.layerNorm(x, axes: [1], gamma: g, beta: b, eps: eps)
                               : f.transpose(f.layerNorm(f.transpose(x, [0, 2, 3, 1]), axes: [3], gamma: g, beta: b, eps: eps), [0, 3, 1, 2])
                case .rows:
                    y = f.reshape(f.slice(f.reshape(x, [1, cin, ih * iw]), axis: 2, oa..<(oa + oh * ow)), [1, cout, oh, ow])
                case .avgpool:
                    y = f.avgPool(x, kernel: [k, k], strides: [k, k])
                case .resize:
                    if oa == 0 {
                        y = f.upsample(x, ob, ob)
                        if ih * ob != oh || iw * ob != ow { y = f.slice(y, begin: [0, 0, 0, 0], end: [1, cout, oh, ow]) }
                    } else {
                        y = f.resize(x, oh, ow)
                    }
                case .shuffle:
                    y = shuffle(f, x, C: cout, H: ih, W: iw)
                case .attend where cin == 1:
                    guard let x2 else { throw AntkError("missing attention scores") }
                    let values = f.reshape(x, [1, ih * iw])
                    let weights = f.softmax(f.reshape(x2, [1, ih * iw]), axis: 1)
                    y = f.reshape(f.reduce(.sum, f.mul(values, weights), axes: [1]), [1, 1, 1, 1])
                case .attend:
                    let s = f.softmax(f.reshape(x2!, [1, 1, ih * iw]), axis: 2)                // [1, 1, n]
                    y = f.reshape(f.matmul(f.reshape(x, [1, cin, ih * iw]), s, transposeY: true), [1, cin, 1, 1])
                case .concat:
                    y = f.concat([x, x2!], axis: 1)
                case .channels:
                    y = f.slice(x, axis: 1, oa..<(oa + ob))
                case .add:
                    y = f.add(x, x2!)
                case .const:
                    let v = try a.floats("op\(owner).c", oh * ow * cout)
                    // NHWC values to NCHW.
                    var nchw = [Float](repeating: 0, count: v.count)
                    for p in 0..<(oh * ow) { for ch in 0..<cout { nchw[ch * oh * ow + p] = v[p * cout + ch] } }
                    y = f.floats(nchw, [1, cout, oh, ow])
                case .mix:
                    // out pixel o, channel c: sum over the input pixels k of w[o][k] x[k][c].
                    let wc = try opWeights(owner, rows: ow, K: K, depthwise: false, quantize: quantize)
                    y = f.reshape(f.linear(f.reshape(x, [1, cin, ih * iw]), f.constant(wc)), [1, cin, 1, ow])
                case .rowaffine:
                    let s = try floats(f, "op\(owner).scales", ih, shape: [1, ih, 1])
                    let b = try floats(f, "op\(owner).b", ih, shape: [1, ih, 1])
                    y = f.reshape(f.add(f.mul(f.reshape(x, [1, ih, iw]), s), b), [1, 1, ih, iw])
                    fused = true
                case .reshape:
                    // NHWC order kept: through NHWC and back.
                    let nhwc = f.reshape(f.transpose(x, [0, 2, 3, 1]), [1, oh, ow, cout])
                    y = f.transpose(nhwc, [0, 3, 1, 2])
                case .ink:
                    y = try ink(f, x, stroke!, i, W: cout, K: K, strokes: oa)
                case .activity:
                    let c = try a.floats("op\(owner).c", 2)
                    let peaks = f.reduce(.max, x, axes: [2])
                    let floor = f.add(f.add(f.reduce(.max, peaks, axes: [3]), -c[0]), c[1])
                    let active = f.cast(f.binary(.greater, peaks, floor), f.compute)
                    y = f.reshape(f.reduce(.max, f.reshape(active, [1, 1, ow, oa]), axes: [3]), [1, 1, 1, ow])
                case .statspool:
                    let c = try a.floats("op\(owner).c", 2)
                    guard let scores = x2, t.indices.contains(oa) else { throw AntkError("missing pooling scores or mask") }
                    let mask = f.reshape(t[oa], [1, 1, 1, ih * iw])
                    let logits = f.select(f.binary(.equal, mask, f.scalar(0)), f.scalar(c[0]), scores)
                    let weights = f.softmax(logits, axis: 3)
                    let mean = f.reduce(.sum, f.mul(x, weights), axes: [2, 3])
                    let variance = f.reduce(.sum, f.mul(f.unary(.square, f.sub(x, mean)), weights), axes: [2, 3])
                    y = f.concat([mean, f.unary(.sqrt, f.add(variance, c[1]))], axis: 1)
                }
                func activate(_ v: Value) -> Value {
                    switch act {
                    case 1: return f.relu(v)
                    case 2: return f.unary(.gelu, v)
                    case 3: return f.sigmoid(v)
                    case 4: return f.unary(.relu6, v)
                    case 5: return f.unary(.softplus, v)
                    case 6: return f.softmax(v, axis: 1)
                    case 7: return f.unary(.tanh, v)
                    default: return v
                    }
                }
                if fused {
                    if act != 6 { y = activate(y) }
                    if let x2, kind != .rowaffine { y = f.add(y, x2) }
                    if act == 6 { y = activate(y) }
                } else {
                    y = activate(y)
                }
                if io.mel != nil && ow == 1 && oh > 1 { y = f.reshape(y, [1, cout, 1, oh]) }
                t.append(y)
                shapes.append((oh, ow, cout))
            }
            for o in outputs[fo..<(fo + no)] {
                guard names.indices.contains(o[0]), t.indices.contains(o[1]) else { throw AntkError("invalid transformer output") }
                let oname = names[o[0]]
                var v = t[o[1]]
                if io.mel == .framesFirst {
                    let s = shapes[o[1]]
                    f.output(f.transpose(f.reshape(v, [1, s.c, s.h * s.w]), [0, 2, 1]), oname)
                    continue
                }
                let kept = f.shape(v).enumerated().filter { $0.offset == 0 || $0.element > 1 }.map(\.element)
                v = f.reshape(v, io.shapes[oname] ?? (kept.count == 1 ? kept + [1] : kept))
                f.output(f.cast(v, io.dtype), oname)
            }
            return f
        }

        static func after(_ n: Int, _ k: Int, _ s: Int, _ p: Int, _ d: Int) -> Int {
            let o = (n + 2 * p - d * (k - 1) - 1) / s + 1
            return max(0, (o - 1) * s + d * (k - 1) + 1 - n - p)
        }

        /// The patch embedding.
        func embed(_ f: Function, _ x: Value) throws -> Value {
            let KP = C * P * P
            let wq = try constant("embed.patch") { try a.blockMatrix("embed.patch", rows: W, cols: KP) }
            let wc = constant("embed.patch#nchw") { wq.reshaped([W, C, P, P]) }
            let patches = f.conv(x, f.constant(wc), strides: [P, P])                     // [1, W, G, G]
            if io.preservePrecision.contains(f.name) {
                let tokens = f.transpose(f.reshape(patches, [1, W, G * G]), [0, 2, 1])
                let cls = try floats(f, "embed.cls", W, shape: [1, 1, W])
                let sequence = f.concat([cls, tokens], axis: 1)
                let positions = try floats(f, "embed.positions", S * W, shape: [1, S, W])
                let y = try layerNorm(f, f.add(sequence, positions), "embed.norm", axis: 2)
                return f.reshape(f.transpose(y, [0, 2, 1]), [1, W, S, 1])
            }
            // Transpose the position table once so the patches can stay channels first through the trunk.
            let positions = try constant("embed.positions#nchw") {
                let table = try a.floats("embed.positions", S * W)
                let values = (0..<(W * S)).map { table[$0 % S * W + $0 / S] }
                return Constant(.floats(values), TensorType([1, W, 1, S], .fp16))
            }
            let cls = try floats(f, "embed.cls", W, shape: [1, W, 1, 1])
            let tokens = f.concat([cls, f.reshape(patches, [1, W, 1, G * G])], axis: 3)
            let y = try layerNorm(f, f.add(tokens, f.constant(positions)), "embed.norm", axis: 1)
            return f.reshape(y, [1, W, S, 1])
        }

        /// Keep Ear's channels first for its convolutions and Groove's frames together for rotary attention.
        func audioLayers(_ f: Function, _ input: Value, first: Int, count: Int, layout: ViTInterface.MelLayout) throws -> Value {
            let d = W / H, channelsFirst = layout == .bandsFirst
            guard d.isMultiple(of: 2), f.shape(input) == [1, W, 1, S] else { throw AntkError("unexpected mel sequence") }
            var rope: (Value, Value)?
            if ropeLayers[first..<(first + count)].contains(1) {
                let table = try a.floats("rope", S * 2 * d)
                var cos = [Float](repeating: 0, count: S * d), sin = cos
                for t in 0..<S {
                    for i in 0..<d {
                        let j = t * 2 * d + i % (d / 2)
                        cos[t * d + i] = table[j]
                        sin[t * d + i] = i < d / 2 ? -table[j + d] : table[j + d]
                    }
                }
                rope = (f.floats(cos, [1, 1, S, d]), f.floats(sin, [1, 1, S, d]))
            }
            let axis = channelsFirst ? 1 : 2
            var x = channelsFirst ? input : f.transpose(f.reshape(input, [1, W, S]), [0, 2, 1])
            for l in first..<(first + count) {
                let p = "l\(l).", pr = precision[l]
                func project(_ x: Value, _ key: String, _ rows: Int, norm: String? = nil, parts: Int = 1) throws -> [Value] {
                    let cols = f.shape(x)[axis]
                    var w = try trunkMatrix(p + key, rows: rows, cols: cols, precision: pr)
                    var b = try a.floats(p + key + ".b", rows)
                    var source = x
                    if let norm {
                        // Fold the channel scale and offset into the projection to avoid another pass over the frames.
                        var dense = w.dense
                        try foldAffine(scale: a.floats(p + norm + ".w", cols), offset: a.floats(p + norm + ".b", cols),
                                       into: &dense, bias: &b)
                        w = Constant(.floats(dense), w.type)
                        source = f.layerNorm(x, axes: [axis], eps: eps)
                    }
                    if !channelsFirst { return [f.linear(source, f.constant(w), bias: f.floats(b, [rows]))] }
                    let n = rows / parts
                    return (0..<parts).map { i in
                        let range = (i * n)..<((i + 1) * n)
                        let kernel = (parts == 1 ? w : w.rows(range)).reshaped([n, cols, 1, 1])
                        return f.conv(source, f.constant(kernel), bias: f.floats(Array(b[range]), [n]))
                    }
                }
                // On iPhone the three convolutions avoid slicing a wide intermediate on the Neural Engine.
                #if os(iOS)
                let parts = channelsFirst ? 3 : 1
                #else
                let parts = 1
                #endif
                let qkv = try project(x, "qkv", 3 * W, norm: "norm1", parts: parts)
                func heads(_ i: Int) -> Value {
                    let part = qkv.count == 3 ? qkv[i] : f.slice(qkv[0], axis: axis, (i * W)..<((i + 1) * W))
                    let v = channelsFirst
                        ? f.transpose(f.reshape(part, [1, H, d, S]), [0, 1, 3, 2])
                        : f.transpose(f.reshape(part, [1, S, H, d]), [0, 2, 1, 3])
                    guard i != 2, ropeLayers[l] == 1, let (c, s) = rope else { return v }
                    return f.rotary(v, cos: c, sin: s)
                }
                let ctx = f.attention(heads(0), heads(1), heads(2))
                let attended = channelsFirst
                    ? f.reshape(f.transpose(ctx, [0, 1, 3, 2]), [1, W, 1, S])
                    : f.reshape(f.transpose(ctx, [0, 2, 1, 3]), [1, S, W])
                x = f.add(x, try project(attended, "o", W)[0])
                let up = try project(x, "up", FF, norm: "norm2")[0]
                x = f.add(x, try project(f.unary(.gelu, up), "down", W)[0])
            }
            return channelsFirst ? x : f.reshape(f.transpose(x, [0, 2, 1]), [1, W, 1, S])
        }

        /// Layers [first, first + count) on tokens [1, W, S, 1].
        func trunk(_ f: Function, _ x0: Value, first: Int, count: Int) throws -> Value {
            let D = W / H
            let precise = io.preservePrecision.contains(f.name)
            var rope: (Value, Value)? = nil
            if ropeLayers[first..<(first + count)].contains(1) {
                let table = try a.floats("rope", S * 2 * D)
                var cos = [Float](repeating: 0, count: D * S), sin = [Float](repeating: 0, count: D * S)
                for t in 0..<S {
                    for d in 0..<D {
                        cos[d * S + t] = table[t * 2 * D + d]
                        let s = table[t * 2 * D + D + d]
                        sin[d * S + t] = d < D / 2 ? -s : s
                    }
                }
                let heads = { [H] (t: [Float]) in Array([[Float]](repeating: t, count: H).joined()) }
                rope = (f.floats(heads(cos), [1, W, 1, S]), f.floats(heads(sin), [1, W, 1, S]))
            }
            func norm(_ x: Value, _ name: String) throws -> Value {
                if first == 0 && precise {
                    let t = f.transpose(x, [0, 3, 2, 1])
                    return f.transpose(try layerNorm(f, t, name, axis: 3), [0, 3, 2, 1])
                }
                return try layerNorm(f, x, name, axis: 1)
            }
            func conv(_ x: Value, _ name: String, rows: Int, cols: Int, precision p: Int) throws -> Value {
                let w = try constant(name + "#conv") { try trunkMatrix(name, rows: rows, cols: cols, precision: p).reshaped([rows, cols, 1, 1]) }
                return f.conv(x, f.constant(w), bias: try floats(f, name + ".b", rows))
            }
            var x = f.reshape(x0, [1, W, 1, S])
            for l in first..<(first + count) {
                let p = "l\(l).", pr = precision[l]
                let qkv = try conv(try norm(x, p + "norm1"), p + "qkv", rows: 3 * W, cols: W, precision: pr)
                var q = f.slice(qkv, axis: 1, 0..<W), k = f.slice(qkv, axis: 1, W..<(2 * W))
                var v = f.slice(qkv, axis: 1, (2 * W)..<(3 * W))
                if ropeLayers[l] == 1, let (c, s) = rope {
                    func rotate(_ z: Value) -> Value {
                        let half: Value
                        if precise {
                            // The Mac GPU compiler can crash validating reshapes in Eye's spatial function.
                            half = f.concat((0..<(H * 2)).map { i in
                                let start = (i ^ 1) * (D / 2)
                                return f.slice(z, axis: 1, start..<(start + D / 2))
                            }, axis: 1)
                        } else {
                            let z5 = f.reshape(z, [H, 2, D / 2, 1, S])
                            half = f.reshape(f.concat([f.slice(z5, axis: 1, 1..<2), f.slice(z5, axis: 1, 0..<1)], axis: 1), [1, W, 1, S])
                        }
                        return f.add(f.mul(z, c), f.mul(half, s))
                    }
                    q = rotate(q); k = rotate(k)
                }
                // Centering reduces rounding error in fp16. Softmax cancels the key shift, and
                // its weights sum to one, so the value shift comes back once per query.
                let mean = precise ? f.reduce(.mean, v, axes: [3]) : nil
                if let mean {
                    v = f.sub(v, mean)
                    k = f.sub(k, f.reduce(.mean, k, axes: [3]))
                }
                let kt = f.transpose(k, [0, 3, 2, 1]), qs = f.mul(q, scale)             // k^T [1, S, 1, W]
                var ctx = f.concat((0..<H).map { h in
                    let r = (h * D)..<((h + 1) * D)
                    let scores = f.clip(f.einsum("bkhc,bchq->bkhq", f.slice(kt, axis: 3, r), f.slice(qs, axis: 1, r)), -65000, 65000)
                    return f.einsum("bchk,bkhq->bchq", f.slice(v, axis: 1, r), f.softmax(scores, axis: 1))
                }, axis: 1)
                if let mean { ctx = f.add(ctx, mean) }
                x = f.add(x, try conv(ctx, p + "o", rows: W, cols: W, precision: pr))
                let up = f.unary(.gelu, try conv(try norm(x, p + "norm2"), p + "up", rows: FF, cols: W, precision: pr))
                x = f.add(x, try conv(up, p + "down", rows: W, cols: FF, precision: pr))
            }
            return f.reshape(x, [1, W, S, 1])
        }

        /// The attention pool on tokens [1, W, S, 1], to [1, W, 1, 1].
        func attentionPool(_ f: Function, _ x: Value) throws -> Value {
            let D = W / PH
            func conv(_ x: Value, _ name: String, rows: Int, cols: Int) throws -> Value {
                let w = try constant(name + "#conv") { try trunkMatrix(name, rows: rows, cols: cols, precision: 0).reshaped([rows, cols, 1, 1]) }
                return f.conv(x, f.constant(w), bias: try floats(f, name + ".b", rows))
            }
            let tok = f.reshape(x, [1, W, 1, S])
            let kv = try conv(tok, "pool.kv", rows: 2 * W, cols: W)                                  // [1, 2W, 1, S]
            let q = try a.floats("pool.q", W)
            var qw = [Float](repeating: 0, count: PH * W)
            for h in 0..<PH { for d in 0..<D { qw[h * W + h * D + d] = q[h * D + d] } }
            let scores = f.conv(f.slice(kv, axis: 1, 0..<W), f.floats(qw, [PH, W, 1, 1]))
            let w = f.softmax(scores, axis: 3)
            let vals = f.reshape(f.slice(kv, axis: 1, W..<(2 * W)), [PH, D, S])
            let u = f.reshape(f.matmul(vals, f.reshape(w, [PH, S, 1])), [1, W])
            // On one vector, linears.
            let y = try trunkLinear(f, u, "pool.o", rows: W, cols: W, precision: 0)
            let h = f.layerNorm(y, axes: [1], gamma: try floats(f, "pool.norm.w", W), beta: try floats(f, "pool.norm.b", W), eps: eps)
            let up = f.unary(.gelu, try trunkLinear(f, h, "pool.up", rows: FF, cols: W, precision: 0))
            return f.reshape(f.add(y, try trunkLinear(f, up, "pool.down", rows: W, cols: FF, precision: 0)), [1, W, 1, 1])
        }

        /// Depth to space by 2: output pixel (2y + dy, 2x + dx) channel c is input (y, x) channel (2dy + dx) C + c.
        func shuffle(_ f: Function, _ x: Value, C: Int, H: Int, W: Int) -> Value {
            func group(_ g: Int) -> Value { f.reshape(f.slice(x, axis: 1, (g * C)..<((g + 1) * C)), [C, H, W, 1]) }
            func row(_ dy: Int) -> Value { f.reshape(f.concat([group(2 * dy), group(2 * dy + 1)], axis: 3), [C, H, 1, 2 * W]) }
            return f.reshape(f.concat([row(0), row(1)], axis: 2), [1, C, 2 * H, 2 * W])
        }

        /// Shapes' ink tokens, [1, W, S, 1].
        func ink(_ f: Function, _ x: Value, _ stroke: Value, _ i: Int, W: Int, K: Int, strokes: Int) throws -> Value {
            let w = f.floats(try a.floats("op\(i).w", W * K), [W, K])
            let pts = f.transpose(f.reshape(x, [1, K, S]), [0, 2, 1])                   // [1, S, K]
            var y = f.linear(pts, w, bias: try floats(f, "op\(i).b", W))
            let st = f.constant(try constant("op\(i).strokes") { try a.palette4("op\(i).strokes", rows: strokes, cols: W) })
            y = f.add(y, f.gather(st, stroke, axis: 0))
            let pos = f.constant(try constant("op\(i).positions") { try a.palette4("op\(i).positions", rows: S, cols: W).reshaped([S, W]) })
            y = f.add(y, f.reshape(pos, [1, S, W]))
            return f.reshape(f.transpose(y, [0, 2, 1]), [1, W, S, 1])
        }
    }
}
#endif
