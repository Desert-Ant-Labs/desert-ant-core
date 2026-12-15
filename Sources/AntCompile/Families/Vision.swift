// Image networks (Face, Moderator), lowered to NCHW convolutions.
#if canImport(Darwin)

/// How a model's input and outputs are presented: the Ant file takes `[1, H, W, C]` pixels in 0-255 and gives its
/// heads by name (or `scores`); a published model may take `[1, C, H, W]` in 0-1 and name its outputs otherwise.
public struct ImageInterface: Sendable {
    public enum Layout: Sendable { case nhwc255, nchw01, mel }
    public var input: String
    public var layout: Layout
    /// The file's output names to the model's.
    public var outputs: [String: String]
    public var dtype: DType
    public init(input: String = "image", layout: Layout = .nhwc255, outputs: [String: String] = [:], dtype: DType = .fp16) {
        self.input = input; self.layout = layout; self.outputs = outputs; self.dtype = dtype
    }
}

public enum VisionFamily {
    enum Kind: Int { case conv = 1, depthwise, pool, l2, gate, upsample }

    public static func lower(_ a: Antk, interface io: ImageInterface = ImageInterface()) throws -> Program {
        guard a.family == 2 else { throw AntkError("not a vision file (family \(a.family))") }
        let s = try a.shape()
        guard s.count == 5, s.allSatisfy({ $0 > 0 }), s[2] <= 4 else { throw AntkError("invalid vision shape") }
        let (H, W, C, outputs, tensors) = (s[0], s[1], s[2], s[3], s[4])
        let mul = try a.floats("input.mul", 4), add = try a.floats("input.add", 4)
        let records = try a.records("ops", fields: 24)
        guard let outTensor = records.last?[2], tensors <= records.count + 1 else { throw AntkError("invalid vision graph") }
        let f = Function("main")

        // The input, normalized as the file says: NCHW from here on.
        var x: Value
        switch io.layout {
        case .nhwc255:
            x = f.transpose(f.cast(f.input(io.input, [1, H, W, C], io.dtype), f.compute), [0, 3, 1, 2])
            x = f.add(f.mul(x, f.floats(Array(mul[..<C]), [1, C, 1, 1])), f.floats(Array(add[..<C]), [1, C, 1, 1]))
        case .nchw01:
            x = f.cast(f.input(io.input, [1, C, H, W], io.dtype), f.compute)
            x = f.add(f.mul(x, f.floats(mul[..<C].map { $0 * 255 }, [1, C, 1, 1])), f.floats(Array(add[..<C]), [1, C, 1, 1]))
        case .mel:
            // Apple passes mel values directly. The Ant runner's mapping to pixels cancels the file's scale and bias.
            guard C == 1, mul[0] == 0.125, add[0] == -16 else { throw AntkError("unexpected voice input") }
            x = f.reshape(f.transpose(f.input(io.input, [1, W, H], io.dtype), [0, 2, 1]), [1, 1, H, W])
        }
        var t = [Value?](repeating: nil, count: tensors)
        t[0] = x

        for (i, r) in records.enumerated() {
            guard let kind = Kind(rawValue: r[0]) else { throw AntkError("op \(i): type \(r[0])") }
            let (src, out, res, act, k, stride, pad, cin, cout) = (r[1], r[2], r[3], r[4], r[5], r[7], r[8], r[9], r[10])
            let K = r[15], gate = r[16], f16 = r[17] == 1, pre = r[20] == 1
            guard t.indices.contains(src), t.indices.contains(out), let input = t[src] else { throw AntkError("invalid tensors at op \(i)") }
            var y: Value
            switch kind {
            case .conv:
                // [cout][K]: K = (ky * k + kx) * cin + c, padded to a multiple of 8; to [cout, cin, k, k].
                guard k > 0, stride > 0, cin > 0, cout > 0, K / cin / k >= k else { throw AntkError("invalid convolution at op \(i)") }
                let n = k * k * cin
                let wc: Constant
                if f16 {
                    wc = try a.half("op\(i).w", rows: cout, cols: K)
                } else {
                    wc = try a.rowScaled("op\(i).w", scales: "op\(i).scales", rows: cout, cols: K)
                }
                let weight = f.constant(Self.convWeight(wc, cout: cout, cin: cin, k: k, K: K, n: n))
                y = f.conv(input, weight, bias: f.floats(try a.floats("op\(i).b", cout), [cout]), strides: [stride, stride],
                           pads: Self.pads(pad, k: k, stride: stride, size: f.shape(input)), groups: 1)
            case .depthwise:
                // [taps][cout] with a scale per channel; to [cout, 1, k, k].
                guard k > 0, stride > 0, cout > 0 else { throw AntkError("invalid depthwise kernel at op \(i)") }
                let taps = k * k
                let bytesPerTap = cout * (f16 ? 2 : 1)
                guard let size = a.size("op\(i).w"), size.isMultiple(of: bytesPerTap), size / bytesPerTap == taps else {
                    throw AntkError("wrong depthwise weight count")
                }
                let c: Constant
                if f16 {
                    let h = try a.halves("op\(i).w")
                    c = Constant(.floats((0..<(cout * taps)).map { h[($0 % taps) * cout + $0 / taps] }), TensorType([cout, 1, k, k], .fp16))
                } else {
                    let codes = try a.values("op\(i).w", Int8.self), sc = try a.floats("op\(i).scales", cout)
                    c = Constant(.quantized(codes: (0..<(cout * taps)).map { codes[($0 % taps) * cout + $0 / taps] }, bits: 8, scales: sc,
                                            scaleShape: [cout, 1, 1, 1]), TensorType([cout, 1, k, k], .fp16))
                }
                y = f.conv(input, f.constant(c), bias: f.floats(try a.floats("op\(i).b", cout), [cout]), strides: [stride, stride],
                           pads: Self.pads(pad, k: k, stride: stride, size: f.shape(input)), groups: cout)
            case .pool:
                y = f.reduce(.mean, input, axes: [2, 3])
            case .l2:
                let n = f.reduce(.sum, f.unary(.square, input), axes: [1])
                y = f.mul(input, f.unary(.rsqrt, f.binary(.maximum, n, f.scalar(1e-6))))
            case .gate:
                guard t.indices.contains(gate), let g = t[gate] else { throw AntkError("op \(i): gate \(gate) unwritten") }
                y = f.mul(input, g)
            case .upsample:
                y = f.upsample(input, stride, stride)
            }
            // Word 20 moves ReLU after the residual addition in Who's voice trunk.
            switch pre ? 0 : act {
            case 1: y = f.relu(y)
            case 2: y = f.unary(.gelu, y)
            case 3: y = f.sigmoid(y)
            case 4: y = f.unary(.relu6, y)
            default: break
            }
            if res >= 0 {
                guard t.indices.contains(res), let r = t[res] else { throw AntkError("op \(i): residual \(res) unwritten") }
                y = f.add(y, r)
            }
            if pre { y = f.relu(y) }
            t[out] = y
        }

        if a.has("heads") {
            let h = try a.i32("heads"), names = try a.names("head.names")
            guard h.count == 2 * outputs, names.count >= outputs else { throw AntkError("invalid vision heads") }
            for j in 0..<outputs {
                guard t.indices.contains(h[2 * j]), let v = t[h[2 * j]], (1...f.shape(v)[1]).contains(h[2 * j + 1]) else {
                    throw AntkError("invalid vision head \(names[j])")
                }
                var y = f.slice(v, axis: 1, 0..<h[2 * j + 1])
                if io.layout == .mel {
                    let s = f.shape(y)
                    y = f.transpose(f.reshape(y, [1, s[1] * s[2], s[3]]), [0, 2, 1])
                }
                f.output(f.cast(y, io.dtype), io.outputs[names[j]] ?? names[j])
            }
        } else {
            // The first `outputs` values of the last tensor, in NHWC order.
            guard var v = t[outTensor] else { throw AntkError("the last tensor is unwritten") }
            let sh = f.shape(v)
            if sh[2] * sh[3] > 1 { v = f.transpose(v, [0, 2, 3, 1]) }
            v = f.reshape(v, [1, sh[1] * sh[2] * sh[3]])
            if f.shape(v)[1] > outputs { v = f.slice(v, axis: 1, 0..<outputs) }
            f.output(f.cast(v, io.dtype), io.outputs["scores"] ?? "scores")
        }
        return Program(f)
    }

    /// A convolution's weights [cout][K] (K the taps times cin, padded) as [cout, cin, k, k].
    static func convWeight(_ c: Constant, cout: Int, cin: Int, k: Int, K: Int, n: Int) -> Constant {
        func reorder<T>(_ v: [T]) -> [T] {
            (0..<(cout * n)).map { e in
                let o = e / n, rem = e % n, ci = rem / (k * k), tap = rem % (k * k)
                return v[o * K + tap * cin + ci]
            }
        }
        let type = TensorType([cout, cin, k, k], .fp16)
        switch c.payload {
        case .quantized(let codes, let bits, let scales, _):
            return Constant(.quantized(codes: reorder(codes), bits: bits, scales: scales, scaleShape: [cout, 1, 1, 1]), type)
        default:
            return Constant(.floats(reorder(c.dense)), type)
        }
    }

    /// The kernels' padding: `pad` before, and after only as much as the last window reaches.
    static func pads(_ pad: Int, k: Int, stride: Int, size: [Int]) -> [Int] {
        func after(_ n: Int) -> Int {
            let o = (n + 2 * pad - k) / stride + 1
            return max(0, (o - 1) * stride + k - n - pad)
        }
        return [pad, after(size[2]), pad, after(size[3])]
    }
}
#endif
