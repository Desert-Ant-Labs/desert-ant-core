// Voz's speech encoder and decode step.
#if canImport(Darwin)
import Foundation

public enum ConformerFamily {
    /// The encoder over `frames` log-mel frames: `mel` [1, mels, 1, frames], `key_bias` [1, T, 1, 1] (0 for a frame
    /// attended to, a large negative for one past the audio) and `pad_mask` [1, 1, 1, T] in, `enc_proj` [1, out, 1, T]
    /// out, T the frames after subsampling. `batch` windows per call.
    public static func encoder(_ a: Antk, frames N: Int, batch B: Int = 1) throws -> Program {
        guard a.family == 1 else { throw AntkError("not a conformer file (family \(a.family))") }
        let s = try a.shape()
        guard s.count >= 9, s[1...8].allSatisfy({ $0 > 0 }), s[2].isMultiple(of: s[3]), N > 0, B > 0 else {
            throw AntkError("invalid encoder dimensions")
        }
        let (L, W, H, FF, K, C, M, F) = (s[1], s[2], s[3], s[4], s[5], s[6], s[7], s[8])
        let D = W / H
        func half(_ n: Int) -> Int { (n - 1) / 2 + 1 }
        let (m3, T) = (half(half(half(M))), half(half(half(N))))
        guard T <= F else { throw AntkError("\(T) frames, the file's position tables hold \(F)") }
        guard let outBytes = a.size("out.b") else { throw AntkError("no projection of the frames") }
        let O = outBytes / 4, R = 2 * T - 1, HB = B * H
        let f = Function("main")
        func vector(_ name: String, _ n: Int, shape: [Int]? = nil) throws -> Value { f.floats(try a.floats(name, n), shape ?? [n]) }
        func matrix(_ name: String, rows: Int, cols: Int, scale: Float = 1) throws -> Value {
            let m = try a.blockMatrix(name, rows: rows, cols: cols)
            let shape = [rows, cols, 1, 1]
            if scale == 1 { return f.constant(m.reshaped(shape)) }
            guard case .quantized(let codes, let bits, let scales, let ss) = m.payload, ss[1] == 1 else {
                return f.floats(m.dense.map { $0 * scale }, shape)
            }
            return f.constant(Constant(.quantized(codes: codes, bits: bits, scales: scales.map { $0 * scale },
                                                  scaleShape: [rows, 1, 1, 1]), TensorType(shape, .fp16)))
        }
        func conv(_ x: Value, _ w: Value, bias: Value? = nil) -> Value { f.conv(x, w, bias: bias) }
        func layerNorm(_ x: Value, _ name: String) throws -> Value {
            f.layerNorm(x, axes: [1], gamma: try vector(name + ".w", W), beta: try vector(name + ".b", W), eps: 1e-5)
        }
        /// A 3x3 depthwise kernel as [C, 1, 3, 3].
        func kernel3(_ name: String) throws -> Value {
            let w = try a.floats(name, C * 9)
            var out = [Float](repeating: 0, count: C * 9)
            for c in 0..<C { for kt in 0..<3 { for kf in 0..<3 { out[c * 9 + kf * 3 + kt] = w[c * 9 + kt * 3 + kf] } } }
            return f.floats(out, [C, 1, 3, 3])
        }

        let mel = f.input("mel", [B, M, 1, N], .fp16)
        let keyBias = f.input("key_bias", [B, T, 1, 1], .fp16)
        let padMask = f.input("pad_mask", [B, 1, 1, T], .fp16)

        var x = f.reshape(mel, [B, 1, M, N])
        x = f.relu(f.conv(x, try kernel3("sub.conv0.w"), bias: try vector("sub.conv0.b", C), strides: [2, 2], pads: [1, 1, 1, 1]))
        x = f.conv(x, try kernel3("sub.dw1.w"), bias: try vector("sub.dw1.b", C), strides: [2, 2], pads: [1, 1, 1, 1], groups: C)
        x = f.relu(conv(x, try matrix("sub.pw1", rows: C, cols: C), bias: try vector("sub.pw1.b", C)))
        x = f.conv(x, try kernel3("sub.dw2.w"), bias: try vector("sub.dw2.b", C), strides: [2, 2], pads: [1, 1, 1, 1], groups: C)
        x = f.relu(conv(x, try matrix("sub.pw2", rows: C, cols: C), bias: try vector("sub.pw2.b", C)))
        x = f.reshape(x, [B, C * m3, 1, T])
        x = conv(x, try matrix("sub.linear", rows: W, cols: C * m3), bias: try vector("sub.linear.b", W))

        let keys = f.reshape(keyBias, [B, 1, T, 1, 1])
        for l in 0..<L {
            let p = "l\(l)."
            let ln1 = try layerNorm(x, p + "norm_feed_forward1")
            let up1 = conv(ln1, try matrix(p + "ff1.up", rows: FF, cols: W))
            var y = f.unary(.silu, up1)
            x = f.add(x, conv(y, try matrix(p + "ff1.down", rows: W, cols: FF, scale: 0.5)))

            y = try layerNorm(x, p + "norm_self_att")
            let qkv = try a.blockMatrix(p + "qkv", rows: 3 * W, cols: W)
            func project(_ i: Int) -> Value {
                let part = qkv.rows((i * W)..<((i + 1) * W))
                return conv(y, f.constant(part.reshaped([W, W, 1, 1])))
            }
            let q = project(0), k = project(1), v = project(2)
            let table = try a.floats(p + "rel")
            guard table.count >= (F - T + R) * W else { throw AntkError("incomplete position table") }
            var pos = [Float](repeating: 0, count: H * R * D)
            for c in 0..<R { for hd in 0..<H { for d in 0..<D { pos[(hd * R + c) * D + d] = table[(F - T + c) * W + hd * D + d] } } }
            var posProj = f.floats(pos, [H, R, D])
            if B > 1 { posProj = f.reshape(f.mul(f.reshape(posProj, [1, H, R, D]), f.floats([Float](repeating: 1, count: B), [B, 1, 1, 1])), [HB, R, D]) }
            let scale = 1 / Float(D).squareRoot()
            let qb = f.reshape(f.mul(f.add(q, try vector(p + "bias_v", W, shape: [1, W, 1, 1])), scale), [HB, D, T])
            var bd = f.transpose(f.matmul(posProj, qb), [0, 2, 1])                                   // [HB, Tq, R]
            bd = f.pad(bd, [(0, 0), (0, 0), (1, 0)])
            bd = f.slice(f.reshape(bd, [HB, R + 1, T]), axis: 1, 1..<(R + 1))
            bd = f.slice(f.reshape(bd, [HB, T, R]), axis: 2, 0..<T)                                  // [HB, Tq, Tk]
            let qu = f.reshape(f.mul(f.add(q, try vector(p + "bias_u", W, shape: [1, W, 1, 1])), scale), [HB, D, T])
            let ac = f.matmul(f.reshape(k, [HB, D, T]), qu, transposeX: true)                       // [HB, Tk, Tq]
            var scores = f.add(ac, f.transpose(bd, [0, 2, 1]))
            scores = B == 1 ? f.add(f.reshape(scores, [H, T, 1, T]), keyBias)
                            : f.reshape(f.add(f.reshape(scores, [B, H, T, 1, T]), keys), [HB, T, 1, T])
            let att = f.reshape(f.softmax(scores, axis: 1), [HB, T, T])
            let ctx = f.matmul(f.reshape(v, [HB, D, T]), att)                                       // [HB, D, Tq]
            x = f.add(x, conv(f.reshape(ctx, [B, W, 1, T]), try matrix(p + "o", rows: W, cols: W)))

            y = conv(try layerNorm(x, p + "norm_conv"), try matrix(p + "pw1", rows: 2 * W, cols: W))
            y = f.mul(f.mul(f.slice(y, axis: 1, 0..<W), f.sigmoid(f.slice(y, axis: 1, W..<(2 * W)))), padMask)
            y = f.unary(.silu, f.conv(y, f.floats(try a.floats(p + "dw.w", W * K), [W, 1, 1, K]), bias: try vector(p + "dw.b", W),
                                       pads: [0, 0, K / 2, K / 2], groups: W))
            x = f.add(x, conv(y, try matrix(p + "pw2", rows: W, cols: W)))

            y = f.unary(.silu, conv(try layerNorm(x, p + "norm_feed_forward2"), try matrix(p + "ff2.up", rows: FF, cols: W)))
            x = f.add(x, conv(y, try matrix(p + "ff2.down", rows: W, cols: FF, scale: 0.5)))
            x = try layerNorm(x, p + "norm_out")
        }
        f.output(conv(x, try matrix("out", rows: O, cols: W), bias: try vector("out.b", O)), "enc_proj")
        return Program(f)
    }

    /// The decode step at each lane count in `lanes` (one function each, the largest `main`, the rest
    /// `decoder_<n>`): `embed` [n, hidden, 1, 1], `h_in` and `c_in` [n, 2 hidden, 1, 1] (two layers, layer-major) and
    /// `enc_step` [n, hidden, 1, width] in; `logits` [n, logits, 1, width], `h_out` and `c_out` out.
    /// `logits`: the logits the model gives (the file may pad its head's rows); nil: all of them.
    public static func decoder(_ a: Antk, lanes: [Int] = [1, 2, 4, 8, 16], width: Int = 8, logits: Int? = nil) throws -> Program {
        guard a.family == 1 else { throw AntkError("not a conformer file (family \(a.family))") }
        guard let hb = a.size("dec.proj.b"), let lb = a.size("dec.head.b") else { throw AntkError("the file has no decode step") }
        let H = hb / 4, V = min(lb / 4, logits ?? lb / 4)
        func lstm(_ name: String) throws -> (Constant, Constant) {
            let m = try a.blockMatrix(name, rows: 4 * H, cols: 2 * H)
            return (m.columns(0..<H).perRow().reshaped([4 * H, H, 1, 1]), m.columns(H..<(2 * H)).perRow().reshaped([4 * H, H, 1, 1]))
        }
        let l0 = try lstm("dec.l0"), l1 = try lstm("dec.l1")
        let proj = try a.blockMatrix("dec.proj", rows: H, cols: H).perRow().reshaped([H, H, 1, 1])
        let head = try a.blockMatrix("dec.head", rows: V, cols: H).perRow().reshaped([V, H, 1, 1])
        func vec(_ name: String, _ n: Int) throws -> Constant { Constant(.floats(try a.floats(name, n)), TensorType([n], .fp16)) }
        let b0 = try vec("dec.l0.b", 4 * H), b1 = try vec("dec.l1.b", 4 * H), pb = try vec("dec.proj.b", H)
        let hbias = Constant(.floats(Array(try a.floats("dec.head.b", lb / 4)[..<V])), TensorType([V], .fp16))
        let program = Program()
        for n in lanes.sorted(by: >) {
            let f = Function(n == lanes.max()! ? "main" : "decoder_\(n)")
            let embed = f.input("embed", [n, H, 1, 1], .fp16), hIn = f.input("h_in", [n, 2 * H, 1, 1], .fp16)
            let cIn = f.input("c_in", [n, 2 * H, 1, 1], .fp16), enc = f.input("enc_step", [n, H, 1, width], .fp16)
            var hs: [Value] = [], cs: [Value] = []
            var input = embed
            for (l, (w, b)) in [(l0, b0), (l1, b1)].enumerated() {
                let hPrev = f.slice(hIn, axis: 1, (l * H)..<((l + 1) * H)), cPrev = f.slice(cIn, axis: 1, (l * H)..<((l + 1) * H))
                let g = f.add(f.conv(input, f.constant(w.0), bias: f.constant(b)), f.conv(hPrev, f.constant(w.1)))
                let i = f.sigmoid(f.slice(g, axis: 1, 0..<H)), fg = f.sigmoid(f.slice(g, axis: 1, H..<(2 * H)))
                let gg = f.unary(.tanh, f.slice(g, axis: 1, (2 * H)..<(3 * H))), o = f.sigmoid(f.slice(g, axis: 1, (3 * H)..<(4 * H)))
                let c = f.add(f.mul(fg, cPrev), f.mul(i, gg))
                let h = f.mul(o, f.unary(.tanh, c))
                hs.append(h); cs.append(c); input = h
            }
            let pred = f.conv(input, f.constant(proj), bias: f.constant(pb))
            let h = f.concat(hs, axis: 1), c = f.concat(cs, axis: 1)
            let z = f.relu(f.add(enc, pred))
            f.output(f.conv(z, f.constant(head), bias: f.constant(hbias)), "logits")
            f.output(h, "h_out")
            f.output(c, "c_out")
            program.add(f)
        }
        return program
    }
}
#endif
