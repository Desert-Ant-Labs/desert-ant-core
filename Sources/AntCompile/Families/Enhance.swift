// Clear's speech enhancement network. Both variants use the same graph.
#if canImport(Darwin)

struct EnhanceFamily {
    let a: Antk
    let f = Function("main")
    let batch = 4, frames = 200, bins = 481, bands = 32, low = 96, order = 5, lookahead = 2
    let channels = 64, hidden = 256, width = 512, blocks = 8, groups = 16, embeddingGroups = 32, filterGroups = 8

    static func lower(_ a: Antk) throws -> Program {
        try EnhanceFamily(a: a).program()
    }

    private func weight(_ key: String, _ shape: [Int]) throws -> Value {
        let w = try a.halves(key)
        guard w.count == shape.reduce(1, *) else { throw AntkError("unexpected shape for \(key)") }
        return f.floats(w, shape)
    }

    private func grouped(_ key: String, _ x: Value, _ count: Int, _ outputs: Int) throws -> Value {
        let w = try weight(key, [outputs, f.shape(x)[1] / count, 1, 1])
        return f.conv(x, w, groups: count)
    }

    private func pointwise(_ key: String, _ x: Value) throws -> Value {
        let bias = try a.halves(key + ".b")
        let w = try weight(key + ".pw", [bias.count, f.shape(x)[1], 1, 1])
        return f.relu(f.conv(x, w, bias: f.floats(bias, [bias.count])))
    }

    private func frequency(_ key: String, _ x: Value, stride: Int = 1, up: Bool = false) throws -> Value {
        let w = try weight(key + ".dw", [channels, 1, 3, 1])
        let y = up
            ? f.convTranspose(x, w, strides: [2, 1], pads: [1, 0, 0, 0], groups: channels)
            : f.conv(x, w, strides: [stride, 1], pads: [1, 1, 0, 0], groups: channels)
        return try pointwise(key, y)
    }

    /// Run the two decoder paths in the same convolutions. Each path normalizes its own chunk.
    private func temporal(_ paths: [String], _ input: Value) throws -> Value {
        let count = paths.count, total = count * width
        func joined(_ suffix: String, _ n: Int) throws -> [Float] {
            try paths.flatMap { prefix -> [Float] in
                let values = try a.halves(prefix + suffix)
                guard values.count == n else { throw AntkError("unexpected shape for \(prefix + suffix)") }
                return values
            }
        }
        func projection(_ suffix: String, _ x: Value, _ rows: Int, _ cols: Int) throws -> Value {
            let w = f.floats(try joined(suffix + ".w", rows * cols), [count * rows, cols, 1, 1])
            return f.conv(x, w, bias: f.floats(try joined(suffix + ".b", rows), [count * rows]), groups: count)
        }
        var x = try projection(".in", input, width, hidden)
        for i in 0..<blocks {
            let block = ".b\(i)", dilation = 1 << i
            let dw = f.floats(try joined(block + ".dw", width * 3), [total, 1, 1, 3])
            let h = f.conv(x, dw, pads: [0, 0, 2 * dilation, 0], dilations: [1, dilation], groups: total)
            let v = f.reshape(h, [batch * count, 1, width, frames])
            let norm = f.layerNorm(v, axes: [2, 3], eps: 1e-5)

            let scale = try joined(block + ".norm.w", width), offset = try joined(block + ".norm.b", width)
            var pw = try joined(block + ".pw.w", width * width), b = try joined(block + ".pw.b", width)
            foldAffine(scale: scale, offset: offset, into: &pw, bias: &b, groups: count)
            let y = f.conv(f.reshape(norm, [batch, total, 1, frames]), f.floats(pw, [total, width, 1, 1]),
                           bias: f.floats(b, [total]), groups: count)
            x = f.add(x, f.unary(.gelu, y))
        }
        return try projection(".out", x, hidden, width)
    }

    private func program() throws -> Program {
        guard a.family == 8,
              try a.shape() == [frames, bins, bands, low, order, lookahead, channels, hidden, width, blocks,
                                groups, embeddingGroups, filterGroups] else { throw AntkError("unexpected enhancement network") }
        let spec = f.input("spec", [batch, 2, bins, frames], .fp16)
        func features(_ name: String, _ c: Int, _ n: Int) -> Value {
            let x = f.input(name, [batch, c, n, frames], .fp16)
            return f.slice(x, axis: 3, lookahead..<frames)
        }
        let pads = [1, 1, 2, lookahead]
        let e0 = try f.relu(f.conv(features("feat_erb", 1, bands), weight("enc.erb0.w", [channels, 1, 3, 3]),
                                     bias: weight("enc.erb0.b", [channels]), pads: pads))
        let e1 = try frequency("enc.erb1", e0, stride: 2)
        let e2 = try frequency("enc.erb2", e1, stride: 2)
        let e3 = try frequency("enc.erb3", e2)
        let stem = try f.conv(features("feat_spec", 2, low), weight("enc.df0.dw", [channels, 1, 3, 3]), pads: pads, groups: 2)
        let c0 = try pointwise("enc.df0", stem)
        let c1 = try frequency("enc.df1", c0, stride: 2)
        func flatten(_ x: Value) -> Value {
            f.reshape(f.transpose(x, [0, 2, 1, 3]), [batch, channels * f.shape(x)[2], 1, frames])
        }
        let combined = try f.add(flatten(e3), f.relu(grouped("enc.df_emb", flatten(c1), embeddingGroups, 2 * hidden)))
        let hx = try f.relu(grouped("enc.in", combined, groups, hidden))
        let enc = try temporal(["enc.tcn"], hx)
        let emb = try f.relu(grouped("enc.out", enc, groups, 2 * hidden))
        let dec = try grouped("dec.in", emb, groups, hidden)
        let df = try grouped("df.in", emb, filterGroups, hidden)
        let first = try temporal(["dec.tcn0", "df.tcn0"], f.relu(f.concat([dec, df], axis: 1)))
        let both = try temporal(["dec.tcn1", "df.tcn1"], first)

        func skip(_ i: Int, _ e: Value, _ d: Value) throws -> Value {
            let w = try weight("dec.p\(i).w", [channels, 1, 1, 1])
            let y = f.conv(e, w, bias: try weight("dec.p\(i).b", [channels]), groups: channels)
            return f.add(f.relu(y), d)
        }
        let wide = try f.relu(grouped("dec.out", f.slice(both, axis: 1, 0..<hidden), groups, 2 * hidden))
        let d3 = f.transpose(f.reshape(wide, [batch, bands / 4, channels, frames]), [0, 2, 1, 3])
        let d2 = try frequency("dec.t3", skip(3, e3, d3))
        let d1 = try frequency("dec.t2", skip(2, e2, d2), up: true)
        let d0 = try frequency("dec.t1", skip(1, e1, d1), up: true)
        let z = try skip(0, e0, d0)
        let mask = try f.sigmoid(f.conv(z, weight("dec.mask.w", [1, channels, 3, 1]),
                                         bias: weight("dec.mask.b", [1]), pads: [1, 1, 0, 0]))
        let gain = try f.conv(f.transpose(mask, [0, 2, 1, 3]), weight("dec.erb_inv", [bins - low, bands, 1, 1]))
        let high = f.mul(f.slice(spec, axis: 2, low..<bins), f.transpose(gain, [0, 2, 1, 3]))
        let h = try f.add(f.slice(both, axis: 1, hidden..<(2 * hidden)), grouped("df.skip", emb, groups, hidden))
        let coefficients = try f.unary(.tanh, grouped("df.out", h, groups, 2 * order * low))
        let filters = f.transpose(f.reshape(coefficients, [batch, low, 2 * order, frames]), [0, 2, 1, 3])
        let dw = try weight("df.convp.dw", [2 * order, channels / 2, 1, order])
        let local = try pointwise("df.convp", f.conv(c0, dw, pads: [0, 0, order - 1, 0], groups: 2))
        let enhanced = filter(f.slice(spec, axis: 2, 0..<low), f.add(filters, local))
        f.output(f.concat([enhanced, high], axis: 2), "spec_enhanced")
        return Program(f)
    }

    private func filter(_ spec: Value, _ coefficients: Value) -> Value {
        let taps = f.pad(spec, [(0, 0), (0, 0), (0, 0), (order - 1 - lookahead, lookahead)])
        func channel(_ x: Value, _ i: Int) -> Value { f.slice(x, axis: 1, i..<(i + 1)) }
        func product(_ i: Int) -> (Value, Value) {
            let tap = f.slice(taps, axis: 3, i..<(i + frames))
            let re = channel(tap, 0), im = channel(tap, 1)
            let cr = channel(coefficients, 2 * i), ci = channel(coefficients, 2 * i + 1)
            return (f.sub(f.mul(re, cr), f.mul(im, ci)), f.add(f.mul(re, ci), f.mul(im, cr)))
        }
        var (real, imag) = product(0)
        for i in 1..<order {
            let (re, im) = product(i)
            real = f.add(real, re)
            imag = f.add(imag, im)
        }
        return f.concat([real, imag], axis: 1)
    }
}
#endif
