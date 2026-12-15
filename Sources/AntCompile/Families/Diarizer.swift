// Who's two window lengths share the same encoder and speaker queries.
#if canImport(Darwin)
import Foundation

final class DiarizerFamily {
    let a: Antk
    let f = Function("main")
    let frames: Int, steps: Int
    let mels = 23, width = 256, heads = 4, hidden = 1024, kernel = 49, layers = 6
    let taps = 15, down = 10, speakers = 50
    let eps: Float, scale: Float, suppressed: Float
    var matrices: [String: Value] = [:]

    init(_ a: Antk, frames: Int) throws {
        self.a = a
        self.frames = frames
        steps = frames / down
        let params = try a.floats("params", 3)
        eps = params[0]; scale = params[1]; suppressed = params[2]
        guard a.family == 7, [6000, 30000].contains(frames),
              try a.shape() == [1, mels, width, heads, hidden, kernel, layers, taps, down, 3, 2, 5, 5, layers, speakers, hidden, 30000]
        else { throw AntkError("unexpected diarizer network") }
    }

    private func floats(_ key: String, _ shape: [Int]) throws -> Value {
        f.floats(try a.floats(key, shape.reduce(1, *)), shape)
    }

    private func norm(_ x: Value, _ key: String) throws -> Value {
        try f.layerNorm(x, axes: [2], gamma: floats(key + ".w", [width]), beta: floats(key + ".b", [width]), eps: eps)
    }

    private func linear(_ x: Value, _ key: String, _ rows: Int = 256) throws -> Value {
        let w: Value
        if let m = matrices[key] {
            w = m
        } else {
            w = f.constant(try a.blockMatrix(key, rows: rows, cols: f.shape(x)[2]))
            matrices[key] = w
        }
        return f.linear(x, w, bias: try floats(key + ".b", [rows]))
    }

    private func split(_ x: Value, _ i: Int = 0) -> Value {
        let n = f.shape(x)[1]
        let part = f.shape(x)[2] == width ? x : f.slice(x, axis: 2, (i * width)..<((i + 1) * width))
        return f.transpose(f.reshape(part, [1, n, heads, width / heads]), [0, 2, 1, 3])
    }

    private func join(_ x: Value) -> Value {
        f.reshape(f.transpose(x, [0, 2, 1, 3]), [1, f.shape(x)[2], width])
    }

    private func downsample(_ mel: Value) throws -> Value {
        let x = f.pad(f.transpose(mel, [0, 2, 1]), [(0, 0), (0, 0), (taps / 2, down - taps / 2)])
        let grid = f.transpose(f.reshape(x, [1, mels, steps + 1, down]), [0, 1, 3, 2])
        let dw = try a.floats("down.dw.w", mels * taps)
        var w = [Float](repeating: 0, count: mels * down * 2)
        for ch in 0..<mels {
            for i in 0..<taps { w[(ch * down + i % down) * 2 + i / down] = dw[ch * taps + i] }
        }
        let h = f.conv(f.reshape(grid, [1, mels * down, 1, steps + 1]), f.floats(w, [mels, down, 1, 2]),
                       bias: try floats("down.dw.b", [mels]), groups: mels)
        let y = try f.conv(h, floats("down.pw", [width, mels, 1, 1]), bias: floats("down.pw.b", [width]))
        let rows = f.transpose(f.reshape(y, [1, width, steps]), [0, 2, 1])
        return f.mul(try norm(rows, "down.norm"), scale)
    }

    /// Factor sin(i-j) and cos(i-j) into products at i and j. This avoids moving a full attention matrix
    /// through a relative shift at every layer.
    private func positions() -> (sin: Value, cos: Value, keys: Value) {
        let half = width / 2, c = Float(-log(10000.0) / Double(width))
        var s = [Float](repeating: 0, count: steps * half), co = s
        var keys = [Float](repeating: 0, count: width * steps)
        for j in 0..<half {
            let frequency = expf(Float(2 * j) * c)
            for t in 0..<steps {
                let angle = Float(t) * frequency
                s[t * half + j] = sinf(angle)
                co[t * half + j] = cosf(angle)
                keys[j * steps + t] = co[t * half + j]
                keys[(j + half) * steps + t] = s[t * half + j]
            }
        }
        let sin = f.floats(s, [steps, half]), cos = f.floats(co, [steps, half])
        return (sin, cos, f.floats(keys, [width, steps]))
    }

    private func relative(_ x: Value, _ key: String, _ pos: (sin: Value, cos: Value, keys: Value)) throws -> Value {
        let d = width / heads, half = width / 2
        let qkv = try linear(x, key + "qkv", 3 * width)
        let q = split(qkv), k = split(qkv, 1), v = split(qkv, 2)
        let qu = f.add(q, try floats(key + "bias_u", [heads, 1, d]))
        let qv = f.add(q, try floats(key + "bias_v", [heads, 1, d]))
        let table = try a.floats(key + "pos", width * width)
        var packed = table
        for i in 0..<width {
            for j in 0..<half {
                packed[i * width + j] = table[i * width + j * 2]
                packed[i * width + j + half] = table[i * width + j * 2 + 1]
            }
        }
        let projected = f.matmul(qv, f.floats(packed, [heads, d, width]))
        let a = f.slice(projected, axis: 3, 0..<half), b = f.slice(projected, axis: 3, half..<width)
        let cosine = f.add(f.mul(a, pos.sin), f.mul(b, pos.cos))
        let sine = f.sub(f.mul(b, pos.sin), f.mul(a, pos.cos))
        let offset = f.matmul(f.concat([cosine, sine], axis: 3), pos.keys)
        let logits = f.add(f.matmul(qu, k, transposeY: true), offset)
        let attention = f.softmax(f.mul(logits, 1 / Float(d).squareRoot()), axis: 3)
        return try linear(join(f.matmul(attention, v)), key + "o")
    }

    private func convolution(_ x: Value, _ key: String) throws -> Value {
        let both = try linear(x, key + "in", 2 * width)
        let gated = f.mul(f.slice(both, axis: 2, 0..<width), f.sigmoid(f.slice(both, axis: 2, width..<(2 * width))))
        let rows = f.reshape(f.transpose(gated, [0, 2, 1]), [1, width, 1, steps])
        let input = f.pad(rows, [(0, 0), (0, 0), (0, 0), (kernel / 2, kernel / 2)])
        let dw = try a.floats(key + "dw.w", width * kernel)
        var total = try floats(key + "dw.b", [1, width, 1, 1])
        for start in stride(from: 0, to: kernel, by: 13) {
            let n = min(13, kernel - start)
            let w = (0..<(width * n)).map { dw[$0 / n * kernel + start + $0 % n] }
            let chunk = f.slice(input, axis: 3, start..<(start + steps + n - 1))
            total = f.add(total, f.conv(chunk, f.floats(w, [width, 1, 1, n]), groups: width))
        }
        let out = f.transpose(f.reshape(total, [1, width, steps]), [0, 2, 1])
        return try linear(f.unary(.silu, norm(out, key + "norm")), key + "out")
    }

    /// Insert zeros between steps and convolve with the taps in reverse order. A strided transposed
    /// convolution sends this stage to the CPU on some Apple chips.
    private func upsample(_ x: Value, stage: Int, kernel: Int, stride: Int) throws -> Value {
        let key = "up.t\(stage)", n = f.shape(x)[1]
        let matrix = try a.blockMatrix(key, rows: width * kernel, cols: width).as(.fp16)
        let weights = matrix.reordered([width, width, 1, kernel]) { i in
            let tap = kernel - 1 - i % kernel
            return (tap * width + i / (width * kernel)) * width + (i / kernel) % width
        }
        let rows = f.reshape(f.transpose(x, [0, 2, 1]), [1, width, 1, n])
        let mask = f.floats((0..<(n * stride)).map { $0 % stride == 0 ? 1 : 0 }, [1, 1, 1, n * stride])
        let spaced = f.mul(f.upsample(rows, 1, stride), mask)
        let y = f.conv(spaced, f.constant(weights), pads: [0, 0, kernel - 1, kernel - stride])
        let out = f.transpose(f.reshape(y, [1, width, f.shape(y)[3]]), [0, 2, 1])
        return try f.unary(.gelu, norm(f.add(out, floats(key + ".b", [width])), "up.norm\(stage)"))
    }

    private func expand(_ x: Value) throws -> Value {
        let middle = try upsample(x, stage: 1, kernel: 3, stride: 2)
        // Keep the five-minute window below the Neural Engine's per-axis limit until the final concat.
        let split = frames == 30000
        let first = try upsample(split ? f.slice(middle, axis: 1, 0..<steps) : middle, stage: 2, kernel: 5, stride: 5)
        var parts = [f.slice(first, axis: 1, 7..<f.shape(first)[1])]
        let tail: Value
        if split {
            tail = try upsample(f.slice(middle, axis: 1, steps..<f.shape(middle)[1]), stage: 2, kernel: 5, stride: 5)
            parts.append(tail)
        } else {
            tail = first
        }
        let end = f.shape(tail)[1], last = f.slice(tail, axis: 1, (end - 1)..<end)
        return f.concat(parts + [last, last], axis: 1)
    }

    func encoder() throws -> Program {
        var x = try downsample(f.input("mel", [1, frames, mels], .fp16))
        let pos = positions()
        for i in 0..<layers {
            let p = "l\(i)."
            func feedForward(_ x: Value, _ name: String) throws -> Value {
                let h = try linear(norm(x, p + "norm_" + name), p + name + ".up", hidden)
                return try f.add(x, f.mul(linear(f.unary(.silu, h), p + name + ".down"), 0.5))
            }
            x = try feedForward(x, "ff1")
            x = try f.add(x, relative(norm(x, p + "norm_attn"), p, pos))
            x = try f.add(x, convolution(norm(x, p + "norm_conv"), p + "conv."))
            x = try norm(feedForward(x, "ff2"), p + "norm_out")
        }
        f.output(x, "memory")
        f.output(try expand(x), "frames")
        return Program(f)
    }

    private func projections(_ x: Value, _ key: String) throws -> (Value, Value) {
        let w = try a.blockMatrix(key, rows: 2 * width, cols: width), b = try a.floats(key + ".b", 2 * width)
        func part(_ r: Range<Int>) -> Value {
            split(f.linear(x, f.constant(w.rows(r)), bias: f.floats(Array(b[r]), [width])))
        }
        return (part(0..<width), part(width..<(2 * width)))
    }

    private func embedding(_ q: Value) throws -> Value {
        let x = try f.relu(linear(q, "head.mask1"))
        return try linear(f.relu(linear(x, "head.mask2")), "head.mask3")
    }

    func queries() throws -> Program {
        let memory = f.input("memory", [1, steps, width], .fp16)
        // The long window splits on a ten-frame boundary below the Neural Engine's axis limit.
        let sizes = frames > 16380 ? [16380, frames - 16380] : [frames]
        let inputs = sizes.enumerated().map { f.input("frames_\($0.offset)", [1, $0.element, width], .fp16) }
        let pairs = zip(inputs, sizes).map { x, n in
            let rows = f.reshape(x, [1, n / down, down, width])
            let middle = f.slice(rows, axis: 2, 4..<6)
            return f.reshape(f.avgPool(middle, kernel: [2, 1], strides: [1, 1]), [1, n / down, width])
        }
        let context = pairs.count == 1 ? pairs[0] : f.concat(pairs, axis: 1)
        var q = try floats("q.feat", [1, speakers, width])
        let pos = try floats("q.pos", [1, speakers, width])
        for i in 0..<layers {
            let p = "d\(i)."
            let coarse = try f.matmul(embedding(norm(q, "head.norm")), context, transposeY: true)
            // A query with no matching frames can attend to the whole window.
            let zero = f.scalar(0)
            let hiddenFrames = f.cast(f.binary(.less, coarse, zero), f.compute)
            let empty = f.cast(f.binary(.less, f.reduce(.max, coarse, axes: [2]), zero), f.compute)
            let masked = f.sub(hiddenFrames, empty)
            let bias = f.reshape(f.mul(masked, suppressed), [1, 1, speakers, steps])
            let query = try split(linear(f.add(q, pos), p + "cross.q"))
            let (key, value) = try projections(memory, p + "cross.kv")
            let scaled = f.mul(query, 1 / Float(width / heads).squareRoot())
            let scores = f.matmul(scaled, key, transposeY: true)
            let cross = f.matmul(f.softmax(f.add(scores, bias), axis: 3), value)
            q = try norm(f.add(q, linear(join(cross), p + "cross.o")), p + "norm1")
            let (sq, sk) = try projections(f.add(q, pos), p + "self.qk")
            let att = try f.attention(sq, sk, split(linear(q, p + "self.v")))
            q = try norm(f.add(q, linear(join(att), p + "self.o")), p + "norm2")
            let ff = try linear(f.relu(linear(q, p + "ff.up", hidden)), p + "ff.down")
            q = try norm(f.add(q, ff), p + "norm3")
        }
        q = try norm(q, "head.norm")
        let presence = try f.linear(q, floats("head.presence", [1, width]), bias: floats("head.presence.b", [1]))
        f.output(f.reshape(presence, [1, speakers]), "presence")
        f.output(q, "queries")
        let masks = try embedding(q)
        for (i, x) in inputs.enumerated() { f.output(f.matmul(masks, x, transposeY: true), "masks_\(i)") }
        return Program(f)
    }
}
#endif
