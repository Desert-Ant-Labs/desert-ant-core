// Uhm's waveform network. The Apple session supplies 30 overlapping tiles instead of one long waveform.
#if canImport(Darwin)

enum AudioFamily {
    static func lower(_ a: Antk) throws -> Program {
        guard a.family == 6, try a.shape() == [480000, 29, 28, 1] else { throw AntkError("unexpected waveform network") }
        let f = Function("main")
        let ops = try a.records("ops", fields: 16)
        guard ops.count == 28, try a.i32("outputs") == [0, 28] else { throw AntkError("unexpected waveform outputs") }
        let tiles = 30, samples = 16080, frames = 1499
        let input = f.input("audio", [tiles, 1, 1, samples], .fp16)
        var t = [input]
        for (i, r) in ops.enumerated() {
            let name = "op\(i)", cin = r[5], cout = r[6]
            guard r[1] == i, r[2] == i + 1, r[3] < t.count, (0...1).contains(r[4]), cin > 0, cout > 0,
                  f.shape(t[i])[1] == cin || i == 0 else { throw AntkError("invalid waveform operation \(i)") }
            var x = t[r[1]]
            func vector(_ suffix: String, _ shape: [Int]? = nil) throws -> Value {
                f.floats(try a.floats(name + suffix, cout), shape ?? [cout])
            }
            func param() throws -> Float { try a.floats(name + ".p", 1)[0] }
            var y: Value
            switch r[0] {
            case 1:
                let k = r[7], stride = r[8], groups = r[11]
                guard k > 0, stride > 0, groups > 0, cin % groups == 0, cout % groups == 0 else {
                    throw AntkError("invalid convolution at \(name)")
                }
                let channels = cin / groups
                let b = try a.floats(name + ".b", cout)
                let bias = b.allSatisfy { $0 == 0 } ? nil : f.floats(b, [cout])
                if i == 0 {
                    guard cin == 1, k == 10, stride == 5 else { throw AntkError("unexpected waveform stride") }
                    // Fold the stride into the channels so the first convolution has a two-sample kernel.
                    let w = try a.floats(name + ".w", cout * k)
                    let kernel = k / stride
                    let packed = (0..<w.count).map { w[$0 / k * k + ($0 % kernel) * stride + ($0 % k) / kernel] }
                    let rows = f.transpose(f.reshape(x, [tiles, 1, samples / stride, stride]), [0, 3, 1, 2])
                    y = f.conv(rows, f.floats(packed, [cout, stride, 1, kernel]), bias: bias)
                } else {
                    let w = try a.blockMatrix(name, rows: cout, cols: k * channels).as(.fp16)
                    if groups == 1 {
                        let kernel = w.reordered([cout, channels, 1, k]) { $0 / (channels * k) * channels * k + $0 % k * channels + ($0 / k) % channels }
                        y = f.conv(x, f.constant(kernel), bias: bias, strides: [1, stride])
                    } else {
                        guard cin == cout, stride == 1, r[9] + r[10] == k - 1 else { throw AntkError("unexpected positional kernel") }
                        y = positional(f, x, w, bias: f.floats(b, [1, cout, 1, 1]), kernel: k, groups: groups, pads: (r[9], r[10]))
                    }
                }
            case 2:
                // Exclude the overlap from the statistics, then use the same scale on every tile, including its halo.
                guard i == 1, ops[0][8] == 5, cout == cin else { throw AntkError("unexpected waveform normalization") }
                let unique = f.slice(x, axis: 3, 0..<(16000 / ops[0][8]))
                let mean = f.reduce(.mean, unique, axes: [0, 3])
                let second = f.reduce(.mean, f.unary(.square, unique), axes: [0, 3])
                let variance = f.sub(second, f.mul(mean, mean))
                let scale = f.mul(f.unary(.rsqrt, f.add(variance, try param())), try vector(".w", [1, cout, 1, 1]))
                let bias = f.sub(try vector(".b", [1, cout, 1, 1]), f.mul(mean, scale))
                y = f.add(f.mul(x, scale), bias)
            case 3:
                if f.shape(x)[0] == tiles {
                    let joined = f.reshape(f.transpose(x, [2, 1, 0, 3]), [1, cin, 1, tiles * f.shape(x)[3]])
                    x = f.slice(joined, axis: 3, 0..<frames)
                }
                y = try f.layerNorm(x, axes: [1], gamma: vector(".w"), beta: vector(".b"), eps: param())
            case 4:
                let w = try a.blockMatrix(name, rows: cout, cols: cin)
                y = f.conv(x, f.constant(w.reshaped([cout, cin, 1, 1])), bias: try vector(".b"))
            case 5:
                let heads = r[13]
                guard heads > 0, cout % heads == 0, cin == 3 * cout else { throw AntkError("invalid waveform attention") }
                let width = cout / heads
                func part(_ i: Int) -> Value {
                    let v = f.slice(x, axis: 1, (i * cout)..<((i + 1) * cout))
                    return f.transpose(f.reshape(v, [1, heads, width, frames]), [0, 1, 3, 2])
                }
                let ctx = f.attention(part(0), part(1), part(2))
                y = f.reshape(f.transpose(ctx, [0, 1, 3, 2]), [1, cout, 1, frames])
            case 6:
                y = f.softmax(f.mul(x, try param()), axis: 1)
            default:
                throw AntkError("unknown waveform operation \(r[0])")
            }
            if r[4] == 1 { y = f.unary(.gelu, y) }
            if r[3] >= 0 {
                guard f.shape(y) == f.shape(t[r[3]]) else { throw AntkError("invalid waveform residual") }
                y = f.add(y, t[r[3]])
            }
            t.append(y)
        }
        guard f.shape(t[28]) == [1, 6, 1, frames] else { throw AntkError("unexpected waveform output shape") }
        f.output(t[28], "probs")
        return Program(f)
    }

    /// Keep Uhm's 128-tap positional convolution on the Neural Engine by summing short kernels.
    private static func positional(_ f: Function, _ x: Value, _ weights: Constant, bias: Value, kernel: Int,
                                   groups: Int, pads: (Int, Int)) -> Value {
        let channels = f.shape(x)[1], width = channels / groups, frames = f.shape(x)[3]
        let padded = f.pad(x, [(0, 0), (0, 0), (0, 0), pads])
        var sum = bias
        for start in stride(from: 0, to: kernel, by: 13) {
            let taps = min(13, kernel - start)
            let w = weights.reordered([channels, width, 1, taps]) { i in
                let row = i / (width * taps), c = i / taps % width
                return (row * kernel + start + i % taps) * width + c
            }
            let part = f.conv(padded, f.constant(w), groups: groups)
            let value = f.slice(part, axis: 3, start..<(start + frames))
            sum = f.add(sum, value)
        }
        return sum
    }
}
#endif
