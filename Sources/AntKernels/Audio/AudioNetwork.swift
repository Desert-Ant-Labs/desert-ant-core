// A waveform network's ops and weights from an audio file (family 6 of the container): a list of convolutions, norms,
// linears, attention and softmax over [frames][channels] tensors, tensor 0 the waveform. Layout in ml-core's
// `ml_core/export/ant/audio.py` and docs/ant-kernels.md.
import CAntKernels

public final class AudioNetwork: @unchecked Sendable {
    public enum Kind: Int { case conv = 1, channelNorm = 2, layerNorm = 3, linear = 4, attention = 5, softmax = 6 }
    public enum Precision: Int { case f32 = 0, f16 = 1, int8 = 2 }

    public struct Op {
        public let kind: Kind, src: Int, out: Int, residual: Int?, gelu: Bool
        public let cin: Int, cout: Int, kernel: Int, stride: Int, padLeft: Int, padRight: Int, groups: Int
        public let precision: Precision, heads: Int
        /// A norm's scale and shift.
        let norm: Norm?
        /// An epsilon, attention's scale or a softmax's multiplier.
        let p: Float
        /// A conv's or linear's int8 weights, one matrix per group ([cout / groups][kernel * cin / groups] each), and the
        /// bias padded to each matrix's rows.
        let matrices: [Q4Matrix]
        let bias: UnsafePointer<Float>?
        /// A conv's or linear's f32 or f16 weights as f32 [groups][kernel][cin / groups][cout / groups], for ant_audio_conv_f32.
        let floats: UnsafePointer<Float>?

        /// Output frames for `frames` input frames, 0 when the conv has none.
        func frames(_ frames: Int) -> Int {
            guard kind == .conv else { return frames }
            let span = frames + padLeft + padRight - kernel
            return span < 0 ? 0 : span / stride + 1
        }
    }

    public let maxSamples: Int
    public let ops: [Op]
    public let widths: [Int]
    public let outputs: [(name: String, tensor: Int)]
    let map: UnsafeMutableRawPointer, mapSize: Int
    private var owned: [UnsafeMutableRawPointer] = []

    public init(path: String) throws {
        var size = 0
        guard let m = ant_map(path, &size) else { throw AntKernelsError.open(path) }
        map = m; mapSize = size
        var allocated: [UnsafeMutableRawPointer] = []
        do {
            let c = try Container(base: UnsafeRawPointer(m), size: size)
            guard c.family == AntFamily.audio.rawValue else { throw AntKernelsError.format("not an audio file") }
            (maxSamples, ops, widths, outputs) = try Self.parse(c.table, own: { allocated.append($0) })
        } catch {
            for p in allocated { p.deallocate() }
            ant_unmap(m, size)
            throw error
        }
        owned = allocated
    }

    deinit {
        for p in owned { p.deallocate() }
        ant_unmap(map, mapSize)
    }

    /// Every int8 matrix, for the backend to repack once.
    var matrices: [Q4Matrix] { ops.flatMap(\.matrices) }

    private static func parse(_ t: WeightTable, own: (UnsafeMutableRawPointer) -> Void) throws
        -> (Int, [Op], [Int], [(name: String, tensor: Int)]) {
        func bad(_ why: String) -> AntKernelsError { AntKernelsError.format(why) }
        let sp = try t.raw("shape", bytes: 16, alignment: 4)
        let s = (0..<4).map { Int(sp.loadUnaligned(fromByteOffset: $0 * 4, as: UInt32.self)) }
        let (samples, nTensors, nOps, nOutputs) = (s[0], s[1], s[2], s[3])
        guard (1...(1 << 26)).contains(samples), (1...4096).contains(nOps), nTensors == nOps + 1, (1...64).contains(nOutputs) else {
            throw bad("the shape's counts")
        }
        let wp = try t.raw("widths", bytes: nTensors * 4, alignment: 4)
        let widths = (0..<nTensors).map { Int(wp.loadUnaligned(fromByteOffset: $0 * 4, as: UInt32.self)) }
        guard widths[0] == 1, widths.allSatisfy({ (1...65536).contains($0) }) else { throw bad("the tensors' widths") }
        let rp = try t.raw("ops", bytes: nOps * 16 * 4, alignment: 4)
        func word(_ op: Int, _ i: Int) -> Int { Int(rp.loadUnaligned(fromByteOffset: (op * 16 + i) * 4, as: Int32.self)) }

        func finite(_ name: String, _ count: Int) throws -> UnsafePointer<Float> {
            let p = try t.floats(name, count)
            guard UnsafeBufferPointer(start: p, count: count).allSatisfy({ $0.isFinite }) else {
                throw bad("\(name) holds a value that is not finite")
            }
            return p
        }
        func allocate(_ count: Int) -> UnsafeMutablePointer<Float> {
            let p = UnsafeMutablePointer<Float>.allocate(capacity: max(count, 1))
            own(UnsafeMutableRawPointer(p))
            return p
        }

        var ops: [Op] = []
        for i in 0..<nOps {
            let r = (0..<16).map { word(i, $0) }
            func refuse(_ why: String) -> AntKernelsError { bad("op \(i): \(why)") }
            guard let kind = Kind(rawValue: r[0]), let precision = Precision(rawValue: r[12]), (0...1).contains(r[4]), r[14] == 0, r[15] == 0 else {
                throw refuse("an unknown type, activation or precision")
            }
            let (src, out, res, cin, cout) = (r[1], r[2], r[3], r[5], r[6])
            let (kernel, stride, pl, pr, groups, heads) = (r[7], r[8], r[9], r[10], r[11], r[13])
            guard out == i + 1, (0...i).contains(src), res == -1 || (0...i).contains(res), cin == widths[src], cout == widths[out] else {
                throw refuse("tensors out of order or of other widths")
            }
            let weighted = kind == .conv || kind == .linear
            guard weighted || precision == .f32 else { throw refuse("a precision on an op without weights") }
            guard res == -1 || weighted else { throw refuse("a residual on an op other than a conv or a linear") }
            if kind == .conv {
                guard (1...4096).contains(kernel), (1...4096).contains(stride), (0..<kernel).contains(pl), (0..<kernel).contains(pr),
                      groups >= 1, cin % groups == 0, cout % groups == 0, heads == 0 else { throw refuse("the conv's shape") }
            } else {
                guard kernel == 0, stride == 0, pl == 0, pr == 0, groups == 0 else { throw refuse("a conv's fields on another op") }
            }
            switch kind {
            case .attention:
                guard (1...256).contains(heads), cin == 3 * cout, cout % heads == 0, (cout / heads) % 16 == 0 else { throw refuse("the attention's shape") }
            default:
                guard heads == 0 else { throw refuse("heads on an op other than attention") }
            }
            if kind == .channelNorm || kind == .layerNorm || kind == .softmax { guard cin == cout else { throw refuse("a norm that changes the channels") } }

            let name = "op\(i)"
            var p: Float = 0
            if kind == .channelNorm || kind == .layerNorm || kind == .attention || kind == .softmax {
                p = try finite(name + ".p", 1)[0]
                if kind == .attention {
                    guard abs(p * Float(cout / heads).squareRoot() - 1) < 1e-5 else { throw refuse("an attention scale other than 1 / sqrt(head width)") }
                } else if kind != .softmax {
                    guard p > 0, p < 0.1 else { throw refuse("epsilon \(p)") }
                }
            }
            var norm: Norm? = nil
            if kind == .channelNorm || kind == .layerNorm { norm = (try finite(name + ".w", cout), try finite(name + ".b", cout)) }

            var matrices: [Q4Matrix] = [], bias: UnsafePointer<Float>? = nil, floats: UnsafePointer<Float>? = nil
            if weighted {
                let k = kind == .conv ? kernel : 1, g = kind == .conv ? groups : 1
                let cg = cin / g, og = cout / g, cols = k * cg
                let b = try finite(name + ".b", cout)
                switch precision {
                case .int8:
                    guard cols % 32 == 0 else { throw refuse("int8 weights of \(cols) columns, not a multiple of 32") }
                    let rows = (cout + 3) / 4 * 4
                    let whole = try t.matrix(name, rows: rows, cols: cols, q8: true)
                    guard UnsafeBufferPointer(start: whole.scales, count: rows * whole.blocks).allSatisfy({ $0 & 0x7C00 != 0x7C00 }) else {
                        throw refuse("\(name).scales holds a value that is not finite")
                    }
                    let padded = allocate(rows)
                    padded.initialize(repeating: 0, count: rows)
                    padded.update(from: b, count: cout)
                    bias = UnsafePointer(padded)
                    if g == 1 {
                        matrices = [whole]
                    } else if og % 4 == 0 {
                        // A group's rows are whole four-row groups of the matrix: its codes and scales are a slice.
                        let nb = cols / 32
                        matrices = (0..<g).map { j in
                            var m = Q4Matrix(rows: og, cols: cols, codes: whole.codes + j * og * cols, scales: whole.scales + j * og * nb)
                            m.q8 = true
                            return m
                        }
                    } else {
                        floats = try Self.pack(dequantized: whole, cout: cout, groups: g, kernel: k, cg: cg, allocate: allocate)
                    }
                case .f32, .f16:
                    let n = cout * cols
                    let w = allocate(n)
                    if precision == .f32 {
                        w.update(from: try finite(name + ".w", n), count: n)
                    } else {
                        let h = try t.raw(name + ".w", bytes: n * 2, alignment: 2).assumingMemoryBound(to: UInt16.self)
                        for j in 0..<n {
                            guard h[j] & 0x7C00 != 0x7C00 else { throw refuse("\(name).w holds a value that is not finite") }
                            w[j] = ant_half(h[j])
                        }
                    }
                    floats = Self.pack(UnsafePointer(w), cout: cout, groups: g, kernel: k, cg: cg, allocate: allocate)
                    bias = b
                }
            } else if t.has(name + ".w") && norm == nil {
                throw refuse("weights on an op that has none")
            }
            let op = Op(kind: kind, src: src, out: out, residual: res >= 0 ? res : nil, gelu: r[4] == 1, cin: cin, cout: cout,
                        kernel: kernel, stride: stride, padLeft: pl, padRight: pr, groups: groups, precision: precision, heads: heads,
                        norm: norm, p: p, matrices: matrices, bias: bias, floats: floats)
            if let res = op.residual { guard widths[res] == cout else { throw refuse("a residual of another shape") } }
            ops.append(op)
        }
        // Frames at the longest waveform: every conv gives at least one, and a residual or attention reads tensors of
        // its own frames.
        var lengths = [samples]
        for (i, op) in ops.enumerated() {
            let n = op.frames(lengths[op.src])
            guard n > 0 else { throw bad("op \(i): no output frame from \(samples) samples") }
            if let res = op.residual { guard lengths[res] == n else { throw bad("op \(i): a residual of another shape") } }
            lengths.append(n)
        }

        let namesSize = t.size("names") ?? 0
        let namesRaw = try t.raw("names", bytes: namesSize, alignment: 1)
        let names = String(decoding: UnsafeRawBufferPointer(start: namesRaw, count: namesSize), as: UTF8.self)
            .split(separator: "\n", omittingEmptySubsequences: false).map(String.init)
        let op = try t.raw("outputs", bytes: nOutputs * 8, alignment: 4)
        var outputs: [(name: String, tensor: Int)] = []
        for i in 0..<nOutputs {
            let n = Int(op.loadUnaligned(fromByteOffset: i * 8, as: Int32.self)), tensor = Int(op.loadUnaligned(fromByteOffset: i * 8 + 4, as: Int32.self))
            guard n == i, names.count == nOutputs, !names[i].isEmpty, (1...nOps).contains(tensor) else { throw bad("output \(i)") }
            outputs.append((names[i], tensor))
        }
        guard Set(outputs.map(\.name)).count == nOutputs else { throw bad("an output name repeated") }
        return (samples, ops, widths, outputs)
    }

    /// File order [cout][kernel][cg] to ant_audio_conv_f32's [groups][kernel][cg][og].
    private static func pack(_ w: UnsafePointer<Float>, cout: Int, groups: Int, kernel: Int, cg: Int,
                             allocate: (Int) -> UnsafeMutablePointer<Float>) -> UnsafePointer<Float> {
        let og = cout / groups, out = allocate(cout * kernel * cg)
        for o in 0..<cout {
            let g = o / og, oo = o % og
            for k in 0..<kernel { for c in 0..<cg { out[((g * kernel + k) * cg + c) * og + oo] = w[(o * kernel + k) * cg + c] } }
        }
        return UnsafePointer(out)
    }

    private static func pack(dequantized m: Q4Matrix, cout: Int, groups: Int, kernel: Int, cg: Int,
                             allocate: (Int) -> UnsafeMutablePointer<Float>) throws -> UnsafePointer<Float> {
        let w = allocate(m.rows * m.cols)
        for r in 0..<m.rows { ant_dequant_row(m.codes, m.scales, Int32(m.blocks), 1, Int32(r), 1, w + r * m.cols) }
        return pack(UnsafePointer(w), cout: cout, groups: groups, kernel: kernel, cg: cg, allocate: allocate)
    }
}
