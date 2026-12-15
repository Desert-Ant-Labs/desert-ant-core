// A query-based diarizer's weights (EEND-M2F, Who) from a diarizer file (family 7 of the container): the downsample,
// the Conformer layers, the upsample, the decoder of speaker queries and its heads. Mapped once. The layout is
// ml-core's `ml_core.export.ant.diarizer`, and this refuses what its `read_diarizer` refuses.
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

public final class DiarizerWeights: @unchecked Sendable {
    public let mels: Int, width: Int, heads: Int, ff: Int, kernel: Int, layers: Int, downKernel: Int, down: Int
    public let upKernel1: Int, upStride1: Int, upKernel2: Int, upStride2: Int, decLayers: Int, queries: Int, decFF: Int, maxFrames: Int
    public let q8: Bool
    let eps: Float, scale: Float, hidden: Float
    let map: UnsafeMutableRawPointer, mapSize: Int

    struct Layer {
        let nFF1: Norm, nAtt: Norm, nConv: Norm, nFF2: Norm, nOut: Norm, convNorm: Norm
        let ff1Up: Q4Matrix, ff1Down: Q4Matrix, ff2Up: Q4Matrix, ff2Down: Q4Matrix, qkv: Q4Matrix, o: Q4Matrix, convIn: Q4Matrix, convOut: Q4Matrix
        let ff1UpB: UnsafePointer<Float>, ff1DownB: UnsafePointer<Float>, ff2UpB: UnsafePointer<Float>, ff2DownB: UnsafePointer<Float>
        let qkvB: UnsafePointer<Float>, oB: UnsafePointer<Float>, convInB: UnsafePointer<Float>, convOutB: UnsafePointer<Float>
        /// The position projection [W][W], applied to the encodings once per table length.
        let pos: UnsafePointer<Float>
        let u: UnsafePointer<Float>, v: UnsafePointer<Float>
        /// The depthwise convolution, tap-major [kernel][W], and its bias.
        let dw: Norm
        var matrices: [Q4Matrix] { [ff1Up, ff1Down, qkv, o, convIn, convOut, ff2Up, ff2Down] }
    }

    struct DecoderLayer {
        let crossQ: Q4Matrix, crossKV: Q4Matrix, crossO: Q4Matrix, selfQK: Q4Matrix, selfV: Q4Matrix, selfO: Q4Matrix, ffUp: Q4Matrix, ffDown: Q4Matrix
        let crossQB: UnsafePointer<Float>, crossKVB: UnsafePointer<Float>, crossOB: UnsafePointer<Float>, selfQKB: UnsafePointer<Float>
        let selfVB: UnsafePointer<Float>, selfOB: UnsafePointer<Float>, ffUpB: UnsafePointer<Float>, ffDownB: UnsafePointer<Float>
        let n1: Norm, n2: Norm, n3: Norm
        var matrices: [Q4Matrix] { [crossQ, crossKV, crossO, selfQK, selfV, selfO, ffUp, ffDown] }
    }

    let L: [Layer]
    let D: [DecoderLayer]
    /// The downsample: depthwise over time (tap-major [downKernel][mels]), pointwise [W][mels] in f32, its norm.
    let downDW: Norm, downPW: Norm, downNorm: Norm
    let up1: Q4Matrix, up1B: UnsafePointer<Float>, up2: Q4Matrix, up2B: UnsafePointer<Float>, upNorm1: Norm, upNorm2: Norm
    let qFeat: UnsafePointer<Float>, qPos: UnsafePointer<Float>
    let headNorm: Norm, presence: UnsafePointer<Float>, presenceB: Float
    let mask1: Q4Matrix, mask2: Q4Matrix, mask3: Q4Matrix, mask1B: UnsafePointer<Float>, mask2B: UnsafePointer<Float>, mask3B: UnsafePointer<Float>

    private let owned: [UnsafeMutablePointer<Float>]

    /// The frames the upsample's output is cropped by to line up with the input.
    var shift: Int { ((upKernel1 - 1) * upStride2 + upKernel2 - 1) / 2 }

    var matrices: [Q4Matrix] { L.flatMap(\.matrices) + [up1, up2] + D.flatMap(\.matrices) + [mask1, mask2, mask3] }

    /// Maps and checks the file: every array the runner reads must be in it at the size its shape needs, or this throws
    /// `AntKernelsError` and leaves nothing behind.
    public init(path: String) throws {
        var size = 0
        guard let m = ant_map(path, &size) else { throw AntKernelsError.open(path) }
        map = m; mapSize = size
        var own: [UnsafeMutablePointer<Float>] = [], parsed = false
        defer { if !parsed { ant_unmap(m, size); for p in own { p.deallocate() } } }
        let c = try Container(base: UnsafeRawPointer(m), size: size)
        guard c.family == AntFamily.diarizer.rawValue else { throw AntKernelsError.format("not a diarizer file") }
        let s = try c.shape(17)
        mels = s[1]; width = s[2]; heads = s[3]; ff = s[4]; kernel = s[5]; layers = s[6]; downKernel = s[7]; down = s[8]
        upKernel1 = s[9]; upStride1 = s[10]; upKernel2 = s[11]; upStride2 = s[12]; decLayers = s[13]; queries = s[14]; decFF = s[15]
        maxFrames = s[16]
        guard s[0] <= 1, s[1...15].allSatisfy({ (1...65536).contains($0) }), (1...(1 << 20)).contains(maxFrames),
              width % heads == 0, (width / heads) % 16 == 0, width % 32 == 0, ff % 32 == 0, decFF % 32 == 0,
              kernel % 2 == 1, downKernel % 2 == 1, upStride1 * upStride2 == down, maxFrames % down == 0 else {
            throw AntKernelsError.format("the shape's dimensions")
        }
        let isQ8 = s[0] == 1
        q8 = isQ8
        let t = c.table
        let params = try t.floats("params", 3)
        eps = params[0]; scale = params[1]; hidden = params[2]
        guard eps > 0, eps.isFinite, scale > 0, scale.isFinite, hidden < 0, hidden.isFinite else {
            throw AntKernelsError.format("params eps \(eps), scale \(scale), hidden \(hidden)")
        }
        let W = width, M = mels, N = queries
        func f(_ name: String, _ n: Int) throws -> UnsafePointer<Float> {
            let p = try t.floats(name, n)
            for i in 0..<n where !p[i].isFinite { throw AntKernelsError.format("\(name) holds \(p[i]) at \(i)") }
            return p
        }
        func wb(_ name: String, _ n: Int = W) throws -> Norm { (try f(name + ".w", n), try f(name + ".b", n)) }
        func q(_ name: String, _ rows: Int, _ cols: Int) throws -> Q4Matrix {
            guard !t.has(name + ".cscales") else { throw AntKernelsError.format("\(name) is Q8C, which a diarizer file never holds") }
            let m = try t.matrix(name, rows: rows, cols: cols, q8: isQ8)
            for i in 0..<(rows * cols / 32) where m.scales[i] & 0x7C00 == 0x7C00 {
                throw AntKernelsError.format("\(name).scales holds a value that is not finite")
            }
            return m
        }
        func tapMajor(_ w: UnsafePointer<Float>, channels C: Int, taps K: Int) -> UnsafePointer<Float> {
            let out = UnsafeMutablePointer<Float>.allocate(capacity: C * K)
            for ch in 0..<C { for k in 0..<K { out[k * C + ch] = w[ch * K + k] } }
            own.append(out)
            return UnsafePointer(out)
        }
        downDW = (tapMajor(try f("down.dw.w", M * downKernel), channels: M, taps: downKernel), try f("down.dw.b", M))
        downPW = (try f("down.pw", W * M), try f("down.pw.b", W))
        downNorm = try wb("down.norm")
        var ls: [Layer] = []
        for i in 0..<layers {
            let p = "l\(i)."
            ls.append(Layer(nFF1: try wb(p + "norm_ff1"), nAtt: try wb(p + "norm_attn"), nConv: try wb(p + "norm_conv"),
                            nFF2: try wb(p + "norm_ff2"), nOut: try wb(p + "norm_out"), convNorm: try wb(p + "conv.norm"),
                            ff1Up: try q(p + "ff1.up", ff, W), ff1Down: try q(p + "ff1.down", W, ff),
                            ff2Up: try q(p + "ff2.up", ff, W), ff2Down: try q(p + "ff2.down", W, ff),
                            qkv: try q(p + "qkv", 3 * W, W), o: try q(p + "o", W, W),
                            convIn: try q(p + "conv.in", 2 * W, W), convOut: try q(p + "conv.out", W, W),
                            ff1UpB: try f(p + "ff1.up.b", ff), ff1DownB: try f(p + "ff1.down.b", W),
                            ff2UpB: try f(p + "ff2.up.b", ff), ff2DownB: try f(p + "ff2.down.b", W),
                            qkvB: try f(p + "qkv.b", 3 * W), oB: try f(p + "o.b", W),
                            convInB: try f(p + "conv.in.b", 2 * W), convOutB: try f(p + "conv.out.b", W),
                            pos: try f(p + "pos", W * W), u: try f(p + "bias_u", W), v: try f(p + "bias_v", W),
                            dw: (tapMajor(try f(p + "conv.dw.w", W * kernel), channels: W, taps: kernel), try f(p + "conv.dw.b", W))))
        }
        L = ls
        up1 = try q("up.t1", upKernel1 * W, W); up1B = try f("up.t1.b", W)
        up2 = try q("up.t2", upKernel2 * W, W); up2B = try f("up.t2.b", W)
        upNorm1 = try wb("up.norm1"); upNorm2 = try wb("up.norm2")
        qFeat = try f("q.feat", N * W); qPos = try f("q.pos", N * W)
        var ds: [DecoderLayer] = []
        for i in 0..<decLayers {
            let p = "d\(i)."
            ds.append(DecoderLayer(crossQ: try q(p + "cross.q", W, W), crossKV: try q(p + "cross.kv", 2 * W, W), crossO: try q(p + "cross.o", W, W),
                                   selfQK: try q(p + "self.qk", 2 * W, W), selfV: try q(p + "self.v", W, W), selfO: try q(p + "self.o", W, W),
                                   ffUp: try q(p + "ff.up", decFF, W), ffDown: try q(p + "ff.down", W, decFF),
                                   crossQB: try f(p + "cross.q.b", W), crossKVB: try f(p + "cross.kv.b", 2 * W), crossOB: try f(p + "cross.o.b", W),
                                   selfQKB: try f(p + "self.qk.b", 2 * W), selfVB: try f(p + "self.v.b", W), selfOB: try f(p + "self.o.b", W),
                                   ffUpB: try f(p + "ff.up.b", decFF), ffDownB: try f(p + "ff.down.b", W),
                                   n1: try wb(p + "norm1"), n2: try wb(p + "norm2"), n3: try wb(p + "norm3")))
        }
        D = ds
        headNorm = try wb("head.norm")
        presence = try f("head.presence", W); presenceB = try f("head.presence.b", 1)[0]
        mask1 = try q("head.mask1", W, W); mask2 = try q("head.mask2", W, W); mask3 = try q("head.mask3", W, W)
        mask1B = try f("head.mask1.b", W); mask2B = try f("head.mask2.b", W); mask3B = try f("head.mask3.b", W)
        owned = own
        parsed = true
    }

    deinit {
        ant_unmap(map, mapSize)
        for p in owned { p.deallocate() }
    }
}
