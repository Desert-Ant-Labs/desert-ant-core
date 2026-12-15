// A Parakeet conformer encoder's weights from a conformer file (family 1 of the container): the subsampler, the
// conformer layers, an optional projection of every frame, and other matrices under "dec." for a decode step. Mapped once.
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

/// The decode step's weights: two LSTM layers (gates i, f, g, o over [input; state]), the prediction network's
/// projection into the joint, and the joint's output layer. Q8.
public struct DecodeStepWeights: @unchecked Sendable {
    let l0: Q4Matrix, l1: Q4Matrix, proj: Q4Matrix, head: Q4Matrix
    let b0: UnsafePointer<Float>, b1: UnsafePointer<Float>, projB: UnsafePointer<Float>, headB: UnsafePointer<Float>
    public let hidden: Int, logits: Int

    init?(_ t: WeightTable) throws {
        let names = ["dec.l0", "dec.l1", "dec.proj", "dec.head"]
        guard t.entries.keys.contains(where: { $0.hasPrefix("dec.") }) else { return nil }
        let rows = try names.map { n -> Int in
            guard let b = t.size(n + ".b"), b > 0, b % 4 == 0 else { throw AntKernelsError.format("missing \(n).b") }
            return b / 4
        }
        let H = rows[2]
        guard H > 0, H % 32 == 0, rows[0] == 4 * H, rows[1] == 4 * H else {
            throw AntKernelsError.format("the decode step's layers don't share one hidden width")
        }
        hidden = H; logits = rows[3]
        l0 = try t.matrix("dec.l0", rows: 4 * H, cols: 2 * H, q8: true)
        l1 = try t.matrix("dec.l1", rows: 4 * H, cols: 2 * H, q8: true)
        proj = try t.matrix("dec.proj", rows: H, cols: H, q8: true)
        head = try t.matrix("dec.head", rows: logits, cols: H, q8: true)
        b0 = try t.floats("dec.l0.b", 4 * H); b1 = try t.floats("dec.l1.b", 4 * H)
        projB = try t.floats("dec.proj.b", H); headB = try t.floats("dec.head.b", logits)
    }
}

public final class ConformerEncoder: @unchecked Sendable {
    public let layers: Int, width: Int, heads: Int, ff: Int, kernel: Int, channels: Int, mels: Int, maxFrames: Int
    let map: UnsafeMutableRawPointer, mapSize: Int

    struct Layer {
        let nFF1: Norm, nAtt: Norm, nConv: Norm, nFF2: Norm, nOut: Norm
        let ff1Up: Q4Matrix, ff1Down: Q4Matrix, ff2Up: Q4Matrix, ff2Down: Q4Matrix, qkv: Q4Matrix, o: Q4Matrix, pw1: Q4Matrix, pw2: Q4Matrix
        let u: UnsafePointer<Float>, v: UnsafePointer<Float>, rel: UnsafePointer<Float>, dwW: UnsafePointer<Float>, dwB: UnsafePointer<Float>
        var matrices: [Q4Matrix] { [ff1Up, ff1Down, qkv, o, pw1, pw2, ff2Up, ff2Down] }
    }
    let L: [Layer]
    let conv0: Norm, dw1: Norm, dw2: Norm
    /// The subsampler's pointwise convolutions as quantized matrices, and their biases.
    let pw1: Q4Matrix, pw1B: UnsafePointer<Float>, pw2: Q4Matrix, pw2B: UnsafePointer<Float>
    let subLinear: Q4Matrix, subLinearB: UnsafePointer<Float>
    /// A linear projection of every frame (Voz: into the joint), when the file has one.
    public let out: Q4Matrix?
    let outB: UnsafePointer<Float>?
    /// The decode step, when the file has one (entries under "dec.").
    public let decodeStep: DecodeStepWeights?

    /// Tap-major copies of the convolution weights, freed with the encoder.
    private let owned: [UnsafeMutablePointer<Float>]
    /// x86: the position rows' panels attention builds from this file's tables, freed with them.
    let positions: OpaquePointer?

    /// Channel-major [C][K] to tap-major [K][C].
    static func tapMajor(_ w: UnsafePointer<Float>, channels C: Int, taps K: Int, into owned: inout [UnsafeMutablePointer<Float>]) -> UnsafePointer<Float> {
        let t = UnsafeMutablePointer<Float>.allocate(capacity: C * K)
        for c in 0..<C { for k in 0..<K { t[k * C + c] = w[c * K + k] } }
        owned.append(t)
        return UnsafePointer(t)
    }

    /// Maps and checks the file: every array the encoder reads must be in it at the size its shape needs, or this
    /// throws `AntKernelsError` and leaves nothing behind.
    public init(path: String) throws {
        var size = 0
        guard let m = ant_map(path, &size) else { throw AntKernelsError.open(path) }
        mapSize = size
        map = m
        var own: [UnsafeMutablePointer<Float>] = [], parsed = false
        defer { if !parsed { ant_unmap(m, size); for p in own { p.deallocate() } } }
        let b = UnsafeRawPointer(m)
        let c = try Container(base: b, size: size)
        guard c.family == AntFamily.conformer.rawValue else { throw AntKernelsError.format("not a conformer file") }
        let s = try c.shape(9)
        let precision = s[0]
        layers = s[1]; width = s[2]; heads = s[3]; ff = s[4]; kernel = s[5]; channels = s[6]; mels = s[7]; maxFrames = s[8]
        guard precision <= 1, [layers, width, heads, ff, kernel, channels, mels, maxFrames].allSatisfy({ (1...65536).contains($0) }),
              width % heads == 0, (width / heads) % 16 == 0, width % 32 == 0, ff % 32 == 0, channels % 32 == 0, kernel % 2 == 1 else {
            throw AntKernelsError.format("the shape's dimensions")
        }
        let q8 = precision == 1
        let t = c.table
        let W = width, FF = ff, C = channels
        func wb(_ name: String, _ n: Int) throws -> Norm { (try t.floats(name + ".w", n), try t.floats(name + ".b", n)) }
        func q(_ name: String, _ rows: Int, _ cols: Int) throws -> Q4Matrix { try t.matrix(name, rows: rows, cols: cols, q8: q8) }
        func conv(_ name: String) throws -> Norm {
            (ConformerEncoder.tapMajor(try t.floats(name + ".w", C * 9), channels: C, taps: 9, into: &own), try t.floats(name + ".b", C))
        }
        var ls: [Layer] = []
        for i in 0..<layers {
            let p = "l\(i)."
            ls.append(Layer(nFF1: try wb(p + "norm_feed_forward1", W), nAtt: try wb(p + "norm_self_att", W), nConv: try wb(p + "norm_conv", W),
                            nFF2: try wb(p + "norm_feed_forward2", W), nOut: try wb(p + "norm_out", W),
                            ff1Up: try q(p + "ff1.up", FF, W), ff1Down: try q(p + "ff1.down", W, FF),
                            ff2Up: try q(p + "ff2.up", FF, W), ff2Down: try q(p + "ff2.down", W, FF),
                            qkv: try q(p + "qkv", 3 * W, W), o: try q(p + "o", W, W), pw1: try q(p + "pw1", 2 * W, W), pw2: try q(p + "pw2", W, W),
                            u: try t.floats(p + "bias_u", W), v: try t.floats(p + "bias_v", W), rel: try t.floats(p + "rel", (2 * maxFrames - 1) * W),
                            dwW: ConformerEncoder.tapMajor(try t.floats(p + "dw.w", W * kernel), channels: W, taps: kernel, into: &own),
                            dwB: try t.floats(p + "dw.b", W)))
        }
        L = ls
        conv0 = try conv("sub.conv0")
        dw1 = try conv("sub.dw1")
        dw2 = try conv("sub.dw2")
        pw1 = try q("sub.pw1", C, C); pw1B = try t.floats("sub.pw1.b", C)
        pw2 = try q("sub.pw2", C, C); pw2B = try t.floats("sub.pw2.b", C)
        subLinear = try q("sub.linear", W, C * ((((mels - 1) / 2 + 1 - 1) / 2 + 1 - 1) / 2 + 1)); subLinearB = try t.floats("sub.linear.b", W)
        if t.has("out.codes") {
            guard let n = t.size("out.b"), n % 4 == 0 else { throw AntKernelsError.format("missing out.b") }
            out = try q("out", n / 4, W); outB = try t.floats("out.b", n / 4)
        } else {
            out = nil; outB = nil
        }
        decodeStep = try DecodeStepWeights(t)
        owned = own
        #if arch(x86_64)
        positions = ant_positions_new(Int32(min(layers * heads * 2, 1 << 16)))
        #else
        positions = nil
        #endif
        parsed = true
        // Touch every page once, so the first window does not fault them in.
        var sink: UInt8 = 0
        for off in stride(from: 0, to: mapSize, by: 4096) { sink &+= b.load(fromByteOffset: off, as: UInt8.self) }
        _ = sink
    }

    deinit {
        ant_positions_free(positions)
        ant_unmap(map, mapSize)
        for p in owned { p.deallocate() }
    }
}
