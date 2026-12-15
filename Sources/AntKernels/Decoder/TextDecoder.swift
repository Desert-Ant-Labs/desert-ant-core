// A text decoder's weights from a decoder file (family 4 of the container): a pre-norm transformer with RMSNorm,
// rotate-half RoPE, grouped-query attention and a SwiGLU MLP, the Granite and Llama shape, with its tokenizer and stop
// tokens. Mapped once.
//
//   shape    u32 [10]: layers, width, heads, kv_heads, head_dim, ff, vocab, max_positions, tied, tokenizer (1)
//   scalars  f32 [6]: embedding multiplier, residual multiplier, attention scale, logits multiplier, RMSNorm epsilon,
//            RoPE multiplier
//   rope.inv_freq f32 [head_dim / 2], stop u32 [n], norms f32 [width] (l<i>.norm_att, l<i>.norm_mlp, norm)
//   embed, head (untied only), l<i>.qkv, l<i>.o, l<i>.up (gate rows, then up rows), l<i>.down: Q4 or Q8, by codes size
//   tok.bytes, tok.offsets, tok.merges, tok.added: the tokenizer (BPETokenizer)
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

public final class TextDecoder: @unchecked Sendable {
    public let layers: Int, width: Int, heads: Int, kvHeads: Int, headDim: Int, ff: Int, vocab: Int, maxPositions: Int
    public let tied: Bool
    // `package`: the GPU decoders outside this module (Title's Metal decoder) read the mapped weights in place.
    package let embedScale: Float, residual: Float, attentionScale: Float, logitScale: Float, eps: Float, ropeScale: Float
    package let invFreq: [Float]

    package struct Layer {
        package let normAtt: UnsafePointer<Float>, normMLP: UnsafePointer<Float>
        package let qkv: Q4Matrix, o: Q4Matrix, up: Q4Matrix, down: Q4Matrix
    }
    package let L: [Layer]
    package let embed: Q4Matrix, head: Q4Matrix, norm: UnsafePointer<Float>
    /// Tokens that end a generation.
    public let stop: Set<Int>
    public let tokenizer: BPETokenizer
    package let map: UnsafeMutableRawPointer, mapSize: Int
    /// The file it maps.
    public let path: String

    package var qkvWidth: Int { (heads + 2 * kvHeads) * headDim }

    /// Maps and checks the file: every array the runner reads must be in it at the size its shape needs, or this throws
    /// `AntKernelsError` and leaves nothing behind.
    public init(path: String) throws {
        self.path = path
        var size = 0
        guard let m = ant_map(path, &size) else { throw AntKernelsError.open(path) }
        map = m; mapSize = size
        do {
            let c = try Container(base: UnsafeRawPointer(m), size: size)
            guard c.family == AntFamily.decoder.rawValue else { throw AntKernelsError.format("\(path) is family \(c.family), not a decoder") }
            let s = try c.shape(10), t = c.table
            (layers, width, heads, kvHeads, headDim, ff, vocab, maxPositions) = (s[0], s[1], s[2], s[3], s[4], s[5], s[6], s[7])
            guard s[0...7].allSatisfy({ (1...(1 << 24)).contains($0) }), s[8] <= 1, s[9] == 1 else {
                throw AntKernelsError.format("shape \(s)")
            }
            guard heads % kvHeads == 0, headDim % 8 == 0, headDim <= 256, width % 32 == 0, ff % 32 == 0, heads * headDim % 32 == 0,
                  vocab % 4 == 0 else {
                throw AntKernelsError.format("a decoder of \(heads) heads over \(kvHeads), head width \(headDim), width \(width), ff \(ff)")
            }
            tied = s[8] == 1
            let sc = try t.floats("scalars", 6)
            (embedScale, residual, attentionScale, logitScale, eps, ropeScale) = (sc[0], sc[1], sc[2], sc[3], sc[4], sc[5])
            invFreq = Array(UnsafeBufferPointer(start: try t.floats("rope.inv_freq", headDim / 2), count: headDim / 2))
            func matrix(_ name: String, _ rows: Int, _ cols: Int) throws -> Q4Matrix {
                try t.matrix(name, rows: rows, cols: cols, q8: t.size(name + ".codes") == rows * cols, q8c: c.version >= 4, q6c: c.version >= 5)
            }
            let W = width
            embed = try matrix("embed", vocab, W)
            head = tied ? embed : try matrix("head", vocab, W)
            norm = try t.floats("norm", W)
            L = try (0..<layers).map { i in
                Layer(normAtt: try t.floats("l\(i).norm_att", W), normMLP: try t.floats("l\(i).norm_mlp", W),
                      qkv: try matrix("l\(i).qkv", (s[2] + 2 * s[3]) * s[4], W), o: try matrix("l\(i).o", W, s[2] * s[4]),
                      up: try matrix("l\(i).up", 2 * s[5], W), down: try matrix("l\(i).down", W, s[5]))
            }
            guard let n = t.size("stop"), n % 4 == 0 else { throw AntKernelsError.format("missing stop") }
            let st = try t.raw("stop", bytes: n, alignment: 4).assumingMemoryBound(to: UInt32.self)
            let V = s[6]
            let stops = Set((0..<(n / 4)).map { Int(st[$0]) })
            guard stops.allSatisfy({ $0 < V }) else { throw AntKernelsError.format("a stop token past the vocabulary") }
            stop = stops
            tokenizer = try BPETokenizer(t, vocab: V)
        } catch {
            ant_unmap(m, size)
            throw error
        }
    }

    deinit { ant_unmap(map, mapSize) }
}
