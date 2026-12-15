// The ops a family runner asks of the hardware. A runner is generic over its backend, so each backend's ops specialize
// into it: the CPU's run today's C kernels on a pool, and a GPU's would keep every buffer on the device. Each op that
// produces a matrix product's input takes the matrix it feeds, so a backend can write that product's own input layout
// (the CPU's int8 tiles, a GPU's fused prologue) instead of floats.

/// A norm's or a convolution's weights and bias, as the file holds them.
typealias Norm = (w: UnsafePointer<Float>, b: UnsafePointer<Float>)

protocol AntBackend: AnyObject {
    associatedtype Buffer

    func buffer(floats: Int) -> Buffer
    func release(_ b: Buffer)
    /// Host memory the caller owns, as a buffer: reads and writes reach it by the time the op returns.
    func host(_ p: UnsafeMutablePointer<Float>) -> Buffer

    /// Repack matrices the runner multiplies by many rows. Once, at load.
    func prepare(_ matrices: [Q4Matrix])

    /// y[rows][w.rows] = W x + bias; SiLU on x first and ReLU on y after when asked.
    func linear(_ w: Q4Matrix, _ x: Buffer, rows: Int, into y: Buffer, bias: UnsafePointer<Float>?, siluInput: Bool, reluOutput: Bool)
    /// h = LayerNorm(x + residual h), or LayerNorm(x) without a residual.
    func layerNorm(_ x: Buffer, _ h: Buffer, residual: Float?, _ norm: Norm, rows: Int, width: Int, eps: Float, feeding: Q4Matrix?)
    /// x = LayerNorm(x + residual h); then h = LayerNorm'(x) when `next` is given.
    func addLayerNorm(_ x: Buffer, _ h: Buffer, residual: Float, _ norm: Norm, then next: Norm?, rows: Int, width: Int, eps: Float,
                      feeding: Q4Matrix?)
    func glu(_ x: Buffer, into y: Buffer, rows: Int, width: Int)
    func depthwiseConvSilu(_ x: Buffer, rows: Int, width: Int, weights: Norm, kernel: Int, into y: Buffer)
    /// Relative-position self-attention over qkv rows [rows][3 width], attending to the first `keys`.
    func relativeAttention(_ qkv: Buffer, rows: Int, keys: Int, width: Int, heads: Int, u: UnsafePointer<Float>, v: UnsafePointer<Float>,
                           rel: UnsafePointer<Float>, maxFrames: Int, positions: OpaquePointer?, into out: Buffer)
    /// The subsampler's first 3x3 convolution and depthwise convolution (both stride 2) over log-mel features.
    func subsampleConv(_ feats: UnsafePointer<Float>, frames: Int, mels: Int, conv: Norm, depthwise: Norm, channels: Int, into y: Buffer,
                       feeding: Q4Matrix)
    /// The subsampler's last depthwise convolution (stride 2).
    func subsampleDepthwise(_ x: Buffer, frames: Int, freqs: Int, depthwise: Norm, channels: Int, outFrames: Int, into y: Buffer, feeding: Q4Matrix)
    /// [frames][freqs][channels] to [frames][channels * freqs + freq].
    func flatten(_ x: Buffer, frames: Int, freqs: Int, channels: Int, into y: Buffer)
}

extension CPUBackend {
    func prepare(_ matrices: [Q4Matrix]) { pack(matrices) }
}
