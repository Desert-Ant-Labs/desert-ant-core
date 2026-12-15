// The ops the diarizer runner asks of its backend beyond the conformer's: the strided downsample over the filterbank, a
// plain depthwise convolution, the transposed convolutions' scatter, attention with an additive window and the
// products of a few rows against many. The CPU's are written here in Swift over the pool; a GPU backend implements the
// same protocol. GELU is the text encoder's (TextBackend).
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

protocol DiarizerBackend: TextBackend {
    /// y[L][W] = LayerNorm(pointwise(depthwise(mel, stride))) * scale: the downsample, L = ceil(T / stride).
    func downsample(_ mel: UnsafePointer<Float>, frames T: Int, mels M: Int, depthwise: Norm, kernel K: Int, stride: Int, pointwise: Norm,
                    width W: Int, norm: Norm, eps: Float, scale: Float, into y: Buffer)
    /// y[n][W] = depthwise convolution of x over rows, stride 1, padded by half the kernel; weights tap-major.
    func depthwiseConv(_ x: Buffer, rows n: Int, width W: Int, weights: Norm, kernel K: Int, into y: Buffer)
    /// y[(n - 1) stride + K][W] = bias + the transposed convolution of taps[n][K * W] (row tap * W + out).
    func scatterTaps(_ taps: Buffer, rows n: Int, width W: Int, kernel K: Int, stride: Int, bias: UnsafePointer<Float>, into y: Buffer)
    /// out[n][W] = softmax(q k^T / sqrt(W / heads) + bias) v per head, q, k and v rows at their own strides; bias [n][m] or nil.
    func attention(q: Buffer, qStride: Int, k: Buffer, v: Buffer, kvStride: Int, rows n: Int, keys m: Int, width W: Int, heads: Int,
                   bias: Buffer?, into out: Buffer)
    /// c[n][m] = a[n][W] b[m][W]^T.
    func productT(_ a: Buffer, rows n: Int, _ b: Buffer, rows m: Int, width W: Int, into c: Buffer)
}

@inline(__always) private func load8(_ p: UnsafePointer<Float>) -> SIMD8<Float> {
    UnsafeRawPointer(p).loadUnaligned(as: SIMD8<Float>.self)
}

/// a . b over n floats, in 16-float strides.
@inline(__always) func dotF(_ a: UnsafePointer<Float>, _ b: UnsafePointer<Float>, _ n: Int) -> Float {
    var s0 = SIMD8<Float>(), s1 = SIMD8<Float>(), i = 0
    while i + 16 <= n {
        s0 += load8(a + i) * load8(b + i)
        s1 += load8(a + i + 8) * load8(b + i + 8)
        i += 16
    }
    var s = (s0 + s1).sum()
    while i < n { s += a[i] * b[i]; i += 1 }
    return s
}

extension CPUBackend: DiarizerBackend {
    func downsample(_ mel: UnsafePointer<Float>, frames T: Int, mels M: Int, depthwise: Norm, kernel K: Int, stride: Int, pointwise: Norm,
                    width W: Int, norm: Norm, eps: Float, scale: Float, into y: Buffer) {
        let L = (T + 2 * (K / 2) - K) / stride + 1, pad = K / 2
        byRows(L, wide: profile.wideRows) { a, b in
            let d = UnsafeMutablePointer<Float>.allocate(capacity: M)
            defer { d.deallocate() }
            for l in a..<b {
                for c in 0..<M { d[c] = depthwise.b[c] }
                for k in 0..<K {
                    let t = l * stride + k - pad
                    guard t >= 0, t < T else { continue }
                    for c in 0..<M { d[c] += depthwise.w[k * M + c] * mel[t * M + c] }
                }
                let row = y + l * W
                for o in 0..<W { row[o] = pointwise.b[o] + dotF(pointwise.w + o * M, d, M) }
            }
        }
        layerNorm(y, y, residual: nil, norm, rows: L, width: W, eps: eps, feeding: nil)
        byRows(L) { a, b in for i in (a * W)..<(b * W) { y[i] *= scale } }
    }

    func depthwiseConv(_ x: Buffer, rows n: Int, width W: Int, weights: Norm, kernel K: Int, into y: Buffer) {
        let pad = K / 2
        byRows(n, wide: profile.wideRows) { a, b in
            for t in a..<b {
                let row = y + t * W
                row.update(from: weights.b, count: W)
                for k in 0..<K {
                    let s = t + k - pad
                    guard s >= 0, s < n else { continue }
                    let w = weights.w + k * W, src = x + s * W
                    for c in 0..<W { row[c] += w[c] * src[c] }
                }
            }
        }
    }

    func scatterTaps(_ taps: Buffer, rows n: Int, width W: Int, kernel K: Int, stride: Int, bias: UnsafePointer<Float>, into y: Buffer) {
        let out = (n - 1) * stride + K
        byRows(out, wide: profile.wideRows) { a, b in
            for o in a..<b {
                let row = y + o * W
                row.update(from: bias, count: W)
                for k in 0..<K where (o - k) >= 0 && (o - k) % stride == 0 && (o - k) / stride < n {
                    let src = taps + ((o - k) / stride) * K * W + k * W
                    for c in 0..<W { row[c] += src[c] }
                }
            }
        }
    }

    func attention(q: Buffer, qStride: Int, k: Buffer, v: Buffer, kvStride: Int, rows n: Int, keys m: Int, width W: Int, heads: Int,
                   bias: Buffer?, into out: Buffer) {
        let dk = W / heads, scale = 1 / Float(dk).squareRoot()
        pool.parallelFor(n * heads) { a, b in
            let s = UnsafeMutablePointer<Float>.allocate(capacity: m), acc = UnsafeMutablePointer<Float>.allocate(capacity: dk)
            defer { s.deallocate(); acc.deallocate() }
            for item in a..<b {
                let i = item / heads, h = item % heads
                let qi = q + i * qStride + h * dk
                var mx = -Float.infinity
                for j in 0..<m {
                    var x = dotF(qi, k + j * kvStride + h * dk, dk) * scale
                    if let bias { x += bias[i * m + j] }
                    s[j] = x
                    mx = max(mx, x)
                }
                var total: Float = 0
                for j in 0..<m { s[j] = expf(s[j] - mx); total += s[j] }
                acc.initialize(repeating: 0, count: dk)
                for j in 0..<m {
                    let p = s[j] / total, vj = v + j * kvStride + h * dk
                    for d in 0..<dk { acc[d] += p * vj[d] }
                }
                (out + i * W + h * dk).update(from: acc, count: dk)
            }
        }
    }

    func productT(_ a: Buffer, rows n: Int, _ b: Buffer, rows m: Int, width W: Int, into c: Buffer) {
        pool.parallelFor(m) { j0, j1 in
            for j in j0..<j1 {
                let bj = b + j * W
                for i in 0..<n { c[i * m + j] = dotF(a + i * W, bj, W) }
            }
        }
    }
}
