// A per-token head (op 3 of a text file): one linear over every kept token's last hidden state, written back to the
// token's place in its sequence, so a padding token's row stays zero. Redact's tagger is one.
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

extension TextRunner {
    /// `op` over the `n` rows `encode` left in `xHost`, into [sequences][tokens][op.rows]; `places[k]` is kept row k's
    /// index in that layout's token rows (sequence * tokens + token).
    func tokenHead(_ op: TextEncoder.Op, rows n: Int, places: [Int], sequences B: Int, tokens T: Int) -> [Float] {
        let R = op.rows
        var y = [Float](repeating: 0, count: B * T * R)
        guard n > 0, let xp = xHost else { return y }
        let w = op.w!, Rp = w.rows, W = w.cols
        var out = [Float](repeating: 0, count: n * Rp)
        if let wf = op.wf {
            // The file keeps this head's input f32: the product runs on the dequantized weights, in one order.
            for t in 0..<n {
                for o in 0..<R {
                    var acc: Float = 0
                    for k in 0..<W { acc += xp[t * W + k] * wf[o * W + k] }
                    out[t * Rp + o] = acc
                }
            }
        } else {
            out.withUnsafeMutableBufferPointer { o in
                backend.linear(w, x, rows: n, into: backend.host(o.baseAddress!), bias: nil, siluInput: false, reluOutput: false)
            }
        }
        let b = op.b!
        for t in 0..<n {
            let dst = places[t] * R
            for c in 0..<R { y[dst + c] = out[t * Rp + c] + b[c] }
            switch op.act {
            case .none: break
            case .gelu: y.withUnsafeMutableBufferPointer { kernels.gelu!($0.baseAddress! + dst, Int32(R)) }
            case .sigmoid: for c in 0..<R { y[dst + c] = 1 / (1 + expf(-y[dst + c])) }
            case .softmax: break
            case .relu: for c in 0..<R { y[dst + c] = max(y[dst + c], 0) }  // the reader allows ReLU only on a pooled linear
            }
        }
        return y
    }
}
