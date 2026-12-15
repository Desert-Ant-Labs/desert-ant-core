// Voz's log-mel front end needs no learned weights.
#if canImport(Darwin)
import Foundation

public enum MelFrontend {
    public static func voz(rows R: Int = 1503, frames N: Int = 1500, mels M: Int = 128, hop: Int = 160, nFFT: Int = 512,
                           window: Int = 400, preemph: Float = 0.97, sampleRate: Double = 16000) -> Program {
        let f = Function("main")
        let bins = nFFT / 2 + 1, offset = (nFFT - window) / 2, taps = (nFFT + hop - 1) / hop
        let rows = f.input("audio_rows", [1, hop, 1, R], .fp16), mask = f.input("mel_mask", [1, 1, 1, N], .fp16)

        var pre = [Float](repeating: 0, count: hop * hop * 2)
        for i in 0..<hop {
            pre[(i * hop + i) * 2 + 1] = 1
            if i > 0 { pre[(i * hop + i - 1) * 2 + 1] = -preemph } else { pre[(0 * hop + hop - 1) * 2 + 0] = -preemph }
        }
        let y = f.conv(f.pad(rows, [(0, 0), (0, 0), (0, 0), (1, 0)]), f.floats(pre, [hop, hop, 1, 2]))

        var hann = [Double](repeating: 0, count: window)
        for k in 0..<window { hann[k] = 0.5 - 0.5 * cos(2 * Double.pi * Double(k) / Double(window - 1)) }
        var basis = [Float](repeating: 0, count: 2 * bins * hop * taps)
        for c in 0..<(2 * bins) {
            let bin = c % bins, im = c >= bins
            for i in 0..<hop {
                for kw in 0..<taps {
                    let s = kw * hop + i, k = s - offset
                    guard k >= 0, k < window, s < nFFT else { continue }
                    let angle = 2 * Double.pi * Double((bin * s) % nFFT) / Double(nFFT)
                    basis[((c * hop + i) * 1) * taps + kw] = Float(im ? -sin(angle) * hann[k] : cos(angle) * hann[k])
                }
            }
        }
        let spec = f.conv(y, f.floats(basis, [2 * bins, hop, 1, taps]))
        let re = f.slice(spec, axis: 1, 0..<bins), im = f.slice(spec, axis: 1, bins..<(2 * bins))
        let power = f.add(f.mul(re, re), f.mul(im, im))

        func hz2mel(_ x: Double) -> Double { x >= 1000 ? 15 + log(x / 1000) / (log(6.4) / 27) : x / (200.0 / 3) }
        func mel2hz(_ m: Double) -> Double { m >= 15 ? 1000 * exp(log(6.4) / 27 * (m - 15)) : m * 200.0 / 3 }
        let top = sampleRate / 2, m0 = hz2mel(0), m1 = hz2mel(top)
        let edge = (0..<(M + 2)).map { mel2hz(m0 + (m1 - m0) * Double($0) / Double(M + 1)) }
        var fb = [Float](repeating: 0, count: M * bins)
        for b in 0..<M {
            let norm = 2.0 / (edge[b + 2] - edge[b])
            for k in 0..<bins {
                let hz = top * Double(k) / Double(bins - 1)
                let v = min((hz - edge[b]) / (edge[b + 1] - edge[b]), (edge[b + 2] - hz) / (edge[b + 2] - edge[b + 1]))
                if v > 0 { fb[b * bins + k] = Float(v * norm * 4096) }
            }
        }
        let melspec = f.conv(power, f.floats(fb, [M, bins, 1, 1]), bias: f.floats([Float](repeating: 1.0 / 4096, count: M), [M]))
        let logmel = f.unary(.log, melspec)

        let n = f.reduce(.sum, mask, axes: [3])
        let mean = f.mul(f.reduce(.mean, f.mul(logmel, mask), axes: [3]), f.div(f.scalar(Float(N)), n))
        let centred = f.sub(logmel, mean)
        let d = f.mul(centred, mask)
        let variance = f.mul(f.reduce(.mean, f.mul(d, d), axes: [3]), f.div(f.scalar(Float(N)), f.sub(n, f.scalar(1))))
        f.output(f.div(centred, f.add(f.unary(.sqrt, variance), f.scalar(1e-5))), "mel")
        return Program(f)
    }
}
#endif
