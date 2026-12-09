// The log-mel the network reads, computed in Swift rather than inside the
// model file, because the complex STFT doesn't export to every runtime.
// `Tests/GrooveTests` checks it against reference values
// (groove_frontend_golden.json).

#if canImport(Darwin)
import Darwin
#elseif canImport(Glibc)
import Glibc
#elseif canImport(Android)
import Android
#elseif canImport(WASILibc)
import WASILibc
#elseif canImport(CRT)
import CRT
#endif
import AudioDSP

struct Frontend: Sendable {
    struct Geometry: Sendable {
        let sampleRate: Int
        let nFFT: Int
        let hop: Int
        let mels: Int
        let logMultiplier: Float
    }

    let geometry: Geometry
    private let stft: STFT
    /// Each mel's nonzero filter weights: first bin and weights from it.
    private let filters: [(first: Int, weights: [Float])]
    private let bins: Int

    /// Frames computed per STFT call, to keep the complex spectrogram of a long
    /// song out of memory at once.
    private static let block = 1024

    init(geometry: Geometry, filterTable: [UInt8]) throws {
        self.geometry = geometry
        stft = STFT(nFFT: geometry.nFFT, hop: geometry.hop,
                    window: Window.hann(geometry.nFFT, periodic: true), center: false)
        bins = stft.bins
        let (table, mels, tableBins) = try Frontend.parseFilters(filterTable)
        guard tableBins == bins else {
            throw GrooveError.invalidModel("mel filterbank has \(tableBins) bins, the transform produces \(bins)")
        }
        guard mels == geometry.mels else { throw GrooveError.invalidModel("mel filterbank has \(mels) bands") }
        filters = (0..<mels).map { m in
            let row = Array(table[(m * tableBins)..<((m + 1) * tableBins)])
            let first = row.firstIndex { $0 != 0 } ?? 0
            let last = row.lastIndex { $0 != 0 } ?? 0
            return (first, Array(row[first...last]))
        }
    }

    /// Frames in the log-mel of `samples`: one per hop, centred.
    func frameCount(_ samples: Int) -> Int { samples / geometry.hop + 1 }

    /// `[frames * mels]` log-mel, frame-major, of mono samples at the model's
    /// rate: Hann-windowed STFT, centred with reflect padding, magnitude
    /// scaled by `1/sqrt(nFFT)`, the mel filters, then `log1p(multiplier * x)`.
    func logmel(_ samples: [Float]) -> [Float] {
        let frames = frameCount(samples.count)
        let half = geometry.nFFT / 2
        // Reflect padding needs more samples than the pad; a tiny input is
        // zero-padded to that first.
        var signal = samples
        if signal.count <= half { signal += [Float](repeating: 0, count: half + 1 - signal.count) }
        let padded = Padding.reflect(signal, pad: half)
        let scale = 1 / Float(geometry.nFFT).squareRoot()
        var out = [Float](repeating: 0, count: frames * geometry.mels)
        var start = 0
        while start < frames {
            let count = min(Frontend.block, frames - start)
            let lo = start * geometry.hop
            let hi = min(lo + (count - 1) * geometry.hop + geometry.nFFT, padded.count)
            let spectrum = stft.forwardPreferringFFT(Array(padded[lo..<hi]))
            let n = min(count, spectrum.frames)
            var magnitude = [Float](repeating: 0, count: bins)
            for f in 0..<n {
                let row = f * bins
                for k in 0..<bins {
                    let re = spectrum.re[row + k], im = spectrum.im[row + k]
                    magnitude[k] = (re * re + im * im).squareRoot() * scale
                }
                let dst = (start + f) * geometry.mels
                for (m, filter) in filters.enumerated() {
                    var energy: Float = 0
                    for (j, w) in filter.weights.enumerated() { energy += w * magnitude[filter.first + j] }
                    out[dst + m] = log1pf(geometry.logMultiplier * energy)
                }
            }
            start += count
        }
        return out
    }

    /// `uint32 mels, uint32 bins`, then `mels * bins` float32, little-endian, mel-major.
    static func parseFilters(_ bytes: [UInt8]) throws -> ([Float], Int, Int) {
        guard bytes.count >= 8 else { throw GrooveError.invalidModel("mel filterbank is truncated") }
        func u32(_ o: Int) -> Int {
            Int(UInt32(bytes[o]) | UInt32(bytes[o + 1]) << 8 | UInt32(bytes[o + 2]) << 16 | UInt32(bytes[o + 3]) << 24)
        }
        let mels = u32(0), bins = u32(4)
        guard bytes.count == 8 + 4 * mels * bins else { throw GrooveError.invalidModel("mel filterbank is the wrong size") }
        var table = [Float](repeating: 0, count: mels * bins)
        for i in 0..<(mels * bins) { table[i] = Float(bitPattern: UInt32(u32(8 + 4 * i))) }
        return (table, mels, bins)
    }
}
