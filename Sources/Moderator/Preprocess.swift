/// The crops the model scores, bit-exact with the evaluation pipeline
/// (moderator-training `fit_multiscale_tiles` + flips, Pillow `BILINEAR`), so an
/// image scores the same here as in the numbers the model was shipped on.
///
/// Tile 0 letterboxes the whole image onto a black square; tiles 1-3 are center
/// squares of 85%, 70% and 55% of the short side. `accurate` adds each tile's
/// mirror image. `fast` is a single center square of the full short side.
enum Preprocess {
    static let side = 384
    private static let zooms: [Double] = [0.85, 0.70, 0.55]

    /// Each crop as `side * side * 3` RGB bytes. The tiles are independent, so
    /// they resample in parallel; cancellation is checked between them.
    static func crops(_ image: ImagePixels, quality: Quality) async throws -> [[UInt8]] {
        try await measuredCrops(image, quality: quality).crops
    }

    /// The crops, and the filter taps the resampler multiplied to make them (per pixel, not per channel). The
    /// count is the resampler's work independent of the machine, so tests can bound it where a clock would flake.
    static func measuredCrops(_ image: ImagePixels, quality: Quality) async throws -> (crops: [[UInt8]], taps: Int) {
        let windows = self.windows(image, quality: quality)
        var tiles = [[UInt8]](repeating: [], count: windows.count)
        var taps = 0
        try await withThrowingTaskGroup(of: (Int, [UInt8], Int).self) { group in
            for (i, w) in windows.enumerated() {
                group.addTask {
                    try Task.checkCancellation()
                    let (tile, n) = resample(image, x0: w.x0, y0: w.y0, size: w.size)
                    return (i, tile, n)
                }
            }
            for try await (i, tile, n) in group { tiles[i] = tile; taps += n }
        }
        guard quality == .accurate else { return (tiles, taps) }
        return (tiles.flatMap { [$0, mirrored($0)] }, taps)
    }

    /// The square source windows each crop is resampled from: tile 0 is the
    /// letterbox (a window larger than the image, black outside it).
    private static func windows(_ image: ImagePixels, quality: Quality) -> [(x0: Int, y0: Int, size: Int)] {
        let w = image.width, h = image.height, short = min(w, h)
        func square(_ s: Int) -> (x0: Int, y0: Int, size: Int) { ((w - s) / 2, (h - s) / 2, s) }
        if quality == .fast { return [square(short)] }
        let long = max(w, h)
        return [(-((long - w) / 2), -((long - h) / 2), long)] + zooms.map { square(Int(Double(short) * $0)) }
    }

    private static func mirrored(_ rgb: [UInt8]) -> [UInt8] {
        var out = rgb
        for y in 0..<side {
            let row = y * side * 3
            for x in 0..<side {
                let src = row + (side - 1 - x) * 3, dst = row + x * 3
                out[dst] = rgb[src]; out[dst + 1] = rgb[src + 1]; out[dst + 2] = rgb[src + 2]
            }
        }
        return out
    }

    // MARK: Pillow bilinear resampler (libImaging/Resample.c)

    private static let precisionBits: Int32 = 32 - 8 - 2

    /// Fixed-point filter taps per output pixel: the first source index, the tap
    /// count, and `ksize` weights per pixel.
    private struct Taps {
        var start: [Int] = []
        var count: [Int] = []
        var weights: [Int32] = []
        let ksize: Int
    }

    private static func taps(inSize: Int, outSize: Int) -> Taps {
        let scale = Double(inSize) / Double(outSize)
        let filterScale = max(scale, 1)
        let support = filterScale  // bilinear support is 1
        let ss = 1 / filterScale
        let ksize = Int(support.rounded(.up)) * 2 + 1
        var t = Taps(ksize: ksize)
        t.weights = [Int32](repeating: 0, count: outSize * ksize)
        var k = [Double](repeating: 0, count: ksize)
        for xx in 0..<outSize {
            let center = (Double(xx) + 0.5) * scale
            let xmin = max(Int(center - support + 0.5), 0)
            let xmax = min(Int(center + support + 0.5), inSize) - xmin
            var total = 0.0
            for x in 0..<xmax {
                // Same operation order as Pillow, so the taps match to the bit.
                let d = abs((Double(x + xmin) - center + 0.5) * ss)
                k[x] = d < 1 ? 1 - d : 0
                total += k[x]
            }
            for x in 0..<xmax {
                let v = total != 0 ? k[x] / total : k[x]
                let fixed = v * Double(1 << precisionBits)
                t.weights[xx * ksize + x] = Int32(v < 0 ? fixed - 0.5 : fixed + 0.5)
            }
            t.start.append(xmin)
            t.count.append(xmax)
        }
        return t
    }

    @inline(__always)
    private static func clip8(_ v: Int32) -> UInt8 {
        let shifted = v >> precisionBits
        return shifted <= 0 ? 0 : shifted >= 255 ? 255 : UInt8(shifted)
    }

    /// The `size` x `size` window at (`x0`, `y0`) of `image`, resized to `side`.
    /// Pixels outside the image read as black, which is the letterbox.
    ///
    /// Pillow's two passes, horizontal then vertical, with the same integer sums. Taps that fall outside the image
    /// add nothing, so they are skipped, and each horizontal row is made only when the vertical pass reaches it and
    /// kept only while it is read: time follows the image's pixels and memory the filter's height, so a 1 x 1,000,000
    /// image costs what its pixels do, not the 384 x 1,000,000 window around it. Also returns the taps it multiplied.
    private static func resample(_ image: ImagePixels, x0: Int, y0: Int, size: Int) -> ([UInt8], Int) {
        let horizontal = taps(inSize: size, outSize: side)
        let vertical = taps(inSize: size, outSize: side)
        let half: Int32 = 1 << (precisionBits - 1)
        let ch = image.channels, w = image.width, h = image.height
        // The horizontal rows a vertical tap can still read: at most ksize at once, since windows only move down.
        let slots = vertical.ksize
        var rows = [UInt8](repeating: 0, count: slots * side * 3)
        var made = Int.min  // source rows below this one are made (or were never needed)
        var result = [UInt8](repeating: 0, count: side * side * 3)
        var taps = 0  // counted per row segment, outside the tap loops
        image.bytes.withUnsafeBufferPointer { src in
            horizontal.weights.withUnsafeBufferPointer { kh in
                vertical.weights.withUnsafeBufferPointer { kv in
                    rows.withUnsafeMutableBufferPointer { buf in
                        result.withUnsafeMutableBufferPointer { out in
                            // Source row sy (inside the image) through the horizontal pass, into its slot.
                            func makeRow(_ sy: Int) {
                                let rowBase = sy * w * ch, slot = (sy % slots) * side * 3
                                for xx in 0..<side {
                                    var s0 = half, s1 = half, s2 = half
                                    let k = xx * horizontal.ksize, left = x0 + horizontal.start[xx]
                                    let lo = max(0, -left), hi = min(horizontal.count[xx], w - left)
                                    if lo < hi {
                                        taps &+= hi - lo
                                        for x in lo..<hi {
                                            let p = rowBase + (left + x) * ch, weight = kh[k + x]
                                            s0 &+= Int32(src[p]) &* weight
                                            s1 &+= Int32(src[p + 1]) &* weight
                                            s2 &+= Int32(src[p + 2]) &* weight
                                        }
                                    }
                                    let o = slot + xx * 3
                                    buf[o] = clip8(s0); buf[o + 1] = clip8(s1); buf[o + 2] = clip8(s2)
                                }
                            }
                            for yy in 0..<side {
                                // Taps on rows outside the image read black and add nothing.
                                let top = y0 + vertical.start[yy], k = yy * vertical.ksize
                                let lo = max(0, -top), hi = min(vertical.count[yy], h - top)
                                guard lo < hi else { continue }  // black row: result stays clip8(half) = 0
                                for sy in max(made, top + lo)..<(top + hi) { makeRow(sy) }
                                made = max(made, top + hi)
                                taps &+= (hi - lo) * side
                                for xx in 0..<side {
                                    var s0 = half, s1 = half, s2 = half
                                    for y in lo..<hi {
                                        let p = ((top + y) % slots) * side * 3 + xx * 3, weight = kv[k + y]
                                        s0 &+= Int32(buf[p]) &* weight
                                        s1 &+= Int32(buf[p + 1]) &* weight
                                        s2 &+= Int32(buf[p + 2]) &* weight
                                    }
                                    let o = (yy * side + xx) * 3
                                    out[o] = clip8(s0); out[o + 1] = clip8(s1); out[o + 2] = clip8(s2)
                                }
                            }
                        }
                    }
                }
            }
        }
        return (result, taps)
    }
}
