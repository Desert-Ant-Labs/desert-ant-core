import Testing
@testable import Moderator

/// Crops of thin and tiny images: the same bytes as Pillow's two full passes (written out below, as the resampler
/// was before it skipped the taps outside the image), at a cost that follows the image's own pixels.
struct PreprocessBoundsTests {
    @Test(arguments: [(1, 1), (1, 2), (2, 1), (3, 5), (7, 1), (383, 384), (385, 384), (1, 3000), (3000, 1), (2, 5000),
                      (5000, 3), (17, 900), (900, 17), (640, 480)])
    func cropsMatchTheFullTwoPassResampler(size: (Int, Int)) async throws {
        let image = ModeratorTests.synthetic(width: size.0, height: size.1)
        let crops = try await Preprocess.crops(image, quality: .balanced)
        let w = size.0, h = size.1, short = min(w, h), long = max(w, h)
        let windows = [(-((long - w) / 2), -((long - h) / 2), long)]
            + [0.85, 0.70, 0.55].map { z -> (Int, Int, Int) in let s = Int(Double(short) * z); return ((w - s) / 2, (h - s) / 2, s) }
        #expect(crops == windows.map { Self.reference(image, x0: $0.0, y0: $0.1, size: $0.2) }, "\(w)x\(h)")
    }

    /// A 1 x 1,000,000 strip is 3MB of pixels; its letterbox window is 384 x 1,000,000 wide, which the full passes
    /// walked tap by tap (minutes) and buffered at 1.1GB. Counted in filter taps rather than seconds, so a loaded
    /// machine or a slow platform cannot fail it: each pass touches a source pixel through at most 3 taps per
    /// output it reaches, which bounds a tile by the image's extent, never by the window's area.
    @Test(arguments: [(1, 100_000), (100_000, 1), (2, 50_000), (640, 480), (1, 1)])
    func aThinStripCostsItsPixels(size: (Int, Int)) async throws {
        let (w, h) = size
        let image = try ImagePixels(width: w, height: h, rgb: [UInt8](repeating: 90, count: w * h * 3))
        let (crops, taps) = try await Preprocess.measuredCrops(image, quality: .accurate)
        #expect(crops.count == 8)
        let side = Preprocess.side, tiles = 4
        let perTile = 3 * h * (w + side) + 3 * side * (h + side)
        #expect(taps > 0)
        #expect(taps <= tiles * perTile, "\(w)x\(h): \(taps) taps")
    }

    /// Ten times the pixels costs ten times the taps, not a hundred.
    @Test func aStripsCostGrowsWithItsLength() async throws {
        func taps(_ h: Int) async throws -> Int {
            let image = try ImagePixels(width: 1, height: h, rgb: [UInt8](repeating: 90, count: h * 3))
            return try await Preprocess.measuredCrops(image, quality: .balanced).taps
        }
        let short = try await taps(10_000), long = try await taps(100_000)
        #expect(Double(long) / Double(short) < 11, "\(short) then \(long) taps")
    }

    /// Pillow's BILINEAR (libImaging/Resample.c) over the whole window: every tap, black outside the image.
    static func reference(_ image: ImagePixels, x0: Int, y0: Int, size: Int) -> [UInt8] {
        let side = Preprocess.side, bits: Int32 = 22, half: Int32 = 1 << 21
        func taps(_ inSize: Int) -> (start: [Int], count: [Int], weights: [Int32], ksize: Int) {
            let scale = Double(inSize) / Double(side), filterScale = max(scale, 1), support = filterScale, ss = 1 / filterScale
            let ksize = Int(support.rounded(.up)) * 2 + 1
            var start: [Int] = [], count: [Int] = [], weights = [Int32](repeating: 0, count: side * ksize)
            var k = [Double](repeating: 0, count: ksize)
            for xx in 0..<side {
                let center = (Double(xx) + 0.5) * scale
                let xmin = max(Int(center - support + 0.5), 0), xmax = min(Int(center + support + 0.5), inSize) - xmin
                var total = 0.0
                for x in 0..<xmax { let d = abs((Double(x + xmin) - center + 0.5) * ss); k[x] = d < 1 ? 1 - d : 0; total += k[x] }
                for x in 0..<xmax {
                    let v = total != 0 ? k[x] / total : k[x], fixed = v * Double(1 << bits)
                    weights[xx * ksize + x] = Int32(v < 0 ? fixed - 0.5 : fixed + 0.5)
                }
                start.append(xmin); count.append(xmax)
            }
            return (start, count, weights, ksize)
        }
        func clip(_ v: Int32) -> UInt8 { let s = v >> bits; return s <= 0 ? 0 : s >= 255 ? 255 : UInt8(s) }
        let hz = taps(size), vt = taps(size), ch = image.channels, w = image.width, h = image.height
        let rowFirst = vt.start[0], rows = vt.start[side - 1] + vt.count[side - 1] - rowFirst
        var temp = [UInt8](repeating: 0, count: rows * side * 3)
        for r in 0..<rows {
            let sy = y0 + rowFirst + r
            guard sy >= 0, sy < h else { continue }
            for xx in 0..<side {
                var s = [half, half, half]
                for x in 0..<hz.count[xx] {
                    let sx = x0 + hz.start[xx] + x
                    guard sx >= 0, sx < w else { continue }
                    for c in 0..<3 { s[c] &+= Int32(image.bytes[(sy * w + sx) * ch + c]) &* hz.weights[xx * hz.ksize + x] }
                }
                for c in 0..<3 { temp[(r * side + xx) * 3 + c] = clip(s[c]) }
            }
        }
        var out = [UInt8](repeating: 0, count: side * side * 3)
        for yy in 0..<side {
            for xx in 0..<side {
                var s = [half, half, half]
                for y in 0..<vt.count[yy] {
                    for c in 0..<3 { s[c] &+= Int32(temp[((vt.start[yy] - rowFirst + y) * side + xx) * 3 + c]) &* vt.weights[yy * vt.ksize + y] }
                }
                for c in 0..<3 { out[(yy * side + xx) * 3 + c] = clip(s[c]) }
            }
        }
        return out
    }
}
