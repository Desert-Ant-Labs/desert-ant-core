import Testing
@testable import PlatformSupport

struct ImageDecodingTests {
    @Test func sizesWithinTheLimitStayAsTheyAre() {
        for (w, h) in [(1, 1), (4032, 3024), (5712, 4284), (8192, 4096), (1, ImageDecoding.maxPixels)] {
            #expect(ImageDecoding.boundedSize(width: w, height: h) == (w, h), "\(w)x\(h)")
        }
    }

    /// Larger sizes shrink to the most pixels that fit, aspect kept to a pixel, never below 1 x 1. Same cases as the
    /// Kotlin SDK's PixelsTest, whose arithmetic must agree.
    @Test func largerSizesShrinkToTheLimit() {
        for (w, h) in [(40000, 40000), (8064, 6048), (8193, 4096), (1, 100_000_000), (100_000_000, 3),
                       (Int(Int32.max), Int(Int32.max)), (65536, 65536), (Int.max, 2)] {
            let (bw, bh) = ImageDecoding.boundedSize(width: w, height: h)
            #expect(bw >= 1 && bh >= 1 && bw * bh <= ImageDecoding.maxPixels, "\(w)x\(h) -> \(bw)x\(bh)")
            #expect(bw == 1 || bh == 1 || Double(bw * bh) > Double(ImageDecoding.maxPixels) * 0.999, "\(w)x\(h) -> \(bw)x\(bh)")
            if bw > 1, bh > 1 {
                #expect(abs(Double(w) / Double(h) - Double(bw) / Double(bh)) <= 2 * Double(w) / Double(h) / Double(min(bw, bh)))
            }
        }
        #expect(ImageDecoding.boundedSize(width: 40000, height: 40000) == (5792, 5792))
        #expect(ImageDecoding.boundedSize(width: 1, height: 100_000_000) == (1, ImageDecoding.maxPixels))
    }
}

#if canImport(ImageIO)
import Foundation
import ImageIO
import TestSupport

extension ImageDecodingTests {
    /// PNGs with alpha (RGBA, gray and alpha, a palette with transparency, 16-bit, low bit depths, Adam7) read as the
    /// RGB Pillow gives the models in training, byte for byte, on macOS and on iOS, whose ImageIO premultiplies them:
    /// the color as stored, alpha dropped, not composited over black.
    @Test func alphaIsIgnoredAndColorReadAsStored() throws {
        let fixtures = try ImageFixtures.alpha()
        let all = fixtures.images.map { (fixtures.width, fixtures.height, $0) } + (try ImageFixtures.pngLayouts())
        for (width, height, fixture) in all {
            let decoded = try #require(ImageDecoding.decode(try Data(contentsOf: fixture.url)), "\(fixture.url.lastPathComponent)")
            #expect(decoded.width == width && decoded.height == height)
            let rgb = stride(from: 0, to: decoded.bytes.count, by: 4).flatMap { decoded.bytes[$0..<($0 + 3)] }
            #expect(rgb == fixture.rgb, "\(fixture.url.lastPathComponent)")
            #expect(stride(from: 3, to: decoded.bytes.count, by: 4).allSatisfy { decoded.bytes[$0] == 255 })
        }
    }

    /// Damaged PNGs fall back to ImageIO or refuse, never trap: truncated anywhere, or a bit flipped in the data.
    @Test func damagedPNGsNeverTrap() throws {
        for fixture in try ImageFixtures.pngLayouts().map(\.image) + (try ImageFixtures.alpha().images) {
            let data = try Data(contentsOf: fixture.url)
            for cut in stride(from: 0, to: data.count, by: max(1, data.count / 40)) {
                _ = PNGDecoding.straightRGBA(data.prefix(cut))
                var flipped = data
                flipped[cut] ^= 0x5A
                _ = PNGDecoding.straightRGBA(flipped)
            }
        }
    }

    /// Damaged PNGs the decoder refuses, so ImageIO reads or refuses them instead: a bad filter byte, too little or too
    /// much data for the size, a bad Adler-32 or chunk CRC, a 2^31 x 2^31 header, and a size the data cannot hold.
    @Test(arguments: ["bad-filter", "short-data", "long-data", "bad-adler", "bad-crc", "huge-ihdr", "size-beyond-data"])
    func damagedPNGsAreRefused(name: String) throws {
        let url = URL(fileURLWithPath: #filePath).deletingLastPathComponent().deletingLastPathComponent()
            .appendingPathComponent("Fixtures/png-damaged/\(name).png")
        let data = try Data(contentsOf: url)
        #expect(PNGDecoding.straightRGBA(data) == nil)
        _ = ImageDecoding.decode(data)  // ImageIO's answer, whatever it is, without a trap
        for cut in [8, 16, 33, data.count / 2, data.count - 13, data.count - 1] {
            #expect(PNGDecoding.straightRGBA(data.prefix(cut)) == nil, "\(name) cut at \(cut)")
        }
    }

    /// A premultiplied image (what a renderer or a reduced decode gives) reads with its alpha divided out: within a
    /// step of the straight color wherever alpha leaves enough of it, black where alpha is 0.
    @Test func premultipliedColorIsUnpremultiplied() throws {
        let (w, h) = (4, 1)
        let alphas: [UInt8] = [255, 128, 64, 0]
        var bytes = [UInt8]()
        for a in alphas { bytes += [200, 100, 50].map { UInt8((Int($0) * Int(a) + 127) / 255) } + [a] }
        let provider = try #require(CGDataProvider(data: Data(bytes) as CFData))
        let space = try #require(CGColorSpace(name: CGColorSpace.sRGB))
        let image = try #require(CGImage(width: w, height: h, bitsPerComponent: 8, bitsPerPixel: 32, bytesPerRow: w * 4,
                                         space: space,
                                         bitmapInfo: CGBitmapInfo(rawValue: CGImageAlphaInfo.premultipliedLast.rawValue),
                                         provider: provider, decode: nil, shouldInterpolate: false, intent: .defaultIntent))
        let rgba = try #require(ImageDecoding.rgba(image))
        for (i, a) in alphas.enumerated() {
            let got = Array(rgba.bytes[(i * 4)..<(i * 4 + 3)])
            if a == 0 {
                #expect(got == [0, 0, 0])
            } else {
                let step = 255 / Int(a) + 1
                #expect(zip(got, [200, 100, 50]).allSatisfy { abs(Int($0) - $1) <= step }, "alpha \(a): \(got)")
            }
        }
    }

    /// A 24576 x 24576 PNG is 1.8GB of pixels, which ImageIO decoded whole (2.4GB as RGBA) before the SDK copied it
    /// (2.4GB more). It decodes reduced to the limit, so the footprint rises by the reduced size, about 0.3GB.
    @Test func aHugeImageDecodesReducedWithoutHoldingItWhole() throws {
        let side = 24576
        let png = ImageFixtures.blackPNG(width: side, height: side)
        let source = try #require(CGImageSourceCreateWithData(png as CFData, nil))
        let (rgba, rise) = ImageFixtures.footprintRise { () -> (width: Int, height: Int, bytes: [UInt8])? in
            guard let decoded = ImageDecoding.image(source) else { return nil }
            return ImageDecoding.rgba(decoded.image)
        }
        let image = try #require(rgba)
        #expect(image.width * image.height <= ImageDecoding.maxPixels)
        #expect(image.width == image.height && image.width >= 5700)
        #expect(image.bytes.prefix(4) == [0, 0, 0, 255])
        #expect(rise < 1 << 30, "the footprint rose \(rise >> 20)MB")
    }

    /// A small image decodes at its own size, untouched by the limit.
    @Test func aSmallImageDecodesAtItsOwnSize() throws {
        let source = try #require(CGImageSourceCreateWithData(ImageFixtures.blackPNG(width: 3000, height: 17) as CFData, nil))
        let decoded = try #require(ImageDecoding.image(source))
        #expect((decoded.image.width, decoded.image.height) == (3000, 17))
    }
}
#endif
