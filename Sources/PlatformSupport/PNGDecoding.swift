// PNGs with alpha, decoded to the straight color they store. iOS's ImageIO premultiplies a PNG's color as it decodes
// (and labels a palette image's premultiplied pixels straight), which loses the color under every pixel that isn't
// opaque, so Apple platforms read these files here, as Pillow does, and give the bytes macOS's ImageIO and Android's
// straight decode give. Everything else (an opaque PNG, other formats) goes through ImageIO.

#if canImport(Compression)
import Compression
import Foundation

package enum PNGDecoding {
    /// RGBA8 of a PNG that has an alpha channel or a transparency chunk: color as stored (16-bit samples by their
    /// high byte, gray replicated, a palette looked up), alpha 255, like Pillow's `convert("RGB")`. Nil for data that
    /// isn't such a PNG, is damaged, or has more than `limit` pixels (ImageIO reduces those as it decodes).
    package static func straightRGBA(_ data: Data, limit: Int = ImageDecoding.maxPixels) -> (width: Int, height: Int, bytes: [UInt8])? {
        // Chunks are read in place: a file that isn't a PNG with alpha costs no copy.
        var width = 0, height = 0, depth = 0, color = -1, interlace = 0
        var palette: [UInt8] = [], hasTRNS = false, idatRanges: [Range<Int>] = [], chunks: [Range<Int>] = []
        let parsed = data.withUnsafeBytes { (bytes: UnsafeRawBufferPointer) -> Bool in
            guard bytes.count > 8, bytes[0..<8].elementsEqual([0x89, 0x50, 0x4E, 0x47, 0x0D, 0x0A, 0x1A, 0x0A]) else { return false }
            func be32(_ i: Int) -> Int { Int(bytes[i]) << 24 | Int(bytes[i + 1]) << 16 | Int(bytes[i + 2]) << 8 | Int(bytes[i + 3]) }
            var at = 8
            while at + 12 <= bytes.count {
                let length = be32(at), type = String(decoding: bytes[(at + 4)..<(at + 8)], as: UTF8.self), body = at + 8
                guard length >= 0, body + length + 4 <= bytes.count else { return false }
                chunks.append((at + 4)..<(body + length))  // type and data, which the CRC after them covers
                switch type {
                case "IHDR":
                    guard length >= 13 else { return false }
                    width = be32(body); height = be32(body + 4)
                    depth = Int(bytes[body + 8]); color = Int(bytes[body + 9]); interlace = Int(bytes[body + 12])
                case "PLTE": palette = Array(bytes[body..<(body + length)])
                case "tRNS": hasTRNS = true
                case "IDAT": idatRanges.append(body..<(body + length))
                case "IEND": return true
                default: break
                }
                at = body + length + 4
            }
            return true
        }
        guard parsed else { return nil }
        // Only images with alpha come here; an opaque one decodes the same through ImageIO everywhere.
        guard color == 4 || color == 6 || hasTRNS else { return nil }
        guard width > 0, height > 0, interlace <= 1 else { return nil }
        let (area, wide) = width.multipliedReportingOverflow(by: height)
        guard !wide, area <= limit else { return nil }
        // A chunk whose CRC doesn't match is a damaged file, as Pillow reads it: ImageIO gets it instead.
        let intact = data.withUnsafeBytes { (bytes: UnsafeRawBufferPointer) -> Bool in
            chunks.allSatisfy { r in
                let stored = UInt32(bytes[r.upperBound]) << 24 | UInt32(bytes[r.upperBound + 1]) << 16
                    | UInt32(bytes[r.upperBound + 2]) << 8 | UInt32(bytes[r.upperBound + 3])
                return crc32(UnsafeRawBufferPointer(rebasing: bytes[r])) == stored
            }
        }
        guard intact else { return nil }
        var idat = [UInt8]()
        idat.reserveCapacity(idatRanges.reduce(0) { $0 + $1.count })
        for r in idatRanges { idat.append(contentsOf: data[(data.startIndex + r.lowerBound)..<(data.startIndex + r.upperBound)]) }
        let channels: Int
        switch (color, depth) {
        case (0, 1), (0, 2), (0, 4), (0, 8), (0, 16), (3, 1), (3, 2), (3, 4), (3, 8): channels = 1
        case (2, 8), (2, 16): channels = 3
        case (4, 8), (4, 16): channels = 2
        case (6, 8), (6, 16): channels = 4
        default: return nil
        }
        if color == 3 { guard !palette.isEmpty, palette.count % 3 == 0 else { return nil } }
        let bitsPerPixel = channels * depth, step = max(1, bitsPerPixel / 8)

        // Adam7's passes, or the one image: (x0, y0, dx, dy).
        let passes = interlace == 1
            ? [(0, 0, 8, 8), (4, 0, 8, 8), (0, 4, 4, 8), (2, 0, 4, 4), (0, 2, 2, 4), (1, 0, 2, 2), (0, 1, 1, 2)]
            : [(0, 0, 1, 1)]
        var expected = 0
        var shapes: [(w: Int, h: Int, rowBytes: Int)] = []
        for (x0, y0, dx, dy) in passes {
            let w = width > x0 ? (width - x0 + dx - 1) / dx : 0, h = height > y0 ? (height - y0 + dy - 1) / dy : 0
            let rowBytes = (w * bitsPerPixel + 7) / 8
            shapes.append((w, h, rowBytes))
            if w > 0, h > 0 { expected += h * (1 + rowBytes) }
        }
        // The zlib stream's 2-byte header, then raw deflate, which the Compression framework inflates.
        // Deflate expands at most 1032 to 1, so a size the data cannot hold is a damaged file, refused before the
        // buffer for it is made.
        guard idat.count > 2, idat[0] & 0x0F == 8, expected / 1032 <= idat.count else { return nil }
        var raw = [UInt8](repeating: 0, count: expected + 1)
        let inflated = idat.withUnsafeBufferPointer { src in
            raw.withUnsafeMutableBufferPointer { dst in
                compression_decode_buffer(dst.baseAddress!, dst.count, src.baseAddress! + 2, src.count - 2, nil, COMPRESSION_ZLIB)
            }
        }
        guard inflated == expected, idat.count >= 6 else { return nil }
        // zlib's Adler-32 of the inflated bytes ends the stream; a mismatch is a damaged file, as in Pillow.
        let tail = idat.suffix(4).reduce(UInt32(0)) { $0 << 8 | UInt32($1) }
        guard adler32(raw, count: expected) == tail else { return nil }

        var out = [UInt8](repeating: 255, count: width * height * 4)
        var offset = 0
        for (p, (x0, y0, dx, dy)) in passes.enumerated() {
            let (w, h, rowBytes) = shapes[p]
            guard w > 0, h > 0 else { continue }
            var previous = [UInt8](repeating: 0, count: rowBytes), row = previous
            for y in 0..<h {
                let filter = raw[offset]
                for i in 0..<rowBytes { row[i] = raw[offset + 1 + i] }
                offset += 1 + rowBytes
                guard unfilter(&row, previous: previous, filter: filter, step: step) else { return nil }
                for x in 0..<w {
                    let o = ((y0 + y * dy) * width + x0 + x * dx) * 4
                    let rgb = pixel(row, x: x, color: color, depth: depth, palette: palette)
                    out[o] = rgb.0; out[o + 1] = rgb.1; out[o + 2] = rgb.2
                }
                swap(&previous, &row)
            }
        }
        return (width, height, out)
    }

    /// Undo one row's filter in place (PNG's five, against the row before and `step` bytes back).
    private static func unfilter(_ row: inout [UInt8], previous: [UInt8], filter: UInt8, step: Int) -> Bool {
        let n = row.count
        switch filter {
        case 0: break
        case 1: for i in step..<max(step, n) { row[i] &+= row[i - step] }
        case 2: for i in 0..<n { row[i] &+= previous[i] }
        case 3:
            for i in 0..<n {
                let left = i >= step ? Int(row[i - step]) : 0
                row[i] &+= UInt8((left + Int(previous[i])) / 2)
            }
        case 4:
            for i in 0..<n {
                let a = i >= step ? Int(row[i - step]) : 0, b = Int(previous[i]), c = i >= step ? Int(previous[i - step]) : 0
                let p = a + b - c, pa = abs(p - a), pb = abs(p - b), pc = abs(p - c)
                row[i] &+= UInt8(pa <= pb && pa <= pc ? a : pb <= pc ? b : c)
            }
        default: return false
        }
        return true
    }

    /// Pixel `x` of an unfiltered row as 8-bit RGB, the way Pillow's RGB conversion reads it.
    private static func pixel(_ row: [UInt8], x: Int, color: Int, depth: Int, palette: [UInt8]) -> (UInt8, UInt8, UInt8) {
        func sample(_ index: Int) -> Int {
            switch depth {
            case 16: return Int(row[index * 2])  // the high byte
            case 8: return Int(row[index])
            default:
                let bit = index * depth, shift = 8 - depth - bit % 8
                return Int(row[bit / 8] >> UInt8(shift)) & ((1 << depth) - 1)
            }
        }
        switch color {
        case 0:
            // 16-bit gray opens in Pillow as I;16, whose RGB conversion clips the whole value to 255, not its high byte.
            let v = depth == 16 ? min(255, Int(row[x * 2]) << 8 | Int(row[x * 2 + 1])) : sample(x)
            let g = UInt8(depth >= 8 ? v : v * 255 / ((1 << depth) - 1))
            return (g, g, g)
        case 2: return (UInt8(sample(x * 3)), UInt8(sample(x * 3 + 1)), UInt8(sample(x * 3 + 2)))
        case 3:
            let i = sample(x) * 3
            guard i + 2 < palette.count else { return (0, 0, 0) }
            return (palette[i], palette[i + 1], palette[i + 2])
        case 4:
            let g = UInt8(sample(x * 2))
            return (g, g, g)
        default: return (UInt8(sample(x * 4)), UInt8(sample(x * 4 + 1)), UInt8(sample(x * 4 + 2)))
        }
    }

    private static let crcTable: [UInt32] = (0..<256).map { n in
        (0..<8).reduce(UInt32(n)) { c, _ in c & 1 != 0 ? 0xEDB8_8320 ^ (c >> 1) : c >> 1 }
    }

    private static func crc32(_ bytes: UnsafeRawBufferPointer) -> UInt32 {
        var c: UInt32 = 0xFFFF_FFFF
        crcTable.withUnsafeBufferPointer { table in
            for b in bytes { c = table[Int((c ^ UInt32(b)) & 0xFF)] ^ (c >> 8) }
        }
        return c ^ 0xFFFF_FFFF
    }

    private static func adler32(_ bytes: [UInt8], count: Int) -> UInt32 {
        var a: UInt32 = 1, b: UInt32 = 0
        var i = 0
        while i < count {
            // 5552 bytes is the most that can be summed before b may pass 2^32.
            let end = min(count, i + 5552)
            while i < end { a &+= UInt32(bytes[i]); b &+= a; i += 1 }
            a %= 65521; b %= 65521
        }
        return b << 16 | a
    }
}
#endif
