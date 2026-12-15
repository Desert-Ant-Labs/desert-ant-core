// Images for the decoder tests every image model shares: PNGs with alpha and the RGB Pillow reads from them
// (Tests/Fixtures/alpha-pixels.json, which the Android tests read too), PNGs of any size made on the spot, and the
// process's memory footprint while a decode runs.

#if canImport(ImageIO)
import Foundation
#if canImport(Darwin)
import Darwin
#endif

public enum ImageFixtures {
    /// One PNG with alpha and the RGB the models were trained to see in it.
    public struct Alpha: Sendable {
        public let url: URL
        public let rgb: [UInt8]
    }

    private struct File: Decodable {
        struct Sized: Decodable { let width: Int; let height: Int; let rgb: [UInt8] }
        let width: Int
        let height: Int
        let images: [String: [UInt8]]
        let decoder: [String: Sized]
    }

    private static let directory = URL(fileURLWithPath: #filePath).deletingLastPathComponent().deletingLastPathComponent()
        .appendingPathComponent("Fixtures")

    private static func file() throws -> File {
        try JSONDecoder().decode(File.self, from: Data(contentsOf: directory.appendingPathComponent("alpha-pixels.json")))
    }

    /// The alpha fixtures, each `width` x `height`.
    public static func alpha() throws -> (width: Int, height: Int, images: [Alpha]) {
        let file = try file()
        let images = file.images.sorted { $0.key < $1.key }.map { Alpha(url: directory.appendingPathComponent($0.key), rgb: $0.value) }
        return (file.width, file.height, images)
    }

    /// PNGs with alpha in the layouts the Apple SDKs decode themselves (every row filter, 16-bit samples, low bit
    /// depths, a palette, Adam7), each with its size and the RGB Pillow reads.
    public static func pngLayouts() throws -> [(width: Int, height: Int, image: Alpha)] {
        try file().decoder.sorted { $0.key < $1.key }.map {
            ($0.value.width, $0.value.height, Alpha(url: directory.appendingPathComponent($0.key), rgb: $0.value.rgb))
        }
    }

    /// An opaque black RGB PNG of `width` x `height`, a few bytes per thousand pixels: deflate's fixed codes, one
    /// zero then copies of the byte before, so a 24576 x 24576 file (1.8GB of pixels) takes 11MB and no time to make.
    public static func blackPNG(width: Int, height: Int) -> Data {
        var png = Data([0x89, 0x50, 0x4E, 0x47, 0x0D, 0x0A, 0x1A, 0x0A])
        var ihdr = Data()
        ihdr.appendBigEndian(UInt32(width)); ihdr.appendBigEndian(UInt32(height))
        ihdr.append(contentsOf: [8, 2, 0, 0, 0])  // 8-bit RGB, deflate, no filter method, no interlace
        png.appendChunk("IHDR", ihdr)
        // Every byte of the image is zero: each row's filter byte and its pixels.
        let total = height * (1 + width * 3)
        var zlib = Data([0x78, 0x01])
        zlib.append(zeros(total))
        zlib.appendBigEndian(UInt32(total % 65521) << 16 | 1)  // Adler-32 of `total` zeros
        png.appendChunk("IDAT", zlib)
        png.appendChunk("IEND", Data())
        return png
    }

    /// A deflate stream of `count` zero bytes in one fixed-code block.
    private static func zeros(_ count: Int) -> Data {
        var out = BitWriter()
        out.write(0b011, 3)  // BFINAL, fixed codes
        out.write(0x0C, 8)  // literal 0 (code 00110000, bits reversed)
        let copies = (count - 1) / 258, rest = (count - 1) % 258
        // Length 258 (code 285, 11000101) at distance 1 (code 00000): 13 bits, reversed. Eight of them are 13 bytes,
        // so once the bits before them have passed, every group of eight writes the same 13 bytes.
        let copy: UInt64 = 0xA3
        var left = copies
        for _ in 0..<min(left, 8) { out.write(copy, 13) }
        left -= min(left, 8)
        if left >= 8 {
            let start = out.bytes.count
            for _ in 0..<8 { out.write(copy, 13) }
            let group = Array(out.bytes[start...])
            left -= 8
            out.bytes.reserveCapacity(out.bytes.count + left / 8 * 13 + 64)
            for _ in 0..<(left / 8) { out.bytes.append(contentsOf: group) }
            left %= 8
        }
        for _ in 0..<left { out.write(copy, 13) }
        for _ in 0..<rest { out.write(0x0C, 8) }
        out.write(0, 7)  // end of block
        out.flush()
        return Data(out.bytes)
    }

    private struct BitWriter {
        var bytes: [UInt8] = []
        var acc: UInt64 = 0, n = 0

        mutating func write(_ value: UInt64, _ count: Int) {
            acc |= value << n
            n += count
            while n >= 8 { bytes.append(UInt8(acc & 0xFF)); acc >>= 8; n -= 8 }
        }

        mutating func flush() { if n > 0 { bytes.append(UInt8(acc & 0xFF)); acc = 0; n = 0 } }
    }

    #if canImport(Darwin)
    /// How far the process's physical footprint rose above where it started while `body` ran, sampled every
    /// millisecond on another thread. The footprint is what the system counts against an app on iOS.
    public static func footprintRise<T>(_ body: () throws -> T) rethrows -> (value: T, rise: Int) {
        let start = footprint()
        let peak = Peak(start)
        let sampler = Thread {
            while !peak.stopped { peak.see(footprint()); usleep(1000) }
        }
        sampler.start()
        let value = try body()
        peak.see(footprint())
        peak.stop()
        return (value, peak.value - start)
    }

    private final class Peak: @unchecked Sendable {
        private let lock = NSLock()
        private var high: Int, done = false
        init(_ value: Int) { high = value }
        var value: Int { lock.withLock { high } }
        var stopped: Bool { lock.withLock { done } }
        func see(_ v: Int) { lock.withLock { high = max(high, v) } }
        func stop() { lock.withLock { done = true } }
    }

    private static func footprint() -> Int {
        var info = task_vm_info_data_t()
        var count = mach_msg_type_number_t(MemoryLayout<task_vm_info_data_t>.size / MemoryLayout<natural_t>.size)
        let result = withUnsafeMutablePointer(to: &info) {
            $0.withMemoryRebound(to: integer_t.self, capacity: Int(count)) {
                task_info(mach_task_self_, task_flavor_t(TASK_VM_INFO), $0, &count)
            }
        }
        return result == KERN_SUCCESS ? Int(info.phys_footprint) : 0
    }
    #endif
}

private extension Data {
    mutating func appendBigEndian(_ v: UInt32) { append(contentsOf: [UInt8(v >> 24), UInt8(v >> 16 & 0xFF), UInt8(v >> 8 & 0xFF), UInt8(v & 0xFF)]) }

    mutating func appendChunk(_ type: String, _ body: Data) {
        appendBigEndian(UInt32(body.count))
        let typed = Data(type.utf8) + body
        append(typed)
        appendBigEndian(crc32(typed))
    }
}

private let crcTable: [UInt32] = (0..<256).map { n in
    (0..<8).reduce(UInt32(n)) { c, _ in c & 1 != 0 ? 0xEDB8_8320 ^ (c >> 1) : c >> 1 }
}

private func crc32(_ data: Data) -> UInt32 {
    data.withUnsafeBytes { raw in
        var c: UInt32 = 0xFFFF_FFFF
        for b in raw { c = crcTable[Int((c ^ UInt32(b)) & 0xFF)] ^ (c >> 8) }
        return c ^ 0xFFFF_FFFF
    }
}
#endif
