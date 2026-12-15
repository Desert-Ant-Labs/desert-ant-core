// An Ant Kernels file as the compiler reads it: its tensors, and its weights as `Constant`s that keep their quantization.
#if canImport(Darwin)
import Foundation

public struct AntkError: Error, CustomStringConvertible {
    public let description: String
    public init(_ d: String) { description = d }
}

public struct Antk {
    public let data: Data
    public let version: Int, family: Int
    public let entries: [String: (offset: Int, size: Int)]

    public init(url: URL) throws {
        let data = try Data(contentsOf: url, options: .alwaysMapped)
        guard data.count >= 24, data.prefix(4) == Data("ANTK".utf8) else { throw AntkError("\(url.lastPathComponent) is not an Ant Kernels file") }
        func u32(_ o: Int) -> Int { data.withUnsafeBytes { Int($0.loadUnaligned(fromByteOffset: o, as: UInt32.self)) } }
        func u64(_ o: Int) -> Int? { data.withUnsafeBytes { Int(exactly: $0.loadUnaligned(fromByteOffset: o, as: UInt64.self)) } }
        var p = 24, table: [String: (Int, Int)] = [:]
        for _ in 0..<u32(16) {
            guard p + 2 <= data.count else { throw AntkError("the table runs past the file") }
            let n = data.withUnsafeBytes { Int($0.loadUnaligned(fromByteOffset: p, as: UInt16.self)) }
            guard p + 18 + n <= data.count else { throw AntkError("the table runs past the file") }
            let name = String(decoding: data[(p + 2)..<(p + 2 + n)], as: UTF8.self)
            guard let o = u64(p + 2 + n), let s = u64(p + 10 + n), o <= data.count, s <= data.count - o else {
                throw AntkError("\(name) lies outside the file")
            }
            table[name] = (o, s)
            p += 18 + n
        }
        self.data = data; version = u32(4); family = u32(8); entries = table
    }

    public func has(_ name: String) -> Bool { entries[name] != nil }
    public func size(_ name: String) -> Int? { entries[name]?.size }

    public func values<T>(_ name: String, _: T.Type) throws -> [T] {
        guard let e = entries[name] else { throw AntkError("missing \(name)") }
        guard e.size.isMultiple(of: MemoryLayout<T>.size) else { throw AntkError("partial element in \(name)") }
        return data.withUnsafeBytes { raw in
            (0..<(e.size / MemoryLayout<T>.size)).map { raw.loadUnaligned(fromByteOffset: e.offset + $0 * MemoryLayout<T>.size, as: T.self) }
        }
    }
    public func floats(_ name: String) throws -> [Float] { try values(name, Float.self) }
    public func floats(_ name: String, _ count: Int) throws -> [Float] {
        let v = try floats(name)
        guard v.count == count else { throw AntkError("\(name) holds \(v.count) floats, not \(count)") }
        return v
    }
    public func halves(_ name: String) throws -> [Float] { try values(name, UInt16.self).map(Half.value) }
    public func i32(_ name: String) throws -> [Int] { try values(name, Int32.self).map(Int.init) }
    /// The "shape" words; 0xFFFF_FFFF reads as -1.
    public func shape() throws -> [Int] { try values("shape", UInt32.self).map { $0 == .max ? -1 : Int($0) } }
    /// Records of `fields` int32 words.
    public func records(_ name: String, fields: Int) throws -> [[Int]] {
        let v = try i32(name)
        guard v.count % fields == 0 else { throw AntkError("\(name) is not records of \(fields) words") }
        return stride(from: 0, to: v.count, by: fields).map { Array(v[$0..<($0 + fields)]) }
    }
    /// A newline-separated list.
    public func names(_ name: String) throws -> [String] {
        String(decoding: try values(name, UInt8.self), as: UTF8.self).split(separator: "\n", omittingEmptySubsequences: false).map(String.init)
    }

    // MARK: matrices

    /// A Q4 or Q8 block matrix [rows][cols].
    public func blockMatrix(_ name: String, rows: Int, cols: Int) throws -> Constant {
        guard rows > 0, cols > 0, rows <= Int.max - 3, cols <= Int.max - 31 else { throw AntkError("invalid shape for \(name)") }
        let R = (rows + 3) / 4 * 4, C = (cols + 31) / 32 * 32, nb = C / 32
        guard R <= Int.max / C else { throw AntkError("invalid shape for \(name)") }
        guard !has(name + ".cscales") else { throw AntkError("\(name) is Q8C, which the compiler doesn't read yet") }
        guard let n = size(name + ".codes") else { throw AntkError("missing \(name).codes") }
        let q8 = n == R * C
        guard q8 || n == R * C / 2 else { throw AntkError("\(name) holds \(n) code bytes for \(R)x\(C)") }
        let raw = try values(name + ".codes", UInt8.self), sc = try values(name + ".scales", UInt16.self)
        guard sc.count == R * nb else { throw AntkError("\(name).scales") }
        var codes = [Int8](repeating: 0, count: R * C), scales = [Float](repeating: 0, count: R * nb)
        for g in 0..<(R / 4) {
            for b in 0..<nb {
                for r in 0..<4 {
                    let row = (g * 4 + r) * C + b * 32
                    if q8 {
                        let base = (g * nb + b) * 128
                        for c in 0..<8 { for j in 0..<4 { codes[row + c * 4 + j] = Int8(bitPattern: raw[base + c * 16 + r * 4 + j]) } }
                    } else {
                        let base = (g * nb + b) * 64
                        for k in 0..<16 {
                            let byte = raw[base + (k / 4) * 16 + r * 4 + k % 4]
                            codes[row + k] = Int8(bitPattern: byte << 4) >> 4
                            codes[row + k + 16] = Int8(bitPattern: byte) >> 4
                        }
                    }
                    scales[(g * 4 + r) * nb + b] = Half.value(sc[(g * nb + b) * 4 + r])
                }
            }
        }
        // One scale per row when every block of a row shares it.
        let perRow = (0..<R).allSatisfy { r in (1..<nb).allSatisfy { scales[r * nb + $0] == scales[r * nb] } }
        let bits = q8 ? 8 : 4
        // The large token tables and encoder projections already fill their tiles. Keep the unpacked storage.
        if rows == R, cols == C {
            let s = perRow ? (0..<rows).map { scales[$0 * nb] } : scales
            return Constant(.quantized(codes: codes, bits: bits, scales: s, scaleShape: [rows, perRow ? 1 : nb]), TensorType([rows, cols], .fp16))
        }
        if perRow || cols % 32 == 0 {
            var kept = [Int8](repeating: 0, count: rows * cols)
            for r in 0..<rows { for c in 0..<cols { kept[r * cols + c] = codes[r * C + c] } }
            let kb = cols / 32
            let s = perRow ? (0..<rows).map { scales[$0 * nb] } : (0..<(rows * kb)).map { scales[($0 / kb) * nb + $0 % kb] }
            return Constant(.quantized(codes: kept, bits: bits, scales: s, scaleShape: [rows, perRow ? 1 : kb]), TensorType([rows, cols], .fp16))
        }
        var w = [Float](repeating: 0, count: rows * cols)
        for r in 0..<rows { for c in 0..<cols { w[r * cols + c] = Float(codes[r * C + c]) * scales[r * nb + c / 32] } }
        return Constant(.floats(w), TensorType([rows, cols], .fp16))
    }

    /// int8 rows [rows][cols] with one fp32 scale per row.
    public func rowScaled(_ name: String, scales: String, rows: Int, cols: Int) throws -> Constant {
        let codes = try values(name, Int8.self), s = try floats(scales)
        guard codes.count == rows * cols, s.count == rows else { throw AntkError("\(name) is not int8 \(rows)x\(cols) with a scale per row") }
        return Constant(.quantized(codes: codes, bits: 8, scales: s, scaleShape: [rows, 1]), TensorType([rows, cols], .fp16))
    }

    /// A palette4 matrix [rows][cols].
    public func palette4(_ name: String, rows: Int, cols: Int) throws -> Constant {
        let codes = try values(name + ".palette", UInt8.self), table = try floats(name + ".table", 16)
        guard codes.count >= rows * cols / 2 else { throw AntkError("\(name).palette holds \(codes.count) bytes for \(rows)x\(cols)") }
        var idx = [UInt8](repeating: 0, count: rows * cols)
        for e in 0..<(rows * cols / 2) { idx[2 * e] = codes[e] & 0xF; idx[2 * e + 1] = codes[e] >> 4 }
        return Constant(.palette(indices: idx, bits: 4, lut: table, groups: 1), TensorType([rows, cols], .fp16))
    }

    /// fp16 weights [rows][cols].
    public func half(_ name: String, rows: Int, cols: Int) throws -> Constant {
        let v = try halves(name)
        guard v.count == rows * cols else { throw AntkError("\(name) holds \(v.count) halves, not \(rows)x\(cols)") }
        return Constant(.floats(v), TensorType([rows, cols], .fp16))
    }
}
#endif
