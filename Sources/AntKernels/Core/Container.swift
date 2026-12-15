// The container every Ant Kernels file uses: a header naming the model family, then named entries, each at a multiple
// of the header's alignment. A family keeps its dimensions in the "shape" entry and its weights in a canonical layout
// that every backend repacks at load, so one file serves the CPU and any later backend.
//
//   header (24 bytes): "ANTK", u32 version (3, or 4 when a matrix is Q8C), u32 family, u32 alignment (a power of two,
//   at least 64), u32 entries, u32 0
//   table: per entry a u16 name length, the UTF-8 name, a u64 offset and a u64 size
import CAntKernels

/// The model families the container holds, each with its own runner.
public enum AntFamily: UInt32, Sendable, CaseIterable {
    case conformer = 1
    case vision = 2
    case text = 3
    case decoder = 4
    case vit = 5
    case audio = 6
    case diarizer = 7
    case enhance = 8
    case audiocnn = 9

    /// The highest family number this SDK knows; a file naming a higher one needs a newer SDK.
    public static let newest = allCases.map(\.rawValue).max()!
}

/// Why a weights file was refused: it could not be opened, its contents don't describe a model these kernels run, or it
/// needs a newer SDK.
public enum AntKernelsError: Error, Equatable, CustomStringConvertible {
    case open(String)
    case format(String)
    /// The file's container version, or the model family it holds, is newer than these kernels read.
    case newer(version: UInt32, family: UInt32)

    public var description: String {
        switch self {
        case .open(let path): "\(path) can't be opened"
        case .format(let why): why
        case .newer(let version, let family): "an Ant Kernels file of version \(version), family \(family), newer than this SDK reads"
        }
    }
}

package extension AntKernelsError {
    /// What an app shows when `file`, one of `model`'s files, needs a newer SDK than `sdk`; nil for any other error.
    func needsNewerSDK(model: String, file: String, sdk: String) -> String? {
        guard case .newer(let version, let family) = self else { return nil }
        let why = version > Container.newest
            ? "the file is version \(version), and this app has SDK \(sdk), which reads versions \(Container.version)-\(Container.newest)"
            : "the file holds model family \(family), and this app has SDK \(sdk), which doesn't run that family"
        return "\(model)'s \(file) needs a newer Desert Ant SDK: \(why). Update the SDK."
    }
}

/// A mapped weights file's named arrays, each checked to lie inside the file at its element's alignment.
package struct WeightTable {
    package let base: UnsafeRawPointer
    package let entries: [String: (offset: Int, size: Int)]

    /// Entries from `offset`: `count` records of a UInt16 name length, the name, a UInt64 offset and size.
    package init(base: UnsafeRawPointer, size: Int, offset start: Int, count: Int) throws {
        self.base = base
        var entries: [String: (offset: Int, size: Int)] = [:]
        var o = start
        func need(_ n: Int) throws { guard n >= 0, o <= size, n <= size - o else { throw AntKernelsError.format("the table runs past the file") } }
        for _ in 0..<count {
            try need(2)
            let n = Int(base.loadUnaligned(fromByteOffset: o, as: UInt16.self))
            try need(2 + n + 16)
            let name = String(decoding: UnsafeRawBufferPointer(start: base + o + 2, count: n), as: UTF8.self)
            let at = base.loadUnaligned(fromByteOffset: o + 2 + n, as: UInt64.self), bytes = base.loadUnaligned(fromByteOffset: o + 2 + n + 8, as: UInt64.self)
            guard at <= UInt64(size), bytes <= UInt64(size) - at else { throw AntKernelsError.format("\(name) lies outside the file") }
            guard entries.updateValue((Int(at), Int(bytes)), forKey: name) == nil else { throw AntKernelsError.format("\(name) appears twice") }
            o += 2 + n + 16
        }
        self.entries = entries
    }

    package func has(_ name: String) -> Bool { entries[name] != nil }
    package func size(_ name: String) -> Int? { entries[name]?.size }
    package func offset(of name: String) -> Int? { entries[name]?.offset }

    package var entryOffsets: [Int] {
        Array(Set(entries.values.map(\.offset))).sorted()
    }

    /// `name`'s bytes, which must be exactly `bytes` long and start at a multiple of `alignment`.
    package func raw(_ name: String, bytes: Int, alignment: Int) throws -> UnsafeRawPointer {
        guard let e = entries[name] else { throw AntKernelsError.format("missing \(name)") }
        guard e.size == bytes else { throw AntKernelsError.format("\(name) holds \(e.size) bytes, its shape needs \(bytes)") }
        guard e.offset % alignment == 0 else { throw AntKernelsError.format("\(name) is not aligned") }
        return base + e.offset
    }

    package func floats(_ name: String, _ count: Int) throws -> UnsafePointer<Float> {
        try raw(name, bytes: count * 4, alignment: 4).assumingMemoryBound(to: Float.self)
    }

    /// The quantized matrix `name` of `rows` x `cols`: Q4 or Q8 (.codes and fp16 .scales), or Q8C (.codes in eight-row
    /// panels and fp32 .cscales, one per row) when the file allows it, or Q6C (Q8C's with six-bit codes, 3/4 the bytes).
    func matrix(_ name: String, rows: Int, cols: Int, q8: Bool, q8c allowed: Bool = false, q6c: Bool = false) throws -> Q4Matrix {
        guard rows > 0, cols > 0, rows % 4 == 0, cols % 32 == 0 else { throw AntKernelsError.format("\(name) is \(rows)x\(cols)") }
        if has(name + ".cscales") {
            guard allowed else { throw AntKernelsError.format("\(name) is Q8C, which needs a version 4 file") }
            guard !has(name + ".scales"), rows % 8 == 0 else { throw AntKernelsError.format("\(name) is not a Q8C matrix") }
            if size(name + ".codes") == rows * cols * 3 / 4 {
                guard q6c else { throw AntKernelsError.format("\(name) is Q6C, which needs a version 5 file") }
                guard cols % 64 == 0 else { throw AntKernelsError.format("\(name) is Q6C with \(cols) columns, not a multiple of 64") }
                let codes = try raw(name + ".codes", bytes: rows * cols * 3 / 4, alignment: 16)
                var m = Q4Matrix(rows: rows, cols: cols, codes: codes.assumingMemoryBound(to: UInt8.self), scales: UnsafePointer<UInt16>(bitPattern: 2)!)
                m.q8 = true; m.q6 = true
                m.rowScales = try floats(name + ".cscales", rows)
                return m
            }
            let codes = try raw(name + ".codes", bytes: rows * cols, alignment: 16)
            let empty = UnsafePointer<UInt16>(bitPattern: 2)!
            var m = Q4Matrix(rows: rows, cols: cols, codes: codes.assumingMemoryBound(to: UInt8.self), scales: empty)
            m.q8 = true
            m.rowScales = try floats(name + ".cscales", rows)
            return m
        }
        let codes = try raw(name + ".codes", bytes: q8 ? rows * cols : rows * cols / 2, alignment: 16)
        let scales = try raw(name + ".scales", bytes: rows * (cols / 32) * 2, alignment: 2)
        var m = Q4Matrix(rows: rows, cols: cols, codes: codes.assumingMemoryBound(to: UInt8.self), scales: scales.assumingMemoryBound(to: UInt16.self))
        m.q8 = q8
        return m
    }
}

package struct Container {
    package static let version: UInt32 = 3
    /// The newest version these kernels read: 4 holds Q8C matrices, 5 Q6C ones.
    package static let newest: UInt32 = 5
    package let family: UInt32, version: UInt32
    package let table: WeightTable

    package init(base b: UnsafeRawPointer, size: Int) throws {
        func u32(_ o: Int) -> Int { Int(b.loadUnaligned(fromByteOffset: o, as: UInt32.self)) }
        guard size >= 24, u32(0) == 0x4B54_4E41 else { throw AntKernelsError.format("not an Ant Kernels file") }
        // A newer version is the app's to fix, by updating the SDK, whatever the rest of the header holds.
        let versionWord = b.loadUnaligned(fromByteOffset: 4, as: UInt32.self)
        let familyWord = b.loadUnaligned(fromByteOffset: 8, as: UInt32.self)
        if versionWord > Container.newest { throw AntKernelsError.newer(version: versionWord, family: familyWord) }
        guard u32(20) == 0 else { throw AntKernelsError.format("not an Ant Kernels file") }
        guard versionWord >= Container.version else {
            throw AntKernelsError.format("an Ant Kernels file of version \(versionWord), older than this SDK reads (\(Container.version)-\(Container.newest))")
        }
        version = versionWord
        let alignment = u32(12)
        guard alignment >= 64, alignment & (alignment - 1) == 0 else { throw AntKernelsError.format("alignment \(alignment)") }
        family = familyWord
        table = try WeightTable(base: b, size: size, offset: 24, count: u32(16))
        for (name, e) in table.entries where e.offset % alignment != 0 { throw AntKernelsError.format("\(name) is not aligned") }
    }

    /// The shape word 0xFFFF_FFFF ("none", as a text file's pad id) as `shape` returns it: compare against this, never a
    /// literal, as it is 4294967295 with a 64-bit Int and -1 on 32-bit wasm.
    package static let noneWord = Int(truncatingIfNeeded: UInt32.max)

    /// The first `count` u32s of the "shape" entry, which holds exactly that many. 0xFFFF_FFFF reads as `noneWord`; any
    /// other word past this build's Int (on 32-bit wasm) is refused.
    package func shape(_ count: Int) throws -> [Int] {
        let p = try table.raw("shape", bytes: count * 4, alignment: 4)
        return try (0..<count).map { i in
            let w = p.loadUnaligned(fromByteOffset: i * 4, as: UInt32.self)
            if w == .max { return Container.noneWord }
            guard let v = Int(exactly: w) else { throw AntKernelsError.format("shape word \(i) is \(w), past this build's integers") }
            return v
        }
    }
}

public enum AntContainer {
    /// The family the file at `path` names in its header, or nil when it is no Ant Kernels file of a version this SDK reads.
    public static func family(atPath path: String) -> UInt32? {
        guard let h = header(atPath: path), (Container.version...Container.newest).contains(h.version) else { return nil }
        return h.family
    }

    /// The version and family in the header of the Ant Kernels file at `path`, whatever its version; nil when it is none.
    public static func header(atPath path: String) -> (version: UInt32, family: UInt32)? {
        var size = 0
        guard let m = ant_map(path, &size) else { return nil }
        defer { ant_unmap(m, size) }
        let b = UnsafeRawPointer(m)
        guard size >= 24, b.loadUnaligned(as: UInt32.self) == 0x4B54_4E41 else { return nil }
        return (b.loadUnaligned(fromByteOffset: 4, as: UInt32.self), b.loadUnaligned(fromByteOffset: 8, as: UInt32.self))
    }

    /// Raw bytes of named entry `name` inside the Ant Kernels file at `path`, or nil if absent.
    public static func entryBytes(atPath path: String, name: String) -> [UInt8]? {
        var size = 0
        guard let m = ant_map(path, &size) else { return nil }
        defer { ant_unmap(m, size) }
        let b = UnsafeRawPointer(m)
        guard size >= 24, b.loadUnaligned(as: UInt32.self) == 0x4B54_4E41 else { return nil }
        let count = Int(b.loadUnaligned(fromByteOffset: 16, as: UInt32.self))
        guard let table = try? WeightTable(base: b, size: size, offset: 24, count: count),
              let entry = table.entries[name] else { return nil }
        return Array(UnsafeRawBufferPointer(start: b + entry.offset, count: entry.size))
    }

    /// The versions this SDK reads.
    public static let versions = Container.version...Container.newest
}
