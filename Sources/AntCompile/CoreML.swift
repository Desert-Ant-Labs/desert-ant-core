// Writes a `Program` as a Core ML ML Program (`.mlpackage`): the protobuf messages and the weight file. Ops are MIL's
// iOS 18 opset.
#if canImport(Darwin)
import Foundation

/// A protobuf message being written: fields in the order they're added.
struct Proto {
    var bytes: [UInt8] = []
    mutating func varint(_ value: UInt64) {
        var v = value
        while v >= 0x80 { bytes.append(UInt8(v & 0x7F) | 0x80); v >>= 7 }
        bytes.append(UInt8(v))
    }
    mutating func key(_ field: Int, _ wire: Int) { varint(UInt64(field << 3 | wire)) }
    mutating func int(_ field: Int, _ value: Int64) { key(field, 0); varint(UInt64(bitPattern: value)) }
    mutating func bytes(_ field: Int, _ data: [UInt8]) { key(field, 2); varint(UInt64(data.count)); bytes += data }
    mutating func string(_ field: Int, _ value: String) { bytes(field, Array(value.utf8)) }
    mutating func message(_ field: Int, _ m: Proto) { bytes(field, m.bytes) }
    mutating func message(_ field: Int, _ build: (inout Proto) -> Void) { var m = Proto(); build(&m); message(field, m) }
    mutating func entry(_ field: Int, _ key: String, _ value: Proto) { message(field) { $0.string(1, key); $0.message(2, value) } }
    mutating func packedVarints(_ field: Int, _ values: [Int64]) {
        var m = Proto()
        for v in values { m.varint(UInt64(bitPattern: v)) }
        bytes(field, m.bytes)
    }
    mutating func packedFloats(_ field: Int, _ values: [Float]) {
        var raw: [UInt8] = []
        raw.reserveCapacity(values.count * 4)
        for v in values { withUnsafeBytes(of: v.bitPattern.littleEndian) { raw += $0 } }
        bytes(field, raw)
    }
}

/// MIL's element types, by `MILSpec.DataType`, and MILBlob's for those a weight file holds.
enum MILType: Int64 {
    case bool = 1, string = 2, fp16 = 10, fp32 = 11, int8 = 21, int32 = 23, uint16 = 32, uint1 = 37, uint2 = 36, uint3 = 39, uint4 = 35, uint6 = 38, int4 = 25, uint8 = 31

    var blob: UInt32 {
        switch self {
        case .fp16: 1
        case .fp32: 2
        case .uint8: 3
        case .int8: 4
        case .int4: 8
        case .uint1: 9
        case .uint2: 10
        case .uint3: 12
        case .uint4: 11
        case .uint6: 13
        case .int32: 14
        default: fatalError("\(self) is not a blob type")
        }
    }
    var name: String {
        switch self {
        case .bool: "bool"
        case .fp16: "fp16"
        case .fp32: "fp32"
        case .int32: "int32"
        case .uint16: "uint16"
        default: "\(self)"
        }
    }
    init(_ d: DType) {
        switch d {
        case .fp16: self = .fp16
        case .fp32: self = .fp32
        case .int32: self = .int32
        case .bool: self = .bool
        }
    }
    static func unsigned(bits: Int) -> MILType { [1: .uint1, 2: .uint2, 3: .uint3, 4: .uint4, 6: .uint6, 8: .uint8][bits]! }
}

struct MILTensorType {
    let type: MILType
    let shape: [Int]
    var proto: Proto {
        var t = Proto()
        t.int(1, type.rawValue)
        t.int(2, Int64(shape.count))
        for d in shape { t.message(3) { dim in dim.message(1) { $0.int(1, Int64(d)) } } }
        var v = Proto()
        v.message(1, t)
        return v
    }
}

/// The weight file: a 64-byte header, then per blob a 64-byte record and its data, each aligned to 64 bytes.
final class MILBlobs {
    private(set) var data = [UInt8](repeating: 0, count: 64)
    private var count: UInt32 = 0

    func append(_ type: MILType, _ payload: UnsafeRawBufferPointer) -> UInt64 {
        while data.count % 64 != 0 { data.append(0) }
        let record = data.count
        data += [UInt8](repeating: 0, count: 64)
        write(UInt32(0xDEAD_BEEF), at: record)
        write(type.blob, at: record + 4)
        write(UInt64(payload.count), at: record + 8)
        write(UInt64(record + 64), at: record + 16)
        data += payload
        count += 1
        write(count, at: 0)
        write(UInt32(2), at: 4)
        return UInt64(record)
    }
    func append<T>(_ type: MILType, _ values: [T]) -> UInt64 { values.withUnsafeBytes { append(type, $0) } }

    private func write<T: FixedWidthInteger>(_ value: T, at offset: Int) {
        withUnsafeBytes(of: value.littleEndian) { for (i, b) in $0.enumerated() { data[offset + i] = b } }
    }
    func finish() -> [UInt8] { while data.count % 64 != 0 { data.append(0) }; return data }
}

/// Packs `bits`-bit unsigned values, the first in the low bits of the first byte.
func packBits(_ v: [UInt8], bits: Int) -> [UInt8] {
    if bits == 8 { return v }
    var out = [UInt8](repeating: 0, count: (v.count * bits + 7) / 8)
    var bit = 0
    for x in v {
        for b in 0..<bits where x >> b & 1 == 1 { out[(bit + b) / 8] |= 1 << ((bit + b) % 8) }
        bit += bits
    }
    return out
}

/// Two signed 4-bit weights per byte, low nibble first. Packing Voz a bit at a time dominates its first load.
func packInt4(_ codes: [Int8]) -> [UInt8] {
    var out = [UInt8](repeating: 0, count: (codes.count + 1) / 2)
    for i in 0..<(codes.count / 2) {
        out[i] = (UInt8(bitPattern: codes[2 * i]) & 15) | (UInt8(bitPattern: codes[2 * i + 1]) << 4)
    }
    if codes.count % 2 == 1 { out[out.count - 1] = UInt8(bitPattern: codes[codes.count - 1]) & 15 }
    return out
}

/// How weights quantized in blocks along a row are written.
public enum BlockScales: String, Sendable {
    /// As the file holds them.
    case keep
    /// Requantized to int8 with one scale per row (the largest magnitude of the row over 127).
    case perRow
    /// Expanded to fp16.
    case dense
}

public enum CoreMLWriter {
    /// The `Model` protobuf and its weight file for `program`: specification version 9 (iOS 18, macOS 15).
    public static func write(_ program: Program, blockScales: BlockScales = .dense,
                             description: String = "Compiled from an Ant Kernels file",
                             metadata: [String: String] = [:]) -> (spec: [UInt8], weights: [UInt8]) {
        let blobs = MILBlobs()
        var shared: [ObjectIdentifier: [UInt64]] = [:]
        var functions: [(Function, Proto)] = []
        for f in program.functions {
            let w = FunctionWriter(f, blobs: blobs, shared: shared, blockScales: blockScales)
            shared = w.shared
            functions.append((f, w.block()))
        }

        var mlProgram = Proto()
        mlProgram.int(1, 1)
        for (f, block) in functions {
            var fn = Proto()
            for (name, v) in f.inputs { fn.message(1) { $0.string(1, name); $0.message(2, MILTensorType(type: MILType(f.type(v).dtype), shape: f.shape(v)).proto) } }
            fn.string(2, "CoreML8")
            fn.entry(3, "CoreML8", block)
            mlProgram.entry(2, program.isMultifunction ? f.name : "main", fn)
        }

        func feature(_ name: String, _ t: TensorType) -> Proto {
            var d = Proto()
            d.string(1, name)
            d.message(3) { ft in
                ft.message(5) { a in
                    a.packedVarints(1, t.shape.map(Int64.init))
                    a.int(2, [DType.fp32: 65568, .fp16: 65552, .int32: 131104][t.dtype]!)
                }
            }
            return d
        }
        var desc = Proto()
        let first = program.functions[0]
        if !program.isMultifunction {
            for (n, v) in first.inputs { desc.message(1, feature(n, first.type(v))) }
            for (n, v) in first.outputs { desc.message(10, feature(n, first.type(v))) }
        } else {
            for f in program.functions {
                desc.message(20) { fd in
                    fd.string(1, f.name)
                    for (n, v) in f.inputs { fd.message(2, feature(n, f.type(v))) }
                    for (n, v) in f.outputs { fd.message(3, feature(n, f.type(v))) }
                }
            }
            desc.string(21, first.name)
        }
        desc.message(100) { m in
            m.string(1, description)
            for (k, v) in metadata.sorted(by: { $0.key < $1.key }) { m.message(100) { $0.string(1, k); $0.string(2, v) } }
        }

        var model = Proto()
        model.int(1, 9)
        model.message(2, desc)
        model.message(502, mlProgram)
        return (model.bytes, blobs.finish())
    }

    /// Writes `url` as an `.mlpackage`.
    public static func writePackage(_ program: Program, to url: URL, blockScales: BlockScales = .dense,
                                    metadata: [String: String] = [:]) throws {
        let (spec, weights) = write(program, blockScales: blockScales, metadata: metadata)
        let fm = FileManager.default
        try? fm.removeItem(at: url)
        let data = url.appendingPathComponent("Data/com.apple.CoreML")
        try fm.createDirectory(at: data.appendingPathComponent("weights"), withIntermediateDirectories: true)
        try Data(spec).write(to: data.appendingPathComponent("model.mlmodel"))
        try Data(weights).write(to: data.appendingPathComponent("weights/weight.bin"))
        let specID = UUID().uuidString, weightsID = UUID().uuidString
        let manifest: [String: Any] = [
            "fileFormatVersion": "1.0.0",
            "itemInfoEntries": [
                specID: ["author": "com.apple.CoreML", "description": "CoreML Model Specification", "name": "model.mlmodel",
                         "path": "com.apple.CoreML/model.mlmodel"],
                weightsID: ["author": "com.apple.CoreML", "description": "CoreML Model Weights", "name": "weights",
                            "path": "com.apple.CoreML/weights"],
            ],
            "rootModelIdentifier": specID,
        ]
        try JSONSerialization.data(withJSONObject: manifest, options: [.prettyPrinted, .sortedKeys]).write(to: url.appendingPathComponent("Manifest.json"))
    }
}

/// One function's block: every value named `v<id>`, every op in graph order.
private struct FunctionWriter {
    let f: Function
    let blobs: MILBlobs
    var ops: [Proto] = []
    var shared: [ObjectIdentifier: [UInt64]]
    let blockScales: BlockScales
    var counter = 0

    init(_ f: Function, blobs: MILBlobs, shared: [ObjectIdentifier: [UInt64]], blockScales: BlockScales) {
        self.f = f; self.blobs = blobs; self.shared = shared; self.blockScales = blockScales
        var readers: [Int: Int] = [:]
        for op in f.ops { for v in Self.operands(op) { readers[v.id, default: 0] += 1 } }
        for op in f.ops { if case .gather(let t, _, _) = op, readers[t.id] == 1 { gathered.insert(t.id) } }
        for (n, v) in f.outputs {
            if case .input = f.ops[v.id] { copies.append((n, v)) } else if renamed[v.id] == nil { renamed[v.id] = n } else { copies.append((n, v)) }
        }
        emitAll()
        for (n, v) in copies {
            var o = Proto()
            o.string(1, "identity")
            o.entry(2, "x", Self.argument(names: [name(v)]))
            o.message(3) { $0.string(1, n); $0.message(2, mt(v).proto) }
            ops.append(o)
        }
    }

    /// Outputs take their own names; a value output twice, or an input output as is, is copied by `identity`.
    var renamed: [Int: String] = [:]
    /// Constants read only as a gather's table.
    var gathered = Set<Int>()
    var copies: [(String, Value)] = []

    func name(_ v: Value) -> String {
        if case .input(let n) = f.ops[v.id] { return n }
        return renamed[v.id] ?? "v\(v.id)"
    }
    func mt(_ v: Value) -> MILTensorType { MILTensorType(type: MILType(f.type(v).dtype), shape: f.shape(v)) }

    func block() -> Proto {
        var b = Proto()
        for (n, _) in f.outputs { b.string(2, n) }
        for o in ops { b.message(3, o) }
        return b
    }

    // MARK: values and consts

    mutating func fresh() -> String { counter += 1; return "c\(counter)" }

    static func immediate(_ t: MILTensorType, _ fill: (inout Proto) -> Void) -> Proto {
        var tensor = Proto(); fill(&tensor)
        var v = Proto()
        v.message(2, t.proto)
        v.message(3) { $0.message(1, tensor) }
        return v
    }
    static func blobValue(_ t: MILTensorType, _ offset: UInt64) -> Proto {
        var v = Proto()
        v.message(2, t.proto)
        v.message(5) { $0.string(1, "@model_path/weights/weight.bin"); $0.int(2, Int64(offset)) }
        return v
    }

    /// A `const` op named `name` holding `value`.
    mutating func const(_ name: String, _ t: MILTensorType, _ value: Proto) {
        var op = Proto()
        op.string(1, "const")
        op.message(3) { $0.string(1, name); $0.message(2, t.proto) }
        op.entry(5, "name", Self.immediate(MILTensorType(type: .string, shape: [])) { $0.message(4) { $0.string(1, name) } })
        op.entry(5, "val", value)
        ops.append(op)
    }

    /// A small parameter: an int32, bool, fp32, string or int32 tensor, written inline.
    enum Param { case int(Int), ints([Int]), bool(Bool), float(Float), string(String), bools([Bool]) }
    mutating func param(_ p: Param) -> String {
        let n = fresh()
        switch p {
        case .int(let v):
            let t = MILTensorType(type: .int32, shape: [])
            const(n, t, Self.immediate(t) { $0.message(2) { $0.packedVarints(1, [Int64(v)]) } })
        case .ints(let v):
            let t = MILTensorType(type: .int32, shape: [v.count])
            const(n, t, Self.immediate(t) { $0.message(2) { $0.packedVarints(1, v.map(Int64.init)) } })
        case .bool(let v):
            let t = MILTensorType(type: .bool, shape: [])
            const(n, t, Self.immediate(t) { $0.message(3) { $0.packedVarints(1, [v ? 1 : 0]) } })
        case .bools(let v):
            let t = MILTensorType(type: .bool, shape: [v.count])
            const(n, t, Self.immediate(t) { $0.message(3) { $0.packedVarints(1, v.map { $0 ? 1 : 0 }) } })
        case .float(let v):
            let t = MILTensorType(type: .fp32, shape: [])
            const(n, t, Self.immediate(t) { $0.message(1) { $0.packedFloats(1, [v]) } })
        case .string(let s):
            let t = MILTensorType(type: .string, shape: [])
            const(n, t, Self.immediate(t) { $0.message(4) { $0.string(1, s) } })
        }
        return n
    }

    /// A scalar of the dtype `like` has (ops take operands of one dtype).
    mutating func scalarLike(_ v: Float, _ like: Value) -> String {
        let n = fresh(), dt = f.type(like).dtype
        if dt == .fp16 {
            let t = MILTensorType(type: .fp16, shape: [])
            let bits = Half.bits(v)
            const(n, t, Self.immediate(t) { $0.message(7) { $0.bytes(1, [UInt8(bits & 0xFF), UInt8(bits >> 8)]) } })
        } else {
            let t = MILTensorType(type: .fp32, shape: [])
            const(n, t, Self.immediate(t) { $0.message(1) { $0.packedFloats(1, [v]) } })
        }
        return n
    }

    mutating func emitConstant(_ v: Value, _ c: Constant) {
        let t = mt(v), id = ObjectIdentifier(c)
        switch c.payload {
        case .floats(let values):
            if c.type.count <= 16 {
                if t.type == .fp16 {
                    let bytes = values.flatMap { x -> [UInt8] in let b = Half.bits(x); return [UInt8(b & 0xFF), UInt8(b >> 8)] }
                    const(name(v), t, Self.immediate(t) { $0.message(7) { $0.bytes(1, bytes) } })
                } else {
                    const(name(v), t, Self.immediate(t) { $0.message(1) { $0.packedFloats(1, values) } })
                }
                return
            }
            let off = shared[id]?[0] ?? (t.type == .fp16 ? blobs.append(.fp16, values.map(Half.bits)) : blobs.append(.fp32, values))
            shared[id] = [off]
            const(name(v), t, Self.blobValue(t, off))
        case .ints(let values):
            const(name(v), t, Self.immediate(t) { $0.message(2) { $0.packedVarints(1, values.map(Int64.init)) } })
        case .quantized(var codes, var bits, var scales, var scaleShape):
            // Blocks along a row: per row or dense, as the options say. A gathered table keeps its blocks.
            if scaleShape.dropFirst().contains(where: { $0 > 1 }) && blockScales != .keep && !gathered.contains(v.id) {
                if blockScales == .dense {
                    let off = shared[id]?[0] ?? blobs.append(.fp16, c.dense.map(Half.bits))
                    shared[id] = [off]
                    const(name(v), t, Self.blobValue(MILTensorType(type: .fp16, shape: t.shape), off))
                    if t.type != .fp16 { fatalError("a dense fp32 weight") }
                    return
                }
                guard case .quantized(let q, let b, let s, let ss) = c.perRow().payload else { fatalError() }
                codes = q; bits = b; scales = s; scaleShape = ss
            }
            // An `exact` weight, expanded to fp16.
            if c.exact && !gathered.contains(v.id) {
                let off = shared[id]?[0] ?? blobs.append(.fp16, c.dense.map(Half.bits))
                shared[id] = [off]
                const(name(v), MILTensorType(type: .fp16, shape: t.shape), Self.blobValue(MILTensorType(type: .fp16, shape: t.shape), off))
                return
            }
            let offs = shared[id] ?? {
                let co: UInt64
                if bits == 4 {
                    co = blobs.append(.int4, packInt4(codes))
                } else {
                    co = blobs.append(.int8, codes)
                }
                return [co, blobs.append(.fp16, scales.map(Half.bits))]
            }()
            shared[id] = offs
            var op = Proto()
            op.string(1, "constexpr_blockwise_shift_scale")
            op.entry(2, "data", Self.argument(Self.blobValue(MILTensorType(type: bits == 4 ? .int4 : .int8, shape: t.shape), offs[0])))
            op.entry(2, "scale", Self.argument(Self.blobValue(MILTensorType(type: .fp16, shape: scaleShape), offs[1])))
            constexpr(op, v)
        case .palette(let indices, let bits, let lut, let groups):
            let offs = shared[id] ?? [blobs.append(.unsigned(bits: bits), packBits(indices, bits: bits)),
                                      blobs.append(.fp16, lut.map(Half.bits))]
            shared[id] = offs
            let lutShape = [groups] + [Int](repeating: 1, count: t.shape.count - 1) + [1 << bits, 1]
            var op = Proto()
            op.string(1, "constexpr_lut_to_dense")
            op.entry(2, "indices", Self.argument(Self.blobValue(MILTensorType(type: .unsigned(bits: bits), shape: t.shape), offs[0])))
            op.entry(2, "lut", Self.argument(Self.blobValue(MILTensorType(type: .fp16, shape: lutShape), offs[1])))
            constexpr(op, v)
        }
    }

    /// A constexpr op, which gives fp16: written as `v`, or cast to `v`'s dtype when that is another.
    mutating func constexpr(_ partial: Proto, _ v: Value) {
        var op = partial
        let out = mt(v).type == .fp16 ? name(v) : name(v) + "_h"
        op.message(3) { $0.string(1, out); $0.message(2, MILTensorType(type: .fp16, shape: f.shape(v)).proto) }
        op.entry(5, "name", Self.immediate(MILTensorType(type: .string, shape: [])) { $0.message(4) { $0.string(1, out) } })
        ops.append(op)
        if out != name(v) {
            let d = param(.string(MILType(f.type(v).dtype).name))
            var c = Proto()
            c.string(1, "cast")
            c.entry(2, "x", Self.argument(name: out))
            c.entry(2, "dtype", Self.argument(name: d))
            c.message(3) { $0.string(1, name(v)); $0.message(2, mt(v).proto) }
            ops.append(c)
        }
    }

    static func argument(_ value: Proto) -> Proto { var a = Proto(); a.message(1) { $0.message(2, value) }; return a }
    static func argument(name: String) -> Proto { var a = Proto(); a.message(1) { $0.string(1, name) }; return a }
    static func argument(names: [String]) -> Proto {
        var a = Proto()
        for n in names { a.message(1) { $0.string(1, n) } }
        return a
    }

    /// An op of `type` writing `out`, its inputs by parameter name (each a value's name, or several for a tuple).
    mutating func op(_ type: String, _ out: Value, _ inputs: [(String, [String])]) {
        var o = Proto()
        o.string(1, type)
        for (p, names) in inputs { o.entry(2, p, Self.argument(names: names)) }
        o.message(3) { $0.string(1, name(out)); $0.message(2, mt(out).proto) }
        ops.append(o)
    }

    /// An op writing a value of the writer's own (not in the graph), named `out`.
    mutating func op(_ type: String, named out: String, _ t: MILTensorType, _ inputs: [(String, [String])]) {
        var o = Proto()
        o.string(1, type)
        for (p, names) in inputs { o.entry(2, p, Self.argument(names: names)) }
        o.message(3) { $0.string(1, out); $0.message(2, t.proto) }
        ops.append(o)
    }

    // MARK: ops

    /// A value's elements when it is a constant.
    func constantValues(_ v: Value) -> [Float]? {
        if case .constant(let c) = f.ops[v.id] { return c.dense }
        return nil
    }

    static func operands(_ o: Op) -> [Value] {
        switch o {
        case .input, .constant: []
        case .unary(_, let x), .reshape(let x, _), .transpose(let x, _), .slice(let x, _, _, _), .reduce(_, let x, _), .softmax(let x, _),
             .pad(let x, _, _), .upsample(let x, _, _), .resize(let x, _, _), .avgPool(let x, _, _), .maxPool(let x, _, _), .cast(let x, _), .clip(let x, _, _), .cumsum(let x): [x]
        case .binary(_, let x, let y), .matmul(let x, let y, _, _), .einsum(_, let x, let y): [x, y]
        case .attention(let q, let k, let v, let mask): [q, k, v] + (mask.map { [$0] } ?? [])
        case .linear(let x, let w, let b): [x, w] + (b.map { [$0] } ?? [])
        case .conv(let x, let w, let b, _, _, _, _): [x, w] + (b.map { [$0] } ?? [])
        case .convTranspose(let x, let w, _, _): [x, w]
        case .concat(let xs, _): xs
        case .gather(let t, let i, _): [t, i]
        case .layerNorm(let x, _, let g, let b, _): [x] + [g, b].compactMap { $0 }
        case .select(let c, let a, let b): [c, a, b]
        }
    }

    mutating func emitAll() {
        // Eye's photo entry point skips a whole transformer branch that only photo_peak reads.
        var live = Set(f.outputs.map { $0.value.id })
        for i in f.ops.indices.reversed() where live.contains(i) {
            for input in Self.operands(f.ops[i]) { live.insert(input.id) }
        }
        for i in f.ops.indices where live.contains(i) { emit(Value(id: i), f.ops[i]) }
    }

    mutating func emit(_ v: Value, _ o: Op) {
        func n(_ x: Value) -> [String] { [name(x)] }
        switch o {
        case .input:
            break
        case .constant(let c):
            emitConstant(v, c)
        case .unary(let u, let x):
            switch u {
            case .gelu, .geluTanh:
                op("gelu", v, [("x", n(x)), ("mode", [param(.string(u == .gelu ? "EXACT" : "TANH_APPROXIMATION"))])])
            case .relu6:
                op("clip", v, [("x", n(x)), ("alpha", [scalarLike(0, x)]), ("beta", [scalarLike(6, x)])])
            case .rsqrt, .inverse:
                op(u.rawValue, v, [("x", n(x)), ("epsilon", [scalarLike(u == .rsqrt ? 1e-12 : 1e-12, x)])])
            case .log:
                op("log", v, [("x", n(x)), ("epsilon", [scalarLike(.leastNonzeroMagnitude, x)])])
            default:
                op(u.rawValue, v, [("x", n(x))])
            }
        case .binary(let b, let x, let y):
            let t: String = switch b {
            case .div: "real_div"
            default: b.rawValue
            }
            op(t, v, [("x", n(x)), ("y", n(y))])
        case .matmul(let x, let y, let tx, let ty):
            op("matmul", v, [("x", n(x)), ("y", n(y)), ("transpose_x", [param(.bool(tx))]), ("transpose_y", [param(.bool(ty))])])
        case .attention(let q, let k, let value, let mask):
            var inputs = [("query", n(q)), ("key", n(k)), ("value", n(value))]
            if let mask { inputs.append(("attn_mask", n(mask))) }
            op("scaled_dot_product_attention", v, inputs)
        case .einsum(let equation, let x, let y):
            op("einsum", v, [("values", [name(x), name(y)]), ("equation", [param(.string(equation))])])
        case .linear(let x, let w, let bias):
            var inputs: [(String, [String])] = [("x", n(x)), ("weight", n(w))]
            if let bias { inputs.append(("bias", n(bias))) }
            op("linear", v, inputs)
        case .conv(let x, let w, let bias, let strides, let pads, let dilations, let groups):
            var inputs: [(String, [String])] = [("x", n(x)), ("weight", n(w)), ("strides", [param(.ints(strides))]),
                                                ("pad_type", [param(.string("custom"))]), ("pad", [param(.ints(pads))]),
                                                ("dilations", [param(.ints(dilations))]), ("groups", [param(.int(groups))])]
            if let bias { inputs.append(("bias", n(bias))) }
            op("conv", v, inputs)
        case .convTranspose(let x, let w, let strides, let groups):
            op("conv_transpose", v, [("x", n(x)), ("weight", n(w)), ("strides", [param(.ints(strides))]),
                                     ("pad_type", [param(.string("custom"))]), ("pad", [param(.ints([0, 0, 0, 0]))]),
                                     ("dilations", [param(.ints([1, 1]))]), ("groups", [param(.int(groups))]),
                                     ("output_shape", [param(.ints(f.shape(v)))])])
        case .reshape(let x, let s):
            op("reshape", v, [("x", n(x)), ("shape", [param(.ints(s))])])
        case .transpose(let x, let perm):
            op("transpose", v, [("x", n(x)), ("perm", [param(.ints(perm))])])
        case .slice(let x, let begin, let end, let strides):
            op("slice_by_index", v, [("x", n(x)), ("begin", [param(.ints(begin))]), ("end", [param(.ints(end))]),
                                     ("stride", [param(.ints(strides))])])
        case .concat(let xs, let axis):
            op("concat", v, [("values", xs.map(name)), ("axis", [param(.int(axis))]), ("interleave", [param(.bool(false))])])
        case .gather(let table, let indices, let axis):
            // Indices into a table of up to 65536 rows as uint16.
            var idx = n(indices)
            if f.shape(table)[axis] <= 65536 && f.type(indices).dtype == .int32 && f.type(table).dtype == .fp16 {
                let u = name(v) + "_u16"
                op("cast", named: u, MILTensorType(type: .uint16, shape: f.shape(indices)), [("x", idx), ("dtype", [param(.string("uint16"))])])
                idx = [u]
            }
            op("gather", v, [("x", n(table)), ("indices", idx), ("axis", [param(.int(axis))]),
                             ("batch_dims", [param(.int(0))]), ("validate_indices", [param(.bool(false))])])
        case .reduce(let r, let x, let axes):
            op("reduce_\(r.rawValue)", v, [("x", n(x)), ("axes", [param(.ints(axes))]), ("keep_dims", [param(.bool(true))])])
        case .softmax(let x, let axis):
            op("softmax", v, [("x", n(x)), ("axis", [param(.int(axis))])])
        case .layerNorm(let x, let axes, let gamma, let beta, let eps)
            where axes == [1] && f.shape(x).count == 4 && gamma != nil && beta != nil && constantValues(gamma!) != nil:
            // Over the channels of NCHW: layer_norm, then the affine part as a batch norm (whose gamma takes back its
            // sqrt(1 + eps)).
            let C = f.shape(x)[1]
            let tmp = name(v) + "_n"
            var o = Proto()
            o.string(1, "layer_norm")
            o.entry(2, "x", Self.argument(names: [name(x)]))
            o.entry(2, "axes", Self.argument(names: [param(.ints([1]))]))
            o.entry(2, "epsilon", Self.argument(names: [scalarLike(eps, x)]))
            o.message(3) { $0.string(1, tmp); $0.message(2, mt(v).proto) }
            ops.append(o)
            let g = constantValues(gamma!)!.map { $0 * (1 + eps).squareRoot() }
            func vec(_ values: [Float]) -> String {
                let n = fresh(), t = MILTensorType(type: mt(x).type, shape: [C])
                if t.type == .fp16 {
                    const(n, t, Self.blobValue(t, blobs.append(.fp16, values.map(Half.bits))))
                } else {
                    const(n, t, Self.blobValue(t, blobs.append(.fp32, values)))
                }
                return n
            }
            let mean = vec([Float](repeating: 0, count: C)), variance = vec([Float](repeating: 1, count: C))
            let gn = vec(g), bn = vec(constantValues(beta!)!)
            var bnOp = Proto()
            bnOp.string(1, "batch_norm")
            for (k, n) in [("x", tmp), ("mean", mean), ("variance", variance), ("gamma", gn), ("beta", bn), ("epsilon", scalarLike(eps, x))] {
                bnOp.entry(2, k, Self.argument(names: [n]))
            }
            bnOp.message(3) { $0.string(1, name(v)); $0.message(2, mt(v).proto) }
            ops.append(bnOp)
        case .layerNorm(let x, let axes, let gamma, let beta, let eps):
            var inputs: [(String, [String])] = [("x", n(x)), ("axes", [param(.ints(axes))]), ("epsilon", [scalarLike(eps, x)])]
            if let gamma { inputs.append(("gamma", n(gamma))) }
            if let beta { inputs.append(("beta", n(beta))) }
            op("layer_norm", v, inputs)
        case .pad(let x, let p, let value):
            op("pad", v, [("x", n(x)), ("pad", [param(.ints(p.flatMap { [$0.0, $0.1] }))]), ("mode", [param(.string("constant"))]),
                          ("constant_val", [scalarLike(value, x)])])
        case .upsample(let x, let h, let w):
            op("upsample_nearest_neighbor", v, [("x", n(x)), ("scale_factor_height", [param(.int(h))]), ("scale_factor_width", [param(.int(w))])])
        case .resize(let x, let h, let w):
            op("resize_bilinear", v, [("x", n(x)), ("target_size_height", [param(.int(h))]), ("target_size_width", [param(.int(w))]),
                                      ("sampling_mode", [param(.string("UNALIGN_CORNERS"))])])
        case .avgPool(let x, let kernel, let strides):
            op("avg_pool", v, [("x", n(x)), ("kernel_sizes", [param(.ints(kernel))]), ("strides", [param(.ints(strides))]),
                               ("pad_type", [param(.string("valid"))]), ("pad", [param(.ints([0, 0, 0, 0]))]),
                               ("exclude_padding_from_average", [param(.bool(false))]),
                               ("ceil_mode", [param(.bool(false))])])
        case .maxPool(let x, let kernel, let strides):
            op("max_pool", v, [("x", n(x)), ("kernel_sizes", [param(.ints(kernel))]), ("strides", [param(.ints(strides))]),
                               ("pad_type", [param(.string("valid"))]), ("pad", [param(.ints([0, 0, 0, 0]))]), ("ceil_mode", [param(.bool(false))])])
        case .cast(let x, let d):
            op("cast", v, [("x", n(x)), ("dtype", [param(.string(MILType(d).name))])])
        case .select(let c, let a, let b):
            op("select", v, [("cond", n(c)), ("a", n(a)), ("b", n(b))])
        case .cumsum(let x):
            op("cumsum", v, [("x", n(x)), ("axis", [param(.int(f.shape(x).count - 1))]), ("exclusive", [param(.bool(false))]),
                             ("reverse", [param(.bool(false))])])
        case .clip(let x, let lo, let hi):
            op("clip", v, [("x", n(x)), ("alpha", [scalarLike(lo, x)]), ("beta", [scalarLike(hi, x)])])
        }
    }
}

#endif
