// Text encoders and their heads (Clips, Emo, Gist, Redact, Toxic).
#if canImport(Darwin)

public struct TextInterface: Sendable {
    /// Token ids and their mask, both [batch, tokens].
    public var ids: String = "ids", mask: String = "mask"
    public var maskType: DType = .int32
    public var batch: Int = 1
    /// Tokens per row; nil: the function's own.
    public var tokens: Int? = nil
    /// Take the token table's rows [batch, tokens, width] under this name instead of ids (the SDK looks them up).
    public var embeddings: String? = nil
    /// Redact supplies position ids and an all-zero segment tensor. Its token table already includes segment zero.
    var bertInputs = false
    /// Functions that can use Core ML's fused attention on the Neural Engine.
    var fusedAttention: Set<String> = []
    /// The n-gram bag's inputs, by the file's names, take these names.
    public var renames: [String: String] = [:]
    public var outputType: DType = .fp16
    /// Keep a width-1 output's width axis ([batch, 1]); the kernels' runner returns [batch].
    public var keepUnitWidth = false
    /// How the products' weights are written.
    public var weights: WeightForm = .file
    public init() {}
}

public enum TextFamily {
    /// Gist pools token rows in Swift. Only the two projections after the concatenation run in Core ML.
    static func pooledHead(_ a: Antk) throws -> Program {
        guard a.family == 3 else { throw AntkError("expected a text encoder") }
        let t = try Trunk(a)
        guard t.L == 0, t.ops.map({ $0[0] }) == [1, 7, 8, 2, 2], t.ops[3][3] == 4, t.ops[4][3] == 2,
              t.ops[3][4] == t.ops[4][5] else { throw AntkError("unexpected pooled text head") }
        let f = Function("main")
        let x = f.input("features", [1, t.ops[3][5]], .fp16)
        let h = try t.linear(f, x, "op3", rows: t.ops[3][4], cols: t.ops[3][5])
        let logits = try t.linear(f, f.relu(h), "op4", rows: t.ops[4][4], cols: t.ops[4][5])
        f.output(f.sigmoid(logits), "topic_probs")
        return Program(f)
    }

    /// Every function of the file as one model (a multifunction model when there are several), or only `functions`.
    public static func lower(_ a: Antk, interface io: TextInterface = TextInterface(), functions only: [String]? = nil) throws -> Program {
        guard a.family == 3 else { throw AntkError("not a text file (family \(a.family))") }
        let t = try Trunk(a)
        t.weights = io.weights
        let program = Program()
        for fn in t.functions where only?.contains(fn.name) ?? true {
            program.add(try t.lower(fn, io))
        }
        return program
    }

    struct Fn {
        let name: String, tokens: Int, firstOp: Int, ops: Int, extra: String?, extraWidth: Int, firstOutput: Int, outputs: Int
    }

    /// On iOS and macOS 27, Redact takes seconds to reopen with a separate attention mask.
    /// One extra coordinate adds the key bias inside the dot product. Core ML divides by
    /// sqrt(D + 1), so multiply both parts of the query by that factor.
    struct BiasedAttention {
        let query, key: Value
        let gain: Float
        let H, T, D: Int

        init(_ f: Function, _ bias: Value, H: Int, T: Int, D: Int, scale: Float) {
            (self.H, self.T, self.D) = (H, T, D)
            let root = Float(D + 1).squareRoot()
            gain = root * scale
            query = f.floats(Array(repeating: root, count: H * T), [H, T, 1])
            key = f.mul(f.floats(Array(repeating: 1, count: H), [H, 1, 1]), f.reshape(bias, [1, T, 1]))
        }

        func apply(_ f: Function, _ projections: [Value]) -> Value {
            let heads = projections.map { f.transpose(f.reshape($0, [T, H, D]), [1, 0, 2]) }
            let q = f.concat([f.mul(heads[0], gain), query], axis: 2)
            let k = f.concat([heads[1], key], axis: 2)
            // The CPU path needs all three head widths to match. Discard the extra value.
            let v = f.concat([heads[2], query], axis: 2)
            let context = f.slice(f.attention(q, k, v), axis: 2, 0..<D)
            return f.reshape(f.transpose(context, [1, 0, 2]), [1, T, H * D])
        }
    }

    final class Trunk {
        let a: Antk
        let L: Int, W: Int, H: Int, FF: Int, V: Int, P: Int
        let pad: Int?, first: Int, preLN: Bool, hasPositions: Bool, hasEmbedNorm: Bool
        let eps: Float, scale: Float
        let names: [String], functions: [Fn], ops: [[Int]], outputs: [[Int]]
        var weights: WeightForm = .file
        /// Constants every function shares.
        var cache: [String: Constant] = [:]

        init(_ a: Antk) throws {
            self.a = a
            let s = try a.shape()
            guard s.count >= 9, s[1] > 0 else { throw AntkError("invalid text encoder shape") }
            (L, W, H, FF, V, P) = (s[0], s[1], s[2], s[3], s[4], s[5])
            pad = s[6] < 0 ? nil : s[6]
            first = s[7]
            preLN = s[8] == 1
            hasPositions = s.count < 15 || s[13] == 1
            hasEmbedNorm = s.count < 15 || s[14] == 1
            let params = try a.floats("params")
            guard params.count >= 2 else { throw AntkError("missing text encoder parameters") }
            eps = params[0]; scale = params[1]
            names = try a.names("names")
            ops = try a.records("ops", fields: 8)
            outputs = try a.records("outputs", fields: 4)
            let names = self.names
            functions = try a.records("functions", fields: 8).map {
                guard names.indices.contains($0[0]), $0[4] < 0 || names.indices.contains($0[4]) else { throw AntkError("invalid function name") }
                return Fn(name: names[$0[0]], tokens: $0[1], firstOp: $0[2], ops: $0[3], extra: $0[4] >= 0 ? names[$0[4]] : nil, extraWidth: $0[5],
                   firstOutput: $0[6], outputs: $0[7])
            }
        }

        func constant(_ key: String, _ make: () throws -> Constant) rethrows -> Constant {
            if let c = cache[key] { return c }
            let c = try make()
            cache[key] = c
            return c
        }
        func vector(_ f: Function, _ name: String, _ n: Int) throws -> Value {
            f.constant(try constant(name) { Constant(.floats(try a.floats(name, n)), TensorType([n], .fp16)) })
        }
        func matrix(_ f: Function, _ name: String, rows: Int, cols: Int) throws -> Value {
            f.constant(try constant("\(name)#\(rows)x\(cols)") {
                try a.blockMatrix(name, rows: rows, cols: cols)
            })
        }
        /// A product's weights: per row when the interface asks.
        func weight(_ name: String, rows: Int, cols: Int) throws -> Constant {
            try constant("\(name)#\(rows)x\(cols)") {
                try a.blockMatrix(name, rows: rows, cols: cols).as(weights)
            }
        }
        func linear(_ f: Function, _ x: Value, _ name: String, rows: Int, cols: Int, bias: Bool = true, exact: Bool = false) throws -> Value {
            let w = try weight(name, rows: rows, cols: cols)
            if exact { w.exact = true }
            return f.linear(x, f.constant(w), bias: bias ? try vector(f, name + ".b", rows) : nil)
        }
        func norm(_ f: Function, _ x: Value, _ name: String, bias: Bool = true) throws -> Value {
            f.layerNorm(x, axes: [-1 + f.shape(x).count], gamma: try vector(f, name + ".w", W), beta: bias ? try vector(f, name + ".b", W) : nil, eps: eps)
        }

        func lower(_ fn: Fn, _ io: TextInterface) throws -> Function {
            let f = Function(fn.name)
            let B = io.batch, T = io.tokens ?? fn.tokens, D = H > 0 ? W / H : 0
            func rename(_ n: String) -> String { io.renames[n] ?? n }

            // The kept tokens, and a finite key bias for the others.
            let keep = f.cast(f.input(io.mask, [B, T], io.maskType), f.compute)
            let maskBias = f.mul(f.add(keep, -1), 10000)

            var states: Value? = nil
            var ids: Value? = nil
            if L == 0 {
                let i = f.input(io.ids, [B, T], .int32)
                ids = i
                states = f.gather(try tokenTable(f), i)
            } else {
                var x: Value
                if let e = io.embeddings {
                    x = f.cast(f.input(e, [B, T, W], .fp16), f.compute)
                } else {
                    let i = f.input(io.ids, [B, T], .int32)
                    ids = i
                    x = f.gather(try tokenTable(f), i)
                    if io.bertInputs {
                        let segment = f.input("token_type_ids", [B, T], .int32)
                        let offsets = f.floats([0], [1, 1])
                        x = f.add(x, f.gather(offsets, segment))
                        let pos = f.input("position_ids", [B, T], .int32)
                        x = f.add(x, f.gather(f.floats(try a.floats("embed.positions", P * W), [P, W]), pos))
                    } else if hasPositions && !preLN { x = f.add(x, try positions(f, i, keep, B: B, T: T)) }
                }
                if hasEmbedNorm { x = try norm(f, x, "embed.norm", bias: !preLN) }
                let keyBias = f.reshape(maskBias, [B, 1, 1, T])
                x = preLN ? try preTrunk(f, x, keyBias, B: B, T: T, D: D)
                          : try postTrunk(f, x, keyBias, B: B, T: T, D: D, bertInputs: io.bertInputs, fused: io.fusedAttention.contains(fn.name))
                states = x
            }

            _ = ids
            var tensors: [Int: Value] = [:]
            var extra: Value? = nil
            if let e = fn.extra { extra = f.cast(f.input(e, [B, fn.extraWidth], .fp32), f.compute) }
            let concats = ops[fn.firstOp..<(fn.firstOp + fn.ops)].contains { $0[0] == 8 }
            var tokenTensors = Set<Int>()
            for i in fn.firstOp..<(fn.firstOp + fn.ops) {
                let r = ops[i]
                let (kind, src, out, act, rows, cols) = (r[0], r[1], r[2], r[3], r[4], r[5])
                let name = "op\(i)"
                var y: Value
                switch kind {
                case 1:  // the mean of the kept tokens' states, then the function's float input unless a concat takes it
                    guard let x = states else { throw AntkError("\(fn.name): a pool in a file without layers") }
                    let sum = f.reduce(.sum, f.mul(x, f.reshape(keep, [B, T, 1])), axes: [1])
                    let n = f.binary(.maximum, f.reduce(.sum, keep, axes: [1]), f.scalar(1))
                    y = f.div(f.reshape(sum, [B, W]), n)
                    if let e = extra, !concats { y = f.concat([y, e], axis: 1) }
                case 2, 3:  // a linear (op 3: over every token), then its activation
                    let xin: Value
                    if kind == 3 {
                        guard let x = states else { throw AntkError("\(fn.name): a token head without layers") }
                        xin = x
                    } else {
                        guard let x = tensors[src] else { throw AntkError("\(name) reads tensor \(src)") }
                        xin = x
                    }
                    y = try linear(f, xin, name, rows: rows, cols: cols)
                    switch act {
                    case 0: break
                    case 1: y = f.unary(.gelu, y)
                    case 2: y = f.sigmoid(y)
                    case 3: y = f.softmax(y, axis: -1 + f.shape(y).count)
                    case 4: y = f.relu(y)
                    default: throw AntkError("\(name): activation \(act)")
                    }
                    if kind == 3 {
                        if !io.bertInputs { y = f.mul(y, f.reshape(keep, [B, T, 1])) }
                        tokenTensors.insert(out)
                    }
                case 5:
                    y = try bag(f, r, name, B: B, rename)
                case 6:
                    guard let x = states else { throw AntkError("\(name): an attention pool without layers") }
                    y = try attentionPool(f, x, maskBias, name, prefix: r[6] >= 0 ? tensors[r[6]] : nil, B: B, T: T)
                case 7:
                    guard let x = tensors[src] else { throw AntkError("\(name) reads tensor \(src)") }
                    let n = f.reduce(.sum, f.unary(.square, x), axes: [1])
                    y = f.mul(x, f.unary(.rsqrt, f.binary(.maximum, n, f.scalar(1e-6))))
                case 8:
                    guard let x = tensors[src], let e = extra else { throw AntkError("\(name): a concat without a float input") }
                    y = f.concat([x, e], axis: 1)
                default:
                    throw AntkError("\(name): op type \(kind), which the compiler doesn't lower yet")
                }
                tensors[out] = y
            }
            for o in outputs[fn.firstOutput..<(fn.firstOutput + fn.outputs)] {
                guard var v = tensors[o[1]] else { throw AntkError("\(fn.name): output \(names[o[0]]) names tensor \(o[1])") }
                if !tokenTensors.contains(o[1]), f.shape(v).last == 1, !io.keepUnitWidth { v = f.reshape(v, [B]) }
                f.output(f.cast(v, io.outputType), rename(names[o[0]]))
            }
            return f
        }

        /// The token table.
        func tokenTable(_ f: Function) throws -> Value {
            if a.has("embed.tokens.palette") {
                return f.constant(try constant("embed.tokens") {
                    let codes = try a.values("embed.tokens.codes", UInt8.self)
                    var idx = [UInt8](repeating: 0, count: V * W)
                    for i in 0..<(V * W / 2) { idx[2 * i] = codes[i] & 0xF; idx[2 * i + 1] = codes[i] >> 4 }
                    return Constant(.palette(indices: idx, bits: 4, lut: try a.halves("embed.tokens.palette"), groups: V / 16), TensorType([V, W], .fp16))
                })
            }
            return try matrix(f, "embed.tokens", rows: (V + 3) / 4 * 4, cols: W)
        }

        /// The positions' rows.
        func positions(_ f: Function, _ ids: Value, _ keep: Value, B: Int, T: Int) throws -> Value {
            let table = f.constant(try constant("embed.positions") { Constant(.floats(try a.floats("embed.positions", P * W)), TensorType([P, W], .fp16)) })
            let index: Value
            if let pad {
                let isToken = f.sub(f.ints([1], [1]), f.cast(f.binary(.equal, ids, f.ints([Int32(pad)], [1])), .int32))
                index = f.add(f.mul(isToken, f.add(f.cumsum(isToken), f.ints([Int32(first - 1 - pad)], [1]))), f.ints([Int32(pad)], [1]))
            } else {
                index = f.ints((0..<T).map { Int32(first + $0) }, [1, T])
            }
            _ = keep
            return f.gather(table, index)
        }

        /// A single projection saves work on Redact when attention runs as separate operations.
        func qkv(_ f: Function, _ x: Value, _ name: String, bias: Bool, combined: Bool = false) throws -> [Value] {
            let c = try weight(name, rows: 3 * W, cols: W)
            let b = bias ? try a.floats(name + ".b", 3 * W) : nil
            if combined {
                let all = f.linear(x, f.constant(c), bias: b.map { f.floats($0, [3 * W]) })
                return (0..<3).map { i in f.slice(all, axis: 2, (i * W)..<((i + 1) * W)) }
            }
            return (0..<3).map { i in
                let part = f.constant(constant("\(name)#\(i)") { c.rows((i * W)..<((i + 1) * W)) })
                return f.linear(x, part, bias: b.map { f.floats(Array($0[(i * W)..<((i + 1) * W)]), [W]) })
            }
        }

        /// Attention over heads: q, k, v [B, T, W] to [B, T, W].
        func attention(_ f: Function, _ qkv: [Value], _ bias: Value, B: Int, T: Int, D: Int,
                       rope: (cos: Value, sin: Value)? = nil, fused: Bool = false) -> Value {
            let heads = qkv.map { f.reshape($0, [B, T, H, D]) }
            var q = f.transpose(heads[0], [0, 2, 1, 3]), kt: Value                         // q [B, H, T, D], k^T [B, H, D, T]
            let v = f.transpose(heads[2], [0, 2, 1, 3])
            if fused, rope == nil, scale == 1 / Float(D).squareRoot() {
                let ctx = f.attention(q, f.transpose(heads[1], [0, 2, 1, 3]), v, mask: bias)
                return f.reshape(f.transpose(ctx, [0, 2, 1, 3]), [B, T, W])
            }
            if let (c, s) = rope {
                q = f.rotary(q, cos: c, sin: s)
                kt = f.transpose(f.rotary(f.transpose(heads[1], [0, 2, 1, 3]), cos: c, sin: s), [0, 1, 3, 2])
            } else {
                kt = f.transpose(heads[1], [0, 2, 3, 1])
            }
            let scores = f.add(f.mul(f.matmul(f.mul(q, scale / 16), kt), 16), bias)
            let ctx = f.matmul(f.softmax(scores, axis: 3), v)
            return f.reshape(f.transpose(ctx, [0, 2, 1, 3]), [B, T, W])
        }

        func postTrunk(_ f: Function, _ x0: Value, _ keyBias: Value, B: Int, T: Int, D: Int, bertInputs: Bool, fused: Bool) throws -> Value {
            var x = x0
            let biased = bertInputs && fused && B == 1 ? BiasedAttention(f, keyBias, H: H, T: T, D: D, scale: scale) : nil
            for l in 0..<L {
                let p = "l\(l)."
                let projections = try qkv(f, x, p + "qkv", bias: true, combined: bertInputs && biased == nil)
                let att = biased?.apply(f, projections) ?? attention(f, projections, keyBias, B: B, T: T, D: D, fused: fused)
                x = try norm(f, f.add(x, try linear(f, att, p + "o", rows: W, cols: W)), p + "norm1")
                let up = f.unary(.gelu, try linear(f, x, p + "up", rows: FF, cols: W))
                x = try norm(f, f.add(x, try linear(f, up, p + "down", rows: W, cols: FF)), p + "norm2")
            }
            return x
        }

        /// Pre-LN layers.
        func preTrunk(_ f: Function, _ x0: Value, _ keyBias: Value, B: Int, T: Int, D: Int) throws -> Value {
            let windows = try a.values("layers.window", UInt32.self).map(Int.init)
            let invFreq = try a.floats("rope.inv_freq", D / 2)
            var cos = [Float](repeating: 0, count: T * D), sin = [Float](repeating: 0, count: T * D)
            for t in 0..<T {
                for d in 0..<(D / 2) {
                    let angle = Double(Float(t + first) * invFreq[d])
                    cos[t * D + d] = Float(Foundation.cos(angle)); cos[t * D + d + D / 2] = cos[t * D + d]
                    sin[t * D + d] = -Float(Foundation.sin(angle)); sin[t * D + d + D / 2] = Float(Foundation.sin(angle))
                }
            }
            let rope = (f.floats(cos, [1, 1, T, D]), f.floats(sin, [1, 1, T, D]))
            var banded: [Int: Value] = [:]
            func bias(_ window: Int) -> Value {
                guard window > 0, window + 1 < T else { return keyBias }
                if let b = banded[window] { return b }
                var band = [Float](repeating: 0, count: T * T)
                for i in 0..<T { for j in 0..<T where abs(i - j) > window { band[i * T + j] = -10000 } }
                let b = f.add(keyBias, f.floats(band, [1, 1, T, T]))
                banded[window] = b
                return b
            }
            var x = x0
            for l in 0..<L {
                let p = "l\(l)."
                let normed = a.has(p + "norm1.w") ? try norm(f, x, p + "norm1", bias: false) : x
                let att = attention(f, try qkv(f, normed, p + "qkv", bias: false), bias(windows[l]), B: B, T: T, D: D,
                                    rope: rope)
                x = f.add(x, try linear(f, att, p + "o", rows: W, cols: W, bias: false))
                let n2 = try norm(f, x, p + "norm2", bias: false)
                let up = try linear(f, n2, p + "up", rows: 2 * FF, cols: W, bias: false)
                let gated = f.mul(f.unary(.gelu, f.slice(up, axis: 2, 0..<FF)), f.slice(up, axis: 2, FF..<(2 * FF)))
                x = f.add(x, try linear(f, gated, p + "down", rows: W, cols: FF, bias: false, exact: true))
            }
            return try norm(f, x, "final.norm", bias: false)
        }

        /// Op 5: the n-gram bag.
        func bag(_ f: Function, _ r: [Int], _ name: String, B: Int, _ rename: (String) -> String) throws -> Value {
            let (dim, hashes, features, signed) = (r[4], r[5], r[6], r[7] == 1)
            let C = (dim + 31) / 32 * 32
            guard let scaleBytes = a.size(name + ".scales") else { throw AntkError("\(name): no table") }
            let rows = scaleBytes / 2 / (C / 32)
            let table = f.constant(try constant(name) { try a.blockMatrix(name, rows: rows, cols: dim) })
            let buckets = f.input(rename("ngram_buckets"), [B, features, hashes], .int32)
            var weight: Value? = nil
            if a.has(name + ".importance") {
                let imp = try a.floats(name + ".importance")
                let impTable = f.floats(imp, [imp.count / hashes, hashes])
                weight = f.gather(impTable, f.input(rename("ngram_importance"), [B, features], .int32))
            }
            if signed {
                let s = f.cast(f.input(rename("ngram_signs"), [B, features, hashes], .fp32), f.compute)
                weight = weight.map { f.mul($0, s) } ?? s
            }
            var rowsOut = f.gather(table, buckets)                                  // [B, F, K, dim]
            if let w = weight { rowsOut = f.mul(rowsOut, f.reshape(w, [B, features, hashes, 1])) }
            let sum = f.reshape(f.reduce(.sum, rowsOut, axes: [1, 2]), [B, dim])
            let count = f.binary(.maximum, f.cast(f.input(rename("ngram_count"), [B, 1], .fp32), f.compute), f.scalar(1))
            return f.div(sum, count)
        }

        /// Op 6: the attention pool.
        func attentionPool(_ f: Function, _ x: Value, _ maskBias: Value, _ name: String, prefix: Value?, B: Int, T: Int) throws -> Value {
            let proj = try linear(f, f.unary(.tanh, x), name, rows: W, cols: W)
            let q = try vector(f, name + ".q", W)
            let s = f.reshape(f.matmul(proj, f.reshape(q, [W, 1])), [B, T])
            let weights = f.softmax(f.add(f.mul(s, 1 / Float(W).squareRoot()), maskBias), axis: 1)
            let pooled = f.reshape(f.matmul(f.reshape(weights, [B, 1, T]), x), [B, W])
            let v = f.layerNorm(pooled, axes: [1], gamma: try vector(f, name + ".norm.w", W), beta: try vector(f, name + ".norm.b", W), eps: eps)
            return prefix.map { f.concat([$0, v], axis: 1) } ?? v
        }
    }
}

import Foundation
#endif
