// An image transformer file's functions on a Vulkan GPU through the image transformer ops (CAntGPU's antvit.h): the
// graph ViTModel read and checked, its weights uploaded at the file's precision (int8 codes with a row scale, or f16;
// depthwise taps, norms and biases as f32), and each function recorded once as a program over one activation buffer
// planned from the tensors' lifetimes. Activations and sums are f32, so outputs agree with the float reference rather
// than match the CPU kernels' bits; the caller self-tests it against the CPU kernels and keeps them as the fallback.
#if canImport(CAntGPU)
import CAntGPU
import CAntKernels

public final class ViTVulkan: @unchecked Sendable {
    public let model: ViTModel
    private let ctx: OpaquePointer
    /// The activation buffer every program reads and writes, and each function's tensor offsets in it (floats).
    private let acts: Int32
    private var offsets: [String: [Int]] = [:]
    private var programs: [String: Int32] = [:]

    /// A matrix on the device: int8 rows with a scale buffer, or f16 rows; `ld` the padded row length (16 inputs).
    struct GMatrix {
        let buf: Int32, format: Int32, rows: Int, cols: Int, ld: Int, scale: Int32, bias: Int32
        /// A batch's step through the codes (elements) and through the scale and bias: one matrix a branch.
        var wz = 0, bz = 0
    }
    private var trunk: [(qkv: GMatrix, o: GMatrix, up: GMatrix, down: GMatrix, norm1: Int32, norm2: Int32)] = []
    private var patch: GMatrix! = nil
    private var pool: (kv: GMatrix, o: GMatrix, up: GMatrix, down: GMatrix, q: Int32, norm: Int32)! = nil
    private var clsPositions: Int32 = -1, embedNorm: Int32 = -1, rope: Int32 = -1
    /// Each weighted op's weights by its owner's index: a matrix (CONV, MIX), f32 taps and bias (DW: [K][C] then C),
    /// a norm's scale and bias, or constant values.
    private var opMatrix: [Int: GMatrix] = [:]
    private var opFloats: [Int: Int32] = [:]
    /// Scratch the trunk and the pool share across functions.
    private var fused = false
    /// Multiply-adds a submission: a phone's driver may kill a submission that runs for seconds (an Adreno's ran 2s for
    /// a whole function), so phones start a new part once a part holds a billion (a trunk layer, 140ms on the slowest
    /// phone measured, the Adreno 810); 0, one submission a function, elsewhere. AV_CUT=n, in millions.
    private var cutMACs = 0.0, partMACs = 0.0
    /// AV_STOP=layer.step (with AV_DEVICE_LOCAL=0): every trunk ends after that layer's step (0 the first LayerNorm through
    /// 9 the down product), so scratchReport sees the scratch as that step left it.
    private var stopAt: (Int, Int)? = nil, stopped = false
    private var traced: String?
    /// The outputs, channels by pixels one after another in the function's order, where the host reads them.
    private var readback: Int32 = -1
    /// The image as given, planes [C][H][W], and each function's normalization (mul then add per channel).
    private var input: Int32 = -1
    private var norms: [String: Int32] = [:]
    private var qkv: Int32 = -1, hbuf: Int32 = -1, att: Int32 = -1, big: Int32 = -1, scores: Int32 = -1
    private var kv: Int32 = -1, psc: Int32 = -1, pu: Int32 = -1, ph: Int32 = -1, pup: Int32 = -1, attend: Int32 = -1
    /// A function's ops [s, s + P) repeated R times over the same inputs (faces_analyze's three backbones): their tensors
    /// sit R in a row, so a CONV or DW of every branch runs as one dispatch with a batch of R.
    struct Branches: Equatable { let s: Int, P: Int, R: Int }
    private var branches: [String: Branches] = [:]
    /// A function's one-pixel 1x1 CONVs on one input whose outputs only leave the function (the heads): one product,
    /// their outputs side by side in the outputs' order. Op indices; the group runs at its earliest op's place.
    private var heads: [String: [[Int]]] = [:]
    /// Weights of those batched dispatches, by the file index of the first branch's op or of a head group's earliest op.
    private var batchMatrix: [Int: GMatrix] = [:]
    private var batchTaps: [Int: (buf: Int32, wz: Int)] = [:]

    /// Opens Vulkan device `device` (GPUDevice.list's index), uploads `model`'s weights and records every function.
    /// Throws GPUError when the device can't run the ops.
    public init(model: ViTModel, device: Int) throws {
        // The Vulkan kernels run Eye's image trunk; a version 4 file (a token trunk, Ear's ops) runs on the CPU until
        // they learn it.
        guard model.version == 3 else {
            throw GPUError(code: AG_UNSUPPORTED, detail: "a version \(model.version) image transformer file, which the Vulkan path doesn't run yet")
        }
        self.model = model
        var code: Int32 = 0
        var err = [CChar](repeating: 0, count: 512)
        guard let c = av_open(Int32(device), &code, &err, 512) else { throw GPUError(code: code, detail: String(cString: err)) }
        ctx = c
        do {
            // AV_TRACE=<function>: that function's tensors all kept, in memory the host maps, for firstNonFinite.
            traced = antSetting("AV_TRACE")
            let t = try Container(base: UnsafeRawPointer(model.map), size: model.mapSize).table
            // AV_BATCH=0: every op its own dispatch, for A/B. The traced function keeps one tensor a buffer region.
            if antSetting("AV_BATCH") != "0" {
                for f in model.functions where f.name != traced {
                    let br = ViTVulkan.branches(f)
                    branches[f.name] = br
                    heads[f.name] = ViTVulkan.heads(f, branches: br) { i, o in t.size("op\(i).w") == (o.kind == .mix ? o.ow : o.cout) * o.K * 2 }
                }
            }
            let plan = try ViTVulkan.plan(model, keep: traced, branches: branches, heads: heads)
            acts = try ViTVulkan.alloc(c, plan.floats * 4, scratch: traced == nil)
            offsets = plan.offsets
            let outFloats = model.functions.map { f in f.outputs.reduce(0) { $0 + f.shapes[$1.1].h * f.shapes[$1.1].w * f.shapes[$1.1].c } }.max() ?? 1
            readback = av_readback(c, outFloats * 4)
            guard readback >= 0 else { throw GPUError(code: readback, detail: "a \(outFloats * 4)-byte readback buffer") }
            input = try ViTVulkan.alloc(c, (model.functions.map { $0.channels * $0.height * $0.width }.max() ?? 1) * 4)
            try upload(t)
            for f in model.functions { norms[f.name] = try floats(Array(f.mul.prefix(f.channels)) + Array(f.add.prefix(f.channels))) }
            for f in model.functions { programs[f.name] = try record(f) }
        } catch {
            av_close(c)
            throw error
        }
    }

    deinit { av_close(ctx) }

    public var deviceName: String { String(cString: av_device_name(ctx)) }
    public var vendor: UInt32 { av_vendor(ctx) }
    /// Bytes of device memory the weights, activations and scratch hold.
    public var allocated: UInt64 { av_allocated(ctx) }

    /// `scratch`: only the GPU touches it, so it may live where the host can't map it.
    private static func alloc(_ c: OpaquePointer, _ bytes: Int, scratch: Bool = false) throws -> Int32 {
        let b = scratch ? av_scratch(c, bytes) : av_buffer(c, bytes)
        guard b >= 0 else { throw GPUError(code: b, detail: "a \(bytes)-byte buffer") }
        return b
    }
    private func alloc(_ bytes: Int, scratch: Bool = false) throws -> Int32 { try ViTVulkan.alloc(ctx, bytes, scratch: scratch) }
    private func floats(_ v: UnsafePointer<Float>, _ n: Int) throws -> Int32 {
        let b = try alloc(n * 4)
        av_map(ctx, b).assumingMemoryBound(to: Float.self).update(from: v, count: n)
        return b
    }
    private func floats(_ v: [Float]) throws -> Int32 { try v.withUnsafeBufferPointer { try floats($0.baseAddress!, v.count) } }

    /// int8 rows [rows][cols] and a scale a row, each row padded to a multiple of 16 codes.
    private func int8(_ codes: UnsafePointer<Int8>, scales: UnsafePointer<Float>, rows: Int, cols: Int, bias: UnsafePointer<Float>?) throws -> GMatrix {
        let ld = (cols + 15) / 16 * 16
        let b = try alloc(rows * ld)
        let d = av_map(ctx, b).assumingMemoryBound(to: Int8.self)
        for r in 0..<rows { (d + r * ld).update(from: codes + r * cols, count: cols) }
        return GMatrix(buf: b, format: Int32(AV_I8), rows: rows, cols: cols, ld: ld, scale: try floats(scales, rows),
                       bias: try bias.map { try floats($0, rows) } ?? -1)
    }

    /// f16 rows [rows][cols], each padded to a multiple of 16.
    private func half(_ h: UnsafePointer<UInt16>, rows: Int, cols: Int, bias: UnsafePointer<Float>?) throws -> GMatrix {
        let ld = (cols + 15) / 16 * 16
        let b = try alloc(rows * ld * 2)
        let d = av_map(ctx, b).assumingMemoryBound(to: UInt16.self)
        for r in 0..<rows { (d + r * ld).update(from: h + r * cols, count: cols) }
        return GMatrix(buf: b, format: Int32(AV_F16), rows: rows, cols: cols, ld: ld, scale: -1, bias: try bias.map { try floats($0, rows) } ?? -1)
    }

    private func q8(_ m: Q4Matrix, bias: UnsafePointer<Float>?) throws -> GMatrix {
        let w = UnsafeMutablePointer<Int8>.allocate(capacity: m.rows * m.cols), s = UnsafeMutablePointer<Float>.allocate(capacity: m.rows)
        defer { w.deallocate(); s.deallocate() }
        m.int8Rows(into: w, scales: s)
        return try int8(w, scales: s, rows: m.rows, cols: m.cols, bias: bias)
    }

    private func matrix(_ m: ViTModel.Matrix) throws -> GMatrix {
        if let q = m.q { return try q8(q, bias: m.bias) }
        return try half(m.half!, rows: m.rows, cols: m.cols, bias: m.bias)
    }

    private func norm(_ n: Norm, _ C: Int) throws -> Int32 {
        try floats(Array(UnsafeBufferPointer(start: n.w, count: C)) + Array(UnsafeBufferPointer(start: n.b, count: C)))
    }

    private func upload(_ t: WeightTable) throws {
        let m = model
        let W = m.width, S = m.grid * m.grid + 1, P = m.patch, C = m.channels, D = W / m.heads
        for l in m.L {
            trunk.append((try matrix(l.qkv), try matrix(l.o), try matrix(l.up), try matrix(l.down), try norm(l.norm1, W), try norm(l.norm2, W)))
        }
        // The patch matrix's inputs from (channel, py, px) to the convolution's (py, px, channel).
        let pq = try t.matrix("embed.patch", rows: W, cols: C * P * P, q8: true)
        let KP = C * P * P
        let codes = UnsafeMutablePointer<Int8>.allocate(capacity: W * KP), sc = UnsafeMutablePointer<Float>.allocate(capacity: W)
        let reordered = UnsafeMutablePointer<Int8>.allocate(capacity: W * KP)
        defer { codes.deallocate(); sc.deallocate(); reordered.deallocate() }
        pq.int8Rows(into: codes, scales: sc)
        for r in 0..<W {
            for ch in 0..<C { for py in 0..<P { for px in 0..<P { reordered[r * KP + (py * P + px) * C + ch] = codes[r * KP + (ch * P + py) * P + px] } } }
        }
        patch = try int8(reordered, scales: sc, rows: W, cols: KP, bias: nil)
        // A version 3 file (the only kind init takes) has the front end, the pool and a rope table.
        clsPositions = try floats(Array(UnsafeBufferPointer(start: m.cls!, count: W)) + Array(UnsafeBufferPointer(start: m.positions!, count: S * W)))
        embedNorm = try norm(m.embedNorm!, W)
        rope = try floats(m.rope!, S * 2 * D)
        pool = (try matrix(m.poolKV!), try matrix(m.poolO!), try matrix(m.poolUp!), try matrix(m.poolDown!), try floats(m.poolQ!, W),
                try norm(m.poolNorm!, W))
        // Batched weights first: each branch's (or head's) matrix or taps one after another. An owner every reader of
        // which runs batched isn't uploaded on its own.
        var batchedOps = Set<Int>()
        for f in m.functions {
            let fi = index(of: f, 0)
            if let br = branches[f.name] {
                for j in br.s..<(br.s + br.P) where ViTVulkan.batchable(f, br, j) {
                    let members = (0..<br.R).map { j + $0 * br.P }
                    let o = f.ops[j]
                    if o.kind == .conv {
                        guard let g = try concat(t, f, members, stacked: true) else { continue }
                        batchMatrix[fi + j] = g
                    } else {
                        var block: [Float] = []
                        for u in members { block += try taps(t, f.ops[u]) }
                        batchTaps[fi + j] = (try floats(block), o.K * o.cout + o.cout)
                    }
                    for u in members { batchedOps.insert(fi + u) }
                }
            }
            for g in heads[f.name] ?? [] {
                guard let w = try concat(t, f, g, stacked: false) else { continue }
                batchMatrix[fi + g.min()!] = w
                for u in g { batchedOps.insert(fi + u) }
            }
        }
        var needed = Set<Int>()
        for f in m.functions { for (j, o) in f.ops.enumerated() where !batchedOps.contains(index(of: f, j)) { needed.insert(o.owner) } }
        // Weighted ops, once per owner, from the file's own entries.
        var longestAttend = 1
        for f in m.functions {
            for (j, o) in f.ops.enumerated() {
                if o.kind == .attend { longestAttend = max(longestAttend, o.ih * o.iw) }
                let i = index(of: f, j)
                guard o.owner == i else { continue }
                if [.conv, .mix, .dw].contains(o.kind) && !needed.contains(i) { continue }
                let wt = m.weights[i]
                switch o.kind {
                case .conv, .mix:
                    let rows = o.kind == .mix ? o.ow : o.cout
                    let bias = o.kind == .conv ? wt.b : nil
                    if t.size("op\(i).w") == rows * o.K * 2 {
                        let h = try t.raw("op\(i).w", bytes: rows * o.K * 2, alignment: 2).assumingMemoryBound(to: UInt16.self)
                        opMatrix[i] = try half(h, rows: rows, cols: o.K, bias: bias)
                    } else {
                        let q = try t.raw("op\(i).w", bytes: rows * o.K, alignment: 1).assumingMemoryBound(to: Int8.self)
                        opMatrix[i] = try int8(q, scales: try t.floats("op\(i).scales", rows), rows: rows, cols: o.K, bias: bias)
                    }
                case .dw:
                    opFloats[i] = try floats(try taps(t, o))
                case .norm:
                    opFloats[i] = try floats(Array(UnsafeBufferPointer(start: wt.v!, count: o.cin)) + Array(UnsafeBufferPointer(start: wt.b!, count: o.cin)))
                case .const:
                    opFloats[i] = try floats(wt.v!, o.oh * o.ow * o.cout)
                default: break
                }
            }
        }
        qkv = try alloc(S * 3 * W * 4, scratch: true); hbuf = try alloc(S * W * 4, scratch: true); att = try alloc(S * W * 4, scratch: true)
        big = try alloc(S * m.ff * 4, scratch: true)
        // Heads of 64 take the fused attention, the scores never stored, where it was faster: AMD on Mesa's RADV, Samsung,
        // Qualcomm, ARM. Intel, NVIDIA and AMD's own driver (ten times slower there, on the Radeon 820M) keep the three
        // steps. AV_ATTENTION=fused or split chooses for A/B.
        let vendor = av_vendor(ctx)
        let fusedFaster = (vendor == 0x1002 && av_driver_id(ctx) == 3) || [0x144d, 0x5143, 0x13b5].contains(vendor)
        fused = m.width == m.heads * 64 && (antSetting("AV_ATTENTION").map { $0 == "fused" } ?? fusedFaster)
        if let v = antSetting("AV_STOP")?.split(separator: "."), v.count == 2, let a = Int(v[0]), let b = Int(v[1]) { stopAt = (a, b) }
        let phone: Set<UInt32> = [0x5143, 0x13b5, 0x144d, 0x1010]
        cutMACs = 1e6 * Double(max(0, antSetting("AV_CUT").flatMap { Int($0) } ?? (phone.contains(vendor) ? 1000 : 0)))
        if !fused { scores = try alloc(m.heads * S * S * 4, scratch: true) }
        kv = try alloc(S * 2 * W * 4); psc = try alloc(m.poolHeads * S * 4); pu = try alloc(W * 4); ph = try alloc(W * 4); pup = try alloc(m.ff * 4)
        attend = try alloc(longestAttend * 4)
    }

    /// The op's index in the file's op table.
    private func index(of f: ViTModel.Function, _ j: Int) -> Int {
        var first = 0
        for g in model.functions { if g.name == f.name { break }; first += g.ops.count }
        return first + j
    }

    /// A DW op's f32 taps [K][C] (the file's f16 widened, or int8 times the channel's scale), then its bias [C].
    private func taps(_ t: WeightTable, _ o: ViTModel.Op) throws -> [Float] {
        let i = o.owner
        var taps = [Float](repeating: 0, count: o.K * o.cout)
        if t.size("op\(i).w") == o.K * o.cout * 2 {
            let h = try t.raw("op\(i).w", bytes: o.K * o.cout * 2, alignment: 2).assumingMemoryBound(to: UInt16.self)
            for e in 0..<taps.count { taps[e] = ant_half(h[e]) }
        } else {
            let q = try t.raw("op\(i).w", bytes: o.K * o.cout, alignment: 1).assumingMemoryBound(to: Int8.self)
            let s = try t.floats("op\(i).scales", o.cout)
            for e in 0..<taps.count { taps[e] = Float(q[e]) * s[e % o.cout] }
        }
        return taps + Array(UnsafeBufferPointer(start: model.weights[i].b!, count: o.cout))
    }

    /// The CONV ops `members`' weights in one matrix, rows padded to 16 inputs: stacked (one matrix a batch, wz and bz
    /// set) or side by side (one matrix of every member's rows). Nil when their formats differ.
    private func concat(_ t: WeightTable, _ f: ViTModel.Function, _ members: [Int], stacked: Bool) throws -> GMatrix? {
        let ops = members.map { f.ops[$0] }
        let K = ops[0].K, ld = (K + 15) / 16 * 16
        let half = ops.map { t.size("op\($0.owner).w") == $0.cout * $0.K * 2 }
        guard Set(half).count == 1, ops.allSatisfy({ $0.K == K }) else { return nil }
        let rows = ops.reduce(0) { $0 + $1.cout }
        var bias = [Float](repeating: 0, count: rows), hasBias = false
        var r = 0
        for o in ops {
            if let b = model.weights[o.owner].b { hasBias = true; for e in 0..<o.cout { bias[r + e] = b[e] } }
            r += o.cout
        }
        let bb: Int32 = hasBias ? try floats(bias) : -1
        let g: GMatrix
        if half[0] {
            let b = try alloc(rows * ld * 2)
            let d = av_map(ctx, b).assumingMemoryBound(to: UInt16.self)
            r = 0
            for o in ops {
                let h = try t.raw("op\(o.owner).w", bytes: o.cout * K * 2, alignment: 2).assumingMemoryBound(to: UInt16.self)
                for e in 0..<o.cout { (d + (r + e) * ld).update(from: h + e * K, count: K) }
                r += o.cout
            }
            g = GMatrix(buf: b, format: Int32(AV_F16), rows: rows, cols: K, ld: ld, scale: -1, bias: bb)
        } else {
            let b = try alloc(rows * ld)
            let d = av_map(ctx, b).assumingMemoryBound(to: Int8.self)
            var scales = [Float](repeating: 0, count: rows)
            r = 0
            for o in ops {
                let q = try t.raw("op\(o.owner).w", bytes: o.cout * K, alignment: 1).assumingMemoryBound(to: Int8.self)
                let s = try t.floats("op\(o.owner).scales", o.cout)
                for e in 0..<o.cout { (d + (r + e) * ld).update(from: q + e * K, count: K); scales[r + e] = s[e] }
                r += o.cout
            }
            g = GMatrix(buf: b, format: Int32(AV_I8), rows: rows, cols: K, ld: ld, scale: try floats(scales), bias: bb)
        }
        guard stacked else { return g }
        let each = ops[0].cout
        return GMatrix(buf: g.buf, format: g.format, rows: each, cols: K, ld: ld, scale: g.scale, bias: g.bias, wz: each * ld, bz: each)
    }

    static func sameShape(_ a: ViTModel.Op, _ b: ViTModel.Op) -> Bool {
        a.kind == b.kind && a.act == b.act && a.k == b.k && a.stride == b.stride && a.pad == b.pad && a.cin == b.cin && a.cout == b.cout &&
            a.ih == b.ih && a.iw == b.iw && a.oh == b.oh && a.ow == b.ow && a.K == b.K && a.dil == b.dil && a.a == b.a && a.b == b.b &&
            a.f32Inputs == b.f32Inputs && a.secondOnePixel == b.secondOnePixel && (a.second >= 0) == (b.second >= 0)
    }

    /// The first run of ops [s, s + P) that the next R - 1 runs repeat, op for op, reading the same tensors from outside
    /// the run and their own run's tensors inside it; nil when a function has none.
    static func branches(_ f: ViTModel.Function) -> Branches? {
        let ops = f.ops, n = ops.count
        for s in 0..<n {
            var P = 1
            while s + 2 * P <= n {
                func matches(_ b: Int) -> Bool {
                    for j in s..<(s + P) {
                        let o = ops[j], q = ops[j + b * P]
                        guard sameShape(o, q) else { return false }
                        func maps(_ t: Int, _ u: Int) -> Bool { t < 0 ? u < 0 : t > s && t <= s + P ? u == t + b * P : u == t }
                        guard maps(o.src, q.src), maps(o.second, q.second) else { return false }
                    }
                    return true
                }
                var R = 1
                while s + (R + 1) * P <= n && matches(R) { R += 1 }
                if R >= 2 { return Branches(s: s, P: P, R: R) }
                P += 1
            }
        }
        return nil
    }

    /// Whether branch op j runs batched: a CONV or DW whose activation the dispatch applies (softmax isn't), with a
    /// residual, when it has one, from inside the branch and the size of its output (the residual moves by y's step).
    static func batchable(_ f: ViTModel.Function, _ br: Branches, _ j: Int) -> Bool {
        let o = f.ops[j]
        guard o.kind == .conv || o.kind == .dw, o.act != 6 else { return false }
        if o.second >= 0 {
            guard o.second > br.s && o.second <= br.s + br.P, padded(f, o.second) == padded(f, j + 1) else { return false }
        }
        return true
    }

    /// Tensor t's floats in the activations, 64-float aligned.
    static func padded(_ f: ViTModel.Function, _ t: Int) -> Int { let s = f.shapes[t]; return (s.h * s.w * s.c + 63) / 64 * 64 }

    /// Groups of two or more one-pixel 1x1 CONVs outside the branches with one input, one activation and one weight
    /// format (`isHalf(owner, op)`) whose outputs no op reads and the function returns, each in the outputs' order.
    static func heads(_ f: ViTModel.Function, branches br: Branches?, isHalf: (Int, ViTModel.Op) -> Bool) -> [[Int]] {
        var readers = Set<Int>()
        for o in f.ops { readers.insert(o.src); if o.second >= 0 { readers.insert(o.second) } }
        var place: [Int: Int] = [:]
        for (k, o) in f.outputs.enumerated() where place[o.tensor] == nil { place[o.tensor] = k }
        var groups: [String: [Int]] = [:], order: [String] = []
        for (j, o) in f.ops.enumerated() {
            if let br, j >= br.s && j < br.s + br.R * br.P { continue }
            guard o.kind == .conv, o.k == 1, o.stride == 1, o.pad == 0, o.oh * o.ow == 1, o.second < 0, !readers.contains(j + 1),
                  place[j + 1] != nil else { continue }
            let key = "\(o.src) \(o.K) \(o.act == 6 ? 0 : o.act) \(isHalf(o.owner, o))"
            if groups[key] == nil { order.append(key) }
            groups[key, default: []].append(j)
        }
        return order.compactMap { k in
            let g = groups[k]!
            return g.count >= 2 ? g.sorted { place[$0 + 1]! < place[$1 + 1]! } : nil
        }
    }

    /// Each function's tensors placed in one buffer by their lifetimes: a tensor is made before its op runs (while the
    /// op's inputs live) and freed after its last reader; first fit, offsets in floats, 64-float aligned. A branch
    /// op's tensors sit in a row (R tensors of the first branch's size) and a head group's side by side; each such block
    /// is placed as one tensor, made when its first op runs and freed after its last reader.
    /// In the function `keep` names, no tensor shares memory with another, so every op's output stays readable after a
    /// run (trace); the others are planned as usual.
    static func plan(_ m: ViTModel, keep: String? = nil, branches: [String: Branches] = [:], heads: [String: [[Int]]] = [:]) throws
        -> (floats: Int, offsets: [String: [Int]])
    {
        var most = 0
        var all: [String: [Int]] = [:]
        if let keep {
            for f in m.functions where f.name == keep {
                var end = 0
                all[f.name] = f.shapes.map { s in defer { end += (s.h * s.w * s.c + 63) / 64 * 64 }; return end }
                most = max(most, end)
            }
        }
        for f in m.functions where f.name != keep {
            let (end, offsets) = layout(f, branches: branches[f.name], heads: heads[f.name] ?? [])
            most = max(most, end)
            all[f.name] = offsets
        }
        guard most > 0 else { throw AntKernelsError.format("a file with no tensors") }
        return (most, all)
    }

    /// One function's tensors placed by ``plan``: the floats the buffer needs and each tensor's offset.
    static func layout(_ f: ViTModel.Function, branches br: Branches?, heads: [[Int]]) -> (floats: Int, offsets: [Int]) {
        let n = f.ops.count
        // Each tensor's block (the tensor itself, or a branch or head block's first tensor), place in it and the
        // block's size; each op's place in time (a batched or grouped op runs at its first's) and whether it runs.
        var block = Array(0...n), rel = [Int](repeating: 0, count: n + 1), wide = (0...n).map { padded(f, $0) }
        var step = Array(0..<n), runs = [Bool](repeating: true, count: n)
        if let br {
            for b in 1..<br.R {
                for j in br.s..<(br.s + br.P) {
                    let u = j + b * br.P
                    runs[u] = false; step[u] = j; block[u + 1] = j + 1; rel[u + 1] = b * padded(f, j + 1)
                }
            }
            for j in br.s..<(br.s + br.P) { wide[j + 1] = br.R * padded(f, j + 1) }
        }
        for g in heads {
            let first = g.min()!
            var r = 0
            for j in g { runs[j] = j == first; step[j] = first; block[j + 1] = first + 1; rel[j + 1] = r; r += f.shapes[j + 1].c }
            wide[first + 1] = (r + 63) / 64 * 64
        }
        // Each block's last reader in the new order: a grouped or batched op moves to its first's step, so any reader
        // may now run last, not only the one that came last in the file.
        var last = [Int](repeating: -1, count: n + 1)
        for (j, o) in f.ops.enumerated() {
            for t in [o.src, o.second] where t >= 0 { last[block[t]] = max(last[block[t]], step[j]) }
        }
        for o in f.outputs { last[block[o.tensor]] = n }
        var free: [(Int, Int)] = []   // (offset, size), sorted by offset
        var end = 0
        var base = [Int](repeating: -1, count: n + 1)
        func take(_ t: Int) {
            let size = wide[t]
            if let k = free.firstIndex(where: { $0.1 >= size }) {
                base[t] = free[k].0
                if free[k].1 == size { free.remove(at: k) } else { free[k] = (free[k].0 + size, free[k].1 - size) }
            } else {
                // Grow from the end, joining a free run that ends there.
                if let l = free.last, l.0 + l.1 == end { base[t] = l.0; free.removeLast(); end = base[t] + size }
                else { base[t] = end; end += size }
            }
        }
        func give(_ t: Int) {
            guard base[t] >= 0 else { return }
            free.append((base[t], wide[t]))
            free.sort { $0.0 < $1.0 }
            var merged: [(Int, Int)] = []
            for r in free { if let l = merged.last, l.0 + l.1 == r.0 { merged[merged.count - 1].1 += r.1 } else { merged.append(r) } }
            free = merged
        }
        take(0)
        for j in 0..<n where runs[j] {
            take(j + 1)
            for t in 0...j where block[t] == t && last[t] == j { give(t) }
            if last[j + 1] == -1 { give(j + 1) }
        }
        return (end, (0...n).map { base[block[$0]] + rel[$0] })
    }

    private func gemm(x: Int32, xoff: Int = 0, xsr: Int, xsk: Int = 1, xz: Int = 0, m w: GMatrix, y: Int32, yoff: Int = 0, ysr: Int, ysm: Int = 1,
                      yz: Int = 0, rows: Int, act: Int = 0, res: Int32 = -1, roff: Int = 0, batch: Int = 1) {
        var d = av_gemm_desc()
        d.x = x; d.w = w.buf; d.y = y; d.bias = w.bias; d.scale = w.scale; d.res = res
        d.format = w.format
        d.M = UInt32(w.rows); d.N = UInt32(rows); d.K = UInt32(w.cols); d.batch = UInt32(batch)
        d.xoff = UInt32(xoff); d.xsr = UInt32(xsr); d.xsk = UInt32(xsk); d.xz = UInt32(xz)
        d.woff = 0; d.wsm = UInt32(w.ld); d.wsk = 1; d.wz = UInt32(w.wz); d.bz = UInt32(w.bz)
        d.yoff = UInt32(yoff); d.ysr = UInt32(ysr); d.ysm = UInt32(ysm); d.yz = UInt32(yz); d.roff = UInt32(roff)
        d.act = Int32(act); d.alpha = 1
        av_gemm(ctx, &d)
    }

    /// An f32 product of activations: Y[z] = alpha A[z] B[z]^T over `batch` heads.
    private func products(x: Int32, xoff: Int, xsr: Int, xsk: Int, xz: Int, w: Int32, woff: Int, wsm: Int, wsk: Int, wz: Int, y: Int32, yoff: Int,
                          ysr: Int, ysm: Int, yz: Int, M: Int, N: Int, K: Int, batch: Int, alpha: Float) {
        var d = av_gemm_desc()
        d.x = x; d.w = w; d.y = y; d.bias = -1; d.scale = -1; d.res = -1
        d.format = Int32(AV_F32)
        d.M = UInt32(M); d.N = UInt32(N); d.K = UInt32(K); d.batch = UInt32(batch)
        d.xoff = UInt32(xoff); d.xsr = UInt32(xsr); d.xsk = UInt32(xsk); d.xz = UInt32(xz)
        d.woff = UInt32(woff); d.wsm = UInt32(wsm); d.wsk = UInt32(wsk); d.wz = UInt32(wz)
        d.yoff = UInt32(yoff); d.ysr = UInt32(ysr); d.ysm = UInt32(ysm); d.yz = UInt32(yz)
        d.act = 0; d.alpha = alpha
        av_gemm(ctx, &d)
    }

    private func misc(_ mode: Int32, n: Int, x: Int32, xoff: Int = 0, x2: Int32 = -1, x2off: Int = 0, y: Int32, yoff: Int = 0, act: Int = 0,
                      _ q: [Int] = []) {
        var p = [UInt32](repeating: 0, count: 8)
        for (i, v) in q.enumerated() { p[i] = UInt32(v) }
        av_misc(ctx, mode, UInt32(n), x, UInt32(xoff), x2, UInt32(x2off), y, UInt32(yoff), Int32(act), p)
    }

    /// Trunk layers [first, first + count) on y [S][W] (at yoff of the activations) in place.
    private func trunk(_ y: Int32, _ yoff: Int, first: Int, count: Int) {
        let m = model, S = m.grid * m.grid + 1, W = m.width, H = m.heads, D = W / H
        let layerMACs = Double(S) * Double(4 * W * W + 2 * W * m.ff) + 2 * Double(S) * Double(S) * Double(W)
        for i in first..<(first + count) {
            let l = trunk[i]
            if stopped { return }
            part(layerMACs)
            func halt(_ step: Int) -> Bool {
                if stopAt.map({ $0.0 == i && $0.1 == step }) ?? false { stopped = true }
                return stopped
            }
            av_layer_norm(ctx, y, UInt32(yoff), UInt32(W), hbuf, 0, UInt32(W), l.norm1, 0, UInt32(W), UInt32(S), UInt32(W), m.eps)
            if halt(0) { return }
            gemm(x: hbuf, xsr: W, m: l.qkv, y: qkv, ysr: 3 * W, rows: S)
            if halt(1) { return }
            av_rope(ctx, qkv, rope, UInt32(S), UInt32(W), UInt32(H))
            if halt(2) { return }
            if fused {
                av_attention(ctx, qkv, att, UInt32(S), UInt32(W), UInt32(H), m.scale)
                if halt(3) || halt(4) || halt(5) { return }
            } else {
                products(x: qkv, xoff: 0, xsr: 3 * W, xsk: 1, xz: D, w: qkv, woff: W, wsm: 3 * W, wsk: 1, wz: D, y: scores, yoff: 0, ysr: S, ysm: 1,
                         yz: S * S, M: S, N: S, K: D, batch: H, alpha: m.scale)
                if halt(3) { return }
                av_softmax(ctx, scores, 0, UInt32(S), scores, 0, UInt32(S), UInt32(H * S), UInt32(S), 1)
                if halt(4) { return }
                products(x: scores, xoff: 0, xsr: S, xsk: 1, xz: S * S, w: qkv, woff: 2 * W, wsm: 1, wsk: 3 * W, wz: D, y: att, yoff: 0, ysr: W,
                         ysm: 1, yz: D, M: D, N: S, K: S, batch: H, alpha: 1)
                if halt(5) { return }
            }
            gemm(x: att, xsr: W, m: l.o, y: y, yoff: yoff, ysr: W, rows: S, res: y, roff: yoff)
            if halt(6) { return }
            av_layer_norm(ctx, y, UInt32(yoff), UInt32(W), hbuf, 0, UInt32(W), l.norm2, 0, UInt32(W), UInt32(S), UInt32(W), m.eps)
            if halt(7) { return }
            gemm(x: hbuf, xsr: W, m: l.up, y: big, ysr: m.ff, rows: S, act: 2)
            if halt(8) { return }
            gemm(x: big, xsr: m.ff, m: l.down, y: y, yoff: yoff, ysr: W, rows: S, res: y, roff: yoff)
            if halt(9) { return }
        }
    }

    /// Before an op of `macs` multiply-adds: a new part when the open one is full (cutMACs), then the op's count added.
    private func part(_ macs: Double) {
        guard cutMACs > 0 else { return }
        if partMACs >= cutMACs { av_cut(ctx); partMACs = 0 }
        partMACs += macs
    }

    /// Op o's multiply-adds, roughly: its products' and convolutions' (a trunk's per layer in trunk), one an output else.
    private static func macs(_ o: ViTModel.Op) -> Double {
        switch o.kind {
        case .conv, .dw: return Double(o.oh * o.ow * o.cout) * Double(o.K)
        case .mix: return Double(o.ow * o.cin) * Double(o.K)
        default: return Double(max(1, o.oh * o.ow * max(o.cout, o.cin)))
        }
    }

    /// The attention pool on x [S][W] into y [W].
    private func attentionPool(_ x: Int32, _ xoff: Int, _ y: Int32, _ yoff: Int) {
        let m = model, S = m.grid * m.grid + 1, W = m.width, PH = m.poolHeads, D = W / PH
        gemm(x: x, xoff: xoff, xsr: W, m: pool.kv, y: kv, ysr: 2 * W, rows: S)
        products(x: kv, xoff: 0, xsr: 2 * W, xsk: 1, xz: D, w: pool.q, woff: 0, wsm: 0, wsk: 1, wz: D, y: psc, yoff: 0, ysr: 1, ysm: 0, yz: S,
                 M: 1, N: S, K: D, batch: PH, alpha: 1)
        av_softmax(ctx, psc, 0, UInt32(S), psc, 0, UInt32(S), UInt32(PH), UInt32(S), 1)
        products(x: psc, xoff: 0, xsr: 0, xsk: 1, xz: S, w: kv, woff: W, wsm: 1, wsk: 2 * W, wz: D, y: pu, yoff: 0, ysr: 0, ysm: 1, yz: D,
                 M: D, N: 1, K: S, batch: PH, alpha: 1)
        gemm(x: pu, xsr: W, m: pool.o, y: y, yoff: yoff, ysr: W, rows: 1)
        av_layer_norm(ctx, y, UInt32(yoff), UInt32(W), ph, 0, UInt32(W), pool.norm, 0, UInt32(W), 1, UInt32(W), m.eps)
        gemm(x: ph, xsr: W, m: pool.up, y: pup, ysr: m.ff, rows: 1, act: 2)
        gemm(x: pup, xsr: m.ff, m: pool.down, y: y, yoff: yoff, ysr: W, rows: 1, res: y, roff: yoff)
    }

    private func record(_ f: ViTModel.Function) throws -> Int32 {
        let prog = av_begin(ctx)
        guard prog >= 0 else { throw GPUError(code: prog, detail: "recording \(f.name)") }
        stopped = false
        let off = offsets[f.name]!, a = acts
        misc(Int32(AV_IMAGE), n: f.channels * f.height * f.width, x: input, x2: norms[f.name]!, y: a, yoff: off[0],
             [0, 0, 0, 0, 0, 0, f.channels, f.height * f.width])
        let br = branches[f.name]
        var group: [Int: [Int]] = [:], grouped = Set<Int>()
        for g in heads[f.name] ?? [] { group[g.min()!] = g; grouped.formUnion(g) }
        partMACs = 0
        for j in 0..<f.ops.count {
            if let br, j >= br.s + br.P && j < br.s + br.R * br.P { continue }
            if grouped.contains(j) && group[j] == nil { continue }
            let inBranch = br.map { j >= $0.s && j < $0.s + $0.P } ?? false
            if f.ops[j].kind != .layers { part(ViTVulkan.macs(f.ops[j]) * Double(inBranch ? br!.R : 1)) }
            if let g = group[j] {
                recordHeads(f, g, off)
            } else if grouped.contains(j) {
                continue
            } else if let br, j >= br.s && j < br.s + br.P {
                if !recordBatched(f, j, br, off) { for b in 0..<br.R { recordOp(f, j + b * br.P, off) } }
            } else {
                recordOp(f, j, off)
            }
        }
        // The outputs into the readback buffer as planes; one-pixel outputs side by side in the activations, one copy.
        var r = 0, k = 0
        while k < f.outputs.count {
            let ti = f.outputs[k].tensor, s = f.shapes[ti]
            var n = s.h * s.w * s.c, e = k + 1
            if s.h * s.w == 1 {
                while e < f.outputs.count, f.shapes[f.outputs[e].tensor].h * f.shapes[f.outputs[e].tensor].w == 1, off[f.outputs[e].tensor] == off[ti] + n {
                    n += f.shapes[f.outputs[e].tensor].c
                    e += 1
                }
                misc(Int32(AV_PLANES), n: n, x: a, xoff: off[ti], y: readback, yoff: r, [0, 0, 0, 0, 0, 0, n, 1])
            } else {
                misc(Int32(AV_PLANES), n: n, x: a, xoff: off[ti], y: readback, yoff: r, [0, 0, 0, 0, 0, 0, s.c, s.h * s.w])
            }
            r += n
            k = e
        }
        guard av_end(ctx) == AG_OK else { throw GPUError(code: Int32(AG_FAILED), detail: "\(f.name): an op the GPU ops refused") }
        return prog
    }

    /// Branch op j of every branch in one dispatch, when its weights were batched; false when they weren't.
    private func recordBatched(_ f: ViTModel.Function, _ j: Int, _ br: Branches, _ off: [Int]) -> Bool {
        let o = f.ops[j], i = index(of: f, j), a = acts
        // A tensor's step from one branch to the next: its own padded size inside the branch, nothing outside it.
        func z(_ t: Int) -> Int { t > br.s && t <= br.s + br.P ? ViTVulkan.padded(f, t) : 0 }
        let x = off[o.src], x2 = o.second >= 0 ? off[o.second] : 0, y = off[j + 1], yz = ViTVulkan.padded(f, j + 1)
        let res: Int32 = o.second >= 0 ? a : -1
        switch o.kind {
        case .conv:
            guard let w = batchMatrix[i] else { return false }
            if o.k == 1 && o.stride == 1 && o.pad == 0 {
                gemm(x: a, xoff: x, xsr: o.cin, xz: z(o.src), m: w, y: a, yoff: y, ysr: o.cout, yz: yz, rows: o.oh * o.ow, act: o.act, res: res,
                     roff: x2, batch: br.R)
            } else {
                var d = convDesc(o, w, x: x, y: y, res: res, roff: x2)
                d.batch = UInt32(br.R); d.xz = UInt32(z(o.src)); d.yz = UInt32(yz)
                av_gemm(ctx, &d)
            }
        case .dw:
            guard let tb = batchTaps[i] else { return false }
            av_dw(ctx, a, UInt32(x), a, UInt32(y), tb.buf, 0, UInt32(o.K * o.cout), res, UInt32(x2), UInt32(o.ih), UInt32(o.iw), UInt32(o.cin),
                  UInt32(o.k), UInt32(o.stride), UInt32(o.pad), UInt32(o.dil), UInt32(o.oh), UInt32(o.ow), Int32(o.act), UInt32(br.R),
                  UInt32(z(o.src)), UInt32(yz), UInt32(tb.wz))
        default:
            return false
        }
        return true
    }

    /// A head group's CONVs as one product into their side by side outputs, then each one's softmax when it has one.
    private func recordHeads(_ f: ViTModel.Function, _ g: [Int], _ off: [Int]) {
        let o = f.ops[g[0]], a = acts
        guard let w = batchMatrix[index(of: f, g.min()!)] else { for j in g.sorted() { recordOp(f, j, off) }; return }
        gemm(x: a, xoff: off[o.src], xsr: o.cin, m: w, y: a, yoff: off[g[0] + 1], ysr: w.rows, rows: 1, act: o.act == 6 ? 0 : o.act)
        for j in g where f.ops[j].act == 6 {
            let c = UInt32(f.ops[j].cout)
            av_softmax(ctx, a, UInt32(off[j + 1]), c, a, UInt32(off[j + 1]), c, 1, c, 1)
        }
    }

    /// A k x k CONV's product over the im2col rows of its input.
    private func convDesc(_ o: ViTModel.Op, _ w: GMatrix, x: Int, y: Int, res: Int32, roff: Int) -> av_gemm_desc {
        var d = av_gemm_desc()
        d.x = acts; d.w = w.buf; d.y = acts; d.bias = w.bias; d.scale = w.scale; d.res = res
        d.format = w.format
        d.M = UInt32(w.rows); d.N = UInt32(o.oh * o.ow); d.K = UInt32(o.K); d.batch = 1
        d.xoff = UInt32(x); d.wsm = UInt32(w.ld); d.wsk = 1; d.wz = UInt32(w.wz); d.bz = UInt32(w.bz)
        d.yoff = UInt32(y); d.ysr = UInt32(o.cout); d.ysm = 1; d.roff = UInt32(roff)
        d.act = Int32(o.act == 6 ? 0 : o.act); d.alpha = 1
        d.conv = 1; d.h = Int32(o.ih); d.w_ = Int32(o.iw); d.cin = Int32(o.cin); d.k = Int32(o.k); d.stride = Int32(o.stride)
        d.pad = Int32(o.pad); d.dil = Int32(o.dil); d.ow = Int32(o.ow)
        return d
    }

    /// Op j of `f` on its own.
    private func recordOp(_ f: ViTModel.Function, _ j: Int, _ off: [Int]) {
        let a = acts, o = f.ops[j]
        let x = off[o.src], x2 = o.second >= 0 ? off[o.second] : 0, y = off[j + 1]
        let fusedAct = o.act == 6 ? 0 : o.act
        switch o.kind {
        case .conv:
            let w = opMatrix[o.owner]!
            let res: Int32 = o.second >= 0 ? a : -1
            if o.k == 1 && o.stride == 1 && o.pad == 0 {
                gemm(x: a, xoff: x, xsr: o.cin, m: w, y: a, yoff: y, ysr: o.cout, rows: o.oh * o.ow, act: fusedAct, res: res, roff: x2)
            } else {
                var d = convDesc(o, w, x: x, y: y, res: res, roff: x2)
                av_gemm(ctx, &d)
            }
        case .dw:
            let wb = opFloats[o.owner]!
            av_dw(ctx, a, UInt32(x), a, UInt32(y), wb, 0, UInt32(o.K * o.cout), o.second >= 0 ? a : -1, UInt32(x2), UInt32(o.ih), UInt32(o.iw),
                  UInt32(o.cin), UInt32(o.k), UInt32(o.stride), UInt32(o.pad), UInt32(o.dil), UInt32(o.oh), UInt32(o.ow), Int32(fusedAct), 1, 0, 0, 0)
        case .mean:
            misc(Int32(AV_MEAN), n: o.cin, x: a, xoff: x, y: a, yoff: y, [o.cin, o.cout, o.ih, o.iw])
        case .l2:
            misc(Int32(AV_L2), n: 1, x: a, xoff: x, y: a, yoff: y, [o.cin])
        case .embed:
            let m = model, W = m.width, G = m.grid, P = m.patch, side = G * P
            var d = av_gemm_desc()
            d.x = a; d.w = patch.buf; d.y = a; d.bias = -1; d.scale = patch.scale; d.res = -1
            d.format = patch.format
            d.M = UInt32(W); d.N = UInt32(G * G); d.K = UInt32(patch.cols); d.batch = 1
            d.xoff = UInt32(x); d.wsm = UInt32(patch.ld); d.wsk = 1
            d.yoff = UInt32(y + W); d.ysr = UInt32(W); d.ysm = 1
            d.alpha = 1
            d.conv = 1; d.h = Int32(side); d.w_ = Int32(side); d.cin = Int32(m.channels); d.k = Int32(P); d.stride = Int32(P); d.pad = 0; d.dil = 1
            d.ow = Int32(G)
            av_gemm(ctx, &d)
            misc(Int32(AV_EMBED), n: (G * G + 1) * W, x: a, x2: clsPositions, y: a, yoff: y, [W])
            av_layer_norm(ctx, a, UInt32(y), UInt32(W), a, UInt32(y), UInt32(W), embedNorm, 0, UInt32(W), UInt32(G * G + 1), UInt32(W), m.eps)
        case .layers:
            misc(Int32(AV_COPY), n: o.ih * o.cin, x: a, xoff: x, y: a, yoff: y)
            trunk(a, y, first: o.a, count: o.b)
        case .pool:
            attentionPool(a, x, a, y)
        case .norm:
            let wb = opFloats[o.owner]!
            av_layer_norm(ctx, a, UInt32(x), UInt32(o.cin), a, UInt32(y), UInt32(o.cin), wb, 0, UInt32(o.cin), UInt32(o.ih * o.iw), UInt32(o.cin),
                          model.eps)
        case .rows:
            misc(Int32(AV_COPY), n: o.oh * o.ow * o.cin, x: a, xoff: x + o.a * o.cin, y: a, yoff: y)
        case .avgpool:
            misc(Int32(AV_AVGPOOL), n: o.oh * o.ow * o.cin, x: a, xoff: x, y: a, yoff: y, [o.cin, o.cout, o.ih, o.iw, o.oh, o.ow, o.k])
        case .resize:
            misc(Int32(o.a == 0 ? AV_NEAREST : AV_BILINEAR), n: o.oh * o.ow * o.cin, x: a, xoff: x, y: a, yoff: y,
                 [o.cin, o.cout, o.ih, o.iw, o.oh, o.ow, o.b])
        case .shuffle:
            misc(Int32(AV_SHUFFLE), n: o.oh * o.ow * o.cout, x: a, xoff: x, y: a, yoff: y, [o.cin, o.cout, o.ih, o.iw, o.oh, o.ow])
        case .attend:
            let n = o.ih * o.iw
            av_softmax(ctx, a, UInt32(x2), UInt32(n), attend, 0, UInt32(n), 1, UInt32(n), 1)
            products(x: attend, xoff: 0, xsr: 0, xsk: 1, xz: 0, w: a, woff: x, wsm: 1, wsk: o.cin, wz: 0, y: a, yoff: y, ysr: 0, ysm: 1, yz: 0,
                     M: o.cin, N: 1, K: n, batch: 1, alpha: 1)
        case .concat:
            misc(Int32(AV_CONCAT), n: o.oh * o.ow * o.cout, x: a, xoff: x, x2: a, x2off: x2, y: a, yoff: y, [o.cin, o.cout])
        case .channels:
            misc(Int32(AV_CHANNELS), n: o.oh * o.ow * o.b, x: a, xoff: x, y: a, yoff: y, [o.cin, o.b, 0, 0, 0, 0, o.a])
        case .add:
            misc(Int32(AV_ADD), n: o.oh * o.ow * o.cin, x: a, xoff: x, x2: a, x2off: x2, y: a, yoff: y, act: fusedAct,
                 [o.cin, o.cout, 0, 0, 0, 0, 0, o.secondOnePixel ? 1 : 0])
        case .const:
            misc(Int32(AV_COPY), n: o.oh * o.ow * o.cout, x: opFloats[o.owner]!, y: a, yoff: y)
        case .convr, .activity, .statspool, .dwr, .rowaffine, .reshape, .ink, .max:
            // init refuses a version 4 file, the only kind with these ops.
            preconditionFailure("version 4 op \(o.kind) on Vulkan")
        case .mix:
            let w = opMatrix[o.owner]!
            gemm(x: a, xoff: x, xsr: 1, xsk: o.cin, m: w, y: a, yoff: y, ysr: 1, ysm: o.cin, rows: o.cin)
        }
        if o.act == 6 {
            av_softmax(ctx, a, UInt32(y), UInt32(o.cout), a, UInt32(y), UInt32(o.cout), UInt32(o.oh * o.ow), UInt32(o.cout), 1)
        } else if o.act != 0 && ![.conv, .dw, .add].contains(o.kind) {
            misc(Int32(AV_ACT), n: o.oh * o.ow * o.cout, x: a, y: a, yoff: y, act: o.act)
        }
    }

    /// `function` on `image` [1, C, H, W] in 0..1, as ViTModel.run: its outputs by name, each [1, c, h, w].
    public func run(_ function: String, image: UnsafePointer<Float>, shape: [Int]) throws -> [String: (shape: [Int], values: [Float])] {
        guard let fn = model.functions.first(where: { $0.name == function }), let prog = programs[function] else {
            throw ViTModel.Failure.noFunction(function)
        }
        let want = [1, fn.channels, fn.height, fn.width]
        guard shape == want else { throw ViTModel.Failure.image(expected: want, got: shape) }
        av_map(ctx, input).assumingMemoryBound(to: Float.self).update(from: image, count: fn.channels * fn.height * fn.width)
        let rc = av_run(ctx, prog)
        guard rc == AG_OK else { throw GPUError(code: rc, detail: "running \(function) on \(deviceName)") }
        var out: [String: (shape: [Int], values: [Float])] = [:]
        var t = UnsafePointer(av_map(ctx, readback).assumingMemoryBound(to: Float.self))
        for (name, ti) in fn.outputs {
            let s = fn.shapes[ti], n = s.h * s.w * s.c
            let v = Array(UnsafeBufferPointer(start: t, count: n))
            // A value that isn't finite is a fault on this GPU (an image in 0..1 gives none on the CPU kernels): the
            // caller's CPU kernels take the run.
            guard v.allSatisfy({ $0.isFinite }) else {
                throw GPUError(code: Int32(AG_FAILED), detail: "\(function) on \(deviceName) gave \(name) values that aren't finite")
            }
            out[name] = ([1, s.c, s.h, s.w], v)
            t += n
        }
        return out
    }

    /// With AV_TRACE=`function` set before the load, after a run of it: the first op whose output holds a value that
    /// isn't finite, as (op index, kind), or nil when every output is finite.
    public func firstNonFinite(_ function: String) -> (op: Int, kind: String)? {
        guard traced == function, let fn = model.functions.first(where: { $0.name == function }), let off = offsets[function],
              let base = av_map(ctx, acts)?.assumingMemoryBound(to: Float.self) else { return nil }
        for t in 0..<fn.shapes.count {
            let s = fn.shapes[t], p = base + off[t]
            if (0..<(s.h * s.w * s.c)).contains(where: { !p[$0].isFinite }) { return (t - 1, t == 0 ? "image" : "\(fn.ops[t - 1].kind)") }
        }
        return nil
    }

    /// `function`'s ops, one line each (kind, input and output shapes, kernel, stride, act), for tuning.
    public static func describe(_ model: ViTModel, _ function: String) -> [String] {
        guard let f = model.functions.first(where: { $0.name == function }) else { return [] }
        let br = branches(f)
        let plan = (try? ViTVulkan.plan(model, branches: br.map { [f.name: $0] } ?? [:]))?.offsets[f.name] ?? []
        return ["branches \(br.map { "s \($0.s) P \($0.P) R \($0.R)" } ?? "none"), heads (any format) \(heads(f, branches: br) { _, _ in true })"]
            + f.ops.enumerated().map { j, o in
            "\(j) \(o.kind) src \(o.src) second \(o.second) in \(o.ih)x\(o.iw)x\(o.cin) out \(o.oh)x\(o.ow)x\(o.cout) k \(o.k) s \(o.stride) K \(o.K) act \(o.act) a \(o.a) b \(o.b) at \(plan.count > j + 1 ? plan[j + 1] : -1)"
        }
    }

    /// After a run with AV_STOP and AV_DEVICE_LOCAL=0: each trunk scratch buffer's count of values that aren't finite and
    /// its largest magnitude.
    public func scratchReport() -> String {
        let m = model, S = m.grid * m.grid + 1, W = m.width
        var parts: [String] = []
        for (name, b, n) in [("hbuf", hbuf, S * W), ("qkv", qkv, S * 3 * W), ("att", att, S * W), ("scores", scores, m.heads * S * S), ("big", big, S * m.ff)] {
            guard b >= 0, let p = av_map(ctx, b)?.assumingMemoryBound(to: Float.self) else { parts.append("\(name) unmapped"); continue }
            var bad = 0, top: Float = 0, firstBad = -1
            for e in 0..<n { let v = p[e]; if !v.isFinite { bad += 1; if firstBad < 0 { firstBad = e } } else { top = max(top, abs(v)) } }
            parts.append("\(name) \(bad) bad (first at \(firstBad)) max \(top)")
        }
        return parts.joined(separator: ", ")
    }

    /// Host milliseconds each submission of the last run of `function` took (one per part; trunk layers go in parts of
    /// AV_CUT on phones), so a run can be checked against a driver's watchdog.
    public func parts(_ function: String) -> [Double] {
        guard let prog = programs[function] else { return [] }
        var ms = [Double](repeating: 0, count: 64)
        return Array(ms[0..<Int(av_parts(ctx, prog, &ms, 64))])
    }

    /// GPU milliseconds by op name of the last run of `function`, when AV_PROFILE=1 was set before the load.
    public func profile(_ function: String) -> [(String, Double)] {
        guard let prog = programs[function] else { return [] }
        var ms = [Double](repeating: 0, count: 4096)
        var names = [UnsafePointer<CChar>?](repeating: nil, count: 4096)
        let n = Int(av_profile(ctx, prog, &ms, &names, 4096))
        return (0..<n).map { (names[$0].map { String(cString: $0) } ?? "?", ms[$0]) }
    }
}
#endif
