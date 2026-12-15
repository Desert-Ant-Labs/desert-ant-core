// One function of an image transformer file on one image: the ops in order over NHWC f32 tensors, placed in the
// model's arena by the plan made at load.
import CAntKernels
#if canImport(Glibc)
import Glibc
#elseif canImport(Android)
import Android
#elseif canImport(ucrt)
import ucrt
#elseif canImport(WASILibc)
import WASILibc
#else
import Darwin
#endif

public extension ViTModel {
    enum Failure: Error, Equatable {
        case noFunction(String)
        case image(expected: [Int], got: [Int])
        /// An ink function run on an image, or an image function on points.
        case input(String)
        /// Point `point` names stroke `stroke`, outside the file's table of `strokes`.
        case stroke(point: Int, stroke: Int, strokes: Int)
    }

    /// `function` on `image` [1, C, H, W] in 0..1: its outputs by name, each [1, c, h, w] with its values.
    func run(_ function: String, image: UnsafePointer<Float>, shape: [Int]) throws -> [String: (shape: [Int], values: [Float])] {
        guard let fn = functions.first(where: { $0.name == function }) else { throw Failure.noFunction(function) }
        let want = [1, fn.channels, fn.height, fn.width]
        guard !fn.ink else { throw Failure.input("\(function) reads x and stroke, not an image") }
        guard shape == want else { throw Failure.image(expected: want, got: shape) }
        let mine = ant_atomic_fetch_add(arenaTakers, 1) == 0
        let base = mine ? arena : UnsafeMutablePointer<Float>.allocate(capacity: arenaFloats)
        defer { if !mine { base.deallocate() }; ant_atomic_add(arenaTakers, -1) }
        return backend.pool.withCaller(pinned: backend.profile.pinCaller, always: true) { forward(fn, image, base) }
    }

    /// An ink function on `x` [1, S, C] (S its height, C its channels) and `stroke` [1, S]: its outputs by name, each
    /// [1, c, h, w] with its values. A stroke id outside the file's stroke table throws ``Failure/stroke``.
    func run(_ function: String, x: UnsafePointer<Float>, stroke: UnsafePointer<Int32>) throws -> [String: (shape: [Int], values: [Float])] {
        guard let fn = functions.first(where: { $0.name == function }) else { throw Failure.noFunction(function) }
        guard fn.ink, let ink = fn.ops.first else { throw Failure.input("\(function) reads an image, not x and stroke") }
        for p in 0..<fn.height where !(0..<ink.a).contains(Int(stroke[p])) {
            throw Failure.stroke(point: p, stroke: Int(stroke[p]), strokes: ink.a)
        }
        let mine = ant_atomic_fetch_add(arenaTakers, 1) == 0
        let base = mine ? arena : UnsafeMutablePointer<Float>.allocate(capacity: arenaFloats)
        defer { if !mine { base.deallocate() }; ant_atomic_add(arenaTakers, -1) }
        return backend.pool.withCaller(pinned: backend.profile.pinCaller, always: true) { forward(fn, x, base, stroke: stroke) }
    }

    func pinned<T>(_ body: () throws -> T) rethrows -> T { try backend.pool.withCaller(pinned: true, body) }
}

/// Arguments for the C bodies the pool runs.
private struct Ctx {
    var x: UnsafePointer<Float>? = nil, y: UnsafeMutablePointer<Float>? = nil, w: UnsafePointer<Float>? = nil
    var b: UnsafePointer<Float>? = nil, res: UnsafePointer<Float>? = nil
    var h: UnsafePointer<UInt16>? = nil, hLimit: Float = 0, hx: UnsafeMutablePointer<UInt16>? = nil, tops: UnsafeMutablePointer<Float>? = nil
    var H = 0, W = 0, C = 0, k = 0, stride = 0, pad = 0, dil = 0, OW = 0, M = 0, K = 0, act = 0, ldx = 0, ldy = 0, rows = 0
    var heads = 0, S = 0, scale: Float = 0
    /// CONVR's width axis (k, stride, pad and dil hold its height axis).
    var kw = 0, sw = 0, pw = 0, dw = 0
    var kp: UnsafePointer<Float>? = nil, vp: UnsafePointer<Float>? = nil, qkv: UnsafeMutablePointer<Float>? = nil
    var kh: UnsafeMutablePointer<UInt16>? = nil, vh: UnsafeMutablePointer<UInt16>? = nil
}

/// Output pixels per im2col block: enough rows to keep the product's 64-row blocks full.
private let convBlock = 64

extension ViTModel {
    typealias Buf = UnsafeMutablePointer<Float>

    /// `image` is [1, C, H, W], or an ink function's points [1, S, C] with `stroke`.
    func forward(_ fn: Function, _ image: UnsafePointer<Float>, _ arena: UnsafeMutablePointer<Float>,
                 stroke: UnsafePointer<Int32>? = nil) -> [String: (shape: [Int], values: [Float])] {
        let H0 = fn.height, W0 = fn.width, C0 = fn.channels
        let ts = fn.offsets.map { arena + $0 }
        let t0 = ts[0]
        if fn.ink {
            t0.update(from: image, count: H0 * C0)                              // the points are [S][C] already: S x 1 x C
        } else {
            for y in 0..<H0 {
                for x in 0..<W0 {
                    for c in 0..<C0 { t0[(y * W0 + x) * C0 + c] = image[(c * H0 + y) * W0 + x] * fn.mul[c] + fn.add[c] }
                }
            }
        }
        for (j, o) in fn.ops.enumerated() {
            let y = ts[j + 1]
            let x = UnsafePointer(ts[o.src]), x2 = o.second >= 0 ? UnsafePointer(ts[o.second]) : nil
            let x3 = o.kind == .statspool ? UnsafePointer(ts[o.a]) : nil             // STATSPOOL's mask
            if profiling {
                let t0 = ant_now()
                run(o, x, x2, y, x3, stroke: stroke)
                let ms = (ant_now() - t0) * 1e3
                let key = profilingByOp
                    ? "\(1000 + j) \(o.kind) k\(o.k) s\(o.stride) \(o.ih)x\(o.iw)x\(o.cin)>\(o.oh)x\(o.ow)x\(o.cout)\(weights[o.owner].h != nil ? " f16" : "")"
                    : o.kind == .conv || o.kind == .dw ? "\(o.kind) k\(o.k)" : "\(o.kind)"
                let p = profile[key] ?? (0, 0)
                profile[key] = (p.ms + ms, p.calls + 1)
            } else {
                run(o, x, x2, y, x3, stroke: stroke)
            }
        }
        var out: [String: (shape: [Int], values: [Float])] = [:]
        for (name, ti) in fn.outputs {
            let s = fn.shapes[ti], t = ts[ti]
            var v = [Float](repeating: 0, count: s.h * s.w * s.c)
            for p in 0..<(s.h * s.w) { for c in 0..<s.c { v[c * s.h * s.w + p] = t[p * s.c + c] } }
            out[name] = ([1, s.c, s.h, s.w], v)
        }
        return out
    }

    /// Rows [0, n) split over the pool in chunks.
    private func items(_ n: Int, _ ctx: inout Ctx, chunk: Int = 0, _ body: @convention(c) (UnsafeMutableRawPointer?, Int, Int) -> Void) {
        withUnsafeMutablePointer(to: &ctx) { backend.pool.items(n, body, UnsafeMutableRawPointer($0), chunk: chunk, wide: false) }
    }

    /// y[r][M] = act(x[r] . W + b) (+ res), rows [0, n): over rows when there are enough, else over the panels.
    func gemm(_ x: UnsafePointer<Float>, ldx: Int, _ wp: UnsafePointer<Float>, bias: UnsafePointer<Float>?, res: UnsafePointer<Float>? = nil,
              M: Int, K: Int, rows n: Int, _ y: Buf, ldy: Int, act: Int) {
        var c = Ctx(x: x, y: y, w: wp, b: bias, res: res, M: M, K: K, act: act, ldx: ldx, ldy: ldy, rows: n)
        let groups = (M + 31) / 32, w = backend.pool.narrow
        if n >= 64 && w > 1 && groups >= 2 * w {
            // Each thread its own run of panels over every row: its share of the weights stays near it.
            items(groups, &c, chunk: (groups + w - 1) / w) { raw, a, b in
                let c = raw!.assumingMemoryBound(to: Ctx.self).pointee
                ant_vit_gemm(c.x, c.ldx, c.w, c.b, c.res, Int32(c.M), Int32(c.K), c.y, c.ldy, 0, Int32(c.rows), Int32(a * 4),
                             Int32(min(b * 4, (c.M + 7) / 8)), Int32(c.act))
            }
        } else if n >= 64 {
            items((n + 7) / 8, &c) { raw, a, b in
                let c = raw!.assumingMemoryBound(to: Ctx.self).pointee
                ant_vit_gemm(c.x, c.ldx, c.w, c.b, c.res, Int32(c.M), Int32(c.K), c.y, c.ldy, Int32(a * 8), Int32(min(b * 8, c.rows)), 0,
                             Int32((c.M + 7) / 8), Int32(c.act))
            }
        } else {
            items((M + 7) / 8, &c) { raw, a, b in
                let c = raw!.assumingMemoryBound(to: Ctx.self).pointee
                ant_vit_gemm(c.x, c.ldx, c.w, c.b, c.res, Int32(c.M), Int32(c.K), c.y, c.ldy, 0, Int32(c.rows), Int32(a), Int32(b), Int32(c.act))
            }
        }
    }

    /// A trunk matrix on rows [0, n) of x: int8 inputs per 32 on the backend's product, or else (f32 inputs, or a layer
    /// at f16) the FP16 product where the CPU has it, each 64-row block's inputs within the matrix's limit, and the f32
    /// product on the widened weights for the rest.
    func linear(_ m: Matrix, _ x: Buf, rows n: Int, _ y: Buf, f32: Bool) {
        if let q = m.q, !f32 {
            backend.linear(q, x, rows: n, into: y, bias: m.bias, siluInput: false, reluOutput: false)
            return
        }
        guard let w = m.f32 else { preconditionFailure("a trunk matrix run in f32 that the load did not pack") }
        if let h = m.f16, n >= 64 {
            let K8 = (m.cols + 7) / 8 * 8
            let hx = UnsafeMutablePointer<UInt16>.allocate(capacity: n * K8)
            defer { hx.deallocate() }
            var c = Ctx(x: UnsafePointer(x), y: y, w: UnsafePointer(w), b: m.bias, M: m.rows, K: m.cols, ldx: m.cols, ldy: m.rows, rows: n)
            c.h = UnsafePointer(h); c.hLimit = m.hLimit; c.hx = hx
            items((n + 7) / 8, &c) { raw, a, b in
                let c = raw!.assumingMemoryBound(to: Ctx.self).pointee
                let K8 = (c.K + 7) / 8 * 8
                // 64 rows at a time, as the f32 product's blocks: a panel stays in L1 across them.
                for r0 in stride(from: a * 8, to: min(b * 8, c.rows), by: 64) {
                    let r1 = min(r0 + 64, b * 8, c.rows)
                    if ant_vit_to_half(c.x! + r0 * c.ldx, c.ldx, Int32(r1 - r0), Int32(c.K), c.hx! + r0 * K8, K8) <= c.hLimit {
                        ant_vit_gemm_h(c.hx! + r0 * K8, K8, c.h, c.b, nil, Int32(c.M), Int32(c.K), c.y! + r0 * c.ldy, c.ldy, 0, Int32(r1 - r0), 0,
                                       Int32((c.M + 7) / 8), 0)
                    } else {
                        ant_vit_gemm(c.x! + r0 * c.ldx, c.ldx, c.w, c.b, nil, Int32(c.M), Int32(c.K), c.y! + r0 * c.ldy, c.ldy, 0, Int32(r1 - r0), 0,
                                     Int32((c.M + 7) / 8), 0)
                    }
                }
            }
        } else {
            gemm(UnsafePointer(x), ldx: m.cols, UnsafePointer(w), bias: m.bias, M: m.rows, K: m.cols, rows: n, y, ldy: m.rows, act: 0)
        }
    }

    func layerNorm(_ x: UnsafePointer<Float>, _ w: UnsafePointer<Float>, _ b: UnsafePointer<Float>, C: Int, rows n: Int, _ y: Buf) {
        var c = Ctx(x: x, y: y, w: w, b: b, C: C)
        c.scale = eps
        items(n, &c) { raw, a, b in
            let c = raw!.assumingMemoryBound(to: Ctx.self).pointee
            ant_vit_layer_norm(c.x, c.C, c.w, c.b, Int32(c.C), c.scale, c.y, c.C, Int32(a), Int32(b))
        }
    }

    func gelu(_ x: Buf, _ n: Int) {
        backend.pool.parallelFor((n + 1023) / 1024) { a, b in kernels.gelu!(x + a * 1024, Int32(min(b * 1024, n) - a * 1024)) }
    }

    /// Trunk layers [first, first + count) on x [S][W] in place.
    func trunk(_ x: Buf, first: Int, count: Int, f32: Bool) {
        let S = tokens, W = width
        let h = Buf.allocate(capacity: S * W), big = Buf.allocate(capacity: S * max(ff, 3 * W)), att = Buf.allocate(capacity: S * W)
        let D = W / heads
        let kp = Buf.allocate(capacity: heads * ant_vit_packed_floats(Int32(S), Int32(D)))
        let vp = Buf.allocate(capacity: heads * ant_vit_packed_floats(Int32(D), Int32(S)))
        let half = attentionHalf
        let kh = UnsafeMutablePointer<UInt16>.allocate(capacity: half ? heads * ant_vit_packed_halves(Int32(S), Int32(D)) : 0)
        let vh = UnsafeMutablePointer<UInt16>.allocate(capacity: half ? heads * ant_vit_packed_halves(Int32(D), Int32(S)) : 0)
        let tops = Buf.allocate(capacity: heads * 3)
        defer { h.deallocate(); big.deallocate(); att.deallocate(); kp.deallocate(); vp.deallocate(); kh.deallocate(); vh.deallocate(); tops.deallocate() }
        // With profilingByOp, each step's time under "trunk <step>" as well.
        var t = profiling && profilingByOp ? ant_now() : 0
        func step(_ name: String) {
            guard profiling && profilingByOp else { return }
            let now = ant_now(), key = "trunk \(name)\(f32 ? " f32" : "")", p = profile[key] ?? (0, 0)
            profile[key] = (p.ms + (now - t) * 1e3, p.calls + 1); t = now
        }
        for i in first..<(first + count) {
            let l = L[i]
            layerNorm(x, l.norm1.w, l.norm1.b, C: W, rows: S, h)
            step("norm")
            linear(l.qkv, h, rows: S, big, f32: f32)
            step("qkv")
            var c = Ctx(W: W, heads: heads, S: S, scale: scale, kp: kp, vp: vp, qkv: big)
            c.y = att
            if layerRope[i] == 1, let rope {                                    // a layer at 0 skips the rotation
                c.x = UnsafePointer(rope)
                items(S, &c) { raw, a, b in
                    let c = raw!.assumingMemoryBound(to: Ctx.self).pointee
                    ant_vit_rope(c.qkv, Int32(c.S), Int32(c.W), Int32(c.heads), c.x, Int32(a), Int32(b))
                }
            }
            step("rope")
            // On FP16, keys and values in f16 when every 32-product sum stays inside f16's range (each probability is at
            // most 1); otherwise, and without FP16, the f32 attention.
            var inHalf = false
            if half {
                c.kh = kh; c.vh = vh; c.tops = tops
                items(heads, &c, chunk: 1) { raw, a, b in
                    let c = raw!.assumingMemoryBound(to: Ctx.self).pointee
                    for hd in a..<b { ant_vit_attention_pack_h(c.qkv, Int32(c.S), Int32(c.W), Int32(c.heads), c.kh, c.vh, Int32(hd), c.tops! + 3 * hd) }
                }
                var q: Float = 0, k: Float = 0, v: Float = 0
                for hd in 0..<heads { q = max(q, tops[3 * hd]); k = max(k, tops[3 * hd + 1]); v = max(v, tops[3 * hd + 2]) }
                inHalf = 32 * q * k <= 60000 && 32 * v <= 60000
            }
            if !inHalf {
                items(heads, &c, chunk: 1) { raw, a, b in
                    let c = raw!.assumingMemoryBound(to: Ctx.self).pointee
                    for hd in a..<b {
                        ant_vit_attention_pack(c.qkv, Int32(c.S), Int32(c.W), Int32(c.heads), UnsafeMutablePointer(mutating: c.kp!),
                                               UnsafeMutablePointer(mutating: c.vp!), Int32(hd))
                    }
                }
            }
            step("pack")
            let blocks = (S + 31) / 32
            if inHalf {
                items(heads * blocks, &c, chunk: 1) { raw, a, b in
                    let c = raw!.assumingMemoryBound(to: Ctx.self).pointee
                    let nb = (c.S + 31) / 32
                    let work = ant_scratch(3, ant_vit_attention_work_h(Int32(c.S), Int32(c.W / c.heads), 32) * 4)!.assumingMemoryBound(to: Float.self)
                    for item in a..<b {
                        let hd = item / nb, i0 = (item % nb) * 32
                        ant_vit_attention_h(c.qkv, Int32(c.S), Int32(c.W), Int32(c.heads), c.kh, c.vh, c.scale, work, c.y, Int32(hd), Int32(i0),
                                            Int32(min(i0 + 32, c.S)))
                    }
                }
            } else {
                items(heads * blocks, &c, chunk: 1) { raw, a, b in
                    let c = raw!.assumingMemoryBound(to: Ctx.self).pointee
                    let nb = (c.S + 31) / 32
                    let work = ant_scratch(3, ant_vit_attention_work(Int32(c.S), 32) * 4)!.assumingMemoryBound(to: Float.self)
                    for item in a..<b {
                        let hd = item / nb, i0 = (item % nb) * 32
                        ant_vit_attention(c.qkv, Int32(c.S), Int32(c.W), Int32(c.heads), c.kp, c.vp, c.scale, work, c.y, Int32(hd), Int32(i0),
                                          Int32(min(i0 + 32, c.S)))
                    }
                }
            }
            step("attention")
            linear(l.o, att, rows: S, h, f32: f32)
            step("o")
            addInPlace(x, h, S * W)
            layerNorm(x, l.norm2.w, l.norm2.b, C: W, rows: S, h)
            step("norm")
            linear(l.up, h, rows: S, big, f32: f32)
            step("up")
            gelu(big, S * ff)
            step("gelu")
            linear(l.down, big, rows: S, h, f32: f32)
            step("down")
            addInPlace(x, h, S * W)
        }
    }

    /// The attention pool on x [S][W] into y [W].
    func attentionPool(_ x: Buf, _ y: Buf, f32: Bool) {
        let S = tokens, W = width, PH = poolHeads, D = W / PH
        // The reader refuses POOL in a file without the pool, so these are present.
        let poolKV = poolKV!, poolQ = poolQ!, poolO = poolO!, poolNorm = poolNorm!, poolUp = poolUp!, poolDown = poolDown!
        let kv = Buf.allocate(capacity: S * 2 * W), u = Buf.allocate(capacity: W), h = Buf.allocate(capacity: W)
        let up = Buf.allocate(capacity: ff), sc = Buf.allocate(capacity: S * PH)
        defer { kv.deallocate(); u.deallocate(); h.deallocate(); up.deallocate(); sc.deallocate() }
        linear(poolKV, x, rows: S, kv, f32: f32)
        for t in 0..<S {
            for hd in 0..<PH {
                var s: Float = 0
                for d in 0..<D { s += kv[t * 2 * W + hd * D + d] * poolQ[hd * D + d] }
                sc[t * PH + hd] = s
            }
        }
        for hd in 0..<PH {
            var mx = -Float.infinity
            for t in 0..<S { mx = max(mx, sc[t * PH + hd]) }
            var sum: Double = 0
            for t in 0..<S { let e = ant_vit_exp(sc[t * PH + hd] - mx); sc[t * PH + hd] = e; sum += Double(e) }
            let inv = Float(1 / sum)
            for d in 0..<D {
                var a: Float = 0
                for t in 0..<S { a += sc[t * PH + hd] * kv[t * 2 * W + W + hd * D + d] }
                u[hd * D + d] = a * inv
            }
        }
        linear(poolO, u, rows: 1, y, f32: f32)
        ant_vit_layer_norm(y, W, poolNorm.w, poolNorm.b, Int32(W), eps, h, W, 0, 1)
        linear(poolUp, h, rows: 1, up, f32: f32)
        kernels.gelu!(up, Int32(ff))
        linear(poolDown, up, rows: 1, h, f32: f32)
        addInPlace(y, h, W)
    }

    /// A CONV kept at f16 on the FP16 product, in blocks of 64 output pixels: each block's inputs go to f16 (a 1x1
    /// convolution's rows, or im2col's), and a block with an input past the op's limit runs on the f32 weights instead.
    private func convHalf(_ o: Op, _ x: UnsafePointer<Float>, _ x2: UnsafePointer<Float>?, _ y: Buf, _ wt: Weights, _ h: UnsafeMutablePointer<UInt16>,
                          _ act: Int) {
        var c = Ctx(x: x, y: y, w: wt.w!, b: wt.b, res: x2, H: o.ih, W: o.iw, C: o.cin, k: o.k, stride: o.stride, pad: o.pad, dil: o.dil,
                    OW: o.ow, M: o.cout, K: o.K, act: act, rows: o.oh * o.ow)
        c.h = UnsafePointer(h); c.hLimit = wt.hLimit
        // A k x k convolution on whole 8-channel blocks reads its taps in place from one f16 copy of the input with
        // its zero border, when every input is within the limit. A copy past a tensor's size goes through im2col.
        let Hp = o.ih + 2 * o.pad, Wp = o.iw + 2 * o.pad
        if o.k > 1 && o.k <= Int(ANT_VIT_CONV_H_MAX_K) && o.cin % 8 == 0 && o.ow >= 8 && Hp * Wp * o.cin <= ViTModel.tensorLimit {
            let padded = UnsafeMutablePointer<UInt16>.allocate(capacity: Hp * Wp * o.cin), tops = Buf.allocate(capacity: Hp)
            defer { padded.deallocate(); tops.deallocate() }
            c.hx = padded; c.tops = tops; c.k = o.k
            items(Hp, &c) { raw, a, b in
                let c = raw!.assumingMemoryBound(to: Ctx.self).pointee
                for yp in a..<b { c.tops![yp] = ant_vit_pad_half(c.x, Int32(c.H), Int32(c.W), Int32(c.C), Int32(c.pad), c.hx, Int32(yp), Int32(yp + 1)) }
            }
            if (0..<Hp).allSatisfy({ tops[$0] <= wt.hLimit }) {
                items(o.oh, &c) { raw, a, b in
                    let c = raw!.assumingMemoryBound(to: Ctx.self).pointee
                    _ = ant_vit_conv_h(c.hx, Int32(c.W + 2 * c.pad), Int32(c.C), Int32(c.k), Int32(c.stride), Int32(c.dil), Int32(c.OW), c.h, c.b, c.res,
                                       Int32(c.M), c.y, Int32(a), Int32(b), Int32(c.act))
                }
                return
            }
        }
        let direct = o.k == 1 && o.stride == 1 && o.pad == 0
        withUnsafeMutablePointer(to: &c) { cp in
            let body: @convention(c) (UnsafeMutableRawPointer?, Int, Int) -> Void = direct ? { raw, a, b in
                let c = raw!.assumingMemoryBound(to: Ctx.self).pointee
                let K8 = (c.K + 7) / 8 * 8, K4 = (c.K + 3) / 4 * 4
                let cols = ant_scratch(4, convBlock * K8 * 2)!.assumingMemoryBound(to: UInt16.self)
                for blk in a..<b {
                    let q0 = blk * convBlock, q1 = min(q0 + convBlock, c.rows)
                    let res = c.res.map { $0 + q0 * c.M }, y = c.y! + q0 * c.M
                    if ant_vit_to_half(c.x! + q0 * c.C, c.C, Int32(q1 - q0), Int32(c.K), cols, K8) <= c.hLimit {
                        ant_vit_gemm_h(cols, K8, c.h, c.b, res, Int32(c.M), Int32(c.K), y, c.M, 0, Int32(q1 - q0), 0, Int32((c.M + 7) / 8), Int32(c.act))
                    } else if c.C % 4 == 0 {
                        ant_vit_gemm(c.x! + q0 * c.C, c.C, c.w, c.b, res, Int32(c.M), Int32(c.K), y, c.M, 0, Int32(q1 - q0), 0, Int32((c.M + 7) / 8), Int32(c.act))
                    } else {
                        let f = ant_scratch(5, convBlock * K4 * 4)!.assumingMemoryBound(to: Float.self)
                        ant_vit_im2col(c.x, Int32(c.H), Int32(c.W), Int32(c.C), 1, 1, 0, 1, Int32(c.OW), Int32(q0), Int32(q1), f)
                        ant_vit_gemm(f, K4, c.w, c.b, res, Int32(c.M), Int32(c.K), y, c.M, 0, Int32(q1 - q0), 0, Int32((c.M + 7) / 8), Int32(c.act))
                    }
                }
            } : { raw, a, b in
                let c = raw!.assumingMemoryBound(to: Ctx.self).pointee
                let K8 = (c.K + 7) / 8 * 8, K4 = (c.K + 3) / 4 * 4
                let cols = ant_scratch(4, convBlock * K8 * 2)!.assumingMemoryBound(to: UInt16.self)
                for blk in a..<b {
                    let q0 = blk * convBlock, q1 = min(q0 + convBlock, c.rows)
                    let res = c.res.map { $0 + q0 * c.M }, y = c.y! + q0 * c.M
                    let top = ant_vit_im2col_h(c.x, Int32(c.H), Int32(c.W), Int32(c.C), Int32(c.k), Int32(c.stride), Int32(c.pad), Int32(c.dil),
                                               Int32(c.OW), Int32(q0), Int32(q1), cols)
                    if top <= c.hLimit {
                        ant_vit_gemm_h(cols, K8, c.h, c.b, res, Int32(c.M), Int32(c.K), y, c.M, 0, Int32(q1 - q0), 0, Int32((c.M + 7) / 8), Int32(c.act))
                    } else {
                        let f = ant_scratch(5, convBlock * K4 * 4)!.assumingMemoryBound(to: Float.self)
                        ant_vit_im2col(c.x, Int32(c.H), Int32(c.W), Int32(c.C), Int32(c.k), Int32(c.stride), Int32(c.pad), Int32(c.dil), Int32(c.OW),
                                       Int32(q0), Int32(q1), f)
                        ant_vit_gemm(f, K4, c.w, c.b, res, Int32(c.M), Int32(c.K), y, c.M, 0, Int32(q1 - q0), 0, Int32((c.M + 7) / 8), Int32(c.act))
                    }
                }
            }
            backend.pool.items((o.oh * o.ow + convBlock - 1) / convBlock, body, UnsafeMutableRawPointer(cp), chunk: 1, wide: false)
        }
    }

    func run(_ o: Op, _ x: UnsafePointer<Float>, _ x2: UnsafePointer<Float>?, _ y: Buf, _ x3: UnsafePointer<Float>? = nil,
             stroke: UnsafePointer<Int32>? = nil) {
        let wt = weights[o.owner]
        let fused = [.conv, .dw, .convr, .dwr, .rowaffine].contains(o.kind)
        switch o.kind {
        case .conv:
            let act = o.act == 6 ? 0 : o.act
            if let h = wt.h, o.oh * o.ow >= 64 {
                convHalf(o, x, x2, y, wt, h, act)
            } else if o.k == 1 && o.stride == 1 && o.pad == 0 && o.cin % 4 == 0 {
                gemm(x, ldx: o.cin, UnsafePointer(wt.w!), bias: wt.b, res: x2, M: o.cout, K: o.K, rows: o.oh * o.ow, y, ldy: o.cout, act: act)
            } else if o.oh * o.ow < 64 {
                let K4 = (o.K + 3) / 4 * 4, n = o.oh * o.ow
                let cols = Buf.allocate(capacity: n * K4)
                defer { cols.deallocate() }
                ant_vit_im2col(x, Int32(o.ih), Int32(o.iw), Int32(o.cin), Int32(o.k), Int32(o.stride), Int32(o.pad), Int32(o.dil), Int32(o.ow), 0,
                               Int32(n), cols)
                gemm(cols, ldx: K4, UnsafePointer(wt.w!), bias: wt.b, res: x2, M: o.cout, K: o.K, rows: n, y, ldy: o.cout, act: act)
            } else {
                var c = Ctx(x: x, y: y, w: wt.w!, b: wt.b, res: x2, H: o.ih, W: o.iw, C: o.cin, k: o.k, stride: o.stride, pad: o.pad, dil: o.dil,
                            OW: o.ow, M: o.cout, K: o.K, act: act, rows: o.oh * o.ow)
                items((o.oh * o.ow + convBlock - 1) / convBlock, &c, chunk: 1) { raw, a, b in
                    let c = raw!.assumingMemoryBound(to: Ctx.self).pointee
                    let K4 = (c.K + 3) / 4 * 4
                    let cols = ant_scratch(5, convBlock * K4 * 4)!.assumingMemoryBound(to: Float.self)
                    for blk in a..<b {
                        let q0 = blk * convBlock, q1 = min(q0 + convBlock, c.rows)
                        ant_vit_conv(c.x, Int32(c.H), Int32(c.W), Int32(c.C), Int32(c.k), Int32(c.stride), Int32(c.pad), Int32(c.dil), Int32(c.OW),
                                     c.w, c.b, c.res, Int32(c.M), Int32(c.K), c.y, Int32(q0), Int32(q1), Int32(c.act), cols)
                    }
                }
            }
        case .dw:
            var c = Ctx(x: x, y: y, w: wt.w!, b: wt.b, res: x2, H: o.ih, W: o.iw, C: o.cin, k: o.k, stride: o.stride, pad: o.pad, dil: o.dil,
                        OW: o.ow, act: o.act == 6 ? 0 : o.act)
            items(o.oh * o.ow, &c) { raw, a, b in
                let c = raw!.assumingMemoryBound(to: Ctx.self).pointee
                ant_vit_dw(c.x, Int32(c.H), Int32(c.W), Int32(c.C), Int32(c.k), Int32(c.stride), Int32(c.pad), Int32(c.dil), c.w, c.b, c.res,
                           Int32(c.OW), Int32(c.act), c.y, Int32(a), Int32(b))
            }
        case .mean:
            let n = o.ih * o.iw
            for ch in 0..<o.cin {
                var s: Double = 0
                for p in 0..<n { s += Double(x[p * o.cin + ch]) }
                y[ch] = Float(s / Double(n))
            }
        case .l2:
            var s: Double = 0
            for ch in 0..<o.cin { s += Double(x[ch]) * Double(x[ch]) }
            let inv = 1 / max(Float(s.squareRoot()), 1e-12)
            for ch in 0..<o.cin { y[ch] = x[ch] * inv }
        case .embed:
            let P = patch, G = grid, C = channels, W = width, KP = C * P * P
            let cols = Buf.allocate(capacity: G * G * KP)
            defer { cols.deallocate() }
            let side = G * P
            backend.pool.parallelFor(G * G) { a, b in
                for g in a..<b {
                    let gy = g / G, gx = g % G
                    for ch in 0..<C {
                        for py in 0..<P {
                            for px in 0..<P { cols[g * KP + (ch * P + py) * P + px] = x[((gy * P + py) * side + gx * P + px) * C + ch] }
                        }
                    }
                }
            }
            // The reader refuses EMBED in a file without the image front end, so these are present.
            let cls = cls!, positions = positions!, embedNorm = embedNorm!
            for ch in 0..<W { y[ch] = cls[ch] }
            gemm(cols, ldx: KP, patchW!, bias: nil, M: W, K: KP, rows: G * G, y + W, ldy: W, act: 0)
            addInPlace(y, positions, (G * G + 1) * W)
            layerNorm(y, embedNorm.w, embedNorm.b, C: W, rows: G * G + 1, y)
        case .layers:
            y.update(from: x, count: o.ih * o.cin)
            trunk(y, first: o.a, count: o.b, f32: o.f32Inputs || trunkF32)
        case .pool:
            attentionPool(UnsafeMutablePointer(mutating: x), y, f32: o.f32Inputs || trunkF32)
        case .norm:
            layerNorm(x, wt.v!, wt.b!, C: o.cin, rows: o.ih * o.iw, y)
        case .rows:
            y.update(from: x + o.a * o.cin, count: o.oh * o.ow * o.cin)
        case .avgpool:
            let k = o.k, C = o.cin, inv = 1 / Float(k * k)
            for oy in 0..<o.oh {
                for ox in 0..<o.ow {
                    for ch in 0..<C {
                        var s: Float = 0
                        for dy in 0..<k { for dx in 0..<k { s += x[((oy * k + dy) * o.iw + ox * k + dx) * C + ch] } }
                        y[(oy * o.ow + ox) * C + ch] = s * inv
                    }
                }
            }
        case .resize:
            let C = o.cin
            if o.a == 0 {
                for oy in 0..<o.oh {
                    for ox in 0..<o.ow { (y + (oy * o.ow + ox) * C).update(from: x + ((oy / o.b) * o.iw + ox / o.b) * C, count: C) }
                }
            } else {
                func axis(_ i: Int, _ nOut: Int, _ nIn: Int) -> (Int, Int, Float) {
                    let s = max((Float(i) + 0.5) * Float(nIn) / Float(nOut) - 0.5, 0)
                    let i0 = min(Int(s), nIn - 1)
                    return (i0, min(i0 + 1, nIn - 1), s - Float(i0))
                }
                let ih = o.ih, iw = o.iw, ow = o.ow
                backend.pool.parallelFor(o.oh) { a, b in
                    for oy in a..<b {
                        let (y0, y1, fy) = axis(oy, o.oh, ih)
                        for ox in 0..<ow {
                            let (x0, x1, fx) = axis(ox, ow, iw)
                            let p00 = x + (y0 * iw + x0) * C, p01 = x + (y0 * iw + x1) * C, p10 = x + (y1 * iw + x0) * C, p11 = x + (y1 * iw + x1) * C
                            let d = y + (oy * ow + ox) * C
                            for ch in 0..<C {
                                let top = p00[ch] * (1 - fy) + p10[ch] * fy, bottom = p01[ch] * (1 - fy) + p11[ch] * fy
                                d[ch] = top * (1 - fx) + bottom * fx
                            }
                        }
                    }
                }
            }
        case .shuffle:
            let C = o.cout
            for iy in 0..<o.ih {
                for ix in 0..<o.iw {
                    for dy in 0..<2 {
                        for dx in 0..<2 {
                            (y + ((2 * iy + dy) * o.ow + 2 * ix + dx) * C).update(from: x + (iy * o.iw + ix) * o.cin + (dy * 2 + dx) * C, count: C)
                        }
                    }
                }
            }
        case .attend:
            let n = o.ih * o.iw, s = x2!
            var mx = -Float.infinity
            for p in 0..<n { mx = max(mx, s[p]) }
            var e = [Float](repeating: 0, count: n)
            var sum: Double = 0
            for p in 0..<n { e[p] = ant_vit_exp(s[p] - mx); sum += Double(e[p]) }
            let inv = Float(1 / sum)
            for ch in 0..<o.cin { y[ch] = 0 }
            for p in 0..<n {
                let wgt = e[p] * inv
                for ch in 0..<o.cin { y[ch] += wgt * x[p * o.cin + ch] }
            }
        case .concat:
            let c2 = o.cout - o.cin
            for p in 0..<(o.ih * o.iw) {
                (y + p * o.cout).update(from: x + p * o.cin, count: o.cin)
                (y + p * o.cout + o.cin).update(from: x2! + p * c2, count: c2)
            }
        case .channels:
            for p in 0..<(o.ih * o.iw) { (y + p * o.cout).update(from: x + p * o.cin + o.a, count: o.b) }
        case .add:
            // The second input is the same shape, or one pixel added to every pixel.
            for p in 0..<(o.ih * o.iw) {
                for ch in 0..<o.cin { y[p * o.cin + ch] = x[p * o.cin + ch] + x2![secondIndex(o, p, ch)] }
            }
        case .const:
            y.update(from: wt.v!, count: o.oh * o.ow * o.cout)
        case .convr:
            // im2col per block of output pixels with each axis's own kernel, stride, pad and dilation, then CONV's product
            // on the f32 weights (the file's int8 or f16 widened at load); the activation, then the residual. Softmax runs
            // after the switch, as for CONV.
            let (sh, sw) = ViTModel.axes(o.stride), (ph, pw) = ViTModel.axes(o.pad), (dh, dw) = ViTModel.axes(o.dil)
            var c = Ctx(x: x, y: y, w: wt.w!, b: wt.b, res: x2, H: o.ih, W: o.iw, C: o.cin, k: o.k, stride: sh, pad: ph, dil: dh,
                        OW: o.ow, M: o.cout, K: o.K, act: o.act == 6 ? 0 : o.act, rows: o.oh * o.ow)
            c.kw = o.kw; c.sw = sw; c.pw = pw; c.dw = dw
            items((o.oh * o.ow + convBlock - 1) / convBlock, &c, chunk: 1) { raw, a, b in
                let c = raw!.assumingMemoryBound(to: Ctx.self).pointee
                let K4 = (c.K + 3) / 4 * 4
                let cols = ant_scratch(5, convBlock * K4 * 4)!.assumingMemoryBound(to: Float.self)
                for blk in a..<b {
                    let q0 = blk * convBlock, q1 = min(q0 + convBlock, c.rows)
                    ant_vit_im2col_r(c.x, Int32(c.H), Int32(c.W), Int32(c.C), Int32(c.k), Int32(c.kw), Int32(c.stride), Int32(c.sw), Int32(c.pad),
                                     Int32(c.pw), Int32(c.dil), Int32(c.dw), Int32(c.OW), Int32(q0), Int32(q1), cols)
                    ant_vit_gemm(cols, K4, c.w, c.b, c.res.map { $0 + q0 * c.M }, Int32(c.M), Int32(c.K), c.y! + q0 * c.M, c.M, 0, Int32(q1 - q0), 0,
                                 Int32((c.M + 7) / 8), Int32(c.act))
                }
            }
        case .dwr:
            // Groove's time and band convolutions: each axis its own kernel, stride, pad and dilation (vit_groove.c).
            let (sh, sw) = ViTModel.axes(o.stride), (ph, pw) = ViTModel.axes(o.pad), (dh, dw) = ViTModel.axes(o.dil)
            var c = Ctx(x: x, y: y, w: wt.w!, b: wt.b, res: x2, H: o.ih, W: o.iw, C: o.cin, k: o.k, stride: sh, pad: ph, dil: dh,
                        OW: o.ow, act: o.act == 6 ? 0 : o.act)
            c.kw = o.kw; c.sw = sw; c.pw = pw; c.dw = dw
            items(o.oh * o.ow, &c) { raw, a, b in
                let c = raw!.assumingMemoryBound(to: Ctx.self).pointee
                ant_vit_dwr(c.x, Int32(c.H), Int32(c.W), Int32(c.C), Int32(c.k), Int32(c.kw), Int32(c.stride), Int32(c.sw), Int32(c.pad),
                            Int32(c.pw), Int32(c.dil), Int32(c.dw), c.w, c.b, c.res, Int32(c.OW), Int32(c.act), c.y, Int32(a), Int32(b))
            }
        case .rowaffine:
            var c = Ctx(x: x, y: y, w: wt.v!, b: wt.b, W: o.iw, C: o.cin, act: o.act == 6 ? 0 : o.act)
            items(o.ih, &c) { raw, a, b in
                let c = raw!.assumingMemoryBound(to: Ctx.self).pointee
                ant_vit_row_affine(c.x, Int32(c.W), Int32(c.C), c.w, c.b, Int32(c.act), c.y, Int32(a), Int32(b))
            }
        case .reshape:
            // NHWC values in order: the same buffer read with another shape.
            y.update(from: x, count: o.oh * o.ow * o.cout)
        case .activity:
            // A column is active when its largest value is above the image's largest minus c[0] plus c[1], in f32 as ml-core
            // computes it; an output pixel is the largest of `a` columns.
            let c = wt.v!, H = o.ih, Wd = o.iw
            var colMax = [Float](repeating: -.infinity, count: Wd)
            for r in 0..<H { for col in 0..<Wd { colMax[col] = max(colMax[col], x[r * Wd + col]) } }
            let top = colMax.max() ?? 0
            let threshold = (top - c[0]) + c[1]
            for i in 0..<o.ow {
                var on: Float = 0
                for j in 0..<o.a where colMax[i * o.a + j] > threshold { on = 1 }
                y[i] = on
            }
        case .statspool:
            // Per channel: softmax over the pixels of the scores, c[0] where the mask is 0; the weighted mean, then
            // sqrt(the weighted variance + c[1]).
            let c = wt.v!, n = o.ih * o.iw, C = o.cin, s = x2!, mask = x3!
            backend.pool.parallelFor(C) { a, b in
                for ch in a..<b {
                    var mx = -Float.infinity
                    for p in 0..<n { mx = max(mx, mask[p] == 0 ? c[0] : s[p * C + ch]) }
                    var sum: Double = 0, mean: Double = 0
                    for p in 0..<n {
                        let e = Double(ant_vit_exp((mask[p] == 0 ? c[0] : s[p * C + ch]) - mx))
                        sum += e; mean += e * Double(x[p * C + ch])
                    }
                    mean /= sum
                    var v: Double = 0
                    for p in 0..<n {
                        let e = Double(ant_vit_exp((mask[p] == 0 ? c[0] : s[p * C + ch]) - mx)), d = Double(x[p * C + ch]) - mean
                        v += e * d * d
                    }
                    y[ch] = Float(mean)
                    y[C + ch] = Float((v / sum + Double(c[1])).squareRoot())
                }
            }
        case .ink:
            // Per point, in ml-core's order: (w . x + b) + the stroke's row + the position's row. `run` checked the ids.
            let w = wt.inkW!, b = wt.b!, ids = stroke!, W = o.cout, C = o.cin
            wt.strokes.withUnsafeBufferPointer { strokes in
                wt.positions.withUnsafeBufferPointer { positions in
                    for p in 0..<o.ih {
                        let row = Int(ids[p]) * W
                        for ch in 0..<W {
                            var acc: Float = 0
                            for k in 0..<C { acc += w[ch * C + k] * x[p * C + k] }
                            y[p * W + ch] = acc + b[ch] + strokes[row + ch] + positions[p * W + ch]
                        }
                    }
                }
            }
        case .max:
            let n = o.ih * o.iw
            for ch in 0..<o.cin {
                var m = x[ch]
                for p in 1..<max(n, 1) { m = max(m, x[p * o.cin + ch]) }
                y[ch] = m
            }
        case .mix:
            let K4 = (o.K + 3) / 4 * 4
            let packed = Buf.allocate(capacity: ant_vit_packed_floats(Int32(o.cin), Int32(o.K)))
            defer { packed.deallocate() }
            ant_vit_pack(x, 1, o.cin, Int32(o.cin), Int32(o.K), packed, 0, Int32((o.cin + 7) / 8))
            gemm(UnsafePointer(wt.w!), ldx: K4, packed, bias: nil, M: o.cin, K: o.K, rows: o.ow, y, ldy: o.cin, act: 0)
        }
        // CONV and DW apply theirs before the residual; softmax over the channels for any op.
        if o.act == 6 {
            let n = o.oh * o.ow, C = o.cout
            for p in 0..<n {
                let r = y + p * C
                var mx = -Float.infinity
                for ch in 0..<C { mx = max(mx, r[ch]) }
                var s: Double = 0
                for ch in 0..<C { r[ch] = ant_vit_exp(r[ch] - mx); s += Double(r[ch]) }
                let inv = Float(1 / s)
                for ch in 0..<C { r[ch] *= inv }
            }
        } else if !fused && o.act != 0 {
            ant_vit_act(y, o.oh * o.ow * o.cout, Int32(o.act))
        }
    }

    @inline(__always)
    private func secondIndex(_ o: Op, _ p: Int, _ ch: Int) -> Int { o.secondOnePixel ? ch : p * o.cin + ch }
}
