// Speech enhancement networks from enhance files (family 8 of the container): Clear's DeepFilterNet3 with causal TCNs.
// The file holds fp16 weights; they load as f32, which holds each one exactly, with the matrices packed for the f32
// product. A batch's chunks run on the pool's threads, one chunk to a thread, so a chunk's result doesn't depend on
// how many threads there are or which one ran it.
import CAntKernels

public final class EnhanceNet: @unchecked Sendable {
    public let frames: Int, freqs: Int, erb: Int, df: Int
    public let threads: Int
    /// The shape's fields, as ml-core's writer names them (ml_core.export.ant.enhance.EnhanceShape).
    static let fields = ["frames", "freqs", "erb", "df", "order", "lookahead", "channels", "hidden", "width", "blocks", "groups",
                         "emb_groups", "df_groups"]
    static let tcnSlots = ["enc.tcn", "dec.tcn0", "dec.tcn1", "df.tcn0", "df.tcn1"]
    /// The most floats one chunk's scratch may take (1GB).
    static let maxFloats = 1 << 28
    let map: UnsafeMutableRawPointer, mapSize: Int
    let net: UnsafeMutablePointer<ant_enh_net>
    let pool: Pool
    let scratch: UnsafeMutablePointer<Float>, scratchStride: Int
    private let owned: [UnsafeMutableRawPointer]

    /// Why `s` (the 13 shape fields) isn't a network the kernels run, or nil: the rules ml-core's writer checks.
    static func refusal(_ s: [Int]) -> String? {
        for (i, v) in s.enumerated() where !(1...65536).contains(v) { return "shape \(fields[i]) = \(v), the kernels take 1-65536" }
        let (T, F, E, D, O, la, C, H) = (s[0], s[1], s[2], s[3], s[4], s[5], s[6], s[7])
        if E % 4 != 0 || D % 2 != 0 || C % 2 != 0 { return "erb \(E) must be a multiple of 4, df \(D) and channels \(C) of 2" }
        if D >= F || E > F { return "df \(D) and erb \(E) must fit under freqs \(F)" }
        if la >= T || O < la + 1 { return "lookahead \(la) needs fewer frames than \(T) and an order past it, not \(O)" }
        if 2 * H != (E / 4) * C { return "the encoder's embedding (erb / 4 x channels) must be twice hidden \(H)" }
        if s[9] > 16 { return "blocks \(s[9]): the kernels take at most 16" }
        for (name, (g, ins, outs)) in linears(s) where ins % g != 0 || outs % g != 0 {
            return "\(name): \(g) groups don't split \(ins) inputs and \(outs) outputs"
        }
        return nil
    }

    /// Each grouped linear's (groups, inputs, outputs).
    static func linears(_ s: [Int]) -> [(String, (Int, Int, Int))] {
        let (D, O, C, H, G, Ge, Gd) = (s[3], s[4], s[6], s[7], s[10], s[11], s[12])
        return [("enc.df_emb", (Ge, (D / 2) * C, 2 * H)), ("enc.in", (G, 2 * H, H)), ("enc.out", (G, H, 2 * H)),
                ("dec.in", (G, 2 * H, H)), ("dec.out", (G, H, 2 * H)), ("df.in", (Gd, 2 * H, H)), ("df.skip", (G, 2 * H, H)),
                ("df.out", (G, H, 2 * D * O))]
    }

    /// `threads` includes the caller.
    public init(path file: String, threads: Int) throws {
        let l = try EnhanceNet.load(file, threads: max(1, threads))
        frames = l.frames; freqs = l.freqs; erb = l.erb; df = l.df
        net = l.net; map = l.map; mapSize = l.mapSize; owned = l.owned
        scratch = l.scratch; scratchStride = l.scratchStride
        pool = Pool(threads: max(1, threads))
        self.threads = pool.threads
    }

    struct Loaded {
        var frames: Int, freqs: Int, erb: Int, df: Int
        var net: UnsafeMutablePointer<ant_enh_net>, map: UnsafeMutableRawPointer, mapSize: Int, owned: [UnsafeMutableRawPointer]
        var scratch: UnsafeMutablePointer<Float>, scratchStride: Int
    }

    /// The file's network in f32 and its packed matrices, and scratch for `threads` chunks at once.
    static func load(_ file: String, threads: Int) throws -> Loaded {
        var size = 0
        guard let m = ant_map(file, &size) else { throw AntKernelsError.open(file) }
        var parsed = false
        var owned: [UnsafeMutableRawPointer] = []
        let n = UnsafeMutablePointer<ant_enh_net>.allocate(capacity: 1)
        n.initialize(to: ant_enh_net())
        defer {
            if !parsed {
                for p in owned { ant_free(p) }
                n.deallocate()
                ant_unmap(m, size)
            }
        }
        let c = try Container(base: UnsafeRawPointer(m), size: size)
        guard c.family == AntFamily.enhance.rawValue else { throw AntKernelsError.format("not an enhance file") }
        guard c.version == Container.version else { throw AntKernelsError.format("enhance files are version 3, not \(c.version)") }
        let s = try c.shape(13)
        if let why = EnhanceNet.refusal(s) { throw AntKernelsError.format(why) }
        let (T, F, E, D, O, la, C, H, W, blocks) = (s[0], s[1], s[2], s[3], s[4], s[5], s[6], s[7], s[8], s[9])
        var sh = ant_enh_shape()
        sh.frames = Int32(T); sh.freqs = Int32(F); sh.erb = Int32(E); sh.df = Int32(D); sh.order = Int32(O)
        sh.lookahead = Int32(la); sh.channels = Int32(C); sh.hidden = Int32(H); sh.width = Int32(W); sh.blocks = Int32(blocks)
        sh.groups = Int32(s[10]); sh.emb_groups = Int32(s[11]); sh.df_groups = Int32(s[12])
        let scratchFloats = withUnsafePointer(to: &sh) { Int(ant_enh_scratch($0)) }
        guard scratchFloats <= EnhanceNet.maxFloats else {
            throw AntKernelsError.format("a chunk needs \(scratchFloats) floats of scratch, past \(EnhanceNet.maxFloats)")
        }
        let t = c.table

        func alloc(_ count: Int) throws -> UnsafeMutablePointer<Float> {
            guard let p = ant_alloc(max(1, count) * 4) else { throw AntKernelsError.format("out of memory loading \(file)") }
            owned.append(p)
            return p.assumingMemoryBound(to: Float.self)
        }
        // Each entry's fp16 values as f32; a value that isn't finite is refused.
        func floats(_ name: String, _ count: Int) throws -> UnsafeMutablePointer<Float> {
            let src = try t.raw(name, bytes: count * 2, alignment: 2).assumingMemoryBound(to: UInt16.self)
            let out = try alloc(count)
            for i in 0..<count {
                let v = ant_half(src[i])
                guard v.isFinite else { throw AntKernelsError.format("\(name) holds a value that isn't finite") }
                out[i] = v
            }
            return out
        }
        func release(_ p: UnsafeMutablePointer<Float>) {
            let raw = UnsafeMutableRawPointer(p)
            if let i = owned.lastIndex(of: raw) { owned.remove(at: i) }
            ant_free(raw)
        }
        // M x K rows of `w` (row m at m * K) packed for the product.
        func pack(_ w: UnsafePointer<Float>, _ M: Int, _ K: Int) throws -> UnsafeMutablePointer<Float> {
            let out = try alloc(Int(ant_vit_packed_floats(Int32(M), Int32(K))))
            ant_vit_pack(w, K, 1, Int32(M), Int32(K), out, 0, Int32((M + 7) / 8))
            return out
        }
        func packed(_ name: String, _ M: Int, _ K: Int) throws -> UnsafeMutablePointer<Float> {
            let w = try floats(name, M * K)
            defer { release(w) }
            return try pack(w, M, K)
        }
        // [rows][cols] as [cols][rows].
        func transposed(_ name: String, _ rows: Int, _ cols: Int) throws -> UnsafeMutablePointer<Float> {
            let w = try floats(name, rows * cols)
            defer { release(w) }
            let out = try alloc(rows * cols)
            for r in 0..<rows { for k in 0..<cols { out[k * rows + r] = w[r * cols + k] } }
            return out
        }
        func fconv(_ name: String) throws -> ant_enh_fconv {
            ant_enh_fconv(dw: try transposed("\(name).dw", C, 3), pw: try packed("\(name).pw", C, C), b: try floats("\(name).b", C))
        }
        func linear(_ name: String, _ g: Int, _ ins: Int, _ outs: Int) throws -> ant_enh_linear {
            let gi = ins / g, go = outs / g, stride = Int(ant_vit_packed_floats(Int32(go), Int32(gi)))
            let w = try floats(name, outs * gi)
            defer { release(w) }
            let out = try alloc(g * stride)
            for k in 0..<g {
                ant_vit_pack(w + k * go * gi, gi, 1, Int32(go), Int32(gi), out + k * stride, 0, Int32((go + 7) / 8))
            }
            return ant_enh_linear(groups: Int32(g), ins: Int32(ins), outs: Int32(outs), w: out, stride: stride)
        }

        n.pointee.s = sh
        n.pointee.erb0_w = UnsafePointer(try floats("enc.erb0.w", C * 9))
        n.pointee.erb0_b = UnsafePointer(try floats("enc.erb0.b", C))
        n.pointee.df0_dw = UnsafePointer(try floats("enc.df0.dw", C * 9))
        n.pointee.df0 = ant_enh_fconv(dw: nil, pw: try packed("enc.df0.pw", C, C), b: try floats("enc.df0.b", C))
        n.pointee.erb1 = try fconv("enc.erb1"); n.pointee.erb2 = try fconv("enc.erb2"); n.pointee.erb3 = try fconv("enc.erb3")
        n.pointee.df1 = try fconv("enc.df1")
        n.pointee.t3 = try fconv("dec.t3"); n.pointee.t2 = try fconv("dec.t2"); n.pointee.t1 = try fconv("dec.t1")
        var lin: [String: ant_enh_linear] = [:]
        for (name, (g, ins, outs)) in EnhanceNet.linears(s) { lin[name] = try linear(name, g, ins, outs) }
        n.pointee.df_emb = lin["enc.df_emb"]!; n.pointee.enc_in = lin["enc.in"]!; n.pointee.enc_out = lin["enc.out"]!
        n.pointee.dec_in = lin["dec.in"]!; n.pointee.dec_out = lin["dec.out"]!; n.pointee.df_in = lin["df.in"]!
        n.pointee.df_skip = lin["df.skip"]!; n.pointee.df_out = lin["df.out"]!
        for (i, slot) in EnhanceNet.tcnSlots.enumerated() {
            var k = ant_enh_tcn()
            k.in_w = UnsafePointer(try packed("\(slot).in.w", W, H)); k.in_b = UnsafePointer(try floats("\(slot).in.b", W))
            k.out_w = UnsafePointer(try packed("\(slot).out.w", H, W)); k.out_b = UnsafePointer(try floats("\(slot).out.b", H))
            for j in 0..<blocks {
                let b = "\(slot).b\(j)"
                set(&k.dw, j, Optional(UnsafePointer(try transposed("\(b).dw", W, 3))))
                set(&k.norm_w, j, Optional(UnsafePointer(try floats("\(b).norm.w", W))))
                set(&k.norm_b, j, Optional(UnsafePointer(try floats("\(b).norm.b", W))))
                set(&k.pw_w, j, Optional(UnsafePointer(try packed("\(b).pw.w", W, W))))
                set(&k.pw_b, j, Optional(UnsafePointer(try floats("\(b).pw.b", W))))
            }
            set(&n.pointee.tcn, i, k)
        }
        for i in 0..<4 {
            set(&n.pointee.path_w, i, Optional(UnsafePointer(try floats("dec.p\(i).w", C))))
            set(&n.pointee.path_b, i, Optional(UnsafePointer(try floats("dec.p\(i).b", C))))
        }
        n.pointee.mask_w = UnsafePointer(try transposed("dec.mask.w", C, 3))
        n.pointee.mask_b = UnsafePointer(try floats("dec.mask.b", 1))
        n.pointee.erb_inv = UnsafePointer(try packed("dec.erb_inv", F - D, E))
        // [2 order][C / 2][order] as [2 order][order][C / 2], each output's taps over contiguous channels.
        let convp = try floats("df.convp.dw", 2 * O * (C / 2) * O)
        let dw = try alloc(2 * O * (C / 2) * O)
        for j in 0..<(2 * O) { for ci in 0..<(C / 2) { for k in 0..<O { dw[(j * O + k) * (C / 2) + ci] = convp[(j * (C / 2) + ci) * O + k] } } }
        // Released here, not in a defer: a defer at this scope would run after `owned` is copied into the result.
        release(convp)
        n.pointee.convp_dw = UnsafePointer(dw)
        n.pointee.convp_pw = UnsafePointer(try packed("df.convp.pw", 2 * O, 2 * O))
        n.pointee.convp_b = UnsafePointer(try floats("df.convp.b", 2 * O))

        let stride = (scratchFloats + 15) / 16 * 16
        guard let sp = ant_alloc(stride * threads * 4) else { throw AntKernelsError.format("out of memory loading \(file)") }
        parsed = true
        return Loaded(frames: T, freqs: F, erb: E, df: D, net: n, map: m, mapSize: size, owned: owned,
                      scratch: sp.assumingMemoryBound(to: Float.self), scratchStride: stride)
    }

    deinit {
        ant_free(scratch)
        for p in owned { ant_free(p) }
        net.deallocate()
        ant_unmap(map, mapSize)
    }

    struct RunCtx {
        var net: UnsafePointer<ant_enh_net>
        var spec: UnsafePointer<Float>, erb: UnsafePointer<Float>, dfs: UnsafePointer<Float>, out: UnsafeMutablePointer<Float>
        var n: Int, specFloats: Int, erbFloats: Int, dfFloats: Int
        var scratch: UnsafeMutablePointer<Float>, stride: Int
    }

    /// Each thread takes the next chunk until none are left, in its own scratch.
    static let job: Job = { me, _, raw in
        let c = Counted<RunCtx>.context(raw!), next = Counted<RunCtx>.next(raw!)
        let s = c.scratch + me * c.stride
        while true {
            let i = Int(ant_atomic_fetch_add(next, 1))
            if i >= c.n { break }
            ant_enh_run(c.net, c.spec + i * c.specFloats, c.erb + i * c.erbFloats, c.dfs + i * c.dfFloats, c.out + i * c.specFloats, s)
        }
    }

    struct ParCtx {
        var pool: Pool
    }

    static let parDispatch: ant_enh_par_fn = { parCtx, items, work, workCtx in
        guard let parCtx, let work else { return }
        let pool = parCtx.assumingMemoryBound(to: ParCtx.self).pointee.pool
        pool.parallelFor(Int(items), wide: true) { a, b in
            work(workCtx, Int32(a), Int32(b))
        }
    }

    /// `n` chunks: spec [n][2][freqs][frames], featErb [n][erb][frames] and featSpec [n][2][df][frames], into out
    /// [n][2][freqs][frames], which must not overlap them. One caller at a time.
    public func run(n: Int, spec: UnsafePointer<Float>, featErb: UnsafePointer<Float>, featSpec: UnsafePointer<Float>,
                    into out: UnsafeMutablePointer<Float>) {
        precondition(n >= 0)
        guard n > 0 else { return }
        if n < threads && threads > 1 {
            let specFloats = 2 * freqs * frames, erbFloats = erb * frames, dfFloats = 2 * df * frames
            var pc = ParCtx(pool: pool)
            pool.withCaller {
                withUnsafeMutablePointer(to: &pc) { pcp in
                    for i in 0..<n {
                        ant_enh_run_par(UnsafePointer(net), spec + i * specFloats, featErb + i * erbFloats,
                                        featSpec + i * dfFloats, out + i * specFloats, scratch,
                                        EnhanceNet.parDispatch, UnsafeMutableRawPointer(pcp))
                    }
                }
            }
            return
        }
        var c = Counted(context: RunCtx(net: UnsafePointer(net), spec: spec, erb: featErb, dfs: featSpec, out: out, n: n,
                                        specFloats: 2 * freqs * frames, erbFloats: erb * frames, dfFloats: 2 * df * frames,
                                        scratch: scratch, stride: scratchStride))
        pool.withCaller { withUnsafeMutablePointer(to: &c) { pool.run(EnhanceNet.job, UnsafeMutableRawPointer($0), wide: true) } }
    }
}

/// Element `i` of a C array Swift imports as a tuple.
private func set<T, E>(_ tuple: inout T, _ i: Int, _ v: E) {
    withUnsafeMutableBytes(of: &tuple) { $0.storeBytes(of: v, toByteOffset: i * MemoryLayout<E>.stride, as: E.self) }
}
