// The CPU backend: the C kernels for the CPU's instruction set, run on a pool, with matrices repacked for them at load.
import CAntKernels
#if canImport(Glibc)
import Glibc
#elseif canImport(Android)
import Android
#elseif canImport(Darwin)
import Darwin
#elseif canImport(WASILibc)
import WASILibc
#endif
#if arch(wasm32)
import Synchronization
#endif

/// The CPU kernels' products: the fewest rows that run the packed per-row int8 product. Fewer rows run the block-scaled
/// product (activations per 32 inputs, weight scales per four rows), an arithmetic the GPU kernels don't implement, so
/// a GPU encoder takes only windows of at least this many frames (ConformerGPU.minFrames).
public enum CPUProducts {
    public static let packedMinRows = 8
}

/// A block-scaled product of a quantized matrix by quantized rows (q4_mul / q8_mul), taken by threads in
/// chunks of groups from `next`, so a faster core does more of the work instead of waiting for the slowest share.
struct LinearJob {
    var w: Q4Matrix; var x: Q8Rows; var n: Int; var y: UnsafeMutablePointer<Float>; var active: Int

    static let run: Job = { me, _, raw in
        let c = Counted<LinearJob>.context(raw!)
        guard me < c.active else { return }
        let next = Counted<LinearJob>.next(raw!)
        let g = Int32(c.w.groups)
        // Eight chunks per thread: the prime core waits less for the last chunk of a slower one, and a chunk's setup
        // stays small beside its work.
        #if os(WASI)
        // WEB PROTOTYPE: one call over every group; the kernel table hands it to the page's kernel threads.
        let chunk = g
        #else
        let chunk = max(1, (g + Int32(c.active) * 8 - 1) / (Int32(c.active) * 8))
        #endif
        while true {
            let a = ant_atomic_fetch_add(next, chunk)
            if a >= g { break }
            let b = min(a + chunk, g)
            let t = c.x.transposedFor(c.n)
            (c.w.q8 ? kernels.q8_mul : kernels.q4_mul)!(c.w.codes, c.w.scales, Int32(c.w.blocks), Int32(c.w.rows), c.x.codes, c.x.scales,
                                                       t?.0, t?.1, Int32(c.n), Int32(c.w.cols), c.y, a, b)
        }
    }
}

/// The pool the ops run on, matrices repacked for the per-row int8 product, and the ops' own scratch.
final class CPUBackend: AntBackend {
    typealias Buffer = UnsafeMutablePointer<Float>
    let pool: Pool
    let linearJob: UnsafeMutablePointer<Counted<LinearJob>>
    /// Threads for one-row products, which are memory-bound with the dot product.
    let gemvThreads: Int
    let profile = CPUProfile.current
    /// Inputs per activation scale in the packed product, 0 for one per row. Set before `prepare`. A text encoder's
    /// hidden states carry outlier channels that a per-row scale flattens.
    var activationBlock = 0
    /// The text encoder's order for its LayerNorms and x86 block-scaled products (text_layer_norm, text_b8_mul): the
    /// reference's, which Arm takes too, so every CPU gives the same bits.
    var textOrder = false

    init(pool: Pool, gemvThreads: Int) {
        self.pool = pool; self.gemvThreads = gemvThreads
        linearJob = .allocate(capacity: 1)
    }

    deinit {
        for q in rowsQ.values { q.free() }
        scores?.deallocate(); textWork?.deallocate()
        linearJob.deallocate(); xp?.deallocate(); xs?.deallocate()
        #if arch(x86_64)
        xu?.deallocate(); padY?.deallocate(); sums?.deallocate()
        #endif
    }

    /// body(arg, a, b) over [0, count) in chunks across the pool's first `narrow` threads.
    @inline(__always)
    func parallel(_ count: Int, _ arg: UnsafeMutableRawPointer?, wide: Bool = false,
                  _ body: @convention(c) (UnsafeMutableRawPointer?, Int, Int) -> Void) {
        pool.items(count, body, arg, wide: wide)
    }

    func byRows(_ n: Int, wide: Bool = false, _ body: (Int, Int) -> Void) {
        if n >= 8 { pool.parallelFor(n, wide: wide, body) } else { body(0, n) }
    }

    func buffer(floats: Int) -> Buffer { .allocate(capacity: max(floats, 1)) }
    func release(_ b: Buffer) { b.deallocate() }
    func host(_ p: UnsafeMutablePointer<Float>) -> Buffer { p }

    /// Activation rows per width, grown to the most rows asked.
    var rowsQ: [Int: Q8Rows] = [:]
    func rows(_ cols: Int, _ n: Int) -> Q8Rows {
        var grown = n
        if let old = rowsQ[cols] {
            if old.capacity >= n { return old }
            old.free()
            grown = max(n, old.capacity * 2)
        }
        let q = Q8Rows(cols: cols, capacity: grown)
        rowsQ[cols] = q
        return q
    }

    func linear(_ w: Q4Matrix, _ x: Buffer, rows n: Int, into y: Buffer, bias: UnsafePointer<Float>?, siluInput: Bool, reluOutput: Bool) {
        linear(w, x, rows(w.cols, n), n, y, bias: bias, siluInput: siluInput, reluOutput: reluOutput)
    }

    /// y[rows][w.rows] = W x + bias, rows of x quantized into q; SiLU on x first, ReLU on y after, when asked.
    func linear(_ w: Q4Matrix, _ x: UnsafePointer<Float>, _ q: Q8Rows, _ n: Int, _ y: UnsafeMutablePointer<Float>, bias: UnsafePointer<Float>? = nil,
                siluInput: Bool = false, reluOutput: Bool = false) {
        ready(w, n)
        #if arch(arm64) || arch(wasm32)
        if w.rowScales != nil, let p = packed[UnsafeRawPointer(w.codes)] {
            linearI8(p, w, x, n, y, bias: bias, silu: siluInput, relu: reluOutput)
            return
        }
        #elseif arch(x86_64)
        if let p = packed[UnsafeRawPointer(w.codes)], p.b4 {
            linearB4(p, w, x, n, y, silu: siluInput)
            if let bias { byRows(n) { a, b in for i in a..<b { addInPlace(y + i * w.rows, bias, w.rows) } } }
            if reluOutput { byRows(n) { a, b in reluInPlace(y + a * w.rows, (b - a) * w.rows) } }
            return
        }
        if w.rowScales != nil, let p = packed[UnsafeRawPointer(w.codes)] {
            linearI8(p, w, x, n, y, bias: bias, silu: siluInput)
            if reluOutput { byRows(n) { a, b in reluInPlace(y + a * w.rows, (b - a) * w.rows) } }
            return
        }
        #endif
        if n >= CPUProducts.packedMinRows, let p = packed[UnsafeRawPointer(w.codes)] {
            #if arch(arm64) || arch(wasm32)
            linearI8(p, w, x, n, y, bias: bias, silu: siluInput, relu: reluOutput)
            return
            #elseif arch(x86_64)
            linearI8(p, w, x, n, y, bias: bias, silu: siluInput)
            if reluOutput { byRows(n) { a, b in reluInPlace(y + a * w.rows, (b - a) * w.rows) } }
            return
            #endif
        }
        if siluInput { byRows(n) { a, b in kernels.silu!(UnsafeMutablePointer(mutating: x) + a * w.cols, Int32((b - a) * w.cols)) } }
        quantize(q, x, n)
        linearJob.pointee = Counted(context: LinearJob(w: w, x: q, n: n, y: y, active: n == 1 ? gemvThreads : pool.threads))
        pool.run(LinearJob.run, UnsafeMutableRawPointer(linearJob), wide: n > 1)
        if let bias { byRows(n) { a, b in for i in a..<b { addInPlace(y + i * w.rows, bias, w.rows) } } }
        if reluOutput { byRows(n) { a, b in reluInPlace(y + a * w.rows, (b - a) * w.rows) } }
    }

    struct QuantCtx { var q: Q8Rows; var x: UnsafePointer<Float>; var n: Int }
    /// Arm: quantize the per-row product's activations across the pool, as x86 always does (the decoder sets it).
    var wideQuantize = false
    /// q.quantize(x, n), on x86 (and on Arm when wideQuantize) across the pool: tiles of rows quantized and transposed
    /// per thread where the product reads them. Each row's codes are the same whichever thread writes them.
    @inline(__always)
    func quantize(_ q: Q8Rows, _ x: UnsafePointer<Float>, _ n: Int) {
        #if arch(x86_64)
        let wide = true
        #else
        let wide = wideQuantize
        #endif
        if wide && n >= 8 {
            var c = QuantCtx(q: q, x: x, n: n)
            withUnsafeMutablePointer(to: &c) { cp in
                if q.tile > 0 {
                    parallel((n + q.tile - 1) / q.tile, UnsafeMutableRawPointer(cp)) { a, t0, t1 in
                        let c = a!.assumingMemoryBound(to: QuantCtx.self).pointee
                        kernels.quantize_tiles!(c.x, Int32(c.n), Int32(c.q.cols), Int32(t0), Int32(t1), c.q.codes, c.q.scales,
                                                c.q.transposed, c.q.transposedScales)
                    }
                } else {
                    parallel(n, UnsafeMutableRawPointer(cp)) { a, j0, j1 in
                        let c = a!.assumingMemoryBound(to: QuantCtx.self).pointee
                        kernels.quantize_rows!(c.x, Int32(c.q.cols), Int32(j0), Int32(j1), c.q.codes, c.q.scales)
                    }
                }
            }
            q.transposedRows.pointee = q.tile > 0 ? n : -1
            return
        }
        q.quantize(x, n)
    }

    // MARK: per-row int8 product

    /// A matrix repacked for the per-row int8 product: int8 panels and one scale per row (eight-row panels on Arm,
    /// 16-row ones on x86, with -128 x each row's code sum as corr), or the block-scaled panels (x86, and Arm's
    /// i8w_mul).
    final class Packed {
        let w: UnsafeMutablePointer<Int8>, s: UnsafeMutablePointer<Float>, corr: UnsafeMutablePointer<Int32>
        /// The block-scaled layout: on x86 x86_b8_mul's (a scale and a correction per row and 32 inputs), on Arm
        /// i8w_mul's (a weight scale per row and 32 inputs).
        var blocks = false
        /// x86: a Q8C matrix's, whose activations take one scale per token over all of K, as Arm's do. Its rows run to
        /// the next multiple of 16 (paddedRows), the rows past the matrix's zero. Without VNNI its activations are
        /// signed (x86_i8s_mul, corr 0).
        var q8c = false, paddedRows = 0, signedX = false
        /// Arm: every code within +-8 (a Q4 matrix kept exactly), for i8_mul_small.
        var small = false
        /// A Q6C matrix's six-bit codes: on Arm the file's panels as they are, for i6_mul; on x86 its 16-row panels'
        /// units (ant_x86_q6_repack), for x86_i6_mul.
        var six = false
        /// x86: a Q4 matrix's 16-row panels, four bits a code (ant_x86_b4_pack), with its fp16 scales in halves.
        var b4 = false, halves: UnsafeMutablePointer<UInt16>? = nil
        /// wasm: a Q8C matrix's file bytes repacked in place into ant_i8_panels4's layout (four-byte tiles), the browser's
        /// file being the module's own memory; read a row's codes with `rowCodes`.
        var inPlace = false
        /// Whether w and s are this object's own (not a mapped file's).
        let owned: Bool
        init(rows: Int, cols: Int, groups: Int = 1, scales: Int? = nil) {
            w = .allocate(capacity: rows * cols); s = .allocate(capacity: scales ?? rows); corr = .allocate(capacity: rows * groups)
            owned = true
        }
        /// A Q8C matrix's file layout as it is, which is this product's (eight-row panels of eight-byte tiles).
        init(mapped w: UnsafePointer<Int8>, scales s: UnsafePointer<Float>) {
            self.w = UnsafeMutablePointer(mutating: w); self.s = UnsafeMutablePointer(mutating: s); corr = .allocate(capacity: 1)
            owned = false
        }
        deinit { if owned { s.deallocate(); w.deallocate() }; corr.deallocate(); halves?.deallocate() }
    }
    var packed: [UnsafeRawPointer: Packed] = [:]
    #if arch(wasm32)
    /// The Q8C codes repacked in place (Packed.inPlace), by address, for every backend in the module.
    static let repackedInPlace = Mutex<Set<Int>>([])
    #endif
    /// Matrices whose repack waits for their first product over packedMinRows rows or more (packLater): a GPU encodes
    /// the long windows, so most never repack and their int8 copies never take memory. The products are the same either way.
    var deferred: [UnsafeRawPointer: Q4Matrix] = [:]
    func packLater(_ ms: [Q4Matrix]) { for m in ms { deferred[UnsafeRawPointer(m.codes)] = m } }
    /// Every deferred matrix repacked now (the CPU encodes after all).
    public func packDeferred() {
        transient = false; lastKey = nil; lastMatrix = nil
        let ms = Array(deferred.values); deferred = [:]; if !ms.isEmpty { prepare(ms) }
    }
    /// Deferred matrices repack for each use and only the latest copy is kept, so the int8 copies take one matrix's
    /// memory instead of the whole encoder's (a CPU slot beside a GPU on a phone). Slower by the repacks.
    public var transient = false
    var lastKey: UnsafeRawPointer? = nil, lastMatrix: Q4Matrix? = nil
    @inline(__always) func ready(_ w: Q4Matrix, _ n: Int) {
        guard n >= CPUProducts.packedMinRows, !deferred.isEmpty || lastKey != nil else { return }
        let key = UnsafeRawPointer(w.codes)
        if transient {
            if key == lastKey { return }
            guard let m = deferred.removeValue(forKey: key) else { return }
            if let k = lastKey, let lm = lastMatrix { packed.removeValue(forKey: k); deferred[k] = lm }
            prepare([m])
            lastKey = key; lastMatrix = m
            return
        }
        if let m = deferred.removeValue(forKey: key) { prepare([m]) }
    }

    #if arch(x86_64)
    /// Inputs per activation scale of the per-row product: the profile's group when it divides K, else the row.
    @inline(__always) func group(_ K: Int) -> Int {
        let g = activationBlock > 0 ? activationBlock : profile.productGroup
        return g > 0 && K % g == 0 ? g : K
    }
    var xu: UnsafeMutablePointer<UInt8>? = nil, xuCap = 0
    /// A padded Q8C product's output rows (linearI8).
    var padY: UnsafeMutablePointer<Float>? = nil, padCap = 0
    static let lanes = 16
    #else
    static let lanes = 4
    /// The per-row product in eight-byte tiles (SMMLA), which the fused LayerNorm and SiLU passes don't write.
    static let wideTiles = kernels.i8_bytes == 8
    #endif

    struct Attention {
        var big: UnsafeMutablePointer<Float>; var T: Int; var Tk: Int; var work: Int; var W: Int; var D: Int; var u: UnsafePointer<Float>
        var v: UnsafePointer<Float>; var rel: UnsafePointer<Float>; var F: Int; var scale: Float; var s: UnsafeMutablePointer<Float>
        var out: UnsafeMutablePointer<Float>; var group: Int; var positions: OpaquePointer?
    }
    /// Attention in items of (head, this many query rows).
    static let queryBlock = 32
    #if arch(arm64) || arch(wasm32)
    static let attentionRows: ItemsBody = { raw, a, b in
        let s = raw!.assumingMemoryBound(to: Attention.self).pointee
        let qb = queryBlock, nb = (s.T + qb - 1) / qb
        for i in a..<b {
            let hd = i / nb, i0 = (i % nb) * qb, i1 = min(s.T, i0 + qb)
            kernels.rel_attention_rows!(s.big, Int32(s.T), Int32(s.Tk), Int32(s.W), Int32(s.D), s.u, s.v, s.scale, s.s + hd * s.work, s.out,
                                        Int32(hd), Int32(i0), Int32(i1))
        }
    }
    #endif
    /// Floats of attention scratch per head.
    static func attentionWork(_ T: Int, _ Tk: Int, _ D: Int) -> Int {
        #if arch(arm64) || arch(wasm32)
        return max(ant_rel_attention_work(Int32(T), Int32(Tk), Int32(D)), (ant_rel_attention_i8_work(Int32(T), Int32(Tk), Int32(D)) + 3) / 4)
        #else
        return ant_rel_attention_work(Int32(T), Int32(Tk), Int32(D))
        #endif
    }
    var xp: UnsafeMutablePointer<Int8>? = nil, xpCap = 0
    var xs: UnsafeMutablePointer<Float>? = nil, xsCap = 0

    struct PackCtx { var w: Q4Matrix; var out: UnsafeMutablePointer<Int8>; var s: UnsafeMutablePointer<Float>; var corr: UnsafeMutablePointer<Int32>? = nil
                     var top: UnsafeMutablePointer<Int32>? = nil; var group = 0; var offset = false
                     var halves: UnsafeMutablePointer<UInt16>? = nil }
    struct QCtx { var x: UnsafePointer<Float>; var n: Int; var K: Int; var out: UnsafeMutablePointer<Int8>; var xs: UnsafeMutablePointer<Float>; var silu: Bool }
    struct GCtx { var w: UnsafePointer<Int8>; var ws: UnsafePointer<Float>; var bias: UnsafePointer<Float>?; var rows: Int; var K: Int
                  var xp: UnsafePointer<Int8>; var xs: UnsafePointer<Float>; var n: Int; var y: UnsafeMutablePointer<Float>
                  var corr: UnsafePointer<Int32>? = nil; var xu: UnsafePointer<UInt8>? = nil; var group = 0; var small = false
                  var ks = 0; var tb = 0; var panels = 0; var relu = false; var panelOuter = false; var textOrder = false; var signedX = false; var six = false }

    /// Hands a mapped range's pages back to the file once its codes live in a packed copy; a later read faults them in.
    static func dropPages(_ p: UnsafeRawPointer, _ bytes: Int) {
        #if canImport(Glibc) || canImport(Android) || canImport(Darwin)
        let page = Int(sysconf(Int32(_SC_PAGESIZE)))
        let lo = (Int(bitPattern: p) + page - 1) / page * page, hi = (Int(bitPattern: p) + bytes) / page * page
        guard hi > lo, let start = UnsafeMutableRawPointer(bitPattern: lo) else { return }
        _ = madvise(start, hi - lo, MADV_DONTNEED)
        #endif
    }

    /// Q8C matrices for the per-row product: the file's panels as they are on SMMLA, else rows taken out of them and
    /// packed. False when this CPU has no per-row product for them.
    /// `mapped`: the codes are a mapped file's (read-only, private), whose pages may go back once copied; never heap.
    func packRowScaled(_ ms: [Q4Matrix], mapped: Bool = false) -> Bool {
        #if arch(arm64) || arch(wasm32)
        // The mapped pages go back in one madvise per 12MB of repacked matrices, about a layer (the span since the last).
        var lo = Int.max, hi = 0
        for m in ms where packed[UnsafeRawPointer(m.codes)] == nil {
            guard let rs = m.rowScales else { continue }
            let codes = UnsafeRawPointer(m.codes).assumingMemoryBound(to: Int8.self)
            if m.q6 {
                // Six-bit panels stay as mapped; i6_mul unpacks each to the product's tiles as it runs.
                let p = Packed(mapped: codes, scales: rs)
                p.six = true
                packed[UnsafeRawPointer(m.codes)] = p
                continue
            }
            if CPUBackend.wideTiles {
                packed[UnsafeRawPointer(m.codes)] = Packed(mapped: codes, scales: rs)
                continue
            }
            #if arch(wasm32)
            // A browser's file is bytes the page wrote into this module's memory, never mapped from disk: the panels
            // are repacked where they are, so the weights are held once. The bytes are repacked once per file, whoever
            // opens it again.
            if mapped {
                let key = Int(bitPattern: codes)
                let mine = CPUBackend.repackedInPlace.withLock { $0.insert(key).inserted }
                if mine {
                    var c = PackCtx(w: m, out: UnsafeMutablePointer(mutating: codes), s: UnsafeMutablePointer(mutating: rs))
                    withUnsafeMutablePointer(to: &c) { cp in
                        parallel(m.rows / 8, UnsafeMutableRawPointer(cp)) { a, g0, g1 in
                            let c = a!.assumingMemoryBound(to: PackCtx.self).pointee
                            ant_i8_panels4_inplace(c.out, Int32(c.w.cols), Int32(g0), Int32(g1))
                        }
                    }
                }
                let p = Packed(mapped: codes, scales: rs)
                p.inPlace = true
                packed[UnsafeRawPointer(m.codes)] = p
                continue
            }
            #endif
            let n = m.rows * m.cols
            let p = Packed(rows: m.rows, cols: m.cols)
            var c = PackCtx(w: m, out: p.w, s: p.s)
            withUnsafeMutablePointer(to: &c) { cp in
                parallel(m.rows / 8, UnsafeMutableRawPointer(cp)) { a, g0, g1 in
                    let c = a!.assumingMemoryBound(to: PackCtx.self).pointee
                    ant_i8_panels4(UnsafeRawPointer(c.w.codes).assumingMemoryBound(to: Int8.self), Int32(c.w.cols), c.out, Int32(g0), Int32(g1))
                }
            }
            p.s.update(from: rs, count: m.rows)
            packed[UnsafeRawPointer(m.codes)] = p
            if mapped {
                lo = min(lo, Int(bitPattern: codes)); hi = max(hi, Int(bitPattern: codes) + n)
                if hi - lo >= 12 << 20, let start = UnsafeRawPointer(bitPattern: lo) {
                    CPUBackend.dropPages(start, hi - lo); lo = .max; hi = 0
                }
            }
        }
        if hi > lo, let start = UnsafeRawPointer(bitPattern: lo) { CPUBackend.dropPages(start, hi - lo) }
        return true
        #elseif arch(x86_64)
        // Repacked into the per-row product's 16-row panels with one activation group over all of K: the same int32 sums
        // as Arm's per-token product, and the same epilogue. VNNI takes the activations unsigned (x + 128, corr -128 x the
        // codes), AVX2 signed (x86_i8s_mul). The mapped codes go back once each matrix is copied (the embedding's rows are
        // read from the file again for the tokens a step embeds). The activations are quantized 32 inputs at a time, so K
        // is a multiple of 32.
        guard profile.isa != ANT_ISA_SCALAR, !ms.contains(where: { $0.rowScales != nil && $0.cols % 32 != 0 }) else { return !ms.contains { $0.rowScales != nil } }
        for m in ms where packed[UnsafeRawPointer(m.codes)] == nil && m.rowScales != nil && m.q6 {
            // Six bits a code still, in x86's own panel order; the product loop unpacks each unit as it loads it.
            let R = (m.rows + 15) / 16 * 16
            let p = Packed(rows: R, cols: m.cols * 3 / 4)
            p.q8c = true; p.six = true; p.paddedRows = R; p.signedX = !profile.vnni
            var c = PackCtx(w: m, out: p.w, s: p.s, corr: p.corr, offset: profile.vnni)
            withUnsafeMutablePointer(to: &c) { cp in
                parallel(R / 16, UnsafeMutableRawPointer(cp)) { a, p0, p1 in
                    let c = a!.assumingMemoryBound(to: PackCtx.self).pointee
                    ant_x86_q6c_prep(c.w.codes, c.w.rowScales!, Int32(c.w.rows), Int32(c.w.cols), c.offset ? 1 : 0, c.s, c.corr!, Int32(p0), Int32(p1))
                    ant_x86_q6_repack(c.w.codes, Int32(c.w.rows), Int32(c.w.cols), UnsafeMutableRawPointer(c.out).assumingMemoryBound(to: UInt8.self),
                                      Int32(p0), Int32(p1))
                }
            }
            packed[UnsafeRawPointer(m.codes)] = p
            if mapped { CPUBackend.dropPages(UnsafeRawPointer(m.codes), m.rows * m.cols * 3 / 4) }
        }
        for m in ms where packed[UnsafeRawPointer(m.codes)] == nil && m.rowScales != nil {
            let R = (m.rows + 15) / 16 * 16
            let p = Packed(rows: R, cols: m.cols, groups: 1)
            p.q8c = true
            p.paddedRows = R
            p.signedX = !profile.vnni
            var c = PackCtx(w: m, out: p.w, s: p.s, corr: p.corr, offset: profile.vnni)
            withUnsafeMutablePointer(to: &c) { cp in
                parallel(R / 16, UnsafeMutableRawPointer(cp)) { a, p0, p1 in
                    let c = a!.assumingMemoryBound(to: PackCtx.self).pointee
                    ant_x86_q8c_pack(UnsafeRawPointer(c.w.codes).assumingMemoryBound(to: Int8.self), c.w.rowScales!, Int32(c.w.rows),
                                     Int32(c.w.cols), c.offset ? 1 : 0, c.out, c.s, c.corr!, Int32(p0), Int32(p1))
                }
            }
            packed[UnsafeRawPointer(m.codes)] = p
            if mapped { CPUBackend.dropPages(UnsafeRawPointer(m.codes), m.rows * m.cols) }
        }
        return true
        #else
        return !ms.contains { $0.rowScales != nil }
        #endif
    }

    /// x86: Q4 matrices into 16-row panels for x86_b4_mul, which unpacks their four-bit codes in registers (the same
    /// bytes as the file's, in the order its loop reads them). Elsewhere, or on a CPU without the kernel, nothing.
    /// `mapped`: as packRowScaled's.
    func packQ4(_ ms: [Q4Matrix], mapped: Bool = false) {
        #if arch(x86_64)
        guard kernels.x86_b4_mul != nil else { return }
        for m in ms where packed[UnsafeRawPointer(m.codes)] == nil && !m.q8 && m.rowScales == nil && m.rows % 16 == 0 && m.cols % 32 == 0 {
            let p = Packed(rows: m.rows, cols: m.cols / 2, scales: 1)
            p.b4 = true
            p.halves = .allocate(capacity: m.rows * m.blocks)
            var c = PackCtx(w: m, out: p.w, s: p.s)
            c.halves = p.halves
            withUnsafeMutablePointer(to: &c) { cp in
                parallel(m.rows / 16, UnsafeMutableRawPointer(cp)) { a, p0, p1 in
                    let c = a!.assumingMemoryBound(to: PackCtx.self).pointee
                    ant_x86_b4_pack(c.w.codes, c.w.scales, Int32(c.w.cols), UnsafeMutableRawPointer(c.out).assumingMemoryBound(to: UInt8.self),
                                    c.halves!, Int32(p0), Int32(p1))
                }
            }
            packed[UnsafeRawPointer(m.codes)] = p
            if mapped {
                CPUBackend.dropPages(UnsafeRawPointer(m.codes), m.rows * m.cols / 2)
                CPUBackend.dropPages(UnsafeRawPointer(m.scales), m.rows * m.blocks * 2)
            }
        }
        #endif
    }

    /// Repack the matrices the encoder multiplies by many rows. Once, at load, across the pool.
    func pack(_ ms: [Q4Matrix]) {
        #if arch(arm64) || arch(wasm32)
        // Without a block-scaled product on these panels, the products stay on the block kernels unpacked.
        if activationBlock > 0 && kernels.i8b_mul == nil { return }
        // A Q8 matrix whose blocks scale apart keeps its scales on i8w_mul's panels where the CPU has it (the dot
        // product, SMMLA), else stays on the block kernels; the per-row panels would requantize each row to one scale.
        for m in ms where packed[UnsafeRawPointer(m.codes)] == nil && m.rows % 8 == 0 && m.cols % 32 == 0
            && ant_x86_i8_uniform(m.scales, Int32(m.rows), Int32(m.blocks)) == 0 && m.q8 && activationBlock == 32 && kernels.i8w_mul != nil {
            let p = Packed(rows: m.rows, cols: m.cols, scales: m.rows * m.blocks)
            p.blocks = true
            var c = PackCtx(w: m, out: p.w, s: p.s)
            withUnsafeMutablePointer(to: &c) { cp in
                parallel(m.rows / 8, UnsafeMutableRawPointer(cp)) { a, g0, g1 in
                    let c = a!.assumingMemoryBound(to: PackCtx.self).pointee
                    ant_i8_pack_blocks(c.w.codes, c.w.scales, Int32(c.w.rows), Int32(c.w.cols), c.out, c.s, Int32(g0 * 8), Int32(g1 * 8))
                    if CPUBackend.wideTiles { ant_i8_panels8(c.out, Int32(c.w.cols), Int32(g0), Int32(g1)) }
                }
            }
            packed[UnsafeRawPointer(m.codes)] = p
        }
        for m in ms where packed[UnsafeRawPointer(m.codes)] == nil && m.rows % 8 == 0 && m.cols % 32 == 0
            && ant_x86_i8_uniform(m.scales, Int32(m.rows), Int32(m.blocks)) != 0 {
            let p = Packed(rows: m.rows, cols: m.cols)
            // Each chunk's largest code at its first panel's index.
            let top = UnsafeMutablePointer<Int32>.allocate(capacity: m.rows / 8)
            top.initialize(repeating: 0, count: m.rows / 8)
            var c = PackCtx(w: m, out: p.w, s: p.s, top: top)
            withUnsafeMutablePointer(to: &c) { cp in
                parallel(m.rows / 8, UnsafeMutableRawPointer(cp)) { a, g0, g1 in
                    let c = a!.assumingMemoryBound(to: PackCtx.self).pointee
                    c.top![g0] = ant_i8_pack(c.w.codes, c.w.scales, c.w.q8 ? 1 : 0, Int32(c.w.rows), Int32(c.w.cols), c.out, c.s, Int32(g0 * 8), Int32(g1 * 8))
                    if CPUBackend.wideTiles { ant_i8_panels8(c.out, Int32(c.w.cols), Int32(g0), Int32(g1)) }
                }
            }
            p.small = (0..<(m.rows / 8)).allSatisfy { top[$0] <= 8 }
            top.deallocate()
            packed[UnsafeRawPointer(m.codes)] = p
        }
        #elseif arch(x86_64)
        // Without VNNI only the text encoder packs, and only its block-scaled matrices: text_b8_mul takes the block
        // kernels' order, so its products are the same bits as unpacked; every other model keeps the unpacked kernels.
        guard profile.vnni || textOrder else { return }
        for m in ms where packed[UnsafeRawPointer(m.codes)] == nil && m.rows % 16 == 0 && m.cols % 32 == 0 {
            let uniform = ant_x86_i8_uniform(m.scales, Int32(m.rows), Int32(m.blocks)) != 0
            if !profile.vnni && uniform { continue }
            if uniform {
                let p = Packed(rows: m.rows, cols: m.cols, groups: m.cols / group(m.cols))
                var c = PackCtx(w: m, out: p.w, s: p.s, corr: p.corr, group: group(m.cols))
                withUnsafeMutablePointer(to: &c) { cp in
                    parallel(m.rows / 16, UnsafeMutableRawPointer(cp)) { a, g0, g1 in
                        let c = a!.assumingMemoryBound(to: PackCtx.self).pointee
                        ant_x86_i8_pack(c.w.codes, c.w.scales, c.w.q8 ? 1 : 0, Int32(c.w.rows), Int32(c.w.cols), Int32(c.group), c.out, c.s, c.corr,
                                        Int32(g0 * 16), Int32(g1 * 16))
                    }
                }
                packed[UnsafeRawPointer(m.codes)] = p
            } else {
                let p = Packed(rows: m.rows, cols: m.cols, groups: m.blocks, scales: m.rows * m.blocks)
                p.blocks = true
                var c = PackCtx(w: m, out: p.w, s: p.s, corr: p.corr)
                withUnsafeMutablePointer(to: &c) { cp in
                    parallel(m.rows / 16, UnsafeMutableRawPointer(cp)) { a, p0, p1 in
                        let c = a!.assumingMemoryBound(to: PackCtx.self).pointee
                        ant_x86_b8_pack(c.w.codes, c.w.scales, c.w.q8 ? 1 : 0, Int32(c.w.rows), Int32(c.w.cols), c.out, c.s, c.corr!, Int32(p0), Int32(p1))
                    }
                }
                packed[UnsafeRawPointer(m.codes)] = p
            }
        }
        #endif
    }

    #if arch(arm64) || arch(wasm32)
    /// One chunk [a, b) of panels for tokens [0, n) of the context.
    @inline(__always)
    static func i8Panels(_ c: GCtx, _ a: Int, _ b: Int, _ xp: UnsafePointer<Int8>, _ xs: UnsafePointer<Float>, _ n: Int, _ y: UnsafeMutablePointer<Float>) {
        if c.six { kernels.i6_mul!(c.w, c.ws, c.bias, Int32(c.rows), Int32(c.K), xp, xs, Int32(n), y, Int32(a), Int32(b)) }
        else if c.ks > 0 { kernels.i8_mul_small_ks!(c.w, c.ws, c.bias, Int32(c.rows), Int32(c.K), Int32(c.ks), xp, xs, Int32(n), y, Int32(a), Int32(b)) }
        else { (c.small ? kernels.i8_mul_small : kernels.i8_mul)!(c.w, c.ws, c.bias, Int32(c.rows), Int32(c.K), xp, xs, Int32(n), y, Int32(a), Int32(b)) }
        if c.relu { for t in 0..<n { reluInPlace(y + t * c.rows + a * 8, (b - a) * 8) } }
    }
    static let i8Body: ItemsBody = { raw, a, b in
        let c = raw!.assumingMemoryBound(to: GCtx.self).pointee
        if c.tb > 0 {
            // Items are token block major: block i / panels, panel i % panels.
            var i = a
            while i < b {
                let blk = i / c.panels, g0 = i % c.panels, g1 = min(c.panels, g0 + (b - i))
                let t0 = blk * c.tb
                if c.panelOuter {
                    for g in g0..<g1 { i8Panels(c, g, g + 1, c.xp + t0 * c.K, c.xs + t0, min(c.tb, c.n - t0), c.y + t0 * c.rows) }
                } else {
                    i8Panels(c, g0, g1, c.xp + t0 * c.K, c.xs + t0, min(c.tb, c.n - t0), c.y + t0 * c.rows)
                }
                i += g1 - g0
            }
            return
        }
        i8Panels(c, a, b, c.xp, c.xs, c.n, c.y)
    }

    /// The next linearI8 takes xp / xs as they are (filled by lnQuantize or the subsampler).
    var preReady = false
    /// Whether w's product over n rows reads four-byte tiles, so a LayerNorm can write them instead.
    func canPre(_ w: Q4Matrix, _ n: Int) -> Bool {
        ready(w, n)
        return n >= CPUProducts.packedMinRows && !CPUBackend.wideTiles && packed[UnsafeRawPointer(w.codes)] != nil
    }
    func ensureXP(_ n: Int, _ K: Int) {
        let need = (n + 7) / 8 * 8 * K
        if need > xpCap { xp?.deallocate(); xp = .allocate(capacity: need); xpCap = need }
        let xsNeed = (n + 7) / 8 * 8
        if xsNeed > xsCap { xs?.deallocate(); xs = .allocate(capacity: xsNeed); xsCap = xsNeed }
    }
    /// LayerNorm (x += a h first when h is given; with `then`, that result kept in x and a second LayerNorm after it)
    /// over rows [0, n) of width W, into xp / xs for the next product.
    func lnQuantize(_ x: UnsafeMutablePointer<Float>, _ h: UnsafePointer<Float>?, _ a: Float, _ wb: Norm,
                    _ n: Int, _ W: Int, _ eps: Float, then: Norm? = nil) {
        ensureXP(n, W)
        let out = xp!, sc = xs!
        byRows(n) { t0, t1 in
            if let s2 = then {
                kernels.ln2_quantize!(x, h!, a, wb.w, wb.b, s2.w, s2.b, Int32(n), Int32(W), eps, Int32(t0), Int32(t1), out, sc)
            } else {
                kernels.ln_quantize!(x, h, a, h != nil ? 1 : 0, wb.w, wb.b, Int32(n), Int32(W), eps, Int32(t0), Int32(t1), out, sc)
            }
        }
        preReady = true
    }

    struct BCtx { var x: UnsafePointer<Float>; var n: Int; var K: Int; var KB: Int; var bytes: Int; var out: UnsafeMutablePointer<Int8>
                  var xs: UnsafeMutablePointer<Float>; var w: UnsafePointer<Int8>; var ws: UnsafePointer<Float>; var bias: UnsafePointer<Float>?
                  var rows: Int; var y: UnsafeMutablePointer<Float>; var blocks = false }

    /// linearI8 with an activation scale per `activationBlock` inputs; on block-scaled panels (i8w_mul) the same floats
    /// as the unpacked product and then the bias.
    func linearI8Blocks(_ p: Packed, _ w: Q4Matrix, _ x: UnsafePointer<Float>, _ n: Int, _ y: UnsafeMutablePointer<Float>,
                        bias: UnsafePointer<Float>?, silu: Bool, relu: Bool) {
        precondition(!preReady)
        let KB = activationBlock, n8 = (n + 7) / 8 * 8
        if n8 * w.cols > xpCap { xp?.deallocate(); xp = .allocate(capacity: n8 * w.cols); xpCap = n8 * w.cols }
        if n8 * (w.cols / KB) > xsCap { xs?.deallocate(); xs = .allocate(capacity: n8 * (w.cols / KB)); xsCap = n8 * (w.cols / KB) }
        if silu { byRows(n) { a, b in kernels.silu!(UnsafeMutablePointer(mutating: x) + a * w.cols, Int32((b - a) * w.cols)) } }
        var c = BCtx(x: x, n: n, K: w.cols, KB: KB, bytes: Int(kernels.i8_bytes), out: xp!, xs: xs!, w: UnsafePointer(p.w),
                     ws: UnsafePointer(p.s), bias: bias, rows: w.rows, y: y, blocks: p.blocks)
        withUnsafeMutablePointer(to: &c) { cp in
            parallel(n, UnsafeMutableRawPointer(cp)) { a, t0, t1 in
                let c = a!.assumingMemoryBound(to: BCtx.self).pointee
                kernels.i8b_quantize!(c.x, Int32(c.n), Int32(c.K), Int32(c.KB), Int32(c.bytes), Int32(t0), Int32(t1), c.out, c.xs)
            }
            pool.items(w.rows / 8, { raw, g0, g1 in
                let c = raw!.assumingMemoryBound(to: BCtx.self).pointee
                (c.blocks ? kernels.i8w_mul : kernels.i8b_mul)!(c.w, c.ws, c.bias, Int32(c.rows), Int32(c.K), Int32(c.KB), c.out, c.xs, Int32(c.n),
                                                                c.y, Int32(g0), Int32(g1))
            // SMMLA's block-scaled panels go four at a time, so each pass of a token block feeds 32 rows.
            }, UnsafeMutableRawPointer(cp), chunk: p.blocks && CPUBackend.wideTiles ? 4 : max(1, w.rows / 8 / 128), wide: true,
               reserve: profile.littleReserve * pool.narrow)
        }
        if relu { byRows(n) { a, b in reluInPlace(y + a * w.rows, (b - a) * w.rows) } }
    }

    func linearI8(_ p: Packed, _ w: Q4Matrix, _ x: UnsafePointer<Float>, _ n: Int, _ y: UnsafeMutablePointer<Float>, bias: UnsafePointer<Float>?,
                  silu: Bool, relu: Bool) {
        if activationBlock > 0 && w.cols % activationBlock == 0 {
            linearI8Blocks(p, w, x, n, y, bias: bias, silu: silu, relu: relu)
            return
        }
        let pre = preReady
        preReady = false
        let need = (n + 7) / 8 * 8 * w.cols
        if need > xpCap { precondition(!pre); xp?.deallocate(); xp = .allocate(capacity: need); xpCap = need }
        let xsNeed = (n + 7) / 8 * 8
        if xsNeed > xsCap { precondition(!pre); xs?.deallocate(); xs = .allocate(capacity: xsNeed); xsCap = xsNeed }
        if !pre {
            var q = QCtx(x: x, n: n, K: w.cols, out: xp!, xs: xs!, silu: silu)
            withUnsafeMutablePointer(to: &q) { qp in
                parallel(n, UnsafeMutableRawPointer(qp), wide: profile.wideRows) { a, t0, t1 in
                    let c = a!.assumingMemoryBound(to: QCtx.self).pointee
                    if CPUBackend.wideTiles {
                        if c.silu { kernels.silu!(UnsafeMutablePointer(mutating: c.x) + t0 * c.K, Int32((t1 - t0) * c.K)) }
                        kernels.i8_quantize!(c.x, Int32(c.n), Int32(c.K), Int32(t0), Int32(t1), c.out, c.xs)
                    } else if c.silu {
                        // SiLU on these rows first, while they are in cache (the feed-forward's hidden layer).
                        kernels.i8_quantize_silu!(c.x, Int32(c.n), Int32(c.K), Int32(t0), Int32(t1), c.out, c.xs)
                    } else {
                        kernels.i8_quantize!(c.x, Int32(c.n), Int32(c.K), Int32(t0), Int32(t1), c.out, c.xs)
                    }
                }
            }
        }
        var g = GCtx(w: UnsafePointer(p.w), ws: UnsafePointer(p.s), bias: bias, rows: w.rows, K: w.cols, xp: UnsafePointer(xp!), xs: UnsafePointer(xs!), n: n, y: y)
        g.small = p.small
        g.six = p.six
        g.relu = relu
        let ks = profile.kSplit
        if ks > 0 && kernels.i8_mul_small_ks != nil && g.small && w.cols > ks && w.cols % ks == 0 && ks % 128 == 0 { g.ks = ks }
        // Panels in chunks of about 1/128 of the matrix (one to four panels): a chunk is 25us-0.1ms of one core's
        // work, so the last one to finish leaves the others idle for little. Times K / chunkK panels for long inputs:
        // the kernels keep a token tile in L1 across a chunk's panels.
        let panels = w.rows / 8
        let tb = profile.tokenBlock
        if tb > 0 && tb % 8 == 0 && w.cols <= profile.tokenBlockMaxK && n > tb {
            g.tb = tb; g.panels = panels; g.panelOuter = profile.panelOuter
            let blocks = (n + tb - 1) / tb
            withUnsafeMutablePointer(to: &g) {
                pool.items(blocks * panels, CPUBackend.i8Body, UnsafeMutableRawPointer($0),
                           chunk: profile.tokenBlockPanels > 0 ? min(panels, profile.tokenBlockPanels) : panels, wide: true,
                           reserve: profile.littleReserve * pool.narrow * 4)
            }
        } else {
            withUnsafeMutablePointer(to: &g) {
                pool.items(panels, CPUBackend.i8Body, UnsafeMutableRawPointer($0), chunk: max(1, panels / 128) * max(1, w.cols / profile.chunkK),
                           wide: true, reserve: profile.littleReserve * pool.narrow)
            }
        }
    }
    #elseif arch(x86_64)
    static let i8Job: Job = { _, _, raw in
        let c = Counted<GCtx>.context(raw!), next = Counted<GCtx>.next(raw!)
        // Chunks of four 16-row panels (the 512-bit tile's 64 rows), about eight per thread.
        let g = Int32(c.rows / 16), chunk: Int32 = max(4, (g / 32 + 3) / 4 * 4)
        while true {
            let a = ant_atomic_fetch_add(next, chunk)
            if a >= g { break }
            if c.six {
                let u = UnsafeRawPointer(c.w).assumingMemoryBound(to: UInt8.self)
                if c.signedX {
                    kernels.x86_i6s_mul!(u, c.ws, c.corr, c.bias, Int32(c.rows), Int32(c.K), c.xp, c.xs, Int32(c.n), c.y, Int32(c.rows), a, min(a + chunk, g))
                } else {
                    kernels.x86_i6_mul!(u, c.ws, c.corr, c.bias, Int32(c.rows), Int32(c.K), c.xu, c.xs, Int32(c.n), c.y, Int32(c.rows), a, min(a + chunk, g))
                }
            } else if c.signedX {
                kernels.x86_i8s_mul!(c.w, c.ws, c.corr, c.bias, Int32(c.rows), Int32(c.K), Int32(c.group), c.xp, c.xs, Int32(c.n), c.y, Int32(c.rows), a,
                                     min(a + chunk, g))
            } else {
                kernels.x86_i8_mul!(c.w, c.ws, c.corr, c.bias, Int32(c.rows), Int32(c.K), Int32(c.group), c.xu, c.xs, Int32(c.n), c.y, Int32(c.rows), a,
                                    min(a + chunk, g))
            }
        }
    }

    static let b8Job: Job = { _, _, raw in
        let c = Counted<GCtx>.context(raw!), next = Counted<GCtx>.next(raw!)
        let g = Int32(c.rows / 16), chunk: Int32 = max(2, (g / 32 + 1) / 2 * 2)
        while true {
            let a = ant_atomic_fetch_add(next, chunk)
            if a >= g { break }
            (c.textOrder ? kernels.text_b8_mul : kernels.x86_b8_mul)!(c.w, c.ws, c.corr, c.bias, Int32(c.rows), Int32(c.K), c.xu, c.xs, Int32(c.n),
                                                                     c.y, a, min(a + chunk, g))
        }
    }

    struct B4Ctx { var w: UnsafePointer<UInt8>; var ws: UnsafePointer<UInt16>; var rows: Int; var K: Int; var xq: UnsafeMutablePointer<Int8>
                   var xs: UnsafeMutablePointer<Float>; var sums: UnsafeMutablePointer<Int32>; var n: Int; var y: UnsafeMutablePointer<Float>
                   var x: UnsafePointer<Float>; var silu: Bool }
    static let b4Job: Job = { _, _, raw in
        let c = Counted<B4Ctx>.context(raw!), next = Counted<B4Ctx>.next(raw!)
        let g = Int32(c.rows / 16), chunk: Int32 = max(2, (g / 32 + 1) / 2 * 2)
        while true {
            let a = ant_atomic_fetch_add(next, chunk)
            if a >= g { break }
            kernels.x86_b4_mul!(c.w, c.ws, Int32(c.rows), Int32(c.K), c.xq, c.xs, c.sums, Int32(c.n), c.y, a, min(a + chunk, g))
        }
    }
    var sums: UnsafeMutablePointer<Int32>? = nil, sumsCap = 0

    /// A Q4 matrix in b4 panels by n rows of x (SiLU on x first when asked): the activations quantized per 32 inputs as
    /// q4_mul's are, with their sums, then the panels across the pool. No bias.
    func linearB4(_ p: Packed, _ w: Q4Matrix, _ x: UnsafePointer<Float>, _ n: Int, _ y: UnsafeMutablePointer<Float>, silu: Bool) {
        let nb = w.blocks
        if n * w.cols > xpCap { xp?.deallocate(); xp = .allocate(capacity: n * w.cols); xpCap = n * w.cols }
        if n * nb > xsCap { xs?.deallocate(); xs = .allocate(capacity: n * nb); xsCap = n * nb }
        if n * nb > sumsCap { sums?.deallocate(); sums = .allocate(capacity: n * nb); sumsCap = n * nb }
        var g = Counted(context: B4Ctx(w: UnsafeRawPointer(p.w).assumingMemoryBound(to: UInt8.self), ws: UnsafePointer(p.halves!), rows: w.rows,
                                       K: w.cols, xq: xp!, xs: xs!, sums: sums!, n: n, y: y, x: x, silu: silu))
        withUnsafeMutablePointer(to: &g) { gp in
            parallel(n, UnsafeMutableRawPointer(gp)) { a, t0, t1 in
                let c = Counted<B4Ctx>.context(a!)
                if c.silu { kernels.silu!(UnsafeMutablePointer(mutating: c.x) + t0 * c.K, Int32((t1 - t0) * c.K)) }
                kernels.x86_b4_quantize!(c.x, Int32(c.K), Int32(t0), Int32(t1), c.xq, c.xs, c.sums)
            }
            pool.run(CPUBackend.b4Job, UnsafeMutableRawPointer(gp))
        }
    }

    struct UCtx { var x: UnsafePointer<Float>; var K: Int; var G: Int; var out: UnsafeMutablePointer<UInt8>; var xs: UnsafeMutablePointer<Float>
                  var silu: Bool; var blocks: Bool; var signedX = false }

    func linearI8(_ p: Packed, _ w: Q4Matrix, _ x: UnsafePointer<Float>, _ n: Int, _ y: UnsafeMutablePointer<Float>, bias: UnsafePointer<Float>?,
                  silu: Bool) {
        let G = p.blocks ? 32 : p.q8c ? w.cols : group(w.cols)
        if n * w.cols > xuCap { xu?.deallocate(); xu = .allocate(capacity: n * w.cols); xuCap = n * w.cols }
        if n * (w.cols / G) > xsCap { xs?.deallocate(); xs = .allocate(capacity: n * (w.cols / G)); xsCap = n * (w.cols / G) }
        var q = UCtx(x: x, K: w.cols, G: G, out: xu!, xs: xs!, silu: silu, blocks: p.blocks, signedX: p.signedX)
        withUnsafeMutablePointer(to: &q) { qp in
            parallel(n, UnsafeMutableRawPointer(qp)) { a, t0, t1 in
                let c = a!.assumingMemoryBound(to: UCtx.self).pointee
                // SiLU on these rows first, while they are in cache (the feed-forward's hidden layer).
                if c.silu { kernels.silu!(UnsafeMutablePointer(mutating: c.x) + t0 * c.K, Int32((t1 - t0) * c.K)) }
                if c.blocks { kernels.x86_b8_quantize!(c.x, Int32(c.K), Int32(t0), Int32(t1), c.out, c.xs) }
                else if c.signedX {
                    kernels.x86_i8s_quantize!(c.x, Int32(c.K), Int32(c.G), Int32(t0), Int32(t1), UnsafeMutableRawPointer(c.out).assumingMemoryBound(to: Int8.self), c.xs)
                } else { kernels.x86_i8_quantize!(c.x, Int32(c.K), Int32(c.G), Int32(t0), Int32(t1), c.out, c.xs) }
            }
        }
        // A Q8C matrix whose rows are not a multiple of 16 runs on its padded panels into scratch, with its bias padded
        // too (the epilogue's fma stays the one the other rows get), and its own rows are copied out.
        let R = p.q8c ? p.paddedRows : w.rows
        var out = y, padBias: UnsafeMutablePointer<Float>? = nil
        if R != w.rows {
            if n * R > padCap { padY?.deallocate(); padY = .allocate(capacity: n * R); padCap = n * R }
            out = padY!
            if let bias {
                padBias = .allocate(capacity: R)
                padBias!.initialize(repeating: 0, count: R)
                padBias!.update(from: bias, count: w.rows)
            }
        }
        defer { padBias?.deallocate() }
        var g = Counted(context: GCtx(w: UnsafePointer(p.w), ws: UnsafePointer(p.s), bias: padBias.map { UnsafePointer($0) } ?? bias, rows: R,
                                      K: w.cols, xp: UnsafePointer(OpaquePointer(xu!)), xs: UnsafePointer(xs!), n: n, y: out,
                                      corr: UnsafePointer(p.corr), xu: UnsafePointer(xu!), group: G, textOrder: textOrder,
                                      signedX: p.signedX, six: p.six))
        withUnsafeMutablePointer(to: &g) { pool.run(p.blocks ? CPUBackend.b8Job : CPUBackend.i8Job, UnsafeMutableRawPointer($0)) }
        if R != w.rows { for t in 0..<n { (y + t * w.rows).update(from: out + t * R, count: w.rows) } }
    }
    #endif

    /// LayerNorm of every row of x into h, or into the next product's tiles where it can take them.
    @inline(__always)
    func norm(_ x: UnsafeMutablePointer<Float>, _ h: UnsafeMutablePointer<Float>, residual a: Float?, _ wb: Norm, _ n: Int, _ W: Int,
              _ eps: Float, intoTiles: Bool) {
        #if arch(arm64) || arch(wasm32)
        if intoTiles { lnQuantize(x, a.map { _ in UnsafePointer(h) }, a ?? 0, wb, n, W, eps); return }
        #endif
        #if os(WASI)
        // WEB PROTOTYPE: the text encoder's norms on the page's kernel threads (the pool has one thread here).
        if textOrder {
            ant_wasm_text_norm(x, h, a ?? 0, a == nil ? 0 : 1, wb.w, wb.b, h, nil, nil, nil, Int32(n), Int32(W), eps)
            return
        }
        #endif
        if let a {
            let addNorm = (textOrder ? kernels.text_add_layer_norm : kernels.add_layer_norm)!
            byRows(n, wide: profile.wideRows) { r0, r1 in for t in r0..<r1 { addNorm(x + t * W, h + t * W, a, wb.w, wb.b, h + t * W, Int32(W), eps) } }
        } else {
            let layerNorm = (textOrder ? kernels.text_layer_norm : kernels.layer_norm)!
            byRows(n, wide: profile.wideRows) { r0, r1 in for t in r0..<r1 { layerNorm(x + t * W, wb.w, wb.b, h + t * W, Int32(W), eps) } }
        }
    }

    @inline(__always)
    func tiles(_ w: Q4Matrix?, _ n: Int) -> Bool {
        #if arch(arm64) || arch(wasm32)
        if let w { return canPre(w, n) }
        #endif
        return false
    }

    func layerNorm(_ x: Buffer, _ h: Buffer, residual: Float?, _ norm: Norm, rows n: Int, width W: Int, eps: Float, feeding: Q4Matrix?) {
        self.norm(x, h, residual: residual, norm, n, W, eps, intoTiles: tiles(feeding, n))
    }

    func addLayerNorm(_ x: Buffer, _ h: Buffer, residual a: Float, _ norm: Norm, then next: Norm?, rows n: Int, width W: Int, eps: Float,
                      feeding: Q4Matrix?) {
        #if arch(arm64) || arch(wasm32)
        if let next, tiles(feeding, n) { lnQuantize(x, h, a, norm, n, W, eps, then: next); return }
        #endif
        #if os(WASI)
        if textOrder {
            ant_wasm_text_norm(x, h, a, 1, norm.w, norm.b, x, next?.w, next?.b, h, Int32(n), Int32(W), eps)
            return
        }
        #endif
        let addNorm = (textOrder ? kernels.text_add_layer_norm : kernels.add_layer_norm)!
        let layerNorm = (textOrder ? kernels.text_layer_norm : kernels.layer_norm)!
        byRows(n) { r0, r1 in
            for t in r0..<r1 {
                addNorm(x + t * W, h + t * W, a, norm.w, norm.b, x + t * W, Int32(W), eps)
                if let next { layerNorm(x + t * W, next.w, next.b, h + t * W, Int32(W), eps) }
            }
        }
    }

    func glu(_ x: Buffer, into y: Buffer, rows n: Int, width W: Int) {
        byRows(n, wide: profile.wideRows) { a, b in kernels.glu!(x + a * 2 * W, y + a * W, Int32(b - a), Int32(W)) }
    }

    func depthwiseConvSilu(_ x: Buffer, rows n: Int, width W: Int, weights: Norm, kernel: Int, into y: Buffer) {
        let lanes = CPUBackend.lanes
        pool.parallelFor(W / lanes, wide: profile.wideRows) { a, b in
            kernels.dwconv_silu!(x, Int32(n), Int32(W), weights.w, weights.b, Int32(kernel), y, Int32(a * lanes), Int32(b * lanes))
        }
    }

    struct Sub { var feats: UnsafePointer<Float>; var n: Int; var mels: Int; var conv: Norm; var dw: Norm; var C: Int; var y: UnsafeMutablePointer<Float>
                 var q: UnsafeMutablePointer<Int8>? = nil; var qs: UnsafeMutablePointer<Float>? = nil; var n3 = 0 }

    func subsampleConv(_ feats: UnsafePointer<Float>, frames n: Int, mels: Int, conv: Norm, depthwise: Norm, channels C: Int, into y: Buffer,
                       feeding: Q4Matrix) {
        let n2 = ((n - 1) / 2 + 1 - 1) / 2 + 1, m2 = ((mels - 1) / 2 + 1 - 1) / 2 + 1
        var s = Sub(feats: feats, n: n, mels: mels, conv: conv, dw: depthwise, C: C, y: y)
        let t = tiles(feeding, n2 * m2)
        withUnsafeMutablePointer(to: &s) { sp in
            #if arch(arm64) || arch(wasm32)
            if t {
                ensureXP(n2 * m2, C)
                sp.pointee.q = xp; sp.pointee.qs = xs
                parallel(n2, UnsafeMutableRawPointer(sp)) { a, t0, t1 in
                    let s = a!.assumingMemoryBound(to: Sub.self).pointee
                    kernels.sub_conv0_dw_q!(s.feats, Int32(s.n), Int32(s.mels), s.conv.w, s.conv.b, s.dw.w, s.dw.b, Int32(s.C), s.q, s.qs, Int32(t0), Int32(t1))
                }
                preReady = true
                return
            }
            #endif
            parallel(n2, UnsafeMutableRawPointer(sp)) { a, t0, t1 in
                let s = a!.assumingMemoryBound(to: Sub.self).pointee
                kernels.sub_conv0_dw!(s.feats, Int32(s.n), Int32(s.mels), s.conv.w, s.conv.b, s.dw.w, s.dw.b, Int32(s.C), s.y, Int32(t0), Int32(t1))
            }
        }
    }

    func subsampleDepthwise(_ x: Buffer, frames n2: Int, freqs m2: Int, depthwise: Norm, channels C: Int, outFrames n3: Int, into y: Buffer,
                            feeding: Q4Matrix) {
        let m3 = (m2 - 1) / 2 + 1
        var s = Sub(feats: UnsafePointer(x), n: n2, mels: m2, conv: depthwise, dw: depthwise, C: C, y: y, n3: n3)
        let t = tiles(feeding, n3 * m3)
        withUnsafeMutablePointer(to: &s) { sp in
            #if arch(arm64) || arch(wasm32)
            if t {
                ensureXP(n3 * m3, C)
                sp.pointee.q = xp; sp.pointee.qs = xs
                parallel(n3, UnsafeMutableRawPointer(sp)) { a, t0, t1 in
                    let s = a!.assumingMemoryBound(to: Sub.self).pointee
                    kernels.sub_dw_q!(s.feats, Int32(s.n), Int32(s.mels), s.dw.w, s.dw.b, Int32(s.C), s.q, s.qs, Int32(t0), Int32(t1), Int32(s.n3))
                }
                preReady = true
                return
            }
            #endif
            parallel(n3, UnsafeMutableRawPointer(sp)) { a, t0, t1 in
                let s = a!.assumingMemoryBound(to: Sub.self).pointee
                kernels.sub_dw!(s.feats, Int32(s.n), Int32(s.mels), s.dw.w, s.dw.b, Int32(s.C), s.y, Int32(t0), Int32(t1))
            }
        }
    }

    func flatten(_ x: Buffer, frames n: Int, freqs m: Int, channels C: Int, into y: Buffer) {
        if profile.wideRows {
            byRows(n, wide: true) { a, b in for t in a..<b { for fr in 0..<m { for c in 0..<C { y[t * C * m + c * m + fr] = x[(t * m + fr) * C + c] } } } }
            return
        }
        for t in 0..<n { for fr in 0..<m { for c in 0..<C { y[t * C * m + c * m + fr] = x[(t * m + fr) * C + c] } } }
    }

    var scores: UnsafeMutablePointer<Float>? = nil, scoresCap = 0
    /// text_attention's work, every (head, query block) item's own.
    var textWork: UnsafeMutableRawPointer? = nil, textWorkCap = 0

    func relativeAttention(_ qkv: Buffer, rows T: Int, keys: Int, width W: Int, heads: Int, u: UnsafePointer<Float>, v: UnsafePointer<Float>,
                           rel: UnsafePointer<Float>, maxFrames: Int, positions: OpaquePointer?, into out: Buffer) {
        let D = W / heads, work = CPUBackend.attentionWork(T, keys, D)
        if heads * work > scoresCap { scores?.deallocate(); scores = .allocate(capacity: heads * work); scoresCap = heads * work }
        var at = Attention(big: qkv, T: T, Tk: keys, work: work, W: W, D: D, u: u, v: v, rel: rel, F: maxFrames, scale: 1 / Float(D).squareRoot(),
                           s: scores!, out: out, group: profile.attentionGroup, positions: positions)
        #if arch(arm64) || arch(wasm32)
        // Keys, positions and V once per head, then (head, block of queries) items. The file's heads are 16-input
        // multiples (ConformerEncoder).
        let nb = (T + CPUBackend.queryBlock - 1) / CPUBackend.queryBlock
        let wide = profile.wideAttention
        withUnsafeMutablePointer(to: &at) { ap in
            parallel(heads, UnsafeMutableRawPointer(ap)) { a, h0, h1 in
                let s = a!.assumingMemoryBound(to: Attention.self).pointee
                for hd in h0..<h1 {
                    kernels.rel_attention_prep!(s.big, Int32(s.T), Int32(s.Tk), Int32(s.W), Int32(s.D), s.rel, Int32(s.F), s.s + hd * s.work, Int32(hd))
                }
            }
            pool.items(heads * nb, CPUBackend.attentionRows, UnsafeMutableRawPointer(ap), chunk: 1, wide: wide,
                       reserve: wide ? profile.littleReserve * pool.narrow : 0)
        }
        #else
        withUnsafeMutablePointer(to: &at) { ap in
            parallel(heads, UnsafeMutableRawPointer(ap)) { a, h0, h1 in
                let s = a!.assumingMemoryBound(to: Attention.self).pointee
                for hd in h0..<h1 {
                    #if arch(x86_64)
                    if CPUProfile.current.vnni && s.D % 32 == 0 {
                        kernels.x86_rel_attention!(s.big, Int32(s.T), Int32(s.Tk), Int32(s.W), Int32(s.D), s.u, s.v, s.rel, Int32(s.F), s.scale,
                                                s.out, Int32(hd), Int32(s.group), s.positions)
                        continue
                    }
                    #endif
                    kernels.rel_attention!(s.big, Int32(s.T), Int32(s.Tk), Int32(s.W), Int32(s.D), s.u, s.v, s.rel, Int32(s.F), s.scale,
                                      s.s + hd * s.work, s.out, Int32(hd))
                }
            }
        }
        #endif
    }
}
