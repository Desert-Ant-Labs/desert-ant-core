// Image models from vision files (family 2 of the container): a list of NHWC ops over f32 activations.
// Convolutions run on the per-row int8 product (SMMLA, the dot product or Armv8.0, picked from the CPU; on x86 the dot
// product's arithmetic on AVX-512, AVX-VNNI, AVX2 or plain C), activations quantized per pixel, or per `activationBlock`
// inputs on all but Armv8.0; depthwise convolutions, gates, upsampling, pooling and the head stay f32. Arm64 and x86-64:
// elsewhere the caller keeps its other engine.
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

#if arch(arm64) || arch(x86_64) || os(WASI)
public final class VisionNet: @unchecked Sendable {
    /// Which int8 product the convolutions run on. x86: the dot product's, to its bits, on the kernel set's vectors.
    public enum Path: String, Sendable { case smmla = "SMMLA", dot, base, x86 }
    public let path: Path
    public let threads: Int
    public let inputHeight: Int, inputWidth: Int, inputChannels: Int, outputs: Int
    /// Inputs per activation scale (0: one per pixel).
    public let activationBlock: Int
    /// Work items per thread a convolution aims for, and output rows per band of a fused stem (stemInto).
    static let blocksPerThread = 18, stemBand = 4
    /// IEEE half bits to Float, without Float16 (which Intel Macs lack).
    static func half(_ h: UInt16) -> Float {
        let sign = UInt32(h & 0x8000) << 16, e = Int(h >> 10 & 0x1f), m = UInt32(h & 0x3ff)
        if e == 0x1f { return Float(bitPattern: sign | 0x7f80_0000 | m << 13) }
        if e == 0 { return Float(bitPattern: sign) + (sign != 0 ? -1 : 1) * Float(m) * 0x1p-24 }
        return Float(bitPattern: sign | UInt32(e + 112) << 23 | m << 13)
    }

    /// The ant_act the kernels apply for a record's activation word: ReLU and ReLU6 in their epilogue, none for none,
    /// GELU and sigmoid (which runOps applies after the op). Any other word is refused.
    static func epilogue(_ act: Int32) throws -> Int32 {
        switch act {
        case 0, 2, 3: Int32(ANT_ACT_NONE.rawValue)
        case 1: Int32(ANT_ACT_RELU.rawValue)
        case 4: Int32(ANT_ACT_RELU6.rawValue)
        default: throw AntKernelsError.format("activation \(act)")
        }
    }

    /// Floats one tensor, and all the activation buffers together, may take: a file asking for more is refused at load
    /// rather than ending the process when the memory isn't there.
    static let tensorLimit = 1 << 26, activationLimit = 1 << 28
    enum Kind: Int32 { case conv = 1, depthwise = 2, pool = 3, l2 = 4, gate = 5, upsample = 6 }
    /// A tensor the file names as an output (its `heads` entry): the first `channels` of each pixel, returned NCHW.
    public struct Head: Sendable {
        public let name: String
        let tensor: Int
        public let channels: Int, height: Int, width: Int
    }
    /// The file's heads, empty for a file that returns the `outputs` scores of its last tensor.
    public let heads: [Head]
    struct Op {
        let kind: Kind, act: Int32, src: Int, out: Int, res: Int
        /// Word 20: the residual goes before the ReLU, relu(conv + residual), as a ResNet block. The op then runs as
        /// conv + residual with no activation (`act` 0) and `runOps` applies the ReLU to its output after it.
        var pre = false
        /// A word-20 op whose convolution epilogue applies the ReLU after the residual (ant_conv's after), so `runOps` has
        /// nothing left to do for it.
        var preFused = false
        /// An int8 convolution whose input is quantized once per pixel before it runs (ant_conv's iq), its patches
        /// gathered from that.
        var gathers = false
        /// The kernels' activation after the sums (an ant_act): ReLU and ReLU6 there, GELU and sigmoid after the op.
        var epi = Int32(ANT_ACT_NONE.rawValue)
        /// A gate's one-pixel tensor (squeeze and excite), -1 for other kinds.
        var gate = -1
        let k: Int, stride: Int, pad: Int, cin: Int, cout: Int, ih: Int, iw: Int, oh: Int, ow: Int, K: Int
        var conv = ant_conv()
        /// Pixels per work item, items along the pixels, groups of panels per pixel block.
        var block = 8, blocks = 1, groups = 1
        var dwW: UnsafeMutablePointer<Float>? = nil, dwB: UnsafePointer<Float>? = nil
        /// Depthwise channels per work item: all of them unless k input rows of the layer pass 48KB.
        var dwGroup = 0
        /// A depthwise op whose output only a 1x1 convolution reads: that op's index. It then writes the int8 tiles
        /// that convolution multiplies (qx, qs on the convolution), not floats.
        var feeds = -1
        /// A convolution whose epilogue quantizes into this 1x1 convolution's tiles (conv.qnext set at run time).
        var qnext = -1
        /// A stem fused into its only reader, a k x k convolution: the stem op does nothing itself, and the reader computes
        /// the stem rows each band of its output needs into a per-thread buffer (stemFrom on the reader).
        var stemInto = -1, stemFrom = -1
        var qx: UnsafeMutablePointer<Int8>? = nil, qs: UnsafeMutablePointer<Float>? = nil
        /// A depthwise op reading a bfloat16 tensor (its producer's conv.hout).
        var halfIn = false
        /// One-pixel convolutions (the head after pooling) run in f32 on the file's int8 rows.
        var gemvW: UnsafePointer<Int8>? = nil
        /// A convolution on at most 4 input channels (the stem) runs in f32 on these weights, [K][cout].
        var smallW: UnsafeMutablePointer<Float>? = nil
        /// An f16 convolution past the stem on a CPU with FP16 products: its weights in ant_vit_pack_h's panels, and the
        /// output rows per work item (smallW stays for inputs past halfLimit).
        var halfW: UnsafeMutablePointer<UInt16>? = nil, halfRows = 0
        /// An f16 convolution past the stem on a CPU without FP16 products (x86-64): its weights in ant_vit_pack's f32 panels.
        var f32W: UnsafeMutablePointer<Float>? = nil
        /// The largest input magnitude halfW takes: 32 products of it and the largest weight stay below 60000, inside
        /// f16's range, as the FP16 product sums them. A band with a larger input runs in f32 on smallW.
        var halfLimit: Float = 0
        /// Weights the file keeps at f16 (word 17): the layer takes f32 inputs, never a bfloat16 handoff.
        var f16 = false
    }
    var ops: [Op]
    let map: UnsafeMutableRawPointer, mapSize: Int
    let pool: Pool
    let normMul: UnsafeMutablePointer<Float>, normAdd: UnsafeMutablePointer<Float>
    /// Activation buffers, tensor id -> buffer.
    var buffers: [UnsafeMutablePointer<Float>] = []
    let tensorBuffer: [Int]
    var packed: [UnsafeMutablePointer<Int8>] = []
    let scratch: UnsafeMutableRawPointer, scratchStride: Int
    /// Per-thread stem rows for a fused stem (stemInto).
    let band: UnsafeMutableRawPointer, bandStride: Int
    let jobCtx: UnsafeMutablePointer<Counted<JobCtx>>
    let convs: UnsafeMutablePointer<ant_conv>
    /// The input of the convolution running now, quantized per pixel in blocks (ant_conv's iq and is), for those that
    /// gather their patches.
    let quantIn: UnsafeMutablePointer<Int8>, quantInScales: UnsafeMutablePointer<Float>
    /// The kernel set every op runs on.
    let set: UnsafePointer<ant_kernels>

    struct JobCtx {
        var set: UnsafePointer<ant_kernels>? = nil
        var conv: UnsafePointer<ant_conv>? = nil
        var n = 0, block = 0, groups = 1, panels = 0, total = 0
        var scratch: UnsafeMutableRawPointer? = nil, stride = 0
    }

    /// `threads` includes the caller. `activationBlock`: inputs per activation scale on all but Armv8.0 (a layer whose
    /// input count it does not divide uses the largest multiple of 8 that does; 0 per pixel). `isa`: a kernel set this
    /// CPU runs, for tests; nil for the process's.
    public convenience init(path file: String, threads: Int, activationBlock: Int = 32, isa: ant_isa? = nil) throws {
        try self.init(path: file, threads: threads, activationBlock: activationBlock, isa: isa, fusesWordTwenty: true)
    }

    /// `fusesWordTwenty` false keeps word 20's ReLU as a pass after the convolution everywhere, and `gathersPatches`
    /// false quantizes every patch on its own: the references those two are tested against.
    init(path file: String, threads: Int, activationBlock: Int = 32, isa: ant_isa? = nil, fusesWordTwenty: Bool,
         gathersPatches: Bool = true) throws {
        guard let set = ant_kernels_for(isa ?? kernels.isa) else {
            throw AntKernelsError.format("kernel set \(String(cString: ant_isa_name(isa ?? kernels.isa))) does not run on this CPU")
        }
        let k = set.pointee
        var size = 0
        guard let m = ant_map(file, &size) else { throw AntKernelsError.open(file) }
        let b = UnsafeRawPointer(m)
        var ops: [Op] = [], panels: [UnsafeMutablePointer<Int8>] = [], parsed = false
        // A bad file leaves nothing behind: the mapping, packed panels and f32 weights go with the error.
        defer {
            if !parsed {
                ant_unmap(m, size)
                for p in panels { p.deallocate() }
                for op in ops { op.dwW?.deallocate(); op.smallW?.deallocate(); op.halfW?.deallocate(); op.f32W?.deallocate() }
            }
        }
        let c = try Container(base: b, size: size)
        guard c.family == AntFamily.vision.rawValue else { throw AntKernelsError.format("not a vision file") }
        let t = c.table
        let shape = try c.shape(5)
        guard let opsBytes = t.size("ops"), opsBytes > 0, opsBytes % 96 == 0 else { throw AntKernelsError.format("the op records") }
        let nOps = opsBytes / 96, nTensors = shape[4]
        // Version 4 adds gates, upsampling, ReLU6 and heads; a version 3 file holds none of them.
        let newer = c.version >= 4
        let records = try t.raw("ops", bytes: opsBytes, alignment: 4)
        func i32(_ o: Int) -> Int { Int(records.loadUnaligned(fromByteOffset: o, as: Int32.self)) }
        let side = 1...16384
        guard (1...4096).contains(nOps), (2...4097).contains(nTensors), side.contains(shape[0]), side.contains(shape[1]),
              (1...4).contains(shape[2]), (1...65536).contains(shape[3]), shape[0] * shape[1] * shape[2] <= VisionNet.tensorLimit else {
            throw AntKernelsError.format("the shape's dimensions")
        }
        inputHeight = shape[0]; inputWidth = shape[1]; inputChannels = shape[2]; outputs = shape[3]
        let mulP = try t.floats("input.mul", 4), addP = try t.floats("input.add", 4)
        let mul = (0..<4).map { mulP[$0] }, add = (0..<4).map { addP[$0] }
        #if os(WASI)
        // WEB PROTOTYPE: the wasm table's i8b products (wasm.c), so activation scales per block as on Arm's dot product.
        path = .dot
        #elseif arch(arm64)
        path = k.isa == ANT_ISA_I8MM || k.isa == ANT_ISA_SME2 ? .smmla : k.isa == ANT_ISA_DOTPROD ? .dot : .base
        #else
        path = .x86
        #endif
        #if os(WASI)
        // WEB PROTOTYPE: the page's kernel threads run the jobs (ant_wasm_vision), one scratch slot each.
        self.threads = max(1, Int(ant_par_threads()))
        #else
        self.threads = max(1, threads)
        #endif
        self.activationBlock = path == .base ? 0 : max(0, activationBlock)
        // Each tensor's shape once an op (or the input) has written it.
        var shapes = [(h: Int, w: Int, c: Int)?](repeating: nil, count: nTensors)
        shapes[0] = (inputHeight, inputWidth, inputChannels)
        for i in 0..<nOps {
            let o = i * 96
            func f(_ j: Int) -> Int { i32(o + 4 * j) }
            func bad(_ why: String) -> AntKernelsError { AntKernelsError.format("op \(i): \(why)") }
            guard let kind = Kind(rawValue: Int32(f(0))), newer || kind.rawValue <= 4 else { throw bad("unknown type \(f(0))") }
            guard (0...1).contains(f(20)) else { throw bad("bad record") }
            let pre = f(20) == 1
            guard !pre || ((kind == .conv || kind == .depthwise) && f(3) >= 0 && f(4) == 1) else {
                throw bad("a residual before an activation that is not a convolution's ReLU")
            }
            var op = Op(kind: kind, act: pre ? 0 : Int32(f(4)), src: f(1), out: f(2), res: f(3), k: f(5), stride: f(7), pad: f(8), cin: f(9),
                        cout: f(10), ih: f(11), iw: f(12), oh: f(13), ow: f(14), K: f(15))
            op.pre = pre
            guard (0...(newer ? 4 : 3)).contains(op.act), (0..<nTensors).contains(op.src), (1..<nTensors).contains(op.out), (-1..<nTensors).contains(op.res),
                  shapes[op.out] == nil, f(16) == 0 || kind == .gate, f(17) == 0 || (newer && f(17) == 1 && (kind == .conv || kind == .depthwise)), f(18) == 0, (0...1).contains(f(19)),
                  f(21) == 0, f(22) == 0, f(23) == 0 else { throw bad("bad record") }
            guard let input = shapes[op.src], input == (op.ih, op.iw, op.cin) else { throw bad("its input is not \(op.ih)x\(op.iw)x\(op.cin)") }
            op.epi = try VisionNet.epilogue(op.act)
            guard [op.ih, op.iw, op.cin, op.cout].allSatisfy({ side.contains($0) }) else { throw bad("shape") }
            switch kind {
            case .conv, .depthwise:
                let k = op.k, s = op.stride, p = op.pad
                guard f(6) == k, (1...16).contains(k), (1...16).contains(s), (0..<k).contains(p),
                      op.oh == (op.ih + 2 * p - k) / s + 1, op.ow == (op.iw + 2 * p - k) / s + 1, op.oh >= 1, op.ow >= 1 else {
                    throw bad("kernel, stride or padding")
                }
                guard op.act == 0 || op.act == 1 || op.act == 4 || op.res < 0 else { throw bad("a residual after GELU or sigmoid") }
            case .gate:
                op.gate = f(16)
                guard (0..<nTensors).contains(op.gate), let g = shapes[op.gate], g == (1, 1, op.cout), op.cin == op.cout, op.cin % 4 == 0,
                      op.oh == op.ih, op.ow == op.iw, op.act == 0, op.res == -1, op.k == 0, f(6) == 0, op.pad == 0, op.K == 0,
                      op.stride == 1 else { throw bad("a gate's shape") }
            case .upsample:
                guard (2...16).contains(op.stride), op.cin == op.cout, op.cin % 4 == 0, op.oh == op.ih * op.stride,
                      op.ow == op.iw * op.stride, op.act == 0, op.k == 0, f(6) == 0, op.pad == 0, op.K == 0 else {
                    throw bad("an upsample's shape")
                }
            case .pool, .l2:
                guard op.cin % 4 == 0, op.cout == op.cin, op.oh == 1, op.ow == 1, kind == .pool || op.ih * op.iw == 1 else { throw bad("shape") }
            }
            if op.res >= 0 { guard let r = shapes[op.res], r == (op.oh, op.ow, op.cout) else { throw bad("its residual's shape") } }
            func blob(_ j: Int, _ bytes: Int, _ align: Int) throws -> UnsafeRawPointer {
                try t.raw("op\(i).\(["w", "scales", "b"][j - 16])", bytes: bytes, alignment: align)
            }
            // Before any weights are allocated, so a refusal leaves nothing behind.
            guard op.oh * op.ow * op.cout <= VisionNet.tensorLimit else { throw bad("an output past \(VisionNet.tensorLimit) floats") }
            // Word 17: the weights' precision, 0 int8 with f32 scales, 1 f16 (the vit family's codes). An f16 layer runs in
            // f32 on its own weights, its inputs f32.
            let f16 = f(17) == 1
            // f16 weights, checked against the file before anything is allocated for them, then widened to f32 ([K][cout]
            // for a convolution, `rows` its cout).
            func halves(_ n: Int, transpose rows: Int = 0) throws -> UnsafeMutablePointer<Float> {
                guard t.size("op\(i).scales") == nil else { throw bad("scales beside f16 weights") }
                let h = try blob(16, n * 2, 2).assumingMemoryBound(to: UInt16.self)
                for j in 0..<n where !VisionNet.half(h[j]).isFinite { throw bad("a weight that is not finite") }
                let to = UnsafeMutablePointer<Float>.allocate(capacity: n)
                for j in 0..<n {
                    let v = VisionNet.half(h[j])
                    if rows > 0 { to[(j % (n / rows)) * rows + j / (n / rows)] = v } else { to[j] = v }
                }
                return to
            }
            op.f16 = f16
            switch kind {
            case .conv where f16:
                guard op.cout % 8 == 0, op.K == (op.k * op.k * op.cin + 7) / 8 * 8 else { throw bad("\(op.cout)x\(op.K) weights") }
                let bias = try blob(18, op.cout * 4, 4).assumingMemoryBound(to: Float.self)
                for j in 0..<op.cout where !bias[j].isFinite { throw bad("a bias that is not finite") }
                let w = try halves(op.cout * op.K, transpose: op.cout)
                op.smallW = w
                if op.cin > 4 && ant_vit_fp16() != 0 {
                    let h = UnsafeMutablePointer<UInt16>.allocate(capacity: ant_vit_packed_halves(Int32(op.cout), Int32(op.K)))
                    ant_vit_pack_h(w, 1, op.cout, Int32(op.cout), Int32(op.K), h, 0, Int32(op.cout / 8))
                    op.halfW = h
                    var top: Float = 0
                    for j in 0..<(op.cout * op.K) { top = max(top, abs(w[j])) }
                    op.halfLimit = min(60000, 60000 / (32 * max(top, 1e-6)))
                    let want = 2 * self.threads
                    op.halfRows = max(1, min(64 / op.ow, (op.oh + want - 1) / want))
                } else if op.cin > 4 && (isa == nil || isa == ant_cpu_isa()) {
                    let kRaw = op.k * op.k * op.cin
                    let f = UnsafeMutablePointer<Float>.allocate(capacity: Int(ant_vit_packed_floats(Int32(op.cout), Int32(kRaw))))
                    ant_vit_pack(w, 1, op.cout, Int32(op.cout), Int32(kRaw), f, 0, Int32(op.cout / 8))
                    op.f32W = f
                    let want = 2 * self.threads
                    op.halfRows = max(1, min(64 / op.ow, (op.oh + want - 1) / want))
                }
                var c = ant_conv()
                c.H = Int32(op.ih); c.W = Int32(op.iw); c.C = Int32(op.cin)
                c.kh = Int32(op.k); c.kw = Int32(op.k); c.stride = Int32(op.stride); c.pad = Int32(op.pad)
                c.OH = Int32(op.oh); c.OW = Int32(op.ow)
                c.bias = bias
                c.rows = Int32(op.cout); c.K = Int32(op.K)
                c.relu = op.epi
                c.bytes = k.i8_bytes
                op.conv = c
                op.block = 8; op.blocks = 1; op.groups = 1
            case .conv:
                guard op.cout % 8 == 0, op.K == (op.k * op.k * op.cin + 7) / 8 * 8 else { throw bad("\(op.cout)x\(op.K) weights") }
                let codes = try blob(16, op.cout * op.K, 1).assumingMemoryBound(to: Int8.self)
                let ws = try blob(17, op.cout * 4, 4).assumingMemoryBound(to: Float.self)
                let bias = try blob(18, op.cout * 4, 4).assumingMemoryBound(to: Float.self)
                let wp = UnsafeMutablePointer<Int8>.allocate(capacity: op.cout * op.K)
                panels.append(wp)
                // The Armv8.0 product's own layout (vision.c builds it on arm64 only).
                #if arch(arm64)
                let c16 = path == .base && op.K % 16 == 0
                if c16 { ant_i8_pack_c16(codes, Int32(op.cout), Int32(op.K), wp) }
                else { ant_i8_pack_rows(codes, Int32(op.cout), Int32(op.K), wp, 0, Int32(op.cout)) }
                #else
                ant_i8_pack_rows(codes, Int32(op.cout), Int32(op.K), wp, 0, Int32(op.cout))
                #endif
                if path == .smmla { ant_i8_panels8(wp, Int32(op.K), 0, Int32(op.cout / 8)) }
                var c = ant_conv()
                c.H = Int32(op.ih); c.W = Int32(op.iw); c.C = Int32(op.cin)
                c.kh = Int32(op.k); c.kw = Int32(op.k); c.stride = Int32(op.stride); c.pad = Int32(op.pad)
                c.OH = Int32(op.oh); c.OW = Int32(op.ow)
                c.wp = UnsafePointer(wp)
                c.ws = ws
                c.bias = bias
                c.rows = Int32(op.cout); c.K = Int32(op.K)
                c.relu = op.epi
                c.bytes = k.i8_bytes
                var kb = 0
                // An input the converter equalized (--equalize) takes one scale per pixel: no per-block sums.
                if self.activationBlock > 0 && f(19) == 0 {
                    kb = self.activationBlock
                    while kb >= 8 && (op.K % kb != 0 || kb % 8 != 0) { kb -= 8 }
                    if kb < 8 || kb == op.K { kb = 0 }
                }
                c.KB = Int32(kb)
                // x86's sets keep image networks' int8 products apart from the models that share i8_*.
                c.quant = k.img_i8_quantize ?? k.i8_quantize; c.mul = k.img_i8_mul ?? k.i8_mul
                c.quantb = k.img_i8b_quantize ?? k.i8b_quantize; c.mulb = k.img_i8b_mul ?? k.i8b_mul
                #if arch(arm64)
                if c16 { c.quant = ant_i8_quantize_c16; c.mul = ant_i8_mul_c16; c.quantb = nil; c.mulb = nil }
                #endif
                if op.oh * op.ow == 1 && op.ih * op.iw == 1 && op.k == 1 { op.gemvW = UnsafePointer(codes) }
                op.conv = c
                if op.cin <= 4 && op.k > 1 {
                    let w = UnsafeMutablePointer<Float>.allocate(capacity: op.K * op.cout)
                    for r in 0..<op.cout { for kk in 0..<op.K { w[kk * op.cout + r] = Float(codes[r * op.K + kk]) * ws[r] } }
                    op.smallW = w
                }
                // Work items: pixel blocks of 8-64, and panel groups when there are too few blocks to go around.
                // About VisionNet.blocksPerThread blocks per thread, so the last round of claims leaves few cores
                // idle (on the Pi 4, 576 pixels in 72 blocks of 8 ran 18% faster than in 15 of 40).
                let n = op.oh * op.ow, want = self.threads > 1 ? self.threads * VisionNet.blocksPerThread : 1
                op.block = min(64, max(8, ((n + want - 1) / want + 7) / 8 * 8))
                op.blocks = (n + op.block - 1) / op.block
                // Panel groups repeat the block's quantization, so only when the blocks are fewer than two per thread.
                op.groups = op.blocks >= 2 * self.threads || self.threads == 1 ? 1 : min(op.cout / 8, (want + op.blocks - 1) / op.blocks)
            case .depthwise where f16:
                guard op.cout % 4 == 0, op.cin == op.cout, op.K == op.k * op.k else { throw bad("depthwise channels") }
                let b = try blob(18, op.cout * 4, 4).assumingMemoryBound(to: Float.self)
                for j in 0..<op.cout where !b[j].isFinite { throw bad("a bias that is not finite") }
                op.dwB = b
                op.dwW = try halves(op.K * op.cout)
                let perChannel = op.iw * op.k * 4
                op.dwGroup = perChannel * op.cout <= 49152 ? op.cout : max(16, 49152 / perChannel / 16 * 16)
            case .depthwise:
                guard op.cout % 4 == 0, op.cin == op.cout, op.K == op.k * op.k else { throw bad("depthwise channels") }
                let taps = op.k * op.k
                let codes = try blob(16, taps * op.cout, 1).assumingMemoryBound(to: Int8.self)
                let sc = try blob(17, op.cout * 4, 4).assumingMemoryBound(to: Float.self)
                op.dwB = try blob(18, op.cout * 4, 4).assumingMemoryBound(to: Float.self)
                let w = UnsafeMutablePointer<Float>.allocate(capacity: taps * op.cout)
                for t in 0..<taps { for c in 0..<op.cout { w[t * op.cout + c] = Float(codes[t * op.cout + c]) * sc[c] } }
                op.dwW = w
                let perChannel = op.iw * op.k * 4
                op.dwGroup = perChannel * op.cout <= 49152 ? op.cout : max(16, 49152 / perChannel / 16 * 16)
            case .pool, .l2, .gate, .upsample:
                break
            }
            shapes[op.out] = (op.oh, op.ow, op.cout)
            ops.append(op)
        }
        guard let last = ops.last else { throw AntKernelsError.format("the op records") }
        var heads: [Head] = []
        if t.size("heads") != nil || t.size("head.names") != nil {
            guard newer else { throw AntKernelsError.format("heads in a version 3 file") }
            guard (1...16).contains(outputs) else { throw AntKernelsError.format("\(outputs) heads") }
            let h = try t.raw("heads", bytes: outputs * 8, alignment: 4)
            let namesBytes = t.size("head.names") ?? 0
            let raw = try t.raw("head.names", bytes: namesBytes, alignment: 1)
            let text = String(decoding: UnsafeRawBufferPointer(start: raw, count: namesBytes), as: UTF8.self)
            let names = text.split(separator: "\n", omittingEmptySubsequences: false).map(String.init)
            guard names.count == outputs, Set(names).count == outputs, names.allSatisfy({ n in
                (1...64).contains(n.utf8.count) && n.utf8.allSatisfy { $0 > 0x20 && $0 < 0x7F && $0 != 0x2F }
            }) else { throw AntKernelsError.format("head.names does not name \(outputs) heads") }
            for j in 0..<outputs {
                let tensor = Int(h.loadUnaligned(fromByteOffset: j * 8, as: Int32.self))
                let real = Int(h.loadUnaligned(fromByteOffset: j * 8 + 4, as: Int32.self))
                guard (1..<nTensors).contains(tensor), let s = shapes[tensor], (1...s.c).contains(real),
                      !heads.contains(where: { $0.tensor == tensor }) else {
                    throw AntKernelsError.format("a head on tensor \(tensor) of \(real) channels")
                }
                heads.append(Head(name: names[j], tensor: tensor, channels: real, height: s.h, width: s.w))
            }
        } else {
            guard last.oh * last.ow * last.cout >= outputs else { throw AntKernelsError.format("fewer scores than \(outputs)") }
        }
        self.heads = heads
        let headTensors = Set(heads.map(\.tensor))
        var readers: [Int: [Int]] = [:]
        for (i, op) in ops.enumerated() {
            readers[op.src, default: []].append(i)
            if op.res >= 0 { readers[op.res, default: []].append(i) }
            if op.gate >= 0 { readers[op.gate, default: []].append(i) }
        }
        // The op that alone reads tensor `t`, as its input and not as its residual: the one a producer may fuse into.
        // A head is the caller's, so nothing fuses it away.
        func soleInput(_ t: Int) -> Int? {
            guard !headTensors.contains(t), let r = readers[t], r.count == 1, ops[r[0]].src == t, ops[r[0]].res != t,
                  ops[r[0]].gate != t else { return nil }
            return r[0]
        }
        // ReLU and ReLU6 go into a convolution's epilogue, so fusing past it keeps them.
        func epilogue(_ act: Int32) -> Bool { act == 0 || act == 1 || act == 4 }
        // The stem's output (192x192x32 floats for Moderator, 4.7MB) never goes to memory: its only reader, a k x k
        // convolution on patches, computes the stem rows it needs per band of output rows, from the stem's input.
        var bandBytes = 0
        for p in ops.indices where ops[p].smallW != nil && ops[p].cin <= 4 && ops[p].k > 1 && epilogue(ops[p].act) && ops[p].res < 0 {
            guard let i = soleInput(ops[p].out) else { continue }
            let c = ops[i]
            guard c.kind == .conv, c.k > 1, c.smallW == nil, c.res < 0 else { continue }
            ops[p].stemInto = i; ops[i].stemFrom = p
            let rows = (VisionNet.stemBand - 1) * c.stride + c.k
            bandBytes = max(bandBytes, rows * ops[p].ow * ops[p].cout * 5 + 64)  // f32 rows, then their int8 copy
        }
        // Buffers: each tensor in a slot that is free from its op until its last use (a fused stem's input: its reader).
        var sizes = [Int](repeating: 0, count: nTensors)
        sizes[0] = inputHeight * inputWidth * inputChannels
        for op in ops { sizes[op.out] = op.oh * op.ow * op.cout }
        var lastUse = [Int](repeating: -1, count: nTensors)
        for (i, op) in ops.enumerated() {
            lastUse[op.src] = max(lastUse[op.src], op.stemInto >= 0 ? op.stemInto : i)
            if op.res >= 0 { lastUse[op.res] = max(lastUse[op.res], i) }
            if op.gate >= 0 { lastUse[op.gate] = max(lastUse[op.gate], i) }
        }
        for t in heads.isEmpty ? [last.out] : heads.map(\.tensor) { lastUse[t] = ops.count }
        var slotSize: [Int] = [sizes[0]], slotFree = [false]
        var tensorBuffer = [Int](repeating: -1, count: nTensors)
        tensorBuffer[0] = 0
        for (i, op) in ops.enumerated() {
            let s = slotFree.firstIndex(of: true) ?? { slotSize.append(0); slotFree.append(true); return slotSize.count - 1 }()
            slotFree[s] = false
            slotSize[s] = max(slotSize[s], sizes[op.out])
            tensorBuffer[op.out] = s
            for t in Set([op.src, op.res, op.gate]) where t >= 0 && lastUse[t] == i { slotFree[tensorBuffer[t]] = true }
        }
        guard slotSize.reduce(0, +) <= VisionNet.activationLimit else {
            throw AntKernelsError.format("activations past \(VisionNet.activationLimit) floats")
        }
        // Per thread: the stem band, and at most a convolution's columns, its output rows twice and its int8 tiles.
        var perThread = bandBytes + 64
        for op in ops where op.kind == .conv {
            let b8 = (op.block + 7) / 8 * 8, k = Int(op.conv.K)
            perThread = max(perThread, bandBytes + op.block * k * 4 + 2 * b8 * op.cout * 4 + b8 * k * 5 + 128)
        }
        for op in ops where op.kind == .depthwise { perThread = max(perThread, bandBytes + op.ow * op.cout * 4 + 128) }
        for op in ops where op.halfW != nil { perThread = max(perThread, bandBytes + op.halfRows * op.ow * op.K * 2 + 128) }
        guard perThread * self.threads <= VisionNet.activationLimit * 4 else {
            throw AntKernelsError.format("scratch past \(VisionNet.activationLimit * 4) bytes")
        }
        parsed = true
        self.set = set
        map = m; mapSize = size
        normMul = .allocate(capacity: 4); normAdd = .allocate(capacity: 4)
        normMul.initialize(from: mul, count: 4); normAdd.initialize(from: add, count: 4)
        packed = panels
        pool = Pool(threads: self.threads)
        self.tensorBuffer = tensorBuffer
        buffers = slotSize.map { n in
            let p = UnsafeMutablePointer<Float>.allocate(capacity: n + 16)
            p.initialize(repeating: 0, count: n + 16)
            return p
        }
        // Depthwise into int8: the 1x1 convolution that alone reads a depthwise output takes it quantized, so the
        // floats never go through memory.
        for j in ops.indices where ops[j].kind == .depthwise && ops[j].res < 0 && epilogue(ops[j].act) {
            guard let i = soleInput(ops[j].out) else { continue }
            let c = ops[i]
            guard c.kind == .conv, c.smallW == nil, c.k == 1, c.stride == 1, c.pad == 0, c.cin == c.K, c.K == ops[j].cout, c.oh * c.ow > 1 else { continue }
            let n8 = (c.oh * c.ow + 7) / 8 * 8, nb = c.conv.KB > 0 ? c.K / Int(c.conv.KB) : 1
            ops[i].qx = .allocate(capacity: n8 * c.K); ops[i].qs = .allocate(capacity: n8 * nb)
            ops[i].conv.pxq = UnsafePointer(ops[i].qx); ops[i].conv.pxs = UnsafePointer(ops[i].qs)
            ops[j].feeds = i
        }
        // bfloat16 between a convolution and the depthwise layer that alone reads it (the expanded tensors): half the
        // traffic, in the tensor's own buffer.
        // Neither fusion below runs `runOps`' ReLU after a word-20 op, so those keep their floats.
        for p in ops.indices where ops[p].kind == .conv && epilogue(ops[p].act) && !ops[p].pre && ops[p].smallW == nil && ops[p].oh * ops[p].ow > 1 {
            guard let i = soleInput(ops[p].out), ops[i].kind == .depthwise, !ops[i].f16 else { continue }
            ops[p].conv.hout = UnsafeMutableRawPointer(buffers[tensorBuffer[ops[p].out]])
            ops[i].halfIn = true
        }
        // A convolution whose only reader is a 1x1 convolution quantizes into that one's tiles in its epilogue
        // (the fused bottleneck's 3x3 expansion into its projection). Its blocks then take every panel.
        for p in ops.indices where ops[p].kind == .conv && epilogue(ops[p].act) && !ops[p].pre && ops[p].smallW == nil && ops[p].oh * ops[p].ow > 1 && ops[p].conv.hout == nil {
            guard let i = soleInput(ops[p].out) else { continue }
            let c = ops[i]
            guard i != p, c.kind == .conv, c.smallW == nil, c.k == 1, c.stride == 1, c.pad == 0, c.cin == c.K, c.K == ops[p].cout, c.oh * c.ow > 1,
                  c.qx == nil else { continue }
            let n8 = (c.oh * c.ow + 7) / 8 * 8, nb = c.conv.KB > 0 ? c.K / Int(c.conv.KB) : 1
            ops[i].qx = .allocate(capacity: n8 * c.K); ops[i].qs = .allocate(capacity: n8 * nb)
            ops[i].conv.pxq = UnsafePointer(ops[i].qx); ops[i].conv.pxs = UnsafePointer(ops[i].qs)
            ops[p].conv.qx = ops[i].qx; ops[p].conv.qs = ops[i].qs
            ops[p].qnext = i
            ops[p].groups = 1
        }
        var stride = 64
        for j in ops.indices where ops[j].halfW != nil { stride = max(stride, (ops[j].halfRows * ops[j].ow * ops[j].K * 2 + 63) / 64 * 64) }
        for j in ops.indices where ops[j].f32W != nil {
            let k4 = (ops[j].k * ops[j].k * ops[j].cin + 3) / 4 * 4
            stride = max(stride, (ops[j].halfRows * ops[j].ow * k4 * 4 + 63) / 64 * 64)
        }
        for j in ops.indices where ops[j].feeds >= 0 { stride = max(stride, (ops[j].ow * ops[j].cout * 4 + 63) / 64 * 64) }
        for i in ops.indices where ops[i].kind == .conv {
            var c = ops[i].conv
            c.in = UnsafePointer(buffers[tensorBuffer[ops[i].src]])
            c.out = buffers[tensorBuffer[ops[i].out]]
            c.res = ops[i].res >= 0 ? UnsafePointer(buffers[tensorBuffer[ops[i].res]]) : nil
            ops[i].conv = c
            // qnext points into `convs`, which does not exist yet: its scratch block is added here.
            let y = ops[i].qnext >= 0 ? (ops[i].block + 7) / 8 * 8 * ops[i].cout * 4 : 0
            stride = max(stride, (ant_conv_scratch(&ops[i].conv, Int32(ops[i].block)) + y + 63) / 64 * 64)
        }
        // Word 20 on the int8 convolution's own path: relu(conv + residual) in its epilogue rather than a pass over the
        // output in runOps. Bit for bit the same, as max(x, 0) is exact either way. Every other path keeps the pass.
        for p in ops.indices where fusesWordTwenty && ops[p].pre && ops[p].kind == .conv && ops[p].gemvW == nil && ops[p].halfW == nil && ops[p].smallW == nil
            && ops[p].stemInto < 0 && ops[p].stemFrom < 0 && ops[p].conv.hout == nil && ops[p].conv.qnext == nil && ops[p].qnext < 0 {
            ops[p].conv.relu = Int32(ANT_ACT_RELU.rawValue)
            ops[p].conv.after = 1
            ops[p].preFused = true
        }
        // A k x k convolution on block scales whose blocks each lie in one pixel's channels quantizes its input once and
        // gathers each patch's codes and scales, rather than quantizing every patch: each input pixel sits in up to
        // k * k patches. Only where a pixel feeds more than one patch on average (k * k above stride squared) and the
        // active lane's op clock showed a win for this shape.
        var gatherBytes = 0, gatherScales = 0
        for p in ops.indices where gathersPatches && VisionNet.shouldGather(isa: k.isa, cin: ops[p].cin, stride: ops[p].stride)
            && ops[p].kind == .conv && ops[p].gemvW == nil && ops[p].halfW == nil && ops[p].smallW == nil
            && ops[p].stemInto < 0 && ops[p].stemFrom < 0 && ops[p].conv.pxq == nil && ops[p].conv.quantb != nil && ops[p].conv.KB > 0
            && ops[p].cin % Int(ops[p].conv.KB) == 0 && ops[p].K == ops[p].k * ops[p].k * ops[p].cin && ops[p].k * ops[p].k > ops[p].stride * ops[p].stride {
            let pixels = ops[p].ih * ops[p].iw
            gatherBytes = max(gatherBytes, (pixels + 7) / 8 * 8 * ops[p].cin)
            gatherScales = max(gatherScales, (pixels + 7) / 8 * 8 * ops[p].cin / Int(ops[p].conv.KB))
            ops[p].gathers = true
        }
        quantIn = .allocate(capacity: max(64, gatherBytes))
        quantInScales = .allocate(capacity: max(16, gatherScales))
        for p in ops.indices where ops[p].gathers {
            ops[p].conv.iq = UnsafePointer(quantIn); ops[p].conv.is = UnsafePointer(quantInScales)
        }
        self.ops = ops
        // The convolutions' records at stable addresses: the kernels hold pointers to them (qnext) during a run.
        convs = .allocate(capacity: max(1, ops.count))
        for i in ops.indices { (convs + i).initialize(to: ops[i].conv) }
        for i in ops.indices where ops[i].qnext >= 0 { convs[i].qnext = UnsafePointer(convs + ops[i].qnext) }
        scratchStride = stride
        scratch = .allocate(byteCount: stride * self.threads, alignment: 64)
        bandStride = (bandBytes + 63) / 64 * 64
        band = .allocate(byteCount: max(64, bandStride * self.threads), alignment: 64)
        jobCtx = .allocate(capacity: 1)
        jobCtx.initialize(to: Counted(context: JobCtx()))
    }

    /// Per-lane and per-shape gate for input-once patch gathering, from the voice trunk op clock.
    static func shouldGather(isa: ant_isa, cin: Int, stride: Int) -> Bool {
        switch isa {
        case ANT_ISA_DOTPROD, ANT_ISA_I8MM: true
        case ANT_ISA_AVX2, ANT_ISA_AVX512: (stride == 1 && cin >= 64) || (stride == 2 && cin >= 128)
        default: false
        }
    }

    deinit {
        for p in buffers { p.deallocate() }
        for p in packed { p.deallocate() }
        for op in ops { op.dwW?.deallocate(); op.qx?.deallocate(); op.qs?.deallocate(); op.smallW?.deallocate(); op.halfW?.deallocate(); op.f32W?.deallocate() }
        scratch.deallocate()
        band.deallocate()
        jobCtx.deallocate()
        convs.deallocate()
        quantIn.deallocate(); quantInScales.deallocate()
        normMul.deallocate(); normAdd.deallocate()
        ant_unmap(map, mapSize)
    }

    static let convJob: Job = { me, _, raw in
        let j = Counted<JobCtx>.context(raw!), next = Counted<JobCtx>.next(raw!)
        let s = j.scratch! + me * j.stride
        while true {
            let i = Int(ant_atomic_fetch_add(next, 1))
            if i >= j.total { break }
            let pb = i / j.groups, pg = i % j.groups
            let p0 = pb * j.block, p1 = min(j.n, p0 + j.block)
            j.set!.pointee.conv_run!(j.conv, Int32(p0), Int32(p1), Int32(pg * j.panels / j.groups), Int32((pg + 1) * j.panels / j.groups), s)
        }
    }

    struct NormCtx { var set: UnsafePointer<ant_kernels>; var pix: UnsafePointer<Float>; var n: Int; var C: Int; var rows: Int; var mul: UnsafePointer<Float>
                     var add: UnsafePointer<Float>; var out: UnsafeMutablePointer<Float> }
    static let normBody: ItemsBody = { raw, a, b in
        let c = raw!.assumingMemoryBound(to: NormCtx.self).pointee, w = c.n / c.rows
        c.set.pointee.normalize_pixels!(c.pix, Int32(c.n), Int32(c.C), c.mul, c.add, c.out, Int32(a * w), Int32(b * w))
    }

    struct DwCtx { var set: UnsafePointer<ant_kernels>; var op: Op; var src: UnsafeRawPointer; var res: UnsafePointer<Float>?; var out: UnsafeMutablePointer<Float>
                   var groups: Int }
    /// Items are (output row, channel group) pairs, row major.
    static let dwBody: ItemsBody = { raw, a, b in
        let c = raw!.assumingMemoryBound(to: DwCtx.self).pointee, o = c.op
        var i = a
        while i < b {
            let row = i / c.groups, g = i % c.groups
            // Whole rows when the range covers them, so a row's channel groups run as one call.
            let rows = g == 0 && b - i >= c.groups ? (b - i) / c.groups : 1
            let c0 = rows > 1 || c.groups == 1 ? 0 : g * o.dwGroup, c1 = rows > 1 || c.groups == 1 ? o.cout : min(o.cout, c0 + o.dwGroup)
            if o.halfIn {
                c.set.pointee.dw_conv_h!(c.src, Int32(o.ih), Int32(o.iw), Int32(o.cout), Int32(o.k), Int32(o.stride), Int32(o.pad), o.dwW, o.dwB,
                              o.epi, c.res, c.out, Int32(o.oh), Int32(o.ow), Int32(row), Int32(row + rows), Int32(c0), Int32(c1))
            } else {
                c.set.pointee.dw_conv!(c.src.assumingMemoryBound(to: Float.self), Int32(o.ih), Int32(o.iw), Int32(o.cout), Int32(o.k), Int32(o.stride),
                            Int32(o.pad), o.dwW, o.dwB, o.epi, c.res, c.out, Int32(o.oh), Int32(o.ow), Int32(row), Int32(row + rows),
                            Int32(c0), Int32(c1))
            }
            i += rows > 1 ? rows * c.groups : 1
        }
    }

    struct SmallCtx { var set: UnsafePointer<ant_kernels>; var op: Op; var src: UnsafePointer<Float>; var out: UnsafeMutablePointer<Float> }
    static let smallBody: ItemsBody = { raw, a, b in
        let c = raw!.assumingMemoryBound(to: SmallCtx.self).pointee, o = c.op
        c.set.pointee.conv_f32_small!(c.src, Int32(o.ih), Int32(o.iw), Int32(o.cin), Int32(o.k), Int32(o.stride), Int32(o.pad), o.smallW,
                           o.conv.bias, Int32(o.cout), o.epi, c.out, Int32(o.ow), Int32(a), Int32(b))
    }

    struct HalfCtx { var set: UnsafePointer<ant_kernels>; var op: Op; var src: UnsafePointer<Float>; var res: UnsafePointer<Float>?
                     var out: UnsafeMutablePointer<Float>; var scratch: UnsafeMutableRawPointer; var stride: Int }
    /// Bands of halfRows output rows of an f16 convolution: the inputs to f16 in this thread's scratch, then the f16
    /// product with f32 sums. A band whose inputs pass the op's halfLimit runs in f32 on smallW instead.
    static let halfJob: Job = { me, _, raw in
        let j = Counted<HalfCtx>.context(raw!), next = Counted<HalfCtx>.next(raw!), o = j.op
        let x = (j.scratch + me * j.stride).assumingMemoryBound(to: UInt16.self)
        let act: Int32 = o.act == 1 ? 1 : o.act == 4 ? 4 : 0
        let bands = (o.oh + o.halfRows - 1) / o.halfRows
        while true {
            let b = Int(ant_atomic_fetch_add(next, 1))
            if b >= bands { break }
            let r0 = b * o.halfRows, r1 = min(o.oh, r0 + o.halfRows), q0 = r0 * o.ow, q1 = r1 * o.ow
            let top = o.k == 1 && o.stride == 1 && o.pad == 0
                ? ant_vit_to_half(j.src + q0 * o.cin, o.cin, Int32(q1 - q0), Int32(o.cin), x, o.K)
                : ant_vit_im2col_h(j.src, Int32(o.ih), Int32(o.iw), Int32(o.cin), Int32(o.k), Int32(o.stride), Int32(o.pad), 1, Int32(o.ow),
                                   Int32(q0), Int32(q1), x)
            if top <= o.halfLimit {
                ant_vit_gemm_h(x, o.K, o.halfW, o.conv.bias, j.res.map { $0 + q0 * o.cout }, Int32(o.cout), Int32(o.K), j.out + q0 * o.cout,
                               o.cout, 0, Int32(q1 - q0), 0, Int32(o.cout / 8), act)
            } else {
                j.set.pointee.conv_f32_small!(j.src, Int32(o.ih), Int32(o.iw), Int32(o.cin), Int32(o.k), Int32(o.stride), Int32(o.pad), o.smallW,
                                              o.conv.bias, Int32(o.cout), o.epi, j.out, Int32(o.ow), Int32(r0), Int32(r1))
                if let r = j.res { for i in q0 * o.cout..<q1 * o.cout { j.out[i] += r[i] } }
            }
        }
    }
    /// Bands of halfRows output rows of an f16 convolution on CPUs without FP16 products: im2col (skipped for 1x1) into
    /// thread scratch, then ant_vit_gemm on the packed f32 weights with bias, activation and residual fused.
    static let f32Job: Job = { me, _, raw in
        let j = Counted<HalfCtx>.context(raw!), next = Counted<HalfCtx>.next(raw!), o = j.op
        let x = (j.scratch + me * j.stride).assumingMemoryBound(to: Float.self)
        let act: Int32 = o.act == 1 ? 1 : o.act == 4 ? 4 : 0
        let kRaw = o.k * o.k * o.cin, k4 = (kRaw + 3) / 4 * 4
        let direct = o.k == 1 && o.stride == 1 && o.pad == 0 && o.cin % 4 == 0
        let bands = (o.oh + o.halfRows - 1) / o.halfRows
        while true {
            let b = Int(ant_atomic_fetch_add(next, 1))
            if b >= bands { break }
            let r0 = b * o.halfRows, r1 = min(o.oh, r0 + o.halfRows), q0 = r0 * o.ow, q1 = r1 * o.ow
            let inp: UnsafePointer<Float>
            let ldx: Int
            if direct {
                inp = j.src + q0 * o.cin
                ldx = o.cin
            } else {
                ant_vit_im2col(j.src, Int32(o.ih), Int32(o.iw), Int32(o.cin), Int32(o.k), Int32(o.stride), Int32(o.pad), 1, Int32(o.ow),
                               Int32(q0), Int32(q1), x)
                inp = UnsafePointer(x)
                ldx = k4
            }
            ant_vit_gemm(inp, ldx, o.f32W, o.conv.bias, j.res.map { $0 + q0 * o.cout }, Int32(o.cout), Int32(kRaw), j.out + q0 * o.cout,
                         o.cout, 0, Int32(q1 - q0), 0, Int32(o.cout / 8), act)
        }
    }

    struct StemCtx { var set: UnsafePointer<ant_kernels>; var stem: Op; var conv: UnsafePointer<ant_conv>; var pix: UnsafePointer<Float>; var oh: Int; var ow: Int; var chunk: Int
                     var band: UnsafeMutableRawPointer; var bandStride: Int; var scratch: UnsafeMutableRawPointer; var stride: Int }
    /// Bands of stemBand output rows: the stem rows the band reads into this thread's buffer, then the convolution over
    /// the band in chunks, its patches read from that buffer.
    static let stemJob: Job = { me, _, raw in
        let j = Counted<StemCtx>.context(raw!), next = Counted<StemCtx>.next(raw!), st = j.stem
        var local = j.conv.pointee
        let rowFloats = st.ow * st.cout
        let buf = (j.band + me * j.bandStride).assumingMemoryBound(to: Float.self)
        let s = j.scratch + me * j.stride
        let bands = (j.oh + VisionNet.stemBand - 1) / VisionNet.stemBand
        while true {
            let bi = Int(ant_atomic_fetch_add(next, 1))
            if bi >= bands { break }
            let r0 = bi * VisionNet.stemBand, r1 = min(j.oh, r0 + VisionNet.stemBand)
            let lo = max(0, r0 * Int(local.stride) - Int(local.pad)), hi = min(st.oh, (r1 - 1) * Int(local.stride) - Int(local.pad) + Int(local.kh))
            // Row iy of the stem lands at buf + (iy - lo) * rowFloats: both kernels index by absolute row.
            let base = buf - lo * rowFloats
            j.set.pointee.conv_f32_small!(j.pix, Int32(st.ih), Int32(st.iw), Int32(st.cin), Int32(st.k), Int32(st.stride), Int32(st.pad), st.smallW,
                               st.conv.bias, Int32(st.cout), st.epi, base, Int32(st.ow), Int32(lo), Int32(hi))
            local.in = UnsafePointer(base)
            var p = r0 * j.ow
            while p < r1 * j.ow {
                let q = min(r1 * j.ow, p + j.chunk)
                j.set.pointee.conv_run!(&local, Int32(p), Int32(q), 0, local.rows / 8, s)
                p = q
            }
        }
    }

    struct DwQCtx { var set: UnsafePointer<ant_kernels>; var op: Op; var src: UnsafeRawPointer; var conv: UnsafePointer<ant_conv>; var qx: UnsafeMutablePointer<Int8>
                    var qs: UnsafeMutablePointer<Float>; var scratch: UnsafeMutableRawPointer; var stride: Int }
    /// Output rows claimed one at a time; each thread's row goes through its scratch into the convolution's tiles.
    static let dwqJob: Job = { me, _, raw in
        let j = Counted<DwQCtx>.context(raw!), next = Counted<DwQCtx>.next(raw!), o = j.op
        let row = (j.scratch + me * j.stride).assumingMemoryBound(to: Float.self)
        while true {
            let y = Int(ant_atomic_fetch_add(next, 1))
            if y >= o.oh { break }
            j.set.pointee.dw_conv_q!(j.src, o.halfIn ? 1 : 0, Int32(o.ih), Int32(o.iw), Int32(o.cout), Int32(o.k), Int32(o.stride), Int32(o.pad), o.dwW, o.dwB,
                          o.epi, Int32(o.oh), Int32(o.ow), Int32(y), Int32(y + 1), row, j.conv, j.qx, j.qs)
        }
    }

    /// The input of a convolution that gathers its patches, quantized per pixel in tiles of 8 pixels [a, b).
    struct QuantInCtx { var conv: UnsafePointer<ant_conv>; var pixels: Int }
    static let quantInBody: ItemsBody = { raw, a, b in
        let q = raw!.assumingMemoryBound(to: QuantInCtx.self).pointee, c = q.conv.pointee
        c.quantb!(c.in, Int32(q.pixels), c.C, c.KB, c.bytes, Int32(a * 8), Int32(min(b * 8, q.pixels)), UnsafeMutablePointer(mutating: c.iq),
                  UnsafeMutablePointer(mutating: c.is))
    }

    struct GateCtx { var src: UnsafePointer<Float>; var gate: UnsafePointer<Float>; var out: UnsafeMutablePointer<Float>; var C: Int; var w: Int }
    static let gateBody: ItemsBody = { raw, a, b in
        let c = raw!.assumingMemoryBound(to: GateCtx.self).pointee
        ant_gate(c.src, c.gate, Int32(c.C), c.out, Int32(a * c.w), Int32(b * c.w))
    }

    struct UpCtx { var op: Op; var src: UnsafePointer<Float>; var res: UnsafePointer<Float>?; var out: UnsafeMutablePointer<Float> }
    static let upBody: ItemsBody = { raw, a, b in
        let c = raw!.assumingMemoryBound(to: UpCtx.self).pointee, o = c.op
        ant_upsample(c.src, Int32(o.ih), Int32(o.iw), Int32(o.cin), Int32(o.stride), c.res, c.out, Int32(a), Int32(b))
    }

    /// Each head of one image, NCHW: `pixels` as for `run(pixels:into:)`, `out[j]` heads[j]'s channels x height x width
    /// floats. One call at a time.
    public func run(pixels: UnsafePointer<Float>, heads out: [UnsafeMutablePointer<Float>]) {
        precondition(out.count == heads.count && !heads.isEmpty)
        pool.withCaller {
            runOps(pixels: pixels, into: nil)
            for (j, h) in heads.enumerated() {
                let y = buffers[tensorBuffer[h.tensor]], c = ops.first { $0.out == h.tensor }!.cout, n = h.height * h.width
                let o = out[j]
                for p in 0..<n { for k in 0..<h.channels { o[k * n + p] = y[p * c + k] } }
            }
        }
    }

    /// Scores for one image: `pixels` [inputHeight][inputWidth][inputChannels] in 0-255, `out` `outputs` floats.
    /// One call at a time.
    public func run(pixels: UnsafePointer<Float>, into out: UnsafeMutablePointer<Float>) {
        precondition(heads.isEmpty, "a file of heads runs through run(pixels:heads:)")
        pool.withCaller { runOps(pixels: pixels, into: out) }
    }

    /// What follows every op's kernel, on every path (runOps and webOps): the ReLU a block applies after its
    /// residual, the activations the kernels leave to here, and a residual the kernel didn't add.
    private func finish(_ op: Op, _ dst: UnsafeMutablePointer<Float>) {
        let n = op.oh * op.ow * op.cout
        if op.pre && !op.preFused { for j in 0..<n { dst[j] = max(dst[j], 0) } }
        switch op.act {
        case 1 where op.kind == .pool || op.kind == .l2: for j in 0..<n { dst[j] = max(dst[j], 0) }
        case 4 where op.kind == .pool || op.kind == .l2: for j in 0..<n { dst[j] = min(max(dst[j], 0), 6) }
        // The kernels' own erf and exp: the same bits on every platform, where libm's last bit differs.
        case 2: for j in 0..<n { let x = dst[j]; dst[j] = 0.5 * x * (1 + ant_erff(x * 0.70710678118654752)) }
        case 3: for j in 0..<n { dst[j] = ant_sigmoidf(dst[j]) }
        default: break
        }
        if op.kind != .conv && op.kind != .depthwise && op.kind != .upsample, op.res >= 0 {
            let r = buffers[tensorBuffer[op.res]]
            for j in 0..<n { dst[j] += r[j] }
        }
    }

    #if os(WASI)
    /// WEB PROTOTYPE: ANT_VISION_POOL=1 keeps the Pool path (one thread on wasm), to compare against.
    static let web = getenv("ANT_VISION_POOL") == nil

    private static func small(_ o: Op, _ src: UnsafePointer<Float>, _ out: UnsafeMutablePointer<Float>) -> ant_vjob_small {
        ant_vjob_small(src: src, ih: Int32(o.ih), iw: Int32(o.iw), cin: Int32(o.cin), k: Int32(o.k), stride: Int32(o.stride), pad: Int32(o.pad),
                       w: o.smallW, bias: o.conv.bias, cout: Int32(o.cout), relu: o.act == 1 ? 1 : o.act == 4 ? 2 : 0, out: out, ow: Int32(o.ow))
    }

    /// runOps with each parallel loop handed to the page's kernel threads as items (CAntKernels/vision.c,
    /// ant_vision_items): the same bodies, the same work split.
    func webOps(pixels: UnsafePointer<Float>, into out: UnsafeMutablePointer<Float>?) {
        let sc = scratch.assumingMemoryBound(to: UInt8.self)
        var nc = ant_vjob_norm(pix: pixels, n: Int32(inputHeight * inputWidth), C: Int32(inputChannels), rows: Int32(inputHeight),
                               mul: normMul, add: normAdd, out: buffers[0])
        ant_wasm_vision(Int32(ANT_VJOB_NORM), &nc, 0, Int32(inputHeight))
        for i in ops.indices {
            let op = ops[i]
            let src = buffers[tensorBuffer[op.src]], dst = buffers[tensorBuffer[op.out]]
            switch op.kind {
            case .conv where op.gemvW != nil:
                ant_gemv_i8f(op.gemvW, op.conv.ws, op.conv.bias, src, Int32(op.cin), Int32(op.K), dst, 0, Int32(op.cout))
                if op.act == 1 { for j in 0..<op.cout { dst[j] = max(dst[j], 0) } }
                if op.act == 4 { for j in 0..<op.cout { dst[j] = min(max(dst[j], 0), 6) } }
                if op.res >= 0 {
                    let r = buffers[tensorBuffer[op.res]]
                    for j in 0..<op.cout { dst[j] += r[j] }
                }
            case .conv where op.stemInto >= 0:
                break
            case .conv where op.stemFrom >= 0:
                let st = ops[op.stemFrom]
                var j = ant_vjob_stem(stem: VisionNet.small(st, UnsafePointer(buffers[tensorBuffer[st.src]]), dst), stemOH: Int32(st.oh),
                                      conv: UnsafePointer(convs + i), oh: Int32(op.oh), ow: Int32(op.ow), chunk: Int32(op.block),
                                      band: Int32(VisionNet.stemBand), bandbuf: band.assumingMemoryBound(to: UInt8.self), bandStride: bandStride,
                                      scratch: sc, stride: scratchStride)
                ant_wasm_vision(Int32(ANT_VJOB_STEM), &j, 0, Int32((op.oh + VisionNet.stemBand - 1) / VisionNet.stemBand))
            case .conv where op.smallW != nil:
                var j = VisionNet.small(op, UnsafePointer(src), dst)
                ant_wasm_vision(Int32(ANT_VJOB_SMALL), &j, 0, Int32(op.oh))
                if op.res >= 0 {
                    let r = buffers[tensorBuffer[op.res]]
                    for j in 0..<op.oh * op.ow * op.cout { dst[j] += r[j] }
                }
            case .conv:
                var j = ant_vjob_conv(conv: UnsafePointer(convs + i), n: Int32(op.oh * op.ow), block: Int32(op.block), groups: Int32(op.groups),
                                      panels: Int32(op.cout / 8), scratch: sc, stride: scratchStride)
                ant_wasm_vision(Int32(ANT_VJOB_CONV), &j, 0, Int32(op.blocks * op.groups))
            case .depthwise where op.feeds >= 0:
                var j = ant_vjob_dwq(src: UnsafeRawPointer(src), half: op.halfIn ? 1 : 0, ih: Int32(op.ih), iw: Int32(op.iw), cout: Int32(op.cout),
                                     k: Int32(op.k), stride: Int32(op.stride), pad: Int32(op.pad), w: op.dwW, b: op.dwB, relu: op.act == 1 ? 1 : op.act == 4 ? 2 : 0,
                                     oh: Int32(op.oh), ow: Int32(op.ow), conv: UnsafePointer(convs + op.feeds), qx: ops[op.feeds].qx!,
                                     qs: ops[op.feeds].qs!, scratch: sc, rowStride: scratchStride)
                ant_wasm_vision(Int32(ANT_VJOB_DWQ), &j, 0, Int32(op.oh))
            case .depthwise:
                let groups = (op.cout + op.dwGroup - 1) / op.dwGroup
                var j = ant_vjob_dw(src: UnsafeRawPointer(src), half: op.halfIn ? 1 : 0, ih: Int32(op.ih), iw: Int32(op.iw), cout: Int32(op.cout),
                                    k: Int32(op.k), stride: Int32(op.stride), pad: Int32(op.pad), w: op.dwW, b: op.dwB, relu: op.act == 1 ? 1 : op.act == 4 ? 2 : 0,
                                    res: op.res >= 0 ? UnsafePointer(buffers[tensorBuffer[op.res]]) : nil, out: dst, oh: Int32(op.oh),
                                    ow: Int32(op.ow), groups: Int32(groups), dwGroup: Int32(op.dwGroup))
                ant_wasm_vision(Int32(ANT_VJOB_DW), &j, 0, Int32(op.oh * groups))
            case .pool:
                ant_mean_pool(src, Int32(op.ih * op.iw), Int32(op.cin), dst, 0, Int32(op.cin))
            case .gate:
                ant_gate(src, buffers[tensorBuffer[op.gate]], Int32(op.cout), dst, 0, Int32(op.oh * op.ow))
            case .upsample:
                ant_upsample(src, Int32(op.ih), Int32(op.iw), Int32(op.cin), Int32(op.stride),
                             op.res >= 0 ? UnsafePointer(buffers[tensorBuffer[op.res]]) : nil, dst, 0, Int32(op.oh))
            case .l2:
                var s: Float = 0
                for c in 0..<op.cin { s += src[c] * src[c] }
                let k = 1 / max(s.squareRoot(), 1e-12)
                for c in 0..<op.cin { dst[c] = src[c] * k }
            }
            finish(op, dst)
        }
        guard let out else { return }
        let y = buffers[tensorBuffer[ops[ops.count - 1].out]]
        for j in 0..<outputs { out[j] = y[j] }
    }
    #endif

    func runOps(pixels: UnsafePointer<Float>, into out: UnsafeMutablePointer<Float>?) {
        #if os(WASI)
        if VisionNet.web { return webOps(pixels: pixels, into: out) }
        #endif
        var nc = NormCtx(set: set, pix: pixels, n: inputHeight * inputWidth, C: inputChannels, rows: inputHeight, mul: normMul, add: normAdd, out: buffers[0])
        withUnsafeMutablePointer(to: &nc) { pool.items(inputHeight, VisionNet.normBody, UnsafeMutableRawPointer($0), wide: true) }
        for i in ops.indices {
            let op = ops[i]
            let src = buffers[tensorBuffer[op.src]], dst = buffers[tensorBuffer[op.out]]
            switch op.kind {
            case .conv where op.gemvW != nil:
                set.pointee.gemv_i8f!(op.gemvW, op.conv.ws, op.conv.bias, src, Int32(op.cin), Int32(op.K), dst, 0, Int32(op.cout))
                if op.act == 1 { for j in 0..<op.cout { dst[j] = max(dst[j], 0) } }
                if op.act == 4 { for j in 0..<op.cout { dst[j] = min(max(dst[j], 0), 6) } }
                if op.res >= 0 {
                    let r = buffers[tensorBuffer[op.res]]
                    for j in 0..<op.cout { dst[j] += r[j] }
                }
            case .conv where op.stemInto >= 0:
                break  // computed inside its reader
            case .conv where op.stemFrom >= 0:
                var c = Counted(context: StemCtx(set: set, stem: ops[op.stemFrom], conv: UnsafePointer(convs + i),
                                                 pix: UnsafePointer(buffers[tensorBuffer[ops[op.stemFrom].src]]), oh: op.oh, ow: op.ow,
                                                 chunk: op.block, band: band, bandStride: bandStride, scratch: scratch, stride: scratchStride))
                withUnsafeMutablePointer(to: &c) { pool.run(VisionNet.stemJob, UnsafeMutableRawPointer($0), wide: true) }
            case .conv where op.halfW != nil:
                var c = Counted(context: HalfCtx(set: set, op: op, src: UnsafePointer(src), res: op.res >= 0 ? UnsafePointer(buffers[tensorBuffer[op.res]]) : nil,
                                                 out: dst, scratch: scratch, stride: scratchStride))
                withUnsafeMutablePointer(to: &c) { pool.run(VisionNet.halfJob, UnsafeMutableRawPointer($0), wide: true) }
            case .conv where op.f32W != nil:
                var c = Counted(context: HalfCtx(set: set, op: op, src: UnsafePointer(src), res: op.res >= 0 ? UnsafePointer(buffers[tensorBuffer[op.res]]) : nil,
                                                 out: dst, scratch: scratch, stride: scratchStride))
                withUnsafeMutablePointer(to: &c) { pool.run(VisionNet.f32Job, UnsafeMutableRawPointer($0), wide: true) }
            case .conv where op.smallW != nil:
                var c = SmallCtx(set: set, op: op, src: UnsafePointer(src), out: dst)
                withUnsafeMutablePointer(to: &c) { pool.items(op.oh, VisionNet.smallBody, UnsafeMutableRawPointer($0), wide: true) }
                if op.res >= 0 {
                    let r = buffers[tensorBuffer[op.res]]
                    for j in 0..<op.oh * op.ow * op.cout { dst[j] += r[j] }
                }
            case .conv:
                do {
                    let cp = UnsafePointer(convs + i)
                    if op.gathers {
                        var q = QuantInCtx(conv: cp, pixels: op.ih * op.iw)
                        withUnsafeMutablePointer(to: &q) { pool.items((op.ih * op.iw + 7) / 8, VisionNet.quantInBody, UnsafeMutableRawPointer($0), wide: true) }
                    }
                    jobCtx.pointee = Counted(context: JobCtx(set: set, conv: cp, n: op.oh * op.ow, block: op.block, groups: op.groups,
                                                             panels: op.cout / 8, total: op.blocks * op.groups, scratch: scratch,
                                                             stride: scratchStride))
                    pool.run(VisionNet.convJob, UnsafeMutableRawPointer(jobCtx), wide: true)
                }
            case .depthwise where op.feeds >= 0:
                do {
                    let cp = UnsafePointer(convs + op.feeds)
                    var c = Counted(context: DwQCtx(set: set, op: op, src: UnsafeRawPointer(src), conv: cp, qx: ops[op.feeds].qx!,
                                                    qs: ops[op.feeds].qs!, scratch: scratch, stride: scratchStride))
                    withUnsafeMutablePointer(to: &c) { pool.run(VisionNet.dwqJob, UnsafeMutableRawPointer($0), wide: true) }
                }
            case .depthwise:
                let groups = (op.cout + op.dwGroup - 1) / op.dwGroup
                var c = DwCtx(set: set, op: op, src: UnsafeRawPointer(src), res: op.res >= 0 ? UnsafePointer(buffers[tensorBuffer[op.res]]) : nil, out: dst,
                              groups: groups)
                withUnsafeMutablePointer(to: &c) { pool.items(op.oh * groups, VisionNet.dwBody, UnsafeMutableRawPointer($0), wide: true) }
            case .pool:
                set.pointee.mean_pool!(src, Int32(op.ih * op.iw), Int32(op.cin), dst, 0, Int32(op.cin))
            case .gate:
                var c = GateCtx(src: UnsafePointer(src), gate: UnsafePointer(buffers[tensorBuffer[op.gate]]), out: dst, C: op.cout, w: op.ow)
                withUnsafeMutablePointer(to: &c) { pool.items(op.oh, VisionNet.gateBody, UnsafeMutableRawPointer($0), wide: true) }
            case .upsample:
                var c = UpCtx(op: op, src: UnsafePointer(src), res: op.res >= 0 ? UnsafePointer(buffers[tensorBuffer[op.res]]) : nil, out: dst)
                withUnsafeMutablePointer(to: &c) { pool.items(op.oh, VisionNet.upBody, UnsafeMutableRawPointer($0), wide: true) }
            case .l2:
                var s: Float = 0
                for c in 0..<op.cin { s += src[c] * src[c] }
                let k = 1 / max(s.squareRoot(), 1e-12)
                for c in 0..<op.cin { dst[c] = src[c] * k }
            }
            finish(op, dst)
        }
        guard let out else { return }
        let y = buffers[tensorBuffer[ops[ops.count - 1].out]]
        for j in 0..<outputs { out[j] = y[j] }
    }

    public func run(pixels: [Float]) -> [Float] {
        precondition(pixels.count == inputHeight * inputWidth * inputChannels)
        var out = [Float](repeating: 0, count: outputs)
        pixels.withUnsafeBufferPointer { p in out.withUnsafeMutableBufferPointer { run(pixels: p.baseAddress!, into: $0.baseAddress!) } }
        return out
    }
}
#endif
