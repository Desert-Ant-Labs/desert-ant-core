// The conformer's ops on a Vulkan GPU (CAntGPU), over a batch of windows: ConformerRunner drives it as it drives the
// CPU, with one window's sizes, and every op runs on all the batch's windows at the batch's row stride. Each op does
// the host CPU family's arithmetic, that of its packed products (ConformerGPU takes no window under minFrames frames).
// Weights and norms go to the device once, keyed by their address in the mapped file.
#if canImport(CAntGPU)
import CAntGPU
import CAntKernels
import Synchronization

/// A GPU failure: the code (AG_*) and what it was doing.
public struct GPUError: Error, CustomStringConvertible {
    public let code: Int, detail: String
    public init(code: Int, detail: String) { self.code = code; self.detail = detail }
    init(code: Int32, detail: String) { self.init(code: Int(code), detail: detail) }
    public var description: String { "\(String(cString: ag_code_name(Int32(code)))): \(detail)" }
    public var deviceLost: Bool { code == AG_DEVICE_LOST }
}

/// A GPU the system lists: what selection matches and the recorder logs.
public struct GPUDevice: Sendable, Equatable {
    public let index: Int, name: String, vendor: UInt32, device: UInt32, driverVersion: UInt32, driverName: String, driverInfo: String
    public let product: String, discrete: Bool, memory: UInt64
    /// A CPU implementation of Vulkan (lavapipe, llvmpipe), which selection skips.
    public let cpu: Bool
    /// Why the exact kernels can't run on it, nil when they can.
    public let unsupported: String?
    /// The device's UUID (VkPhysicalDeviceIDProperties), which CUDA reports for the same GPU too; zeros where the driver
    /// gives none.
    public let uuid: [UInt8]

    public init(index: Int, name: String, vendor: UInt32, device: UInt32, driverVersion: UInt32 = 0, driverName: String = "",
                driverInfo: String = "", product: String = "", discrete: Bool = false, memory: UInt64 = 0, cpu: Bool = false, unsupported: String? = nil,
                uuid: [UInt8] = Array(repeating: 0, count: 16)) {
        self.index = index; self.name = name; self.vendor = vendor; self.device = device; self.driverVersion = driverVersion
        self.driverName = driverName; self.driverInfo = driverInfo; self.product = product; self.discrete = discrete; self.memory = memory
        self.cpu = cpu
        self.unsupported = unsupported
        self.uuid = uuid
    }

    /// The system's Vulkan devices, or the reason there are none.
    public static func list() -> Result<[GPUDevice], GPUError> {
        var raw = [ag_device](repeating: ag_device(), count: 16)
        var err = [CChar](repeating: 0, count: 256)
        let n = ag_devices(&raw, 16, &err, 256)
        guard n >= 0 else { return .failure(GPUError(code: n, detail: String(cString: err))) }
        return .success((0..<min(Int(n), 16)).map { i in
            var d = raw[i]
            func s<T>(_ t: inout T) -> String { withUnsafeBytes(of: &t) { String(cString: $0.bindMemory(to: CChar.self).baseAddress!) } }
            let why = s(&d.unsupported)
            return GPUDevice(index: i, name: s(&d.name), vendor: d.vendor, device: d.device, driverVersion: d.driver_version,
                             driverName: s(&d.driver_name), driverInfo: s(&d.driver_info),
                             product: d.coop_m > 0 ? "\(d.coop_m)x\(d.coop_n)x\(d.coop_k)/\(d.coop_subgroup)" : d.dot4 != 0 ? "dot4" : "int32",
                             discrete: d.discrete != 0, memory: d.device_memory, cpu: d.cpu != 0, unsupported: why.isEmpty ? nil : why,
                             uuid: withUnsafeBytes(of: &d.uuid) { Array($0) })
        })
    }
}

/// The GPU's family for this CPU: the arithmetic the CPU kernels run here, or nil when the GPU has no exact match for it
/// (x86 without VNNI runs float attention).
func gpuFamily(_ p: CPUProfile) -> Int32? {
    #if arch(arm64)
    return Int32(AG_FAM_ARM)
    #elseif arch(x86_64)
    guard p.vnni else { return nil }
    return x86GPUFamily(productGroup: p.productGroup, attentionGroup: p.attentionGroup)
    #else
    return nil
    #endif
}

/// The x86 family whose activation scales are the CPU kernels' own (CPUProfile.activationGroups): X512 for 1024 inputs a
/// product scale and 32 a query scale, X256 for one scale a row. The two families differ only there, so an AVX-VNNI CPU
/// that scales like AVX-512 takes X512 too. Nil for any other grouping, which no GPU family matches.
func x86GPUFamily(productGroup: Int, attentionGroup: Int) -> Int32? {
    switch (productGroup, attentionGroup) {
    case (1024, 32): return Int32(AG_FAM_X512)
    case (0, 0): return Int32(AG_FAM_X256)
    default: return nil
    }
}

final class VulkanBackend: AntBackend {
    final class Buffer {
        /// nil when its allocation failed (the batch then fails at run) or, for a host buffer, before its first product.
        var b: OpaquePointer?
        /// The caller's memory for this batch, for host buffers: filled from the device when the batch has run, `width`
        /// floats a row. The device buffer stays, retargeted each batch.
        var host: UnsafeMutablePointer<Float>?
        var width = 0
        init(_ b: OpaquePointer?, host: UnsafeMutablePointer<Float>? = nil) { self.b = b; self.host = host }
    }

    let ctx: OpaquePointer
    let device: GPUDevice
    let maxWindows: Int
    /// A stream's parent, which owns the weights every stream reads.
    private let parent: VulkanBackend?
    /// Weights and floats uploaded by any stream go to the parent's tables, under this lock.
    private let tables = Mutex(())
    private var mats: [UnsafeRawPointer: OpaquePointer] = [:]
    private var floats: [UnsafeRawPointer: Buffer] = [:]
    private var hostBuffers: [Buffer] = []
    /// The first failure since begin, reported by run.
    private(set) var failure: GPUError?
    private var windows = 0, frames = 0
    private var mel: Buffer?
    /// A product waiting for the next op: when that is the SiLU product over its output, the two fuse.
    private var pending: (m: OpaquePointer, y: Buffer, ldy: Int)?
    /// Whether the SiLU and its row maxima run in the product's epilogue (AG_FUSE=0: in the next quantize).
    var fuseSilu = ag_env_int("AG_FUSE", 1) != 0

    /// Device `index`, for the CPU's family, with the named product variant (nil: the device's default). Batches of
    /// up to `maxWindows` windows.
    init(device: GPUDevice, family: Int32, maxWindows: Int, product: String? = nil) throws {
        var code: Int32 = 0
        var err = [CChar](repeating: 0, count: 256)
        guard let c = ag_open(Int32(device.index), family, product, &code, &err, 256) else { throw GPUError(code: code, detail: String(cString: err)) }
        ctx = c
        self.device = device
        self.maxWindows = maxWindows
        parent = nil
    }

    /// A second stream on `parent`'s device, sharing its weights; batches on the two may run at the same time.
    init(streamOf parent: VulkanBackend) throws {
        var code: Int32 = 0
        guard let c = ag_open_stream(parent.ctx, &code) else { throw GPUError(code: code, detail: "opening a second stream") }
        ctx = c
        device = parent.device
        maxWindows = parent.maxWindows
        self.parent = parent
    }

    deinit {
        for (_, m) in mats { ag_matrix_free(ctx, m) }
        for (_, b) in floats { ag_free(ctx, b.b) }
        for b in hostBuffers { ag_free(ctx, b.b) }
        if let m = mel { ag_free(ctx, m.b) }
        ag_close(ctx)
    }

    var lost: Bool { ag_lost(ctx) != 0 }
    var abandoned: Bool { ag_abandoned(ctx) != 0 }
    var allocated: UInt64 { ag_allocated(ctx) }
    /// A count that moves on with every dispatch recorded and every submission waited on: still while the device hangs.
    var progress: UInt64 { ag_progress(ctx) }
    /// What the stream is doing, for a stall's log line.
    var stage: String { String(cString: ag_stage(ctx)) }

    private func note(_ code: Int, _ what: String) { if failure == nil { failure = GPUError(code: code, detail: what) } }
    private func note(_ code: Int32, _ what: String) { note(Int(code), what) }

    private func alloc(_ bytes: Int) -> OpaquePointer? {
        guard let b = ag_alloc(ctx, bytes) else { note(lost ? AG_DEVICE_LOST : AG_OUT_OF_MEMORY, "allocating \(bytes) bytes"); return nil }
        return b
    }

    /// A buffer for weights, kept as long as the backend: part of a shared chunk by default (ag_alloc_weights).
    private func allocWeights(_ bytes: Int) -> OpaquePointer? {
        guard let b = ag_alloc_weights(ctx, bytes) else { note(lost ? AG_DEVICE_LOST : AG_OUT_OF_MEMORY, "allocating \(bytes) bytes of weights"); return nil }
        return b
    }

    /// Buffers hold `floats` for each of the batch's windows, plus room for products' padded rows.
    func buffer(floats n: Int) -> Buffer { Buffer(alloc((n * maxWindows + 128 * 4096) * 4)) }

    func release(_ b: Buffer) {
        if b.host != nil { hostBuffers.removeAll { $0 === b } }
        ag_free(ctx, b.b)
    }

    /// The output projection's destination: a device buffer, sized at its product, copied to p when the batch has run.
    func host(_ p: UnsafeMutablePointer<Float>) -> Buffer {
        if let b = hostBuffers.first { b.host = p; return b }
        let b = Buffer(nil, host: p)
        hostBuffers.append(b)
        return b
    }

    /// Host floats on the device, once per address.
    private func upload(_ p: UnsafePointer<Float>, _ count: Int) -> Buffer {
        if let parent { return parent.upload(p, count) }
        var b: Buffer?
        tables.withLock { _ in b = uploadLocked(p, count) }
        return b!
    }

    private func uploadLocked(_ p: UnsafePointer<Float>, _ count: Int) -> Buffer {
        if let b = floats[UnsafeRawPointer(p)] { return b }
        guard let raw = allocWeights(count * 4) else { return Buffer(nil) }
        ag_map(raw).copyMemory(from: p, byteCount: count * 4)
        let b = Buffer(raw)
        floats[UnsafeRawPointer(p)] = b
        return b
    }

    /// A norm's weights and bias as one buffer: w at 0, b at width.
    private func norm(_ n: Norm, _ width: Int) -> Buffer {
        if let parent { return parent.norm(n, width) }
        var b: Buffer?
        tables.withLock { _ in b = normLocked(n, width) }
        return b!
    }

    private func normLocked(_ n: Norm, _ width: Int) -> Buffer {
        if let b = floats[UnsafeRawPointer(n.w)] { return b }
        guard let raw = allocWeights(2 * width * 4) else { return Buffer(nil) }
        let d = ag_map(raw)!.assumingMemoryBound(to: Float.self)
        d.update(from: n.w, count: width)
        (d + width).update(from: n.b, count: width)
        let b = Buffer(raw)
        floats[UnsafeRawPointer(n.w)] = b
        return b
    }

    /// Threads for the weights' int8 conversion, made on the first upload. Half the CPUs, so a GPU opening while the CPU
    /// kernels transcribe leaves them room.
    private lazy var converter = Pool(threads: max(1, min(8, CPUProfile.current.cpus / 2)))

    func prepare(_ matrices: [Q4Matrix]) {
        if let parent { parent.prepare(matrices); return }
        tables.withLock { _ in prepareLocked(matrices) }
    }

    private func prepareLocked(_ matrices: [Q4Matrix]) {
        for m in matrices where mats[UnsafeRawPointer(m.codes)] == nil {
            guard ant_x86_i8_uniform(m.scales, Int32(m.rows), Int32(m.blocks)) != 0 else {
                note(AG_UNSUPPORTED, "a matrix's block scales differ within a row"); continue
            }
            let w = UnsafeMutablePointer<Int8>.allocate(capacity: m.rows * m.cols), s = UnsafeMutablePointer<Float>.allocate(capacity: m.rows)
            defer { w.deallocate(); s.deallocate() }
            m.int8Rows(into: w, scales: s, pool: converter)
            var code: Int32 = 0
            guard let g = ag_matrix(ctx, w, s, Int32(m.rows), Int32(m.cols), &code) else { note(code, "uploading a \(m.rows)x\(m.cols) matrix"); continue }
            mats[UnsafeRawPointer(m.codes)] = g
        }
    }

    private func mat(_ m: Q4Matrix) -> OpaquePointer? {
        if let parent { return parent.mat(m) }
        var g: OpaquePointer?
        tables.withLock { _ in
            if mats[UnsafeRawPointer(m.codes)] == nil { prepareLocked([m]) }
            g = mats[UnsafeRawPointer(m.codes)]
        }
        return g
    }

    /// Start a batch: features [w][melFrames][mels] for each window (melFrames the stride, each window's own `n` and
    /// `keys`). The runner then runs with n = melFrames.
    func begin(features: UnsafePointer<Float>, melFrames: Int, mels: Int, n: [Int], keys: [Int]) -> Bool {
        failure = nil
        pending = nil
        windows = n.count
        precondition(windows > 0 && windows <= maxWindows)
        let n1s = (melFrames - 1) / 2 + 1, n2s = (n1s - 1) / 2 + 1
        frames = (n2s - 1) / 2 + 1
        var win = [Int32]()
        for (w, nw) in n.enumerated() {
            let a = (nw - 1) / 2 + 1, b = (a - 1) / 2 + 1, c = (b - 1) / 2 + 1
            win += [Int32(nw), Int32(a), Int32(b), Int32(c), Int32(min(max(keys[w], 1), c))]
        }
        let bytes = windows * melFrames * mels * 4
        if mel == nil || ag_size(mel!.b) < bytes {
            if let m = mel { ag_free(ctx, m.b) }
            mel = Buffer(alloc(maxWindows * melFrames * mels * 4))
        }
        guard let m = mel, m.b != nil else { return false }
        ag_map(m.b).copyMemory(from: features, byteCount: bytes)
        let rc = ag_begin(ctx, Int32(windows), Int32(frames), Int32(melFrames), Int32(mels), win)
        if rc != Int32(AG_OK) { note(rc, "starting a batch of \(windows)"); return false }
        return true
    }

    /// Submit the batch and wait; host buffers get their rows (windows x frames each). The first failure, if any.
    func run() -> GPUError? {
        flushPending()
        let rc = ag_run(ctx)
        if failure == nil && rc != Int32(AG_OK) { note(rc, "running a batch of \(windows)") }
        if let f = failure { return f }
        for b in hostBuffers {
            guard let dst = b.host else { continue }
            // The caller's memory would keep whatever it held: a failure, never a result.
            guard let raw = b.b, b.width > 0 else { return GPUError(code: AG_FAILED, detail: "a batch of \(windows) left its output unwritten") }
            dst.update(from: ag_map(raw)!.assumingMemoryBound(to: Float.self), count: windows * frames * b.width)
            b.host = nil
        }
        return nil
    }



    private var rowsFrames: Int32 { Int32(windows * frames) }
    private var rowsPadded: Int32 { Int32((windows * frames + 127) / 128 * 128) }

    private func flushPending(fused: Bool = false) {
        guard let p = pending else { return }
        pending = nil
        guard ok(p.y) else { return }
        ag_linear(ctx, p.m, rowsFrames, p.y.b, Int32(p.ldy), nil, 0, 0, fused ? 1 : 0)
    }

    /// Every buffer an op uses, or nil after a failure has been recorded (the batch fails at run).
    private func ok(_ bs: Buffer...) -> Bool {
        if failure != nil { return false }
        if bs.contains(where: { $0.b == nil }) { note(AG_OUT_OF_MEMORY, "a buffer"); return false }
        return true
    }

    func linear(_ w: Q4Matrix, _ x: Buffer, rows: Int, into y: Buffer, bias: UnsafePointer<Float>?, siluInput: Bool, reluOutput: Bool) {
        if let p = y.host, y.b == nil || ag_size(y.b) < (windows * frames + 128) * w.rows * 4 {
            if let old = y.b { ag_free(ctx, old) }
            y.b = alloc((maxWindows * frames + 128) * w.rows * 4)
            _ = p
        }
        if y.host != nil { y.width = w.rows }
        guard let m = mat(w), ok(x, y) else { return }
        if siluInput {
            if fuseSilu, let p = pending, p.y === x, p.ldy == w.cols {
                flushPending(fused: true)
                ag_quantize_fused(ctx, x.b, rowsFrames, Int32(w.cols))
            } else {
                flushPending()
                ag_quantize(ctx, x.b, 0, Int32(w.cols), rowsFrames, Int32(w.cols), 1)
            }
        } else {
            flushPending()
            if !quantized(x) { ag_quantize(ctx, x.b, 0, Int32(w.cols), rowsFrames, Int32(w.cols), 0) }
        }
        let b = bias.map { upload($0, w.rows) }
        if let bb = b, !ok(bb) { return }
        // Frame-rate products with no bias whose output a SiLU product may read wait for the next op.
        if bias == nil && !reluOutput && w.rows % 1024 == 0 && w.rows > w.cols {
            pending = (m, y, w.rows)
            lastQuantized = nil
            return
        }
        let r = stageRows ?? rowsFrames
        ag_linear(ctx, m, r, y.b, Int32(w.rows), b?.b, 0, reluOutput ? 1 : 0, 0)
        stageRows = nil
        lastQuantized = nil
    }

    /// The buffer whose int8 rows the last op left for the next product, and the row count when not frame rows.
    private var lastQuantized: Buffer?
    private var stageRows: Int32?
    private func quantized(_ x: Buffer) -> Bool { lastQuantized === x }

    func layerNorm(_ x: Buffer, _ h: Buffer, residual: Float?, _ n: Norm, rows: Int, width: Int, eps: Float, feeding: Q4Matrix?) {
        flushPending()
        guard width == 1024, eps == 1e-5 else { note(AG_UNSUPPORTED, "LayerNorm width \(width)"); return }
        let nb = norm(n, width)
        guard ok(x, h, nb) else { return }
        ag_norm(ctx, x.b, h.b, rowsPadded, residual ?? 0, 0, nb.b, 0, 1024, nil, 0, 0)
        lastQuantized = h
    }

    func addLayerNorm(_ x: Buffer, _ h: Buffer, residual: Float, _ n: Norm, then next: Norm?, rows: Int, width: Int, eps: Float,
                      feeding: Q4Matrix?) {
        flushPending()
        guard width == 1024, eps == 1e-5 else { note(AG_UNSUPPORTED, "LayerNorm width \(width)"); return }
        let nb = norm(n, width)
        guard ok(x, h, nb) else { return }
        if let nx = next {
            let n2 = norm(nx, width)
            guard ok(n2) else { return }
            ag_norm(ctx, x.b, h.b, rowsPadded, residual, 1, nb.b, 0, 1024, n2.b, 0, 1024)
            lastQuantized = h
        } else {
            ag_norm(ctx, x.b, h.b, rowsPadded, residual, 2, nb.b, 0, 1024, nil, 0, 0)
            lastQuantized = x
        }
    }

    func glu(_ x: Buffer, into y: Buffer, rows: Int, width: Int) {
        flushPending()
        guard ok(x, y) else { return }
        ag_glu(ctx, x.b, y.b, rowsFrames, Int32(width))
    }

    func depthwiseConvSilu(_ x: Buffer, rows: Int, width: Int, weights: Norm, kernel: Int, into y: Buffer) {
        flushPending()
        let dw = upload(weights.w, kernel * width), db = upload(weights.b, width)
        guard ok(x, y, dw, db) else { return }
        ag_conv(ctx, x.b, dw.b, db.b, Int32(kernel))
        // The conv's output is only the next product's input: its int8 rows stand for y.
        lastQuantized = y
    }

    func relativeAttention(_ qkv: Buffer, rows: Int, keys: Int, width: Int, heads: Int, u: UnsafePointer<Float>, v: UnsafePointer<Float>,
                           rel: UnsafePointer<Float>, maxFrames: Int, positions: OpaquePointer?, into out: Buffer) {
        flushPending()
        let D = width / heads
        let ub = upload(u, width), vb = upload(v, width), rb = upload(rel, (2 * maxFrames - 1) * width)
        guard D == 128, ok(qkv, out, ub, vb, rb) else { if D != 128 { note(AG_UNSUPPORTED, "head width \(D)") }; return }
        ag_attention(ctx, qkv.b, ub.b, vb.b, rb.b, Int32(maxFrames), Int32(heads), 1 / Float(D).squareRoot(), out.b)
    }

    func subsampleConv(_ feats: UnsafePointer<Float>, frames n: Int, mels: Int, conv: Norm, depthwise: Norm, channels: Int, into y: Buffer,
                       feeding: Q4Matrix) {
        flushPending()
        guard channels == 256, let m = mel else { note(AG_UNSUPPORTED, "subsampler channels \(channels)"); return }
        let w0 = upload(conv.w, 9 * channels), b0 = upload(conv.b, channels), w1 = upload(depthwise.w, 9 * channels), b1 = upload(depthwise.b, channels)
        guard ok(m, y, w0, b0, w1, b1) else { return }
        ag_sub1(ctx, m.b, w0.b, b0.b, w1.b, b1.b)
        lastQuantized = y
        stageRows = ag_sub_rows(ctx, 1)
    }

    func subsampleDepthwise(_ x: Buffer, frames: Int, freqs: Int, depthwise: Norm, channels: Int, outFrames: Int, into y: Buffer,
                            feeding: Q4Matrix) {
        flushPending()
        let w = upload(depthwise.w, 9 * channels), b = upload(depthwise.b, channels)
        guard ok(x, y, w, b) else { return }
        ag_sub2(ctx, x.b, w.b, b.b)
        lastQuantized = y
        stageRows = ag_sub_rows(ctx, 2)
    }

    func flatten(_ x: Buffer, frames: Int, freqs: Int, channels: Int, into y: Buffer) {
        flushPending()
        guard ok(x, y) else { return }
        ag_sub3(ctx, x.b)
        lastQuantized = y
        stageRows = ag_sub_rows(ctx, 3)
    }

    func checks(_ on: Bool, verbose: Bool = false) { ag_set_check(ctx, on ? 1 : 0, verbose ? 1 : 0) }
}
#endif
