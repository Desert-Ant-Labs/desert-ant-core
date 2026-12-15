// A conformer encoder on a GPU: batches of windows through ConformerRunner on the Vulkan backend, each window's
// projections, with the exact numerics, equal to ConformerModel's to the bit. A window under minFrames encoder frames
// is refused: there the CPU kernels run their small-row products, which the GPU kernels don't implement. The decode
// step stays on the CPU.
#if canImport(CAntGPU)
import CAntGPU
import Synchronization

public final class ConformerGPU: @unchecked Sendable {
    public let encoder: ConformerEncoder
    public let device: GPUDevice
    public let maxWindows: Int
    /// The fast numerics: the X256 family's arithmetic whatever the CPU (one activation group a product, a single fp32
    /// epilogue), not bit-exact to this CPU's kernels when it is X512. The exact numerics are the default.
    public let fast: Bool
    /// The fast numerics' tolerance against the CPU kernels: the encoder output's cosine at least this, per window.
    public static let fastCosine = 0.99
    let backend: VulkanBackend
    let runner: ConformerRunner<VulkanBackend>
    /// Further streams on the same device and weights, each a batch in flight beside the first's.
    private final class Stream {
        let backend: VulkanBackend, runner: ConformerRunner<VulkanBackend>
        let busy = Atomic<Bool>(false)
        init(_ b: VulkanBackend, _ r: ConformerRunner<VulkanBackend>? = nil) { backend = b; runner = r ?? ConformerRunner(backend: b) }
    }
    private var streams: [Stream] = []
    private var all: [Stream] = []

    /// The encoder's weights on device `device` for this CPU's family, in batches of up to `maxWindows` windows, with the
    /// named product variant (nil: the device's default).
    public init(encoder: ConformerEncoder, device: GPUDevice, maxWindows: Int, product: String? = nil, streams: Int = 1,
                fuseSilu: Bool? = nil, spin: Bool? = nil, fast: Bool = false) throws {
        guard encoder.out != nil else { throw AntKernelsError.format("the encoder has no projection") }
        // The GPU's quantize holds a row of 4,096 at most: refused here, before any weight goes to the device.
        guard encoder.ff <= 4096 else { throw GPUError(code: AG_UNSUPPORTED, detail: "a feed-forward width of \(encoder.ff), over the 4,096 the GPU takes") }
        let family: Int32
        if fast { family = Int32(AG_FAM_X256) } else {
            guard let f = gpuFamily(CPUProfile.current) else { throw GPUError(code: AG_UNSUPPORTED, detail: "no exact GPU arithmetic for this CPU") }
            family = f
        }
        self.fast = fast
        self.encoder = encoder
        self.device = device
        self.maxWindows = maxWindows
        backend = try VulkanBackend(device: device, family: family, maxWindows: maxWindows, product: product)
        // The tree-sum LayerNorm only on Intel, the one vendor where it is faster.

        if fast { ag_set_fast(backend.ctx, device.vendor == 0x8086 ? 3 : 1) }
        runner = ConformerRunner(backend: backend)
        var ms = [encoder.subLinear, encoder.pw1, encoder.pw2]
        for l in encoder.L { ms += l.matrices }
        ms.append(encoder.out!)
        backend.prepare(ms)
        if let fuseSilu { backend.fuseSilu = fuseSilu }
        if let spin { ag_set_spin(backend.ctx, spin ? 1 : 0) }
        if let f = backend.failure { throw f }
        for _ in 1..<max(1, streams) {
            let b = try VulkanBackend(streamOf: backend)
            b.fuseSilu = backend.fuseSilu
            self.streams.append(Stream(b))
        }
        all = [Stream(backend, runner)] + self.streams
    }

    deinit { all.removeAll(); streams.removeAll() }

    /// Batches that can be in flight at once.
    public var streamCount: Int { 1 + streams.count }

    public var outWidth: Int { encoder.out!.rows }
    public var deviceBytes: UInt64 { backend.allocated }
    public var lost: Bool { backend.lost }
    /// Whether the device was left open after a submission that didn't finish: closing frees nothing on it.
    public var abandoned: Bool { backend.abandoned }
    /// Stream `stream`'s progress count, which stands still while its device hangs, and what it is doing.
    public func progress(stream: Int) -> (count: UInt64, stage: String) { (all[stream].backend.progress, all[stream].backend.stage) }

    /// The fewest encoder frames a window may have: the CPU kernels' products run their packed arithmetic, the one the
    /// GPU kernels implement, from this many rows. encodeBatch refuses a shorter window, which a CPU encoder takes.
    public static let minFrames = CPUProducts.packedMinRows

    /// Encoder frames a window of `melFrames` features gives: the row stride of encodeBatch's output.
    public static func frames(melFrames n: Int) -> Int { ((((n - 1) / 2 + 1) - 1) / 2 + 1 - 1) / 2 + 1 }

    /// Windows' projections: features [w][melFrames][mels], window w with n[w] frames of audio attending to keys[w]
    /// encoder frames. Writes out[w][frames(melFrames)][outWidth]; window w's own frames are its first
    /// frames(melFrames: n[w]) rows. Throws the GPU's error; the caller then has the CPU kernels. `started` gets the
    /// stream the batch runs on, for progress(stream:).
    public func encodeBatch(features: UnsafePointer<Float>, melFrames: Int, n: [Int], keys: [Int], out: UnsafeMutablePointer<Float>,
                            checks: Bool = false, started: ((Int) -> Void)? = nil) throws {
        // The first idle stream; callers keep at most streamCount batches in flight, so one frees up.
        while true {
            for (i, st) in all.enumerated() where st.busy.compareExchange(expected: false, desired: true, ordering: .acquiring).exchanged {
                defer { st.busy.store(false, ordering: .releasing) }
                started?(i)
                try encode(st.backend, st.runner, features: features, melFrames: melFrames, n: n, keys: keys, out: out, checks: checks)
                return
            }
        }
    }

    private func encode(_ backend: VulkanBackend, _ runner: ConformerRunner<VulkanBackend>, features: UnsafePointer<Float>, melFrames: Int,
                        n: [Int], keys: [Int], out: UnsafeMutablePointer<Float>, checks: Bool) throws {
        precondition(n.count == keys.count && !n.isEmpty && n.count <= maxWindows && n.allSatisfy { $0 > 0 && $0 <= melFrames })
        if let w = n.firstIndex(where: { ConformerGPU.frames(melFrames: $0) < ConformerGPU.minFrames }) {
            throw GPUError(code: AG_UNSUPPORTED, detail: "window \(w) has \(ConformerGPU.frames(melFrames: n[w])) encoder frames, under the \(ConformerGPU.minFrames) the GPU takes")
        }
        let n3 = ConformerGPU.frames(melFrames: melFrames)
        guard n3 <= encoder.maxFrames else { throw AntKernelsError.format("windows of \(melFrames) frames are longer than the file's tables") }
        backend.checks(checks)
        guard backend.begin(features: features, melFrames: melFrames, mels: encoder.mels, n: n, keys: keys) else {
            throw backend.failure ?? GPUError(code: AG_FAILED, detail: "starting a batch")
        }
        let frames = runner.encode(encoder, mels: features, n: melFrames, keys: n3)
        guard frames == n3 else { throw GPUError(code: AG_UNSUPPORTED, detail: "the runner gave \(frames) frames, the batch \(n3)") }
        backend.linear(encoder.out!, runner.x, rows: n3, into: backend.host(out), bias: encoder.outB, siluInput: false, reluOutput: false)
        if let e = backend.run() { throw e }
        let w = outWidth
        for i in 0..<(n.count * n3 * w) where !out[i].isFinite {
            throw GPUError(code: AG_NONFINITE, detail: "window \(i / (n3 * w)) row \(i / w % n3)")
        }
    }
}

#endif
