#if canImport(CAntGPU)
import AntKernels
import CAntGPU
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

private final class HybridVulkanCPUHelper: @unchecked Sendable {
    let weights: HybridWeights
    let full: HybridWeights.Full
    let pool: Pool
    var eupBuf: [Float] = []
    var eactBuf: [Float] = []
    var edownBuf: [Float] = []
    var hiddenBuf: [Float]
    var logitsBuf: [Float] = []

    init(weights: HybridWeights, full: HybridWeights.Full, threads: Int = 0) {
        self.weights = weights
        self.full = full
        let n = threads > 0 ? threads : max(1, Int(ant_cpu_big_cores()))
        self.pool = Pool(threads: n)
        self.hiddenBuf = [Float](repeating: 0, count: weights.shape.width)
    }

    func runMoE(layer i: Int, tokens B: Int,
                mixIn: UnsafePointer<Float>, eids: UnsafePointer<Int32>, ewts: UnsafePointer<Float>,
                yIO: UnsafeMutablePointer<Float>) {
        let s = weights.shape
        // Index `layers` is the draft head's layer.
        let ly = i < full.layers.count ? full.layers[i] : weights.mtp!.layer
        let W = s.width
        let eff = s.expertFF
        let eff2 = 2 * eff
        let topK = s.topK
        let jobs = B * topK
        if eupBuf.count < jobs * eff2 { eupBuf = [Float](repeating: 0, count: jobs * eff2) }
        if eactBuf.count < jobs * eff { eactBuf = [Float](repeating: 0, count: jobs * eff) }
        if edownBuf.count < jobs * W { edownBuf = [Float](repeating: 0, count: jobs * W) }

        eupBuf.withUnsafeMutableBufferPointer { eupP in
            eactBuf.withUnsafeMutableBufferPointer { actP in
                edownBuf.withUnsafeMutableBufferPointer { dnP in
                    let eupBase = eupP.baseAddress!
                    let actBase = actP.baseAddress!
                    let dnBase = dnP.baseAddress!
                    pool.parallelFor(jobs) { a, b in
                        for job in a..<b {
                            let tok = job / topK
                            let eid = Int(eids[job])
                            let xPtr = mixIn + tok * W
                            var eupSlice = ly.expertsUp.slice(rowStart: eid * eff2, rows: eff2, expertIndex: eid)
                            let myEup = eupBase + job * eff2
                            let myAct = actBase + job * eff
                            let myDn = dnBase + job * W
                            ant_llm_matmul_rows(&eupSlice, xPtr, 1, myEup, Int32(eff2), 0, Int32(eff2), 0)
                            ant_llm_swiglu(myEup, myAct, 1, Int32(eff))
                            var edownSlice = ly.expertsDown.slice(rowStart: eid * W, rows: W, expertIndex: eid)
                            ant_llm_matmul_rows(&edownSlice, myAct, 1, myDn, Int32(W), 0, Int32(W), 0)
                        }
                    }
                    for tok in 0..<B {
                        let yPtr = yIO + tok * W
                        for slot in 0..<topK {
                            let job = tok * topK + slot
                            let wt = ewts[job]
                            let src = dnBase + job * W
                            for d in 0..<W { yPtr[d] = fmaf(wt, src[d], yPtr[d]) }
                        }
                    }
                }
            }
        }
    }

    func computeHead(hidden: [Float]) -> [Float] {
        let rows = weights.shape.vocab
        if logitsBuf.count != rows { logitsBuf = [Float](repeating: 0, count: rows) }
        let baseMat = weights.head.cMat()
        hidden.withUnsafeBufferPointer { xp in
            logitsBuf.withUnsafeMutableBufferPointer { yp in
                let xBase = xp.baseAddress!
                let yBase = yp.baseAddress!
                let slices = (rows + 15) / 16
                pool.parallelFor(slices) { a, b in
                    let r0 = a * 16, r1 = min(rows, b * 16)
                    if r0 < r1 {
                        var local = baseMat
                        ant_llm_matmul_rows(&local, xBase, 1, yBase, Int32(rows), Int32(r0), Int32(r1), 0)
                    }
                }
            }
        }
        return logitsBuf
    }

    /// The head's logits for `count` rows of hidden states into `out` (`count` rows of vocab floats). Each row is the
    /// same one-row product `computeHead` makes, slice by slice, so verified rows match plain decoding exactly.
    func computeHeadRows(hidden: UnsafePointer<Float>, count: Int, out: UnsafeMutablePointer<Float>) {
        let rows = weights.shape.vocab
        let W = weights.shape.width
        let baseMat = weights.head.cMat()
        let slices = (rows + 15) / 16
        pool.parallelFor(slices) { a, b in
            let r0 = a * 16, r1 = min(rows, b * 16)
            guard r0 < r1 else { return }
            var local = baseMat
            for t in 0..<count {
                ant_llm_matmul_rows(&local, hidden + t * W, 1, out + t * rows, Int32(rows), Int32(r0), Int32(r1), 0)
            }
        }
    }

    /// `computeHeadGreedy` on one row of hidden state.
    func headArgmax(hidden: UnsafePointer<Float>) -> Int {
        let rows = weights.shape.vocab
        if logitsBuf.count != rows { logitsBuf = [Float](repeating: 0, count: rows) }
        let baseMat = weights.head.cMat()
        logitsBuf.withUnsafeMutableBufferPointer { yp in
            let yBase = yp.baseAddress!
            pool.parallelFor((rows + 15) / 16) { a, b in
                let r0 = a * 16, r1 = min(rows, b * 16)
                if r0 < r1 {
                    var local = baseMat
                    ant_llm_matmul_rows(&local, hidden, 1, yBase, Int32(rows), Int32(r0), Int32(r1), 0)
                }
            }
        }
        var bestIdx = 0
        var bestVal = -Float.infinity
        logitsBuf.withUnsafeBufferPointer { yp in
            for i in 0..<rows where yp[i] > bestVal {
                bestVal = yp[i]
                bestIdx = i
            }
        }
        return bestIdx
    }

    func computeHeadGreedy(hidden: [Float]) -> Int {
        let rows = weights.shape.vocab
        if logitsBuf.count != rows { logitsBuf = [Float](repeating: 0, count: rows) }
        let baseMat = weights.head.cMat()
        hidden.withUnsafeBufferPointer { xp in
            logitsBuf.withUnsafeMutableBufferPointer { yp in
                let xBase = xp.baseAddress!
                let yBase = yp.baseAddress!
                let slices = (rows + 15) / 16
                pool.parallelFor(slices) { a, b in
                    let r0 = a * 16, r1 = min(rows, b * 16)
                    if r0 < r1 {
                        var local = baseMat
                        ant_llm_matmul_rows(&local, xBase, 1, yBase, Int32(rows), Int32(r0), Int32(r1), 0)
                    }
                }
            }
        }
        var bestIdx = 0
        var bestVal = -Float.infinity
        logitsBuf.withUnsafeBufferPointer { yp in
            for i in 0..<rows {
                let v = yp[i]
                if v > bestVal { bestVal = v; bestIdx = i }
            }
        }
        return bestIdx
    }
}

private func hybCPUMoECallback(_ ctx: UnsafeMutableRawPointer?, _ layer: Int32, _ tokens: Int32,
                               _ mixIn: UnsafePointer<Float>?, _ eids: UnsafePointer<Int32>?,
                               _ ewts: UnsafePointer<Float>?, _ yIO: UnsafeMutablePointer<Float>?) {
    guard let ctx, let mixIn, let eids, let ewts, let yIO else { return }
    let helper = Unmanaged<HybridVulkanCPUHelper>.fromOpaque(ctx).takeUnretainedValue()
    helper.runMoE(layer: Int(layer), tokens: Int(tokens), mixIn: mixIn, eids: eids, ewts: ewts, yIO: yIO)
}

public final class HybridVulkanModel: @unchecked Sendable {
    public let weights: HybridWeights
    public let deviceName: String
    private let full: HybridWeights.Full
    private let handle: OpaquePointer
    private let cpuHelper: HybridVulkanCPUHelper
    private let hostHead: Bool
    private let hasCPUMoE: Bool
    private let maxContext: Int
    private var mctx0: Int
    private var mctx1: Int
    private var hBuf: [Float]
    private var ngBuf: [Float]
    private let hasMTPHead: Bool
    /// The sampled step whose logits the tests treat as non-finite.
    package var nonFiniteStepForTesting: Int?

    /// Whether `generate` speculates with the model's MTP head, when the file has one and `speculatesOnDevice` (greedy
    /// calls) or `speculatesSampledOnDevice` (sampled ones) holds. Takes effect on the next call.
    public var speculative: Bool = true
    private var mtpMultimodalStale = false
    private var mropeDelta: Int = 0
    /// Whether greedy calls draft on this device: where Qwen4 35B-A3B Silver drafted faster than plain decoding on
    /// every prompt measured, 256 greedy tokens a turn: 4 prompts on the 780M, 20 turns on the 5090.
    ///
    /// | GPU         | Plain      | Speculating | Slowest prompt | Default |
    /// |-------------|------------|-------------|----------------|---------|
    /// | Radeon 780M | 29.9 tok/s | 42.2 tok/s  | 1.26x          | on      |
    /// | RTX 5090    | 93.4 tok/s | 130.3 tok/s | 1.14x          | on      |
    ///
    /// The drivers name them "AMD Radeon 780M Graphics (RADV PHOENIX)" (Mesa 26.0.8) and "NVIDIA GeForce RTX 5090"
    /// (595.112.13), both with coopmat at its default, on.
    ///
    /// Both ran with the head and all 40 layers' experts on the GPU. Every other device, and a model that leaves the head
    /// or any experts on the CPU, decodes plainly until someone measures it: on a 14GB 780M host that keeps most experts
    /// on the CPU, a first drafting call ran 2.6 tok/s against 7.6 plain. Settable, so a test or a bench can speculate
    /// anywhere.
    public var speculatesOnDevice: Bool
    /// Whether sampled calls draft on this device: on the RTX 5090 only, where Qwen4 35B-A3B Silver sampling at 0.6 / 40 /
    /// 0.95 drafted faster than plain decoding on every prompt, 256 tokens a prompt, the median of 3 runs taking turns:
    ///
    /// | Prompt | Plain      | Speculating | Ratio |
    /// |--------|------------|-------------|-------|
    /// | code   | 71.9 tok/s | 81.0 tok/s  | 1.13x |
    /// | math   | 64.1 tok/s | 92.4 tok/s  | 1.44x |
    /// | json   | 67.2 tok/s | 92.2 tok/s  | 1.37x |
    /// | prose  | 66.5 tok/s | 67.9 tok/s  | 1.02x |
    ///
    /// The RTX 5090 ran driver 595.112.07 with coopmat at its default, on.
    ///
    /// The 780M wasn't measured sampling. As with greedy calls, a model that leaves the head or any experts on the CPU
    /// decodes plainly. Settable, like `speculatesOnDevice`.
    public var speculatesSampledOnDevice: Bool
    /// What speculative decoding did in the last `generate`: nil when it ran no verify round.
    public private(set) var lastSpeculationStats: SpeculationStats?
    /// Drafts per round, 1 to 4.
    public var speculativeDraftCount: Int = {
        if let v = getenv("ANT_LLM_HYB_DRAFT_K"), let k = Int(String(cString: v)) { return max(1, min(k, 4)) }
        return 3
    }()

    public var position: Int { Int(al_hyb_position(handle)) }
    public var kvCapacity: Int { Int(al_hyb_kv_capacity(handle)) }
    package func resetKVCapacityForTesting(_ cap: Int) throws {
        let st = al_hyb_set_kv_capacity_for_testing(handle, Int32(cap))
        guard st == AG_OK else {
            throw AntKernelsError.format("Hybrid Vulkan KV capacity resize failed (\(st)): \(String(cString: al_hyb_last_error(handle)))")
        }
    }

    /// Whether greedy drafting was measured faster than plain decoding on `device` (`speculatesOnDevice`). Matches the
    /// whole device name the driver reports, so a sibling chip (the 760M and 740M are Phoenix too), a laptop part or a
    /// renamed device stays plain until it is measured.
    static func speculatesByDefault(on device: String) -> Bool {
        device == "NVIDIA GeForce RTX 5090" || device == "AMD Radeon 780M Graphics (RADV PHOENIX)"
    }

    /// Whether sampled drafting was measured faster than plain decoding on `device` (`speculatesSampledOnDevice`).
    static func speculatesSampledByDefault(on device: String) -> Bool {
        device == "NVIDIA GeForce RTX 5090"
    }

    /// Whether the file has an MTP head the device runs, so `generate` can speculate.
    public var hasSpeculation: Bool { hasMTPHead }

    private static func makeMatDesc(_ m: AntLLMMatrix) -> al_hyb_mat_desc {
        let codesBytes: Int
        switch m.kind {
        case .nl4, .q4, .q5, .nv4: codesBytes = m.rows * m.cols / 2
        case .nl3, .nl2: codesBytes = m.rows * m.cols / 4
        case .q8, .mx8: codesBytes = m.rows * m.cols
        case .f16: codesBytes = m.rows * m.cols * 2
        case .f32: codesBytes = m.rows * m.cols * 4
        }
        let scalesBytes: Int
        switch m.kind {
        case .f16, .f32: scalesBytes = 0
        case .nv4: scalesBytes = m.rows * (m.cols / 16)
        case .mx8: scalesBytes = m.rows * (m.cols / 32)
        default: scalesBytes = m.rows * (m.cols / 32) * 2
        }
        let highBytes: Int
        switch m.kind {
        case .q5, .nl3: highBytes = m.rows * m.cols / 8
        default: highBytes = 0
        }
        return al_hyb_mat_desc(
            kind: m.kind.rawValue,
            rows: Int32(m.rows),
            cols: Int32(m.cols),
            codes: m.codes,
            codes_bytes: codesBytes,
            scales: m.scales,
            scales_bytes: scalesBytes,
            high: m.high.map { UnsafeRawPointer($0) },
            high_bytes: highBytes
        )
    }

    /// Refuses a matrix al_hyb_open takes on the GPU that the Hybrid shaders can't read. The MTP head's matrices, the
    /// embedding table among them, are left to al_hyb_open, which turns off a head it can't run.
    private static func requireVulkanReadable(_ w: HybridWeights, _ full: HybridWeights.Full) throws {
        var mats = [w.head, full.mixDown, full.mixUp, full.pleKey, full.pleValue]
        for ly in full.layers {
            mats += [ly.hcaDown, ly.hcaUp, ly.hcaInject, ly.hcmDown, ly.hcmUp, ly.hcmInject,
                     ly.router, ly.expertsUp, ly.expertsDown, ly.sharedUp, ly.sharedDown]
            mats += [ly.qkv, ly.z, ly.ba, ly.out, ly.q, ly.kv, ly.o, ly.idxQK].compactMap { $0 }
        }
        for m in mats { try m.requireVulkanReadable(by: "Hybrid") }
    }

    private static var emptyMatDesc: al_hyb_mat_desc {
        al_hyb_mat_desc(kind: 0, rows: 0, cols: 0, codes: nil, codes_bytes: 0,
                        scales: nil, scales_bytes: 0, high: nil, high_bytes: 0)
    }

    public init(path: String, context: Int = 2048, deviceIndex: Int = -1) throws {
        let w = try HybridWeights(path: path)
        guard let full = w.full else {
            throw AntKernelsError.format("\(path) is missing Hybrid layer weights")
        }
        try Self.requireVulkanReadable(w, full)
        self.weights = w
        self.full = full
        let s = w.shape
        let ctx = min(max(1, context), s.maxPositions)
        self.maxContext = ctx
        self.mctx0 = s.eos
        self.mctx1 = s.eos

        let layerDescs: [al_hyb_layer_desc] = full.layers.map(Self.makeLayerDesc)
        var mtpDesc: al_hyb_mtp_desc? = nil
        if let mtp = w.mtp, getenv("ANT_LLM_NO_MTP") == nil {
            // The drafts pick from the head's first rows and the tokens the context holds (the shortlist), as the full
            // head would almost always; verify reads the whole head either way.
            var dv = 16384, extra = 4096
            if let v = getenv("ANT_LLM_HYB_DRAFT_VOCAB"), let n = Int(String(cString: v)) { dv = n }
            if let v = getenv("ANT_LLM_HYB_DRAFT_EXTRA"), let n = Int(String(cString: v)) { extra = n }
            dv = min(s.vocab, max(16, dv)) & ~15
            extra = dv + extra < s.vocab ? max(0, extra) & ~15 : 0
            mtpDesc = al_hyb_mtp_desc(
                enorm: mtp.enorm, hnorm: mtp.hnorm,
                fc_emb: Self.makeMatDesc(mtp.fcEmb), fc_hid: Self.makeMatDesc(mtp.fcHid),
                mix_norm: mtp.mixNorm, mix_down: Self.makeMatDesc(mtp.mixDown), mix_up: Self.makeMatDesc(mtp.mixUp),
                layer: Self.makeLayerDesc(mtp.layer),
                embed: Self.makeMatDesc(full.embed),
                draft_vocab: Int32(dv), draft_extra: Int32(extra))
        }

        let helper = HybridVulkanCPUHelper(weights: w, full: full)
        var code: Int32 = 0
        var err = [CChar](repeating: 0, count: 256)
        let h: OpaquePointer? = layerDescs.withUnsafeBufferPointer { lbp in
            Self.withOptionalPointer(mtpDesc) { mp in
                var desc = Self.makeDesc(w: w, full: full, ctx: ctx, layers: lbp.baseAddress, helper: helper, mtp: mp)
                return al_hyb_open(Int32(deviceIndex), &desc, &code, &err, Int32(err.count))
            }
        }
        guard let handle = h else {
            let msg = err.withUnsafeBufferPointer { buf -> String in
                let len = buf.firstIndex(of: 0) ?? buf.count
                return String(decoding: buf.prefix(len).map { UInt8(bitPattern: $0) }, as: UTF8.self)
            }
            throw AntKernelsError.format("Hybrid Vulkan init failed (\(code)): \(msg)")
        }
        self.handle = handle
        self.cpuHelper = helper
        self.hostHead = al_hyb_host_head(handle) != 0
        self.hasCPUMoE = al_hyb_cpu_moe_layers(handle) > 0
        self.hasMTPHead = al_hyb_has_mtp(handle) != 0
        let device = String(cString: al_hyb_device_name(handle))
        self.deviceName = device
        // Measured with the head and every expert on the GPU: a model that spills either to the CPU decodes plainly.
        self.speculatesOnDevice = Self.speculatesByDefault(on: device) && !hostHead && !hasCPUMoE
        self.speculatesSampledOnDevice = Self.speculatesSampledByDefault(on: device) && !hostHead && !hasCPUMoE
        self.hBuf = [Float](repeating: 0, count: s.width)
        self.ngBuf = [Float](repeating: 0, count: max(1, s.ngramHeads * s.ngramDim))
    }

    private static func withOptionalPointer<T, R>(_ v: T?, _ body: (UnsafePointer<T>?) -> R) -> R {
        guard var v else { return body(nil) }
        return withUnsafePointer(to: &v) { body($0) }
    }

    private static func makeLayerDesc(_ ly: HybridWeights.Layer) -> al_hyb_layer_desc {
        al_hyb_layer_desc(
            is_full_attention: ly.isFullAttention ? 1 : 0,
            hca_norm: ly.hcaNorm,
            hcm_norm: ly.hcmNorm,
            hca_down: Self.makeMatDesc(ly.hcaDown),
            hca_up: Self.makeMatDesc(ly.hcaUp),
            hca_inject: Self.makeMatDesc(ly.hcaInject),
            hcm_down: Self.makeMatDesc(ly.hcmDown),
            hcm_up: Self.makeMatDesc(ly.hcmUp),
            hcm_inject: Self.makeMatDesc(ly.hcmInject),
            qkv: ly.qkv.map(Self.makeMatDesc) ?? Self.emptyMatDesc,
            z: ly.z.map(Self.makeMatDesc) ?? Self.emptyMatDesc,
            ba: ly.ba.map(Self.makeMatDesc) ?? Self.emptyMatDesc,
            out: ly.out.map(Self.makeMatDesc) ?? Self.emptyMatDesc,
            conv: ly.conv,
            decay: ly.decay,
            dt_bias: ly.dtBias,
            gnorm: ly.gnorm,
            q: ly.q.map(Self.makeMatDesc) ?? Self.emptyMatDesc,
            kv: ly.kv.map(Self.makeMatDesc) ?? Self.emptyMatDesc,
            o: ly.o.map(Self.makeMatDesc) ?? Self.emptyMatDesc,
            q_norm: ly.qNorm,
            k_norm: ly.kNorm,
            has_indexer: ly.idxQK != nil ? 1 : 0,
            idx_qk: ly.idxQK.map(Self.makeMatDesc) ?? Self.emptyMatDesc,
            idx_q_norm: ly.idxQNorm,
            idx_k_norm: ly.idxKNorm,
            router: Self.makeMatDesc(ly.router),
            experts_up: Self.makeMatDesc(ly.expertsUp),
            experts_down: Self.makeMatDesc(ly.expertsDown),
            shared_up: Self.makeMatDesc(ly.sharedUp),
            shared_down: Self.makeMatDesc(ly.sharedDown),
            shared_gate: ly.sharedGate
        )
    }

    private static func makeDesc(w: HybridWeights, full: HybridWeights.Full, ctx: Int,
                                 layers: UnsafePointer<al_hyb_layer_desc>?, helper: HybridVulkanCPUHelper,
                                 mtp: UnsafePointer<al_hyb_mtp_desc>?) -> al_hyb_desc {
        let s = w.shape
        return al_hyb_desc(
            layers: Int32(s.layers),
            width: Int32(s.width),
            vocab: Int32(s.vocab),
            max_ctx: Int32(ctx),
            hc: Int32(s.hc),
            hc_rank: Int32(s.hcRank),
            heads: Int32(s.heads),
            kv_heads: Int32(s.kvHeads),
            head_dim: Int32(s.headDim),
            rope_dims: Int32(s.ropeDims),
            lin_k_heads: Int32(s.linKHeads),
            lin_v_heads: Int32(s.linVHeads),
            lin_k_dim: Int32(s.linKDim),
            lin_v_dim: Int32(s.linVDim),
            conv_kernel: Int32(s.convKernel),
            experts: Int32(s.experts),
            top_k: Int32(s.topK),
            expert_ff: Int32(s.expertFF),
            shared_ff: Int32(s.sharedFF),
            idx_heads: Int32(s.idxHeads),
            idx_dim: Int32(s.idxDim),
            idx_budget: Int32(s.idxBudget),
            idx_group: Int32(s.idxGroup),
            ple_layer: Int32(s.pleLayer),
            ngram: Int32(s.ngram),
            ngram_heads: Int32(s.ngramHeads),
            ngram_dim: Int32(s.ngramDim),
            ple_conv: Int32(s.pleConv),
            eps: full.eps,
            inv_freq: full.invFreq,
            mix_norm: full.mixNorm,
            ple_norm_key: full.pleNormKey,
            ple_norm_query: full.pleNormQuery,
            ple_norm_conv: full.pleNormConv,
            ple_conv_w: full.pleConv,
            mix_down: Self.makeMatDesc(full.mixDown),
            mix_up: Self.makeMatDesc(full.mixUp),
            ple_key: Self.makeMatDesc(full.pleKey),
            ple_value: Self.makeMatDesc(full.pleValue),
            head: Self.makeMatDesc(w.head),
            layer_descs: layers,
            cpu_moe_cb: hybCPUMoECallback,
            cpu_moe_ctx: Unmanaged.passUnretained(helper).toOpaque(),
            mtp: mtp,
            gpu_budget_mb: Int32(Self.gpuBudgetMBForTesting ?? 0),
            host_head: Self.headOnHostForTesting ? 1 : 0
        )
    }

    /// For the tests: the GPU memory a model opened in this task plans for, in MB, as ANT_VK_GPU_BUDGET_MB would set for
    /// the whole process.
    @TaskLocal package static var gpuBudgetMBForTesting: Int?
    /// For the tests: whether a model opened in this task runs the head's logits on the host, wherever it would fit.
    @TaskLocal package static var headOnHostForTesting = false
    /// Whether the head's logits run on the host, and whether any layer's experts do.
    package var headOnHost: Bool { hostHead }
    package var expertsOnCPU: Bool { hasCPUMoE }
    /// The subgroup size the DeltaNet and PLE decode and verify copies run at, 0 when the driver picks.
    package var stateSubgroupSize: Int { Int(al_hyb_state_subgroup(handle)) }
    /// Where the model runs and each fallback a failed allocation or pipeline build made in its open or first batch
    /// prefill: experts and head placement and why, coopmat, the state subgroup size, the prefill batch rows, and each
    /// kernel at the driver's subgroup size or whose build failed. Two models on one device with the same placement run
    /// the same kernels on the same rows.
    public var placement: String {
        var buf = [CChar](repeating: 0, count: 1280)
        let n = Int(al_hyb_placement(handle, &buf, Int32(buf.count)))
        if n >= buf.count {
            buf = [CChar](repeating: 0, count: n + 1)
            _ = al_hyb_placement(handle, &buf, Int32(buf.count))
        }
        let len = buf.firstIndex(of: 0) ?? buf.count
        return String(decoding: buf.prefix(len).map { UInt8(bitPattern: $0) }, as: UTF8.self)
    }

    deinit {
        al_hyb_close(handle)
    }

    public func reset() {
        mctx0 = weights.shape.eos
        mctx1 = weights.shape.eos
        mtpMultimodalStale = false
        mropeDelta = 0
        al_hyb_reset(handle)
    }

    /// The n-gram context after `tokenId`.
    private func advanceContext(_ tokenId: Int) {
        mctx0 = mctx1
        mctx1 = tokenId
    }

    private func fillTokenInputs(_ tokenId: Int, hOut: UnsafeMutablePointer<Float>, ngOut: UnsafeMutablePointer<Float>) {
        let s = weights.shape
        var embC = full.embed.cMat()
        ant_llm_dequant_row(&embC, Int32(tokenId), hOut)

        let s0 = Int64(tokenId), s1 = Int64(mctx1)
        let s2 = (s1 == Int64(s.eos)) ? Int64(s.eos) : Int64(mctx0)
        advanceContext(tokenId)

        if s.ngramHeads > 0 && s.ngramDim > 0 {
            let m2 = (UInt64(bitPattern: s0) &* UInt64(bitPattern: full.ngMult[0]))
                ^ (UInt64(bitPattern: s1) &* UInt64(bitPattern: full.ngMult[1]))
            let m3 = m2 ^ (UInt64(bitPattern: s2) &* UInt64(bitPattern: full.ngMult[2]))
            let per = s.ngramHeads / max(1, s.ngram - 1)
            var ngC = full.ngram.cMat()
            for hi in 0..<s.ngramHeads {
                let m = Int64(bitPattern: hi < per ? m2 : m3)
                let sz = full.ngSizes[hi]
                var rem = m % sz
                if rem < 0 { rem += sz }
                let row = Int(rem + full.ngOffsets[hi])
                ant_llm_dequant_row(&ngC, Int32(row), ngOut + hi * s.ngramDim)
            }
        }
    }

    public func step(tokenId: Int, computeLogits: Bool = true) throws -> [Float] {
        let s = weights.shape
        guard tokenId >= 0 && tokenId < s.vocab else {
            throw AntKernelsError.format("token \(tokenId) outside vocab 0..<\(s.vocab)")
        }
        guard position < maxContext else {
            throw AntKernelsError.format("position \(position) reached context limit \(maxContext)")
        }
        hBuf.withUnsafeMutableBufferPointer { hp in
            ngBuf.withUnsafeMutableBufferPointer { np in
                fillTokenInputs(tokenId, hOut: hp.baseAddress!, ngOut: np.baseAddress!)
            }
        }
        if computeLogits && hostHead {
            let st: Int32 = hBuf.withUnsafeBufferPointer { hp in
                ngBuf.withUnsafeBufferPointer { np in
                    cpuHelper.hiddenBuf.withUnsafeMutableBufferPointer { op in
                        al_hyb_step_hidden(handle, hp.baseAddress!, np.baseAddress!, op.baseAddress!)
                    }
                }
            }
            guard st == AG_OK else { throw AntKernelsError.format("Hybrid Vulkan step failed (\(st))") }
            return cpuHelper.computeHead(hidden: cpuHelper.hiddenBuf)
        }
        var logits = computeLogits ? [Float](repeating: 0, count: s.vocab) : []
        let st: Int32 = hBuf.withUnsafeBufferPointer { hp in
            ngBuf.withUnsafeBufferPointer { np in
                if computeLogits {
                    return logits.withUnsafeMutableBufferPointer { lp in
                        al_hyb_step(handle, hp.baseAddress!, np.baseAddress!, 1, lp.baseAddress!, nil)
                    }
                } else {
                    return al_hyb_step(handle, hp.baseAddress!, np.baseAddress!, 0, nil, nil)
                }
            }
        }
        guard st == AG_OK else { throw AntKernelsError.format("Hybrid Vulkan step failed (\(st))") }
        return logits
    }

    public func stepGreedy(tokenId: Int, computeLogits: Bool = true) throws -> Int {
        let s = weights.shape
        guard tokenId >= 0 && tokenId < s.vocab else {
            throw AntKernelsError.format("token \(tokenId) outside vocab 0..<\(s.vocab)")
        }
        guard position < maxContext else {
            throw AntKernelsError.format("position \(position) reached context limit \(maxContext)")
        }
        hBuf.withUnsafeMutableBufferPointer { hp in
            ngBuf.withUnsafeMutableBufferPointer { np in
                fillTokenInputs(tokenId, hOut: hp.baseAddress!, ngOut: np.baseAddress!)
            }
        }
        if computeLogits && hostHead {
            let st: Int32 = hBuf.withUnsafeBufferPointer { hp in
                ngBuf.withUnsafeBufferPointer { np in
                    cpuHelper.hiddenBuf.withUnsafeMutableBufferPointer { op in
                        al_hyb_step_hidden(handle, hp.baseAddress!, np.baseAddress!, op.baseAddress!)
                    }
                }
            }
            guard st == AG_OK else { throw AntKernelsError.format("Hybrid Vulkan step failed (\(st))") }
            return cpuHelper.computeHeadGreedy(hidden: cpuHelper.hiddenBuf)
        }
        var nextTok: Int32 = 0
        let st: Int32 = hBuf.withUnsafeBufferPointer { hp in
            ngBuf.withUnsafeBufferPointer { np in
                if computeLogits {
                    return al_hyb_step(handle, hp.baseAddress!, np.baseAddress!, 1, nil, &nextTok)
                } else {
                    return al_hyb_step(handle, hp.baseAddress!, np.baseAddress!, 0, nil, nil)
                }
            }
        }
        guard st == AG_OK else { throw AntKernelsError.format("Hybrid Vulkan step failed (\(st))") }
        return Int(nextTok)
    }

    private func prefillBatch(_ tokens: [Int]) throws {
        guard !tokens.isEmpty else { return }
        let s = weights.shape
        let W = s.width
        let ngDim = s.ngramHeads * s.ngramDim
        for tok in tokens {
            guard tok >= 0 && tok < s.vocab else {
                throw AntKernelsError.format("token \(tok) outside vocab 0..<\(s.vocab)")
            }
        }
        guard position + tokens.count <= maxContext else {
            throw AntKernelsError.format("position \(position) + \(tokens.count) exceeds context \(maxContext)")
        }
        var hBatch = [Float](repeating: 0, count: tokens.count * W)
        var ngBatch = [Float](repeating: 0, count: max(1, tokens.count * ngDim))
        hBatch.withUnsafeMutableBufferPointer { hp in
            ngBatch.withUnsafeMutableBufferPointer { np in
                for (t, tok) in tokens.enumerated() {
                    fillTokenInputs(tok, hOut: hp.baseAddress! + t * W,
                                    ngOut: np.baseAddress! + (ngDim > 0 ? t * ngDim : 0))
                }
            }
        }
        let st: Int32 = hBatch.withUnsafeBufferPointer { hp in
            ngBatch.withUnsafeBufferPointer { np in
                al_hyb_prefill_batch(handle, hp.baseAddress!, ngDim > 0 ? np.baseAddress! : nil, Int32(tokens.count))
            }
        }
        guard st == AG_OK else { throw AntKernelsError.format("Hybrid Vulkan prefill failed (\(st))") }
    }

    public func generate(prompt: [Int], maxTokens: Int, sampling: Sampling = .greedy, stop: Set<Int>? = nil,
                         resetCache: Bool = true, onToken: ((Int) -> Bool)? = nil) throws -> Generation {
        guard !prompt.isEmpty else { throw AntKernelsError.format("an empty prompt") }
        let basePos = resetCache ? 0 : position
        guard maxTokens >= 0, basePos + prompt.count + maxTokens <= maxContext else {
            throw AntKernelsError.format("\(basePos + prompt.count) prompt tokens + \(maxTokens) decode exceeds context \(maxContext)")
        }
        if resetCache { reset() }
        lastSpeculationStats = nil
        let greedy: Bool
        if case .greedy = sampling { greedy = true } else { greedy = false }
        let speculate = speculative && (greedy ? speculatesOnDevice : speculatesSampledOnDevice) && hasMTPHead && !mtpMultimodalStale
            && getenv("ANT_LLM_NO_SPEC") == nil
        if hasMTPHead { al_hyb_mtp_set_enabled(handle, speculate ? 1 : 0) }
        let stops = stop ?? [weights.shape.eos]
        var out: [Int] = [], stopped = false

        let t0 = ant_now()
        let runBody: () throws -> Generation = {
            if prompt.count > 1 {
                try self.prefillBatch(Array(prompt.dropLast()))
            }
            // A call for no tokens, a prefill, takes the plain path, which picks none; a drafting round always emits one.
            if speculate && maxTokens > 0 && al_hyb_mtp_synced(self.handle) != 0 {
                let seen = prompt.map(Int32.init) + [Int32(self.weights.shape.eos)]
                seen.withUnsafeBufferPointer { al_hyb_mtp_add_tokens(self.handle, $0.baseAddress!, Int32($0.count)) }
                return try self.generateSpeculative(
                    root: prompt.last!, maxTokens: maxTokens, sampling: sampling, stops: stops,
                    promptTokens: prompt.count, t0: t0, onToken: onToken)
            }
            if greedy {
                var next = try self.stepGreedy(tokenId: prompt.last!, computeLogits: true)
                let t1 = ant_now()
                while out.count < maxTokens {
                    if stops.contains(next) { stopped = true; break }
                    out.append(next)
                    if let onToken, !onToken(next) { break }
                    if out.count == maxTokens { break }
                    next = try self.stepGreedy(tokenId: next, computeLogits: true)
                }
                return Generation(tokens: out, stopped: stopped, promptTokens: prompt.count,
                                  prefillSeconds: t1 - t0, decodeSeconds: ant_now() - t1)
            } else {
                var picker = Picker(sampling)
                var logits = try self.step(tokenId: prompt.last!, computeLogits: true)
                let t1 = ant_now()
                while out.count < maxTokens {
                    guard logits.withUnsafeBufferPointer({ pickable($0, step: out.count, poison: self.nonFiniteStepForTesting) })
                    else { throw NonFiniteLogits(step: out.count) }
                    let next = logits.withUnsafeBufferPointer { picker.pick($0) }
                    if stops.contains(next) { stopped = true; break }
                    out.append(next)
                    if let onToken, !onToken(next) { break }
                    if out.count == maxTokens { break }
                    logits = try self.step(tokenId: next, computeLogits: true)
                }
                return Generation(tokens: out, stopped: stopped, promptTokens: prompt.count,
                                  prefillSeconds: t1 - t0, decodeSeconds: ant_now() - t1)
            }
        }
        if hostHead || hasCPUMoE {
            return try cpuHelper.pool.withCaller(runBody)
        }
        return try runBody()
    }

    /// For the tests: the logits a verify gives at each of `tokens` (at most AL_HYB_MTP_MAX_TV) after `prompt`, and the
    /// logits plain steps give there, from a fresh cache each.
    package func verifyRowsForTesting(prompt: [Int], tokens: [Int]) throws -> (verify: [[Float]], decode: [[Float]]) {
        let s = weights.shape
        let W = s.width, V = s.vocab, ngDim = s.ngramHeads * s.ngramDim
        guard hasMTPHead, !tokens.isEmpty, tokens.count <= Int(AL_HYB_MTP_MAX_TV) else {
            throw AntKernelsError.format("verify rows need the MTP head and at most \(AL_HYB_MTP_MAX_TV) tokens")
        }
        reset()
        al_hyb_mtp_set_enabled(handle, 1)
        try prefillBatch(prompt)
        var h = [Float](repeating: 0, count: tokens.count * W)
        var ng = [Float](repeating: 0, count: max(1, tokens.count * ngDim))
        h.withUnsafeMutableBufferPointer { hp in
            ng.withUnsafeMutableBufferPointer { np in
                for (t, tok) in tokens.enumerated() {
                    fillTokenInputs(tok, hOut: hp.baseAddress! + t * W, ngOut: np.baseAddress! + (ngDim > 0 ? t * ngDim : 0))
                }
            }
        }
        var lp: UnsafePointer<Float>? = nil
        var hidden = [Float](repeating: 0, count: hostHead ? tokens.count * W : 1)
        let st = h.withUnsafeBufferPointer { hp in
            ng.withUnsafeBufferPointer { np in
                hidden.withUnsafeMutableBufferPointer { op in
                    let ngp = ngDim > 0 ? np.baseAddress! : nil, T = Int32(tokens.count)
                    return hostHead ? al_hyb_verify(handle, hp.baseAddress!, ngp, T, nil, nil, op.baseAddress!)
                                    : al_hyb_verify(handle, hp.baseAddress!, ngp, T, nil, &lp, nil)
                }
            }
        }
        guard st == AG_OK else { throw AntKernelsError.format("Hybrid Vulkan verify failed (\(st))") }
        let verify: [[Float]]
        if hostHead {
            var rows = [Float](repeating: 0, count: tokens.count * V)
            cpuHelper.pool.withCaller {
                hidden.withUnsafeBufferPointer { hp in
                    rows.withUnsafeMutableBufferPointer { rp in
                        cpuHelper.computeHeadRows(hidden: hp.baseAddress!, count: tokens.count, out: rp.baseAddress!)
                    }
                }
            }
            verify = (0..<tokens.count).map { Array(rows[$0 * V..<($0 + 1) * V]) }
        } else {
            guard let lp else { throw AntKernelsError.format("Hybrid Vulkan verify gave no logits") }
            verify = (0..<tokens.count).map { Array(UnsafeBufferPointer(start: lp + $0 * V, count: V)) }
        }
        reset()
        al_hyb_mtp_set_enabled(handle, 0)
        try prefillBatch(prompt)
        let decode = try cpuHelper.pool.withCaller { try tokens.map { try step(tokenId: $0, computeLogits: true) } }
        reset()
        return (verify, decode)
    }

    /// Decoding with the MTP head: each round drafts up to `speculativeDraftCount` tokens greedily from the head, then
    /// verifies the root and the drafts in one pass of the model, which leaves the recurrent state as it was. The
    /// request's picker picks at each verified position, as plain decoding would; a pick equal to the next draft
    /// accepts it, and the first other pick ends the round. The positions picked at are then committed, the recurrent
    /// state replayed over them. Every round drafts until the call ends, whatever its drafts accept.
    private func generateSpeculative(root firstRoot: Int, maxTokens: Int, sampling: Sampling, stops: Set<Int>,
                                     promptTokens: Int, t0: Double,
                                     onToken: ((Int) -> Bool)?) throws -> Generation {
        let s = weights.shape
        let W = s.width, V = s.vocab
        let ngDim = s.ngramHeads * s.ngramDim
        let maxT = Int(AL_HYB_MTP_MAX_TV)
        let greedy: Bool
        if case .greedy = sampling { greedy = true } else { greedy = false }
        var picker = Picker(sampling)
        var out: [Int] = [], stopped = false
        var stats = SpeculationStats()
        let t1 = ant_now()
        defer {
            if stats.rounds > 0 { lastSpeculationStats = stats }
            _ = al_hyb_mtp_flush(handle)
        }

        var hRows = [Float](repeating: 0, count: maxT * W)
        var ngRows = [Float](repeating: 0, count: max(1, maxT * ngDim))
        var hidden = [Float](repeating: 0, count: hostHead ? maxT * W : 1)
        var hostLogits = [Float](repeating: 0, count: hostHead && !greedy ? maxT * V : 1)
        var argmax = [Int32](repeating: 0, count: maxT)
        var drafts = [Int32](repeating: 0, count: maxT)

        func emit(_ tok: Int) -> Bool {
            if stops.contains(tok) { stopped = true; return false }
            out.append(tok)
            if let onToken, !onToken(tok) { return false }
            return out.count < maxTokens
        }

        /// One round from `root` with `K` drafts: the positions it commits, whether the generation ended, the last pick,
        /// and the step whose logits were not finite, if any.
        func round(root: Int, K: Int) throws -> (committed: Int, ended: Bool, last: Int, nonFinite: Int?) {
            let T = K + 1
            let ctx0 = mctx0, ctx1 = mctx1
            var logitsPtr: UnsafePointer<Float>? = nil
            try hRows.withUnsafeMutableBufferPointer { hp in
                try ngRows.withUnsafeMutableBufferPointer { np in
                    let hb = hp.baseAddress!, nb = np.baseAddress!
                    fillTokenInputs(root, hOut: hb, ngOut: nb)
                    if K > 0 {
                        let st = drafts.withUnsafeMutableBufferPointer { dp in
                            al_hyb_mtp_draft(handle, hb, Int32(K), dp.baseAddress!)
                        }
                        guard st == AG_OK else { throw AntKernelsError.format("Hybrid Vulkan draft failed (\(st))") }
                        for j in 0..<K {
                            fillTokenInputs(Int(drafts[j]), hOut: hb + (j + 1) * W,
                                            ngOut: nb + (ngDim > 0 ? (j + 1) * ngDim : 0))
                        }
                    }
                    let ng: UnsafePointer<Float>? = ngDim > 0 ? UnsafePointer(nb) : nil
                    let st: Int32
                    if hostHead {
                        st = hidden.withUnsafeMutableBufferPointer { op in
                            al_hyb_verify(handle, hb, ng, Int32(T), nil, nil, op.baseAddress!)
                        }
                    } else if greedy {
                        st = argmax.withUnsafeMutableBufferPointer { ap in
                            al_hyb_verify(handle, hb, ng, Int32(T), ap.baseAddress!, nil, nil)
                        }
                    } else {
                        st = al_hyb_verify(handle, hb, ng, Int32(T), nil, &logitsPtr, nil)
                    }
                    guard st == AG_OK else { throw AntKernelsError.format("Hybrid Vulkan verify failed (\(st))") }
                }
            }
            if hostHead {
                hidden.withUnsafeBufferPointer { hp in
                    if greedy {
                        for t in 0..<T { argmax[t] = Int32(cpuHelper.headArgmax(hidden: hp.baseAddress! + t * W)) }
                    } else {
                        hostLogits.withUnsafeMutableBufferPointer { lp in
                            cpuHelper.computeHeadRows(hidden: hp.baseAddress!, count: T, out: lp.baseAddress!)
                        }
                    }
                }
            }

            var committed = 0, ended = false, last = 0
            var nonFinite: Int? = nil
            if greedy {
                var j = 0
                while true {
                    let tok = Int(argmax[j])
                    committed += 1
                    last = tok
                    if !emit(tok) { ended = true; break }
                    guard j < K, Int(drafts[j]) == tok else { break }
                    j += 1
                }
            } else {
                let walk: SampledDraftWalk = try hostLogits.withUnsafeBufferPointer { hl in
                    let base = hostHead ? hl.baseAddress! : logitsPtr!
                    return try SampledDraftWalk.chain(
                        count: T, drafted: { Int(drafts[$0 - 1]) }, written: out.count, picker: &picker,
                        poison: nonFiniteStepForTesting,
                        logits: { UnsafeBufferPointer(start: base + $0 * V, count: V) }, emit: emit)
                }
                committed = walk.nodes.count
                ended = walk.ended
                last = walk.last
                nonFinite = walk.nonFiniteStep
            }

            let acc = al_hyb_accept(handle, Int32(committed))
            guard acc == AG_OK else { throw AntKernelsError.format("Hybrid Vulkan accept failed (\(acc))") }
            mctx0 = ctx0
            mctx1 = ctx1
            advanceContext(root)
            for j in 0..<(committed - 1) { advanceContext(Int(drafts[j])) }
            drafts[committed - 1] = Int32(last)
            drafts.withUnsafeBufferPointer { al_hyb_mtp_add_tokens(handle, $0.baseAddress!, Int32(committed)) }
            stats.rounds += 1
            stats.drafted += K
            stats.accepted += committed - 1
            return (committed, ended, last, nonFinite)
        }

        var root = firstRoot
        while true {
            let room = maxContext - position
            guard room >= 1 else {
                throw AntKernelsError.format("position \(position) reached context limit \(maxContext)")
            }
            let K = max(0, min(speculativeDraftCount, room - 1, maxT - 1))
            let r = try round(root: root, K: K)
            if let step = r.nonFinite { throw NonFiniteLogits(step: step) }
            if r.ended { break }
            root = r.last
        }
        return Generation(tokens: out, stopped: stopped, promptTokens: promptTokens,
                          prefillSeconds: t1 - t0, decodeSeconds: ant_now() - t1)
    }

    /// Multimodal generation: splices visual embedding spans into `hBatch` before Vulkan prefill and runs normal
    /// Vulkan decode afterwards.
    public func generate(
        multimodal input: AntLLMMultimodalInput,
        maxTokens: Int,
        sampling: Sampling = .greedy,
        stop: Set<Int>? = nil,
        resetCache: Bool = true,
        onToken: ((Int) -> Bool)? = nil
    ) throws -> Generation {
        if input.spans.isEmpty && input.mropePositionIDs == nil && input.mropePositionDelta == (resetCache ? 0 : mropeDelta) {
            return try generate(prompt: input.tokens, maxTokens: maxTokens, sampling: sampling,
                                stop: stop, resetCache: resetCache, onToken: onToken)
        }
        let s = weights.shape
        let W = s.width
        let ngDim = s.ngramHeads * s.ngramDim
        let tokens = input.tokens
        guard !tokens.isEmpty else { throw AntKernelsError.format("an empty prompt") }
        let basePos = resetCache ? 0 : position
        guard maxTokens >= 0, basePos + tokens.count + maxTokens <= maxContext else {
            throw AntKernelsError.format("\(basePos + tokens.count) prompt tokens + \(maxTokens) decode exceeds context \(maxContext)")
        }
        for tok in tokens where tok < 0 || tok >= s.vocab {
            throw AntKernelsError.format("token \(tok) outside vocab 0..<\(s.vocab)")
        }
        if let mrope = input.mropePositionIDs {
            guard mrope.count == 3 * tokens.count else {
                throw AntKernelsError.format("mropePositionIDs count \(mrope.count) != 3 * \(tokens.count)")
            }
        }
        let lookup = try antBuildMultimodalSpanLookup(input, width: W)
        if resetCache { reset() }
        mtpMultimodalStale = true
        if hasMTPHead { al_hyb_mtp_set_enabled(handle, 0) }
        lastSpeculationStats = nil
        let stops = stop ?? [s.eos]
        var picker = Picker(sampling)
        var out: [Int] = [], stopped = false

        var pos3Interleaved: [Int32]? = nil
        if let mrope = input.mropePositionIDs {
            var p3 = [Int32](repeating: 0, count: 3 * tokens.count)
            let N = tokens.count
            for t in 0..<N {
                p3[t * 3 + 0] = mrope[t]
                p3[t * 3 + 1] = mrope[N + t]
                p3[t * 3 + 2] = mrope[2 * N + t]
            }
            pos3Interleaved = p3
        }

        var hBatch = [Float](repeating: 0, count: tokens.count * W)
        var ngBatch = [Float](repeating: 0, count: max(1, tokens.count * ngDim))
        hBatch.withUnsafeMutableBufferPointer { hp in
            ngBatch.withUnsafeMutableBufferPointer { np in
                for (t, tok) in tokens.enumerated() {
                    let row = hp.baseAddress! + t * W
                    fillTokenInputs(tok, hOut: row, ngOut: np.baseAddress! + (ngDim > 0 ? t * ngDim : 0))
                    if let hit = lookup[t] {
                        let sp = input.spans[hit.spanIndex]
                        sp.embeddings.withUnsafeBufferPointer { ep in
                            _ = memcpy(row, ep.baseAddress! + hit.rowInSpan * W, W * 4)
                        }
                    }
                }
            }
        }

        let t0 = ant_now()
        if tokens.count > 1 {
            let st: Int32 = hBatch.withUnsafeBufferPointer { hp in
                ngBatch.withUnsafeBufferPointer { np in
                    if let p3 = pos3Interleaved {
                        return p3.withUnsafeBufferPointer { pp in
                            al_hyb_prefill_batch_mrope(handle, hp.baseAddress!, ngDim > 0 ? np.baseAddress! : nil,
                                                       Int32(tokens.count - 1), pp.baseAddress!)
                        }
                    }
                    return al_hyb_prefill_batch(handle, hp.baseAddress!, ngDim > 0 ? np.baseAddress! : nil, Int32(tokens.count - 1))
                }
            }
            guard st == AG_OK else { throw AntKernelsError.format("Hybrid Vulkan multimodal prefill failed (\(st))") }
        }
        let lastH = (tokens.count - 1) * W
        let lastNG = ngDim > 0 ? (tokens.count - 1) * ngDim : 0
        let lastP3Off = (tokens.count - 1) * 3
        var next = 0
        if case .greedy = sampling {
            if hostHead {
                let st: Int32 = hBatch.withUnsafeBufferPointer { hp in
                    ngBatch.withUnsafeBufferPointer { np in
                        cpuHelper.hiddenBuf.withUnsafeMutableBufferPointer { op in
                            if let p3 = pos3Interleaved {
                                return p3.withUnsafeBufferPointer { pp in
                                    al_hyb_step_hidden_mrope(handle, hp.baseAddress! + lastH,
                                                             ngDim > 0 ? np.baseAddress! + lastNG : nil,
                                                             op.baseAddress!, pp.baseAddress! + lastP3Off)
                                }
                            }
                            return al_hyb_step_hidden(handle, hp.baseAddress! + lastH,
                                                      ngDim > 0 ? np.baseAddress! + lastNG : nil, op.baseAddress!)
                        }
                    }
                }
                guard st == AG_OK else { throw AntKernelsError.format("Hybrid Vulkan multimodal step failed (\(st))") }
                next = cpuHelper.computeHeadGreedy(hidden: cpuHelper.hiddenBuf)
            } else {
                var tok32: Int32 = 0
                let st: Int32 = hBatch.withUnsafeBufferPointer { hp in
                    ngBatch.withUnsafeBufferPointer { np in
                        if let p3 = pos3Interleaved {
                            return p3.withUnsafeBufferPointer { pp in
                                al_hyb_step_mrope(handle, hp.baseAddress! + lastH,
                                                  ngDim > 0 ? np.baseAddress! + lastNG : nil,
                                                  1, nil, &tok32, pp.baseAddress! + lastP3Off)
                            }
                        }
                        return al_hyb_step(handle, hp.baseAddress! + lastH,
                                           ngDim > 0 ? np.baseAddress! + lastNG : nil, 1, nil, &tok32)
                    }
                }
                guard st == AG_OK else { throw AntKernelsError.format("Hybrid Vulkan multimodal step failed (\(st))") }
                next = Int(tok32)
            }
        } else {
            var logits = [Float](repeating: 0, count: s.vocab)
            if hostHead {
                let st: Int32 = hBatch.withUnsafeBufferPointer { hp in
                    ngBatch.withUnsafeBufferPointer { np in
                        cpuHelper.hiddenBuf.withUnsafeMutableBufferPointer { op in
                            if let p3 = pos3Interleaved {
                                return p3.withUnsafeBufferPointer { pp in
                                    al_hyb_step_hidden_mrope(handle, hp.baseAddress! + lastH,
                                                             ngDim > 0 ? np.baseAddress! + lastNG : nil,
                                                             op.baseAddress!, pp.baseAddress! + lastP3Off)
                                }
                            }
                            return al_hyb_step_hidden(handle, hp.baseAddress! + lastH,
                                                      ngDim > 0 ? np.baseAddress! + lastNG : nil, op.baseAddress!)
                        }
                    }
                }
                guard st == AG_OK else { throw AntKernelsError.format("Hybrid Vulkan multimodal step failed (\(st))") }
                logits = cpuHelper.computeHead(hidden: cpuHelper.hiddenBuf)
            } else {
                let st: Int32 = hBatch.withUnsafeBufferPointer { hp in
                    ngBatch.withUnsafeBufferPointer { np in
                        logits.withUnsafeMutableBufferPointer { lp in
                            if let p3 = pos3Interleaved {
                                return p3.withUnsafeBufferPointer { pp in
                                    al_hyb_step_mrope(handle, hp.baseAddress! + lastH,
                                                      ngDim > 0 ? np.baseAddress! + lastNG : nil,
                                                      1, lp.baseAddress!, nil, pp.baseAddress! + lastP3Off)
                                }
                            }
                            return al_hyb_step(handle, hp.baseAddress! + lastH,
                                               ngDim > 0 ? np.baseAddress! + lastNG : nil, 1, lp.baseAddress!, nil)
                        }
                    }
                }
                guard st == AG_OK else { throw AntKernelsError.format("Hybrid Vulkan multimodal step failed (\(st))") }
            }
            guard logits.withUnsafeBufferPointer({ pickable($0, step: 0, poison: nonFiniteStepForTesting) }) else {
                throw NonFiniteLogits(step: 0)
            }
            next = logits.withUnsafeBufferPointer { picker.pick($0) }
        }
        mropeDelta = input.mropePositionDelta
        al_hyb_set_mrope_delta(handle, Int32(input.mropePositionDelta))
        let t1 = ant_now()
        while out.count < maxTokens {
            if stops.contains(next) { stopped = true; break }
            out.append(next)
            if let onToken, !onToken(next) { break }
            if out.count == maxTokens { break }
            if case .greedy = sampling {
                next = try stepGreedy(tokenId: next, computeLogits: true)
            } else {
                let logits = try step(tokenId: next, computeLogits: true)
                guard logits.withUnsafeBufferPointer({ pickable($0, step: out.count, poison: nonFiniteStepForTesting) }) else {
                    throw NonFiniteLogits(step: out.count)
                }
                next = logits.withUnsafeBufferPointer { picker.pick($0) }
            }
        }
        return Generation(tokens: out, stopped: stopped, promptTokens: tokens.count,
                          prefillSeconds: t1 - t0, decodeSeconds: ant_now() - t1)
    }
}
#endif
