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

private final class InklingVulkanCPUHelper: @unchecked Sendable {
    let weights: InklingWeights
    let pool: Pool
    var eupBuf: [Float] = []
    var egBuf: [Float] = []
    var edownBuf: [Float] = []
    var hiddenBuf: [Float]
    var logitsPad: [Float] = []

    init(weights: InklingWeights, threads: Int = 0) {
        self.weights = weights
        let n = threads > 0 ? threads : max(1, Int(ant_cpu_big_cores()))
        self.pool = Pool(threads: n)
        self.hiddenBuf = [Float](repeating: 0, count: weights.shape.width)
    }

    private static func sigmoid(_ x: Float) -> Float { 1.0 / (1.0 + expf(-x)) }

    func runMoE(layer ip: Int, tokens B: Int,
                ffnX: UnsafePointer<Float>, eids: UnsafePointer<Int32>, ewts: UnsafePointer<Float>,
                moeOut: UnsafeMutablePointer<Float>) {
        let s = weights.shape
        let ly = weights.layers[ip]
        let W = s.width
        let eff = s.expertFF
        let eff2 = 2 * eff
        let topK = s.topK
        let jobs = B * topK
        if eupBuf.count < jobs * eff2 { eupBuf = [Float](repeating: 0, count: jobs * eff2) }
        if egBuf.count < jobs * eff { egBuf = [Float](repeating: 0, count: jobs * eff) }
        if edownBuf.count < jobs * W { edownBuf = [Float](repeating: 0, count: jobs * W) }
        let beta = weights.gateSoftcap
        let lb = weights.upSoftcap

        eupBuf.withUnsafeMutableBufferPointer { eupP in
            egBuf.withUnsafeMutableBufferPointer { egP in
                edownBuf.withUnsafeMutableBufferPointer { dnP in
                    let eupBase = eupP.baseAddress!
                    let egBase = egP.baseAddress!
                    let dnBase = dnP.baseAddress!
                    pool.parallelFor(jobs) { a, b in
                        for job in a..<b {
                            let tok = job / topK
                            let eid = Int(eids[job])
                            let xPtr = ffnX + tok * W
                            var eupSlice = ly.eup.slice(rowStart: eid * eff2, rows: eff2, expertIndex: eid)
                            let myEup = eupBase + job * eff2
                            let myEg = egBase + job * eff
                            let myDn = dnBase + job * W
                            ant_llm_matmul_rows(&eupSlice, xPtr, 1, myEup, Int32(eff2), 0, Int32(eff2), 0)
                            for f in 0..<eff {
                                let g = myEup[f]
                                let u = myEup[eff + f]
                                let aVal = (beta > 0 ? beta * tanhf(g / beta) : g) * Self.sigmoid(g)
                                let bVal = (lb > 0 ? lb * tanhf(u / lb) : u)
                                myEg[f] = aVal * bVal
                            }
                            var edownSlice = ly.edown.slice(rowStart: eid * W, rows: W, expertIndex: eid)
                            ant_llm_matmul_rows(&edownSlice, myEg, 1, myDn, Int32(W), 0, Int32(W), 0)
                        }
                    }
                    for tok in 0..<B {
                        let outPtr = moeOut + tok * W
                        for d in 0..<W { outPtr[d] = 0 }
                        for slot in 0..<topK {
                            let job = tok * topK + slot
                            let wt = ewts[job]
                            let src = dnBase + job * W
                            for d in 0..<W { outPtr[d] = fmaf(wt, src[d], outPtr[d]) }
                        }
                    }
                }
            }
        }
    }

    func computeUnembed(hidden: [Float], applySoftcap: Bool) -> [Float] {
        let s = weights.shape
        let rows = s.vocabPad
        if logitsPad.count != rows { logitsPad = [Float](repeating: 0, count: rows) }
        let baseMat = weights.unembed.cMat()
        hidden.withUnsafeBufferPointer { xp in
            logitsPad.withUnsafeMutableBufferPointer { yp in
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
        var out = Array(logitsPad.prefix(s.vocabUnpad))
        if applySoftcap && weights.logitSoftcap > 0 {
            let cap = weights.logitSoftcap
            for i in 0..<out.count { out[i] = cap * tanhf(out[i] / cap) }
        }
        return out
    }

    func computeUnembedGreedy(hidden: [Float]) -> Int {
        let s = weights.shape
        let rows = s.vocabPad
        let unpad = s.vocabUnpad
        if logitsPad.count != rows { logitsPad = [Float](repeating: 0, count: rows) }
        let baseMat = weights.unembed.cMat()
        hidden.withUnsafeBufferPointer { xp in
            logitsPad.withUnsafeMutableBufferPointer { yp in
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
        logitsPad.withUnsafeBufferPointer { yp in
            for i in 0..<unpad {
                let v = yp[i]
                if v > bestVal { bestVal = v; bestIdx = i }
            }
        }
        return bestIdx
    }
}

private func inkCPUMoECallback(_ ctx: UnsafeMutableRawPointer?, _ layer: Int32, _ tokens: Int32,
                               _ ffnX: UnsafePointer<Float>?, _ eids: UnsafePointer<Int32>?,
                               _ ewts: UnsafePointer<Float>?, _ moeOut: UnsafeMutablePointer<Float>?) {
    guard let ctx, let ffnX, let eids, let ewts, let moeOut else { return }
    let helper = Unmanaged<InklingVulkanCPUHelper>.fromOpaque(ctx).takeUnretainedValue()
    helper.runMoE(layer: Int(layer), tokens: Int(tokens), ffnX: ffnX, eids: eids, ewts: ewts, moeOut: moeOut)
}

public final class InklingVulkanModel: @unchecked Sendable {
    public let weights: InklingWeights
    public let deviceName: String
    private let handle: OpaquePointer
    private let cpuHelper: InklingVulkanCPUHelper
    private let hostUnembed: Bool
    private let hasCPUMoE: Bool
    private let maxContext: Int
    private var hBuf: [Float]

    public var position: Int { Int(al_ink_position(handle)) }
    /// What speculation did in the last generate call: nil unless at least one verify round ran.
    public private(set) var lastSpeculationStats: SpeculationStats?
    /// Whether generate drafts with the MTP head, where the file has one. Takes effect on the next call.
    public var speculative: Bool
    private var mtpMultimodalStale = false
    /// A sampled step whose logits the next generate calls treat as non-finite, for the tests.
    package var nonFiniteStepForTesting: Int?

    private func recordRound(drafted: Int, accepted: Int) {
        var st = lastSpeculationStats ?? SpeculationStats()
        st.rounds += 1
        st.drafted += drafted
        st.accepted += accepted
        lastSpeculationStats = st
    }

    private static func makeMatDesc(_ m: AntLLMMatrix) -> al_ink_mat_desc {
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
        let highBytes: Int = (m.high != nil && (m.kind == .nl3 || m.kind == .q5)) ? (m.rows * m.cols / 8) : 0
        let outerBytes: Int = (m.kind == .nv4 && m.outerScales != nil) ? (m.expertCount * MemoryLayout<Float>.stride) : 0
        return al_ink_mat_desc(
            kind: m.kind.rawValue,
            rows: Int32(m.rows),
            cols: Int32(m.cols),
            codes: m.codes,
            codes_bytes: codesBytes,
            scales: m.scales,
            scales_bytes: scalesBytes,
            high: m.high.map { UnsafeRawPointer($0) },
            high_bytes: highBytes,
            outer_scales: m.outerScales,
            outer_scales_bytes: outerBytes
        )
    }

    private static var emptyMatDesc: al_ink_mat_desc {
        al_ink_mat_desc(kind: 0, rows: 0, cols: 0, codes: nil, codes_bytes: 0,
                        scales: nil, scales_bytes: 0, high: nil, high_bytes: 0,
                        outer_scales: nil, outer_scales_bytes: 0)
    }

    private static var emptyCtrlDesc: al_ink_ctrl_desc {
        al_ink_ctrl_desc(down: emptyMatDesc, gain: emptyMatDesc, forget: emptyMatDesc)
    }

    public init(path: String, context: Int = 2048, deviceIndex: Int = -1, speculative: Bool = true) throws {
        self.speculative = speculative
        let w = try InklingWeights(path: path)
        guard !w.layers.isEmpty else {
            throw AntKernelsError.format("\(path) is missing Inkling layer weights")
        }
        self.weights = w
        let s = w.shape
        let ctx = min(max(1, context), s.maxPositions)
        self.maxContext = ctx

        let layerDescs: [al_ink_layer_desc] = w.layers.map { ly in
            let hasCtrl = !ly.ctrl.isEmpty
            let c0 = hasCtrl ? al_ink_ctrl_desc(down: Self.makeMatDesc(ly.ctrl[0].down),
                                                gain: Self.makeMatDesc(ly.ctrl[0].gain),
                                                forget: Self.makeMatDesc(ly.ctrl[0].forget)) : Self.emptyCtrlDesc
            let c1 = hasCtrl ? al_ink_ctrl_desc(down: Self.makeMatDesc(ly.ctrl[1].down),
                                                gain: Self.makeMatDesc(ly.ctrl[1].gain),
                                                forget: Self.makeMatDesc(ly.ctrl[1].forget)) : Self.emptyCtrlDesc
            let c2 = hasCtrl ? al_ink_ctrl_desc(down: Self.makeMatDesc(ly.ctrl[2].down),
                                                gain: Self.makeMatDesc(ly.ctrl[2].gain),
                                                forget: Self.makeMatDesc(ly.ctrl[2].forget)) : Self.emptyCtrlDesc
            let c3 = hasCtrl ? al_ink_ctrl_desc(down: Self.makeMatDesc(ly.ctrl[3].down),
                                                gain: Self.makeMatDesc(ly.ctrl[3].gain),
                                                forget: Self.makeMatDesc(ly.ctrl[3].forget)) : Self.emptyCtrlDesc
            return al_ink_layer_desc(
                is_swa: ly.isSwa ? 1 : 0,
                has_ctrl: hasCtrl ? 1 : 0,
                attn_res_q: ly.attnResQ,
                mlp_res_q: ly.mlpResQ,
                attn_norm: ly.attnNorm,
                q_norm: ly.qNorm,
                k_norm: ly.kNorm,
                v_norm: ly.vNorm,
                k_conv_proj: ly.kConvProj.map(Self.makeMatDesc) ?? Self.emptyMatDesc,
                v_conv_proj: ly.vConvProj.map(Self.makeMatDesc) ?? Self.emptyMatDesc,
                k_conv: ly.kConv,
                v_conv: ly.vConv,
                attn_conv: ly.attnConv,
                mlp_conv: ly.mlpConv,
                wqgr: Self.makeMatDesc(ly.wqgr),
                wk: Self.makeMatDesc(ly.wk),
                wv: Self.makeMatDesc(ly.wv),
                wo: Self.makeMatDesc(ly.wo),
                wsink: Self.makeMatDesc(ly.wsink),
                q_clip: ly.qClip,
                rel_clip: ly.relClip,
                rel_bias: ly.relBias,
                mlp_norm: ly.mlpNorm,
                router: Self.makeMatDesc(ly.router),
                router_bias: ly.routerBias,
                eup: Self.makeMatDesc(ly.eup),
                edown: Self.makeMatDesc(ly.edown),
                msg_q: ly.msgQ,
                ctrl: (c0, c1, c2, c3)
            )
        }

        let mtpLayerDescs: [al_ink_mtp_layer_desc] = w.mtp?.layerWeights.map { ml in
            al_ink_mtp_layer_desc(
                is_local: ml.isLocal ? 1 : 0,
                dflare_norm: ml.dflareNorm,
                in_norm: ml.inNorm,
                post_norm: ml.postNorm,
                q_norm: ml.qNorm,
                k_norm: ml.kNorm,
                k_norm_ctx: ml.kNormCtx,
                wq: Self.makeMatDesc(ml.wq),
                wk: Self.makeMatDesc(ml.wk),
                wv: Self.makeMatDesc(ml.wv),
                wk_ctx: Self.makeMatDesc(ml.wkCtx),
                wv_ctx: Self.makeMatDesc(ml.wvCtx),
                wo: Self.makeMatDesc(ml.wo),
                wg: Self.makeMatDesc(ml.wg),
                wu: Self.makeMatDesc(ml.wu),
                wd: Self.makeMatDesc(ml.wd)
            )
        } ?? []

        let helper = InklingVulkanCPUHelper(weights: w)
        var code: Int32 = 0
        var err = [CChar](repeating: 0, count: 256)
        let h: OpaquePointer? = layerDescs.withUnsafeBufferPointer { lbp in
            mtpLayerDescs.withUnsafeBufferPointer { mlbp in
                var mtpDescStorage: al_ink_mtp_desc? = w.mtp.map { m in
                    let embCodes: UnsafeRawPointer = w.embedIsQ8
                        ? UnsafeRawPointer(w.embedQ8Codes!)
                        : UnsafeRawPointer(w.embed)
                    let embCodesBytes: Int = w.embedIsQ8
                        ? (s.vocabPad * s.width)
                        : (s.vocabPad * s.width * 2)
                    let embScales: UnsafeRawPointer? = w.embedIsQ8 ? UnsafeRawPointer(w.embedQ8Scales!) : nil
                    let embScalesBytes: Int = w.embedIsQ8 ? (s.vocabPad * (s.width / 32) * 2) : 0
                    return al_ink_mtp_desc(
                        layers: Int32(m.layers),
                        width: Int32(m.width),
                        heads: Int32(m.heads),
                        kv_heads: Int32(m.kvHeads),
                        head_dim: Int32(m.headDim),
                        inter_dim: Int32(m.interDim),
                        block_size: Int32(m.blockSize),
                        swa_window: Int32(m.swaWindow),
                        rank: Int32(m.rank),
                        n_taps: Int32(m.nTaps),
                        taps: (Int32(m.taps.0), Int32(m.taps.1), Int32(m.taps.2), Int32(m.taps.3)),
                        rms_eps: m.rmsEps,
                        rope_theta: m.ropeTheta,
                        fuse_alpha: m.fuseAlpha,
                        mask_embed: m.maskEmbed,
                        norm: m.norm,
                        layer_descs: mlbp.baseAddress,
                        mh_dflare_norm: m.mhDflareNorm,
                        mh_w1_codes: m.mhW1Codes,
                        mh_w1_codes_bytes: m.mhW1CodesBytes,
                        mh_w1_scales: m.mhW1Scales,
                        mh_w1_scales_bytes: m.mhW1ScalesBytes,
                        mh_rnn_w: Self.makeMatDesc(m.mhRnnW),
                        mh_rnn_b: m.mhRnnB,
                        mh_fold_w: Self.makeMatDesc(m.mhFoldW),
                        mh_fold_b: m.mhFoldB,
                        embed_is_q8: w.embedIsQ8 ? 1 : 0,
                        embed_codes: embCodes,
                        embed_codes_bytes: embCodesBytes,
                        embed_scales: embScales,
                        embed_scales_bytes: embScalesBytes
                    )
                }
                let openWithMtp: (UnsafePointer<al_ink_mtp_desc>?) -> OpaquePointer? = { mtpPtr in
                    var desc = al_ink_desc(
                        layers: Int32(s.layers),
                        width: Int32(s.width),
                        vocab_pad: Int32(s.vocabPad),
                        vocab_unpad: Int32(s.vocabUnpad),
                        max_ctx: Int32(ctx),
                        heads: Int32(s.heads),
                        kv_heads: Int32(s.kvHeads),
                        head_dim: Int32(s.headDim),
                        d_rel: Int32(s.dRel),
                        rel_extent: Int32(s.relExtent),
                        swa_window: Int32(s.swaWindow),
                        sconv_k: Int32(s.sconvK),
                        attn_res_block: Int32(s.attnResBlock),
                        experts: Int32(s.experts),
                        top_k: Int32(s.topK),
                        expert_ff: Int32(s.expertFF),
                        core_start: Int32(s.coreStart),
                        core_end: Int32(s.coreEnd),
                        num_passes: Int32(s.numPasses),
                        gate_rank: Int32(s.gateRank),
                        rms_eps: w.rmsEps,
                        qk_clip: w.qkClip,
                        rel_clip: w.relClip,
                        log_floor: w.logFloor,
                        log_alpha: w.logAlpha,
                        route_scale: w.routeScale,
                        gate_softcap: w.gateSoftcap,
                        up_softcap: w.upSoftcap,
                        logit_softcap: w.logitSoftcap,
                        embed_norm: w.embedNorm,
                        out_res_query: w.outResQuery,
                        out_norm: w.outNorm,
                        unembed: Self.makeMatDesc(w.unembed),
                        layer_descs: lbp.baseAddress,
                        mtp: mtpPtr,
                        cpu_moe_cb: inkCPUMoECallback,
                        cpu_moe_ctx: Unmanaged.passUnretained(helper).toOpaque()
                    )
                    return al_ink_open(Int32(deviceIndex), &desc, &code, &err, Int32(err.count))
                }
                if mtpDescStorage != nil {
                    return withUnsafePointer(to: &mtpDescStorage!) { openWithMtp($0) }
                }
                return openWithMtp(nil)
            }
        }
        guard let handle = h else {
            let msg = err.withUnsafeBufferPointer { buf -> String in
                let len = buf.firstIndex(of: 0) ?? buf.count
                return String(decoding: buf.prefix(len).map { UInt8(bitPattern: $0) }, as: UTF8.self)
            }
            throw AntKernelsError.format("Inkling Vulkan init failed (\(code)): \(msg)")
        }
        self.handle = handle
        self.cpuHelper = helper
        self.hostUnembed = al_ink_host_unembed(handle) != 0
        self.hasCPUMoE = al_ink_cpu_moe_layers(handle) > 0
        self.deviceName = String(cString: al_ink_device_name(handle))
        self.hBuf = [Float](repeating: 0, count: s.width)
    }

    /// Where the model runs and each fallback a failed allocation or pipeline build made in its open or first batch
    /// prefill: experts and unembedding placement and why, coopmat, the prefill batch rows, and each kernel at the
    /// driver's subgroup size or whose build failed. Two models on one device with the same placement run the same
    /// kernels on the same rows.
    public var placement: String {
        var buf = [CChar](repeating: 0, count: 1280)
        let n = Int(al_ink_placement(handle, &buf, Int32(buf.count)))
        if n >= buf.count {
            buf = [CChar](repeating: 0, count: n + 1)
            _ = al_ink_placement(handle, &buf, Int32(buf.count))
        }
        let len = buf.firstIndex(of: 0) ?? buf.count
        return String(decoding: buf.prefix(len).map { UInt8(bitPattern: $0) }, as: UTF8.self)
    }

    deinit {
        al_ink_close(handle)
    }

    public func reset() {
        mtpMultimodalStale = false
        al_ink_reset(handle)
    }

    private func fillEmbedding(_ tokenId: Int, into dst: UnsafeMutablePointer<Float>) {
        weights.fillEmbedding(tokenId, into: dst)
    }

    private func buildMtpShortlist(prompt: [Int]) -> [UInt32] {
        let vocabUnpad = weights.shape.vocabUnpad
        let totalG = (vocabUnpad + 3) / 4
        var seen = [Bool](repeating: false, count: totalG)
        var out: [UInt32] = []
        out.reserveCapacity(6400 + prompt.count)
        let g0End = min(totalG, (8192 + 3) / 4)
        for g in 0..<g0End { seen[g] = true; out.append(UInt32(g)) }
        let g1Start = min(totalG, 149_856 / 4)
        let g1End = min(totalG, (149_856 + 16_384 + 3) / 4)
        if g1Start < g1End {
            for g in g1Start..<g1End where !seen[g] { seen[g] = true; out.append(UInt32(g)) }
        }
        for tok in prompt where tok >= 0 && tok < vocabUnpad {
            let g = tok / 4
            if !seen[g] { seen[g] = true; out.append(UInt32(g)) }
        }
        return out
    }

    public func step(tokenId: Int, computeLogits: Bool = true) throws -> [Float] {
        let s = weights.shape
        guard tokenId >= 0 && tokenId < s.vocabPad else {
            throw AntKernelsError.format("token \(tokenId) outside vocab 0..<\(s.vocabPad)")
        }
        guard position < maxContext else {
            throw AntKernelsError.format("position \(position) reached context limit \(maxContext)")
        }
        hBuf.withUnsafeMutableBufferPointer { hp in
            fillEmbedding(tokenId, into: hp.baseAddress!)
        }
        if computeLogits && hostUnembed {
            let st: Int32 = hBuf.withUnsafeBufferPointer { hp in
                cpuHelper.hiddenBuf.withUnsafeMutableBufferPointer { op in
                    al_ink_step_hidden(handle, hp.baseAddress!, op.baseAddress!)
                }
            }
            guard st == AG_OK else { throw AntKernelsError.format("Inkling Vulkan step failed (\(st))") }
            return cpuHelper.computeUnembed(hidden: cpuHelper.hiddenBuf, applySoftcap: true)
        }
        var logits = computeLogits ? [Float](repeating: 0, count: s.vocabUnpad) : []
        let st: Int32 = hBuf.withUnsafeBufferPointer { hp in
            if computeLogits {
                return logits.withUnsafeMutableBufferPointer { lp in
                    al_ink_step(handle, hp.baseAddress!, 1, lp.baseAddress!, nil)
                }
            } else {
                return al_ink_step(handle, hp.baseAddress!, 0, nil, nil)
            }
        }
        guard st == AG_OK else { throw AntKernelsError.format("Inkling Vulkan step failed (\(st))") }
        return logits
    }

    public func stepGreedy(tokenId: Int, computeLogits: Bool = true) throws -> Int {
        let s = weights.shape
        guard tokenId >= 0 && tokenId < s.vocabPad else {
            throw AntKernelsError.format("token \(tokenId) outside vocab 0..<\(s.vocabPad)")
        }
        guard position < maxContext else {
            throw AntKernelsError.format("position \(position) reached context limit \(maxContext)")
        }
        hBuf.withUnsafeMutableBufferPointer { hp in
            fillEmbedding(tokenId, into: hp.baseAddress!)
        }
        if computeLogits && hostUnembed {
            let st: Int32 = hBuf.withUnsafeBufferPointer { hp in
                cpuHelper.hiddenBuf.withUnsafeMutableBufferPointer { op in
                    al_ink_step_hidden(handle, hp.baseAddress!, op.baseAddress!)
                }
            }
            guard st == AG_OK else { throw AntKernelsError.format("Inkling Vulkan step failed (\(st))") }
            return cpuHelper.computeUnembedGreedy(hidden: cpuHelper.hiddenBuf)
        }
        var nextTok: Int32 = 0
        let st: Int32 = hBuf.withUnsafeBufferPointer { hp in
            if computeLogits {
                return al_ink_step(handle, hp.baseAddress!, 1, nil, &nextTok)
            } else {
                return al_ink_step(handle, hp.baseAddress!, 0, nil, nil)
            }
        }
        guard st == AG_OK else { throw AntKernelsError.format("Inkling Vulkan step failed (\(st))") }
        return Int(nextTok)
    }

    private func prefillBatch(_ tokens: [Int]) throws {
        guard !tokens.isEmpty else { return }
        let s = weights.shape
        let W = s.width
        for tok in tokens {
            guard tok >= 0 && tok < s.vocabPad else {
                throw AntKernelsError.format("token \(tok) outside vocab 0..<\(s.vocabPad)")
            }
        }
        guard position + tokens.count <= maxContext else {
            throw AntKernelsError.format("position \(position) + \(tokens.count) exceeds context \(maxContext)")
        }
        var hBatch = [Float](repeating: 0, count: tokens.count * W)
        hBatch.withUnsafeMutableBufferPointer { hp in
            for (t, tok) in tokens.enumerated() {
                fillEmbedding(tok, into: hp.baseAddress! + t * W)
            }
        }
        let st: Int32 = hBatch.withUnsafeBufferPointer { hp in
            al_ink_prefill_batch(handle, hp.baseAddress!, Int32(tokens.count))
        }
        guard st == AG_OK else { throw AntKernelsError.format("Inkling Vulkan prefill failed (\(st))") }
    }

    public func generate(prompt: [Int], maxTokens: Int, sampling: Sampling = .greedy, stop: Set<Int>? = nil,
                         resetCache: Bool = true, onToken: ((Int) -> Bool)? = nil) throws -> Generation {
        guard !prompt.isEmpty else { throw AntKernelsError.format("an empty prompt") }
        let basePos = resetCache ? 0 : position
        guard maxTokens >= 0, basePos + prompt.count + maxTokens <= maxContext else {
            throw AntKernelsError.format("\(basePos + prompt.count) prompt tokens + \(maxTokens) decode exceeds context \(maxContext)")
        }
        if resetCache { reset() }
        let stops = stop ?? [weights.shape.eos]
        var out: [Int] = [], stopped = false

        // With the draft head on, every forward also feeds its context. It is on only where this model speculates,
        // and then on every turn, prefill only ones included, so the next turn drafts from the whole conversation.
        // Off, decoding takes the plain path.
        let hasMtp = al_ink_has_mtp(handle) != 0
        let headWorks = sampling == .greedy || al_ink_mtp_sampled_ok(handle) != 0
        let keepHead = hasMtp && speculative && headWorks && !mtpMultimodalStale
        let useMtp = keepHead && maxTokens > 1
        al_ink_mtp_set_enabled(handle, keepHead ? 1 : 0)
        lastSpeculationStats = nil

        let t0 = ant_now()
        let runBody: () throws -> Generation = {
            if prompt.count > 1 {
                try self.prefillBatch(Array(prompt.dropLast()))
            }
            if case .greedy = sampling {
                var next = try self.stepGreedy(tokenId: prompt.last!, computeLogits: true)
                let t1 = ant_now()
                if useMtp {
                    var candG = self.buildMtpShortlist(prompt: prompt)
                    var candSet = Set(candG)
                    let vocabUnpad = self.weights.shape.vocabUnpad
                    if next >= 0 && next < vocabUnpad {
                        let g = UInt32(next / 4)
                        if candSet.insert(g).inserted { candG.append(g) }
                    }
                    candG.withUnsafeBufferPointer { cp in
                        _ = al_ink_mtp_set_shortlist(self.handle, cp.baseAddress, Int32(cp.count))
                    }
                    let mtpK = 3
                    var stepOut = [Int32](repeating: 0, count: 8)
                    while out.count < maxTokens {
                        if stops.contains(next) { stopped = true; break }
                        out.append(next)
                        if let onToken, !onToken(next) { break }
                        if out.count == maxTokens { break }
                        let rem = maxTokens - out.count
                        let curK = min(mtpK, rem - 1, self.maxContext - self.position - 1)
                        if curK <= 0 {
                            // A token decoded plainly at the end of the context joins the draft shortlist.
                            if next >= 0 && next < vocabUnpad && candSet.insert(UInt32(next / 4)).inserted {
                                candG.append(UInt32(next / 4))
                                candG.withUnsafeBufferPointer { cp in
                                    _ = al_ink_mtp_set_shortlist(self.handle, cp.baseAddress, Int32(cp.count))
                                }
                            }
                            next = try self.stepGreedy(tokenId: next, computeLogits: true)
                            continue
                        }
                        var emitted: Int32 = 0
                        var accepted: Int32 = 0
                        let st: Int32 = stepOut.withUnsafeMutableBufferPointer { sp in
                            al_ink_mtp_step(self.handle, Int32(next), Int32(curK), sp.baseAddress, &emitted, &accepted, nil, nil)
                        }
                        guard st == AG_OK else { throw AntKernelsError.format("Inkling Vulkan MTP step failed (\(st))") }
                        let m = Int(emitted)
                        self.recordRound(drafted: curK, accepted: Int(accepted))
                        var hitStop = false
                        var keepM = m
                        var addedCand = false
                        for j in 0..<(m - 1) {
                            let tok = Int(stepOut[j])
                            if tok >= 0 && tok < vocabUnpad {
                                let g = UInt32(tok / 4)
                                if candSet.insert(g).inserted { candG.append(g); addedCand = true }
                            }
                            if stops.contains(tok) { stopped = true; hitStop = true; keepM = j + 1; break }
                            out.append(tok)
                            if let onToken, !onToken(tok) { hitStop = true; keepM = j + 1; break }
                            if out.count == maxTokens { hitStop = true; keepM = j + 1; break }
                        }
                        if hitStop {
                            al_ink_mtp_trim(self.handle, Int32(keepM))
                            break
                        }
                        next = Int(stepOut[m - 1])
                        if next >= 0 && next < vocabUnpad {
                            let g = UInt32(next / 4)
                            if candSet.insert(g).inserted { candG.append(g); addedCand = true }
                        }
                        if addedCand {
                            candG.withUnsafeBufferPointer { cp in
                                _ = al_ink_mtp_set_shortlist(self.handle, cp.baseAddress, Int32(cp.count))
                            }
                        }
                    }
                    _ = al_ink_mtp_flush(self.handle)
                } else {
                    while out.count < maxTokens {
                        if stops.contains(next) { stopped = true; break }
                        out.append(next)
                        if let onToken, !onToken(next) { break }
                        if out.count == maxTokens { break }
                        next = try self.stepGreedy(tokenId: next, computeLogits: true)
                    }
                }
                return Generation(tokens: out, stopped: stopped, promptTokens: prompt.count,
                                  prefillSeconds: t1 - t0, decodeSeconds: ant_now() - t1)
            } else {
                var picker = Picker(sampling)
                var logits = try self.step(tokenId: prompt.last!, computeLogits: true)
                let t1 = ant_now()
                let poison = self.nonFiniteStepForTesting
                func pickPlain() throws -> Int {
                    guard logits.withUnsafeBufferPointer({ pickable($0, step: out.count, poison: poison) }) else {
                        throw NonFiniteLogits(step: out.count)
                    }
                    return logits.withUnsafeBufferPointer { picker.pick($0) }
                }
                guard maxTokens > 0 else {
                    return Generation(tokens: out, stopped: false, promptTokens: prompt.count,
                                      prefillSeconds: t1 - t0, decodeSeconds: ant_now() - t1)
                }
                var next = try pickPlain()
                let vocabUnpad = self.weights.shape.vocabUnpad
                var speculate = useMtp
                var candG: [UInt32] = [], candSet = Set<UInt32>()
                func addCandidate(_ tok: Int) -> Bool {
                    guard tok >= 0 && tok < vocabUnpad else { return false }
                    let g = UInt32(tok / 4)
                    guard candSet.insert(g).inserted else { return false }
                    candG.append(g)
                    return true
                }
                func sendShortlist() {
                    candG.withUnsafeBufferPointer { cp in
                        _ = al_ink_mtp_set_shortlist(self.handle, cp.baseAddress, Int32(cp.count))
                    }
                }
                if speculate {
                    candG = self.buildMtpShortlist(prompt: prompt)
                    candSet = Set(candG)
                    _ = addCandidate(next)
                    sendShortlist()
                }
                let mtpK = 3
                var drafts = [Int32](repeating: 0, count: 8)
                // Whether `next` still has to be written: a round writes its own picks, the last one included.
                var unwritten = true
                while true {
                    if unwritten {
                        if stops.contains(next) { stopped = true; break }
                        out.append(next)
                        if let onToken, !onToken(next) { break }
                        if out.count == maxTokens { break }
                    }
                    unwritten = true
                    let curK = min(mtpK, maxTokens - out.count - 1, self.maxContext - self.position - 1)
                    var verified: (k: Int, logits: UnsafePointer<Float>, stride: Int)?
                    if speculate && curK > 0 {
                        var kOut: Int32 = 0, stride: Int32 = 0
                        var lp: UnsafePointer<Float>?
                        let st = drafts.withUnsafeMutableBufferPointer { dp in
                            al_ink_mtp_verify_logits(self.handle, Int32(next), Int32(curK), dp.baseAddress, &kOut, &lp, &stride)
                        }
                        if st == AG_UNSUPPORTED {
                            speculate = false
                        } else {
                            guard st == AG_OK, let lp else {
                                throw AntKernelsError.format("Inkling Vulkan MTP verify failed (\(st))")
                            }
                            verified = (Int(kOut), lp, Int(stride))
                        }
                    }
                    guard let verified else {
                        // A token decoded plainly (at the end of the context, or after the GPU turned the draft
                        // head's verify down) joins the draft shortlist.
                        if speculate && addCandidate(next) { sendShortlist() }
                        logits = try self.step(tokenId: next, computeLogits: true)
                        next = try pickPlain()
                        continue
                    }
                    // Pick at each verified position in order; a pick equal to the next draft accepts it.
                    let anchor = next, written = out.count
                    let walk = SampledDraftWalk.chain(
                        count: verified.k + 1, drafted: { $0 == 0 ? anchor : Int(drafts[$0 - 1]) }, written: out.count,
                        picker: &picker, poison: poison,
                        logits: { UnsafeBufferPointer(start: verified.logits + $0 * verified.stride, count: vocabUnpad) },
                        emit: { tok in
                            if stops.contains(tok) { stopped = true; return false }
                            out.append(tok)
                            if let onToken, !onToken(tok) { return false }
                            return out.count < maxTokens
                        })
                    let m = walk.nodes.count
                    guard al_ink_mtp_accept(self.handle, Int32(m)) == AG_OK else {
                        throw AntKernelsError.format("Inkling Vulkan MTP accept failed")
                    }
                    self.recordRound(drafted: verified.k, accepted: m - 1)
                    // A verified position's logits were not finite: the cache holds what plain decoding has fed when
                    // it throws.
                    if let step = walk.nonFiniteStep {
                        _ = al_ink_mtp_flush(self.handle)
                        throw NonFiniteLogits(step: step)
                    }
                    if walk.ended { break }
                    var added = false
                    for tok in out[written...] { added = addCandidate(tok) || added }
                    if added { sendShortlist() }
                    next = walk.last
                    unwritten = false
                }
                _ = al_ink_mtp_flush(self.handle)
                return Generation(tokens: out, stopped: stopped, promptTokens: prompt.count,
                                  prefillSeconds: t1 - t0, decodeSeconds: ant_now() - t1)
            }
        }
        if hostUnembed || hasCPUMoE {
            return try cpuHelper.pool.withCaller(runBody)
        }
        return try runBody()
    }

    /// Multimodal generation: normalizes text embeddings with `embed_norm` on host, interleaves raw post-norm
    /// visual embeddings via `al_ink_prefill_batch_normed` / `al_ink_step_normed`, then decodes on Vulkan GPU.
    public func generate(
        multimodal input: AntLLMMultimodalInput,
        maxTokens: Int,
        sampling: Sampling = .greedy,
        stop: Set<Int>? = nil,
        resetCache: Bool = true,
        onToken: ((Int) -> Bool)? = nil
    ) throws -> Generation {
        if input.spans.isEmpty {
            return try generate(prompt: input.tokens, maxTokens: maxTokens, sampling: sampling,
                                stop: stop, resetCache: resetCache, onToken: onToken)
        }
        let s = weights.shape
        let W = s.width
        let tokens = input.tokens
        guard !tokens.isEmpty else { throw AntKernelsError.format("an empty prompt") }
        let basePos = resetCache ? 0 : position
        guard maxTokens >= 0, basePos + tokens.count + maxTokens <= maxContext else {
            throw AntKernelsError.format("\(basePos + tokens.count) prompt tokens + \(maxTokens) decode exceeds context \(maxContext)")
        }
        for tok in tokens where tok < 0 || tok >= s.vocabPad {
            throw AntKernelsError.format("token \(tok) outside vocab 0..<\(s.vocabPad)")
        }
        let lookup = try antBuildMultimodalSpanLookup(input, width: W)
        if resetCache { reset() }
        mtpMultimodalStale = true
        al_ink_mtp_set_enabled(handle, 0)
        lastSpeculationStats = nil
        let stops = stop ?? [s.eos]
        var picker = Picker(sampling)
        var out: [Int] = [], stopped = false

        var hBatch = [Float](repeating: 0, count: tokens.count * W)
        let normW = weights.embedNorm
        let eps = weights.rmsEps
        hBatch.withUnsafeMutableBufferPointer { hp in
            for (t, tok) in tokens.enumerated() {
                let row = hp.baseAddress! + t * W
                if let hit = lookup[t] {
                    let sp = input.spans[hit.spanIndex]
                    sp.embeddings.withUnsafeBufferPointer { ep in
                        _ = memcpy(row, ep.baseAddress! + hit.rowInSpan * W, W * 4)
                    }
                } else {
                    fillEmbedding(tok, into: row)
                    var ss: Float = 0
                    for d in 0..<W { ss = fmaf(row[d], row[d], ss) }
                    let inv = 1.0 / sqrtf(ss / Float(W) + eps)
                    for d in 0..<W { row[d] = row[d] * inv * normW[d] }
                }
            }
        }

        let runBody: () throws -> Generation = {
            let t0 = ant_now()
            if tokens.count > 1 {
                let st: Int32 = hBatch.withUnsafeBufferPointer { hp in
                    al_ink_prefill_batch_normed(self.handle, hp.baseAddress!, Int32(tokens.count - 1))
                }
                guard st == AG_OK else { throw AntKernelsError.format("Inkling Vulkan multimodal prefill failed (\(st))") }
            }
            let lastOffset = (tokens.count - 1) * W
            var next = 0
            if self.hostUnembed {
                let st: Int32 = hBatch.withUnsafeBufferPointer { hp in
                    self.cpuHelper.hiddenBuf.withUnsafeMutableBufferPointer { op in
                        al_ink_step_hidden_normed(self.handle, hp.baseAddress! + lastOffset, op.baseAddress!)
                    }
                }
                guard st == AG_OK else { throw AntKernelsError.format("Inkling Vulkan multimodal step failed (\(st))") }
                if case .greedy = sampling {
                    next = self.cpuHelper.computeUnembedGreedy(hidden: self.cpuHelper.hiddenBuf)
                } else {
                    let logits = self.cpuHelper.computeUnembed(hidden: self.cpuHelper.hiddenBuf, applySoftcap: true)
                    guard logits.withUnsafeBufferPointer({ pickable($0, step: 0, poison: self.nonFiniteStepForTesting) }) else {
                        throw NonFiniteLogits(step: 0)
                    }
                    next = logits.withUnsafeBufferPointer { picker.pick($0) }
                }
            } else if case .greedy = sampling {
                var tok32: Int32 = 0
                let st: Int32 = hBatch.withUnsafeBufferPointer { hp in
                    al_ink_step_normed(self.handle, hp.baseAddress! + lastOffset, 1, nil, &tok32)
                }
                guard st == AG_OK else { throw AntKernelsError.format("Inkling Vulkan multimodal step failed (\(st))") }
                next = Int(tok32)
            } else {
                var logits = [Float](repeating: 0, count: s.vocabUnpad)
                let st: Int32 = hBatch.withUnsafeBufferPointer { hp in
                    logits.withUnsafeMutableBufferPointer { lp in
                        al_ink_step_normed(self.handle, hp.baseAddress! + lastOffset, 1, lp.baseAddress!, nil)
                    }
                }
                guard st == AG_OK else { throw AntKernelsError.format("Inkling Vulkan multimodal step failed (\(st))") }
                guard logits.withUnsafeBufferPointer({ pickable($0, step: 0, poison: self.nonFiniteStepForTesting) }) else {
                    throw NonFiniteLogits(step: 0)
                }
                next = logits.withUnsafeBufferPointer { picker.pick($0) }
            }
            let t1 = ant_now()
            while out.count < maxTokens {
                if stops.contains(next) { stopped = true; break }
                out.append(next)
                if let onToken, !onToken(next) { break }
                if out.count == maxTokens { break }
                if case .greedy = sampling {
                    next = try self.stepGreedy(tokenId: next, computeLogits: true)
                } else {
                    let logits = try self.step(tokenId: next, computeLogits: true)
                    guard logits.withUnsafeBufferPointer({ pickable($0, step: out.count, poison: self.nonFiniteStepForTesting) }) else {
                        throw NonFiniteLogits(step: out.count)
                    }
                    next = logits.withUnsafeBufferPointer { picker.pick($0) }
                }
            }
            return Generation(tokens: out, stopped: stopped, promptTokens: tokens.count,
                              prefillSeconds: t1 - t0, decodeSeconds: ant_now() - t1)
        }
        if hostUnembed || hasCPUMoE {
            return try cpuHelper.pool.withCaller(runBody)
        }
        return try runBody()
    }
}
#endif
