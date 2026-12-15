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
        let ly = full.layers[i]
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

    public var position: Int { Int(al_hyb_position(handle)) }

    private static func makeMatDesc(_ m: AntLLMMatrix) throws -> al_hyb_mat_desc {
        try m.validateVulkanOuterScaleSupported()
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

    private static var emptyMatDesc: al_hyb_mat_desc {
        al_hyb_mat_desc(kind: 0, rows: 0, cols: 0, codes: nil, codes_bytes: 0,
                        scales: nil, scales_bytes: 0, high: nil, high_bytes: 0)
    }

    public init(path: String, context: Int = 2048, deviceIndex: Int = -1) throws {
        let w = try HybridWeights(path: path)
        guard let full = w.full else {
            throw AntKernelsError.format("\(path) is missing Hybrid layer weights")
        }
        self.weights = w
        self.full = full
        let s = w.shape
        let ctx = min(max(1, context), s.maxPositions)
        self.maxContext = ctx
        self.mctx0 = s.eos
        self.mctx1 = s.eos

        let layerDescs: [al_hyb_layer_desc] = try full.layers.map { ly in
            try al_hyb_layer_desc(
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
                router: Self.makeMatDesc(ly.router),
                experts_up: Self.makeMatDesc(ly.expertsUp),
                experts_down: Self.makeMatDesc(ly.expertsDown),
                shared_up: Self.makeMatDesc(ly.sharedUp),
                shared_down: Self.makeMatDesc(ly.sharedDown),
                shared_gate: ly.sharedGate
            )
        }

        let mixDownDesc = try Self.makeMatDesc(full.mixDown)
        let mixUpDesc = try Self.makeMatDesc(full.mixUp)
        let pleKeyDesc = try Self.makeMatDesc(full.pleKey)
        let pleValueDesc = try Self.makeMatDesc(full.pleValue)
        let headDesc = try Self.makeMatDesc(w.head)

        let helper = HybridVulkanCPUHelper(weights: w, full: full)
        var code: Int32 = 0
        var err = [CChar](repeating: 0, count: 256)
        let h: OpaquePointer? = layerDescs.withUnsafeBufferPointer { lbp in
            var desc = al_hyb_desc(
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
                mix_down: mixDownDesc,
                mix_up: mixUpDesc,
                ple_key: pleKeyDesc,
                ple_value: pleValueDesc,
                head: headDesc,
                layer_descs: lbp.baseAddress,
                cpu_moe_cb: hybCPUMoECallback,
                cpu_moe_ctx: Unmanaged.passUnretained(helper).toOpaque()
            )
            return al_hyb_open(Int32(deviceIndex), &desc, &code, &err, Int32(err.count))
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
        self.deviceName = String(cString: al_hyb_device_name(handle))
        self.hBuf = [Float](repeating: 0, count: s.width)
        self.ngBuf = [Float](repeating: 0, count: max(1, s.ngramHeads * s.ngramDim))
    }

    deinit {
        al_hyb_close(handle)
    }

    public func reset() {
        mctx0 = weights.shape.eos
        mctx1 = weights.shape.eos
        al_hyb_reset(handle)
    }

    private func fillTokenInputs(_ tokenId: Int, hOut: UnsafeMutablePointer<Float>, ngOut: UnsafeMutablePointer<Float>) {
        let s = weights.shape
        var embC = full.embed.cMat()
        ant_llm_dequant_row(&embC, Int32(tokenId), hOut)

        let s0 = Int64(tokenId), s1 = Int64(mctx1)
        let s2 = (s1 == Int64(s.eos)) ? Int64(s.eos) : Int64(mctx0)
        mctx0 = Int(s1)
        mctx1 = tokenId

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
        let stops = stop ?? [weights.shape.eos]
        var out: [Int] = [], stopped = false

        let t0 = ant_now()
        let runBody: () throws -> Generation = {
            if prompt.count > 1 {
                try self.prefillBatch(Array(prompt.dropLast()))
            }
            if case .greedy = sampling {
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
                    guard logits.allSatisfy({ $0.isFinite }) else { throw NonFiniteLogits(step: out.count) }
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
}
#endif
