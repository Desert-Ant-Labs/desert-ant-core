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

private final class DiffusionGemmaVulkanCPUHelper: @unchecked Sendable {
    let weights: DiffusionGemmaWeights
    let pool: Pool
    var softEmbBuf: [Float]
    var headBlockLogits: [Float]
    var xqBuf: [Int8]
    var xsBuf: [Float]
    let headBlockTokens = 16
    let scTopMax = 512

    init(weights: DiffusionGemmaWeights, threads: Int = 0) {
        self.weights = weights
        let s = weights.shape
        let n = threads > 0 ? threads : max(1, Int(ant_cpu_big_cores()))
        self.pool = Pool(threads: n)
        self.softEmbBuf = [Float](repeating: 0, count: s.canvasLength * s.width)
        self.headBlockLogits = [Float](repeating: 0, count: min(s.canvasLength, headBlockTokens) * s.vocab)
        let np = (headBlockTokens + 1) / 2
        let nTiles = (np + 3) / 4
        self.xqBuf = [Int8](repeating: 0, count: max(headBlockTokens * s.width, nTiles * (s.width / 32) * 256))
        self.xsBuf = [Float](repeating: 0, count: max(headBlockTokens * max(1, s.width / 32), nTiles * (s.width / 32) * 8))
    }

    @inline(__always)
    private static func hashU01(_ seed: UInt64, _ t: Int, _ v: Int) -> Float {
        var x = seed ^ (UInt64(t) &* 0x9E37_79B9_7F4A_7C15) ^ (UInt64(v) &* 0xBF58_476D_1CE4_E5B9)
        x ^= x >> 30
        x = x &* 0xBF58_476D_1CE4_E5B9
        x ^= x >> 27
        x = x &* 0x94D0_49BB_1331_11EB
        x ^= x >> 31
        let u = Float((x >> 40) & 0x00FF_FFFF) * (1.0 / 16777216.0)
        return max(1e-7, min(1.0 - 1e-7, u))
    }

    func runMoE(layer i: Int, tokens T: Int,
                hn2: UnsafePointer<Float>, topIdx: UnsafePointer<Int32>,
                moeOut: UnsafeMutablePointer<Float>) {
        let s = weights.shape
        let ly = weights.layers[i]
        let W = s.width
        let moeFF = s.moeFF
        let E = s.experts
        let K = s.topK

        var expertBuckets = [[(tok: Int, slot: Int)]](repeating: [], count: E)
        for t in 0..<T {
            for k in 0..<K {
                let eid = Int(topIdx[t * K + k])
                if eid >= 0 && eid < E {
                    expertBuckets[eid].append((t, k))
                }
            }
        }
        var activeExperts: [Int] = []
        activeExperts.reserveCapacity(min(E, T * K))
        for e in 0..<E where !expertBuckets[e].isEmpty {
            activeExperts.append(e)
        }
        if activeExperts.isEmpty { return }

        let runChunk: (Int, Int) -> Void = { a, b in
            var maxCnt = 1
            for idx in a..<b {
                let c = expertBuckets[activeExperts[idx]].count
                if c > maxCnt { maxCnt = c }
            }
            let np = (maxCnt + 1) / 2
            let nTiles = (np + 3) / 4
            let maxCols = max(W, moeFF)
            var locIn = [Float](repeating: 0, count: maxCnt * W)
            var locGU = [Float](repeating: 0, count: maxCnt * 2 * moeFF)
            var locAct = [Float](repeating: 0, count: maxCnt * moeFF)
            var locOut = [Float](repeating: 0, count: maxCnt * W)
            var locXq = [Int8](repeating: 0, count: max(maxCnt * maxCols, nTiles * (maxCols / 32) * 256))
            var locXs = [Float](repeating: 0, count: max(maxCnt * max(1, maxCols / 32), nTiles * (maxCols / 32) * 8))

            locIn.withUnsafeMutableBufferPointer { inP in
                locGU.withUnsafeMutableBufferPointer { guP in
                    locAct.withUnsafeMutableBufferPointer { actP in
                        locOut.withUnsafeMutableBufferPointer { outP in
                            locXq.withUnsafeMutableBufferPointer { xqP in
                                locXs.withUnsafeMutableBufferPointer { xsP in
                                    for idx in a..<b {
                                        let eid = activeExperts[idx]
                                        let pairs = expertBuckets[eid]
                                        let cnt = pairs.count
                                        for m in 0..<cnt {
                                            let tok = pairs[m].tok
                                            (inP.baseAddress! + m * W).update(from: hn2 + tok * W, count: W)
                                        }
                                        var guMat = ly.expertsGateUp.slice(rowStart: eid * 2 * moeFF, rows: 2 * moeFF, expertIndex: eid)
                                        ant_llm_quant_x(inP.baseAddress!, Int32(cnt), Int32(W), xqP.baseAddress!, xsP.baseAddress!)
                                        ant_llm_matmul_rows_q8x(&guMat, inP.baseAddress!, xqP.baseAddress!, xsP.baseAddress!,
                                                                Int32(cnt), guP.baseAddress!, Int32(2 * moeFF), 0, Int32(2 * moeFF), 0)
                                        ant_llm_geglu(guP.baseAddress!, actP.baseAddress!, Int32(cnt), Int32(moeFF))

                                        var dnMat = ly.expertsDown.slice(rowStart: eid * W, rows: W, expertIndex: eid)
                                        ant_llm_quant_x(actP.baseAddress!, Int32(cnt), Int32(moeFF), xqP.baseAddress!, xsP.baseAddress!)
                                        ant_llm_matmul_rows_q8x(&dnMat, actP.baseAddress!, xqP.baseAddress!, xsP.baseAddress!,
                                                                Int32(cnt), outP.baseAddress!, Int32(W), 0, Int32(W), 0)

                                        for m in 0..<cnt {
                                            let (tok, slot) = pairs[m]
                                            (moeOut + (tok * K + slot) * W).update(from: outP.baseAddress! + m * W, count: W)
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        if pool.threads == 1 || activeExperts.count <= 1 {
            runChunk(0, activeExperts.count)
        } else {
            pool.parallelFor(activeExperts.count, runChunk)
        }
    }

    func computeHeadAndSample(
        hn: [Float],
        T: Int,
        temperature: Float,
        rngSeed: UInt64,
        computeNextSoftEmbed: Bool,
        materializeLogits: Bool,
        lastLogits: inout [Float]
    ) -> (argmax: [Int], sampled: [Int], entropies: [Float]) {
        let s = weights.shape
        let W = s.width
        let V = s.vocab
        let softcap = weights.softcap
        let invSoftcap: Float = softcap > 0 ? (1.0 / softcap) : 0
        let invTemp: Float = 1.0 / max(temperature, 1e-4)
        let embScale = weights.embedScale
        let headBase = weights.head.cMat()
        let scTop = scTopMax

        var argmax = [Int](repeating: 0, count: T)
        var sampled = [Int](repeating: 0, count: T)
        var entropies = [Float](repeating: 0, count: T)
        if materializeLogits && lastLogits.count < T * V {
            lastLogits = [Float](repeating: 0, count: T * V)
        }

        pool.withCaller(pinned: true, always: true) {
            var t0 = 0
            while t0 < T {
                let tb = min(headBlockTokens, T - t0)
                hn.withUnsafeBufferPointer { hnp in
                    headBlockLogits.withUnsafeMutableBufferPointer { lp in
                        xqBuf.withUnsafeMutableBufferPointer { xqp in
                            xsBuf.withUnsafeMutableBufferPointer { xsp in
                                let xPtr = hnp.baseAddress! + t0 * W
                                ant_llm_quant_x(xPtr, Int32(tb), Int32(W), xqp.baseAddress!, xsp.baseAddress!)
                                let align = 32
                                let slices = (V + align - 1) / align
                                pool.parallelFor(slices) { a, b in
                                    let r0 = a * align
                                    let r1 = min(V, b * align)
                                    if r0 < r1 {
                                        var local = headBase
                                        ant_llm_matmul_rows_q8x(&local, xPtr, xqp.baseAddress!, xsp.baseAddress!,
                                                                Int32(tb), lp.baseAddress!, Int32(V), Int32(r0), Int32(r1), 0)
                                    }
                                }
                            }
                        }
                    }
                }

                headBlockLogits.withUnsafeMutableBufferPointer { lp in
                    argmax.withUnsafeMutableBufferPointer { ap in
                        sampled.withUnsafeMutableBufferPointer { sp in
                            entropies.withUnsafeMutableBufferPointer { ep in
                                softEmbBuf.withUnsafeMutableBufferPointer { sep in
                                    let logBase = lp.baseAddress!
                                    let aBase = ap.baseAddress!
                                    let sBase = sp.baseAddress!
                                    let eBase = ep.baseAddress!
                                    let seBase = sep.baseAddress!
                                    let processTok: (Int, Int) -> Void = { a, b in
                                        var rowEmb = computeNextSoftEmbed ? [Float](repeating: 0, count: W) : []
                                        var scIdx = computeNextSoftEmbed ? [Int](repeating: 0, count: scTop) : []
                                        var scProb = computeNextSoftEmbed ? [Float](repeating: 0, count: scTop) : []
                                        var localHead = headBase
                                        for localT in a..<b {
                                            let tokIdx = t0 + localT
                                            let row = logBase + localT * V
                                            var bestV: Float = -.infinity
                                            var bestG: Float = -.infinity
                                            var bestI = 0
                                            var bestGI = 0
                                            for v in 0..<V {
                                                var x = row[v]
                                                if softcap > 0 {
                                                    let c = max(-15.0, min(15.0, x * invSoftcap))
                                                    x = tanhf(c) * softcap
                                                }
                                                x *= invTemp
                                                row[v] = x
                                                if x > bestV { bestV = x; bestI = v }
                                                let u = Self.hashU01(rngSeed, tokIdx, v)
                                                let g = x - logf(-logf(u))
                                                if g > bestG { bestG = g; bestGI = v }
                                            }
                                            aBase[tokIdx] = bestI
                                            sBase[tokIdx] = bestGI

                                            var sumE: Double = 0
                                            var sumED: Double = 0
                                            var cnt = 0
                                            if computeNextSoftEmbed {
                                                scIdx[0] = bestI
                                                scProb[0] = 1.0
                                                cnt = 1
                                            }
                                            for v in 0..<V {
                                                let d = row[v] - bestV
                                                let e = expf(d)
                                                sumE += Double(e)
                                                sumED += Double(e) * Double(d)
                                                if computeNextSoftEmbed && v != bestI && d > -6.0 && cnt < scTop {
                                                    scIdx[cnt] = v
                                                    scProb[cnt] = e
                                                    cnt += 1
                                                }
                                            }
                                            let Z = Float(sumE)
                                            let totED = Float(sumED)
                                            eBase[tokIdx] = max(0.0, logf(Z) - totED / Z)

                                            if computeNextSoftEmbed {
                                                var subSum: Float = 0
                                                for k in 0..<cnt { subSum += scProb[k] }
                                                let invSub = subSum > 0 ? (1.0 / subSum) : 1.0
                                                let dst = seBase + tokIdx * W
                                                for j in 0..<W { dst[j] = 0 }
                                                rowEmb.withUnsafeMutableBufferPointer { rep in
                                                    let rPtr = rep.baseAddress!
                                                    for k in 0..<cnt {
                                                        let pk = scProb[k] * invSub * embScale
                                                        ant_llm_dequant_row(&localHead, Int32(scIdx[k]), rPtr)
                                                        for j in 0..<W { dst[j] = fmaf(pk, rPtr[j], dst[j]) }
                                                    }
                                                }
                                            }
                                        }
                                    }
                                    if pool.threads == 1 || tb < 2 {
                                        processTok(0, tb)
                                    } else {
                                        pool.parallelFor(tb, processTok)
                                    }
                                }
                            }
                        }
                    }
                }

                if materializeLogits {
                    headBlockLogits.withUnsafeBufferPointer { lp in
                        lastLogits.withUnsafeMutableBufferPointer { dst in
                            (dst.baseAddress! + t0 * V).update(from: lp.baseAddress!, count: tb * V)
                        }
                    }
                }
                t0 += tb
            }
        }
        return (argmax, sampled, entropies)
    }
}

private func dgCPUMoECallback(_ ctx: UnsafeMutableRawPointer?, _ layer: Int32, _ tokens: Int32,
                              _ hn2: UnsafePointer<Float>?, _ topIdx: UnsafePointer<Int32>?,
                              _ moeOut: UnsafeMutablePointer<Float>?) {
    guard let ctx, let hn2, let topIdx, let moeOut else { return }
    let helper = Unmanaged<DiffusionGemmaVulkanCPUHelper>.fromOpaque(ctx).takeUnretainedValue()
    helper.runMoE(layer: Int(layer), tokens: Int(tokens), hn2: hn2, topIdx: topIdx, moeOut: moeOut)
}

public final class DiffusionGemmaVulkanModel: @unchecked Sendable {
    public let weights: DiffusionGemmaWeights
    public let deviceName: String
    public let maxContext: Int
    public let hostHead: Bool
    public let cpuMoELayers: Int
    public private(set) var lastDiffusionStats: DiffusionGemmaStats? = nil

    private let handle: OpaquePointer
    private let cpuHelper: DiffusionGemmaVulkanCPUHelper
    private var embBuf: [Float]
    private var hostHnBuf: [Float] = []
    private var lastLogits: [Float] = []

    public var position: Int { Int(al_dg_position(handle)) }
    public var kvCapacity: Int { Int(al_dg_kv_capacity(handle)) }

    /// al_dg_open takes every matrix here, the experts too.
    private static func makeMatDesc(_ m: AntLLMMatrix) throws -> al_dg_mat_desc {
        try m.requireVulkanReadable(by: "DiffusionGemma")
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
        return al_dg_mat_desc(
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

    public init(path: String, context maxCtx: Int = 2048, deviceIndex: Int = -1, threads: Int = 0) throws {
        let w = try DiffusionGemmaWeights(path: path)
        self.weights = w
        let s = w.shape
        let clampedCtx = min(max(max(128, s.canvasLength * 2), maxCtx), s.maxPositions)
        self.maxContext = clampedCtx

        let layerDescs: [al_dg_layer_desc] = try w.layers.map { ly in
            try al_dg_layer_desc(
                is_global: ly.isGlobal ? 1 : 0,
                head_dim: Int32(ly.headDim),
                kv_heads: Int32(ly.kvHeads),
                scalar: ly.scalar,
                in_norm: ly.inNorm,
                post_att_norm: ly.postAttNorm,
                pre_ff_norm: ly.preFFNorm,
                post_ff_norm_1: ly.postFFNorm1,
                pre_ff_norm_2: ly.preFFNorm2,
                post_ff_norm_2: ly.postFFNorm2,
                post_ff_norm: ly.postFFNorm,
                q_norm: ly.qNorm,
                k_norm: ly.kNorm,
                router_scale: ly.routerScale,
                router_per_expert_scale: ly.routerPerExpertScale,
                qkv: Self.makeMatDesc(ly.qkv),
                o: Self.makeMatDesc(ly.o),
                mlp_gate_up: Self.makeMatDesc(ly.mlpGateUp),
                mlp_down: Self.makeMatDesc(ly.mlpDown),
                router_proj: Self.makeMatDesc(ly.routerProj),
                experts_gate_up: Self.makeMatDesc(ly.expertsGateUp),
                experts_down: Self.makeMatDesc(ly.expertsDown)
            )
        }

        let headDesc = try Self.makeMatDesc(w.head)
        let scGateUpDesc = try Self.makeMatDesc(w.scGateUp), scDownDesc = try Self.makeMatDesc(w.scDown)
        let helper = DiffusionGemmaVulkanCPUHelper(weights: w, threads: threads)
        var code: Int32 = 0
        var err = [CChar](repeating: 0, count: 256)
        let h: OpaquePointer? = layerDescs.withUnsafeBufferPointer { lbp in
            var desc = al_dg_desc(
                layers: Int32(s.layers),
                width: Int32(s.width),
                vocab: Int32(s.vocab),
                max_ctx: Int32(clampedCtx),
                heads: Int32(s.heads),
                slide_kv_heads: Int32(s.slideKVHeads),
                full_kv_heads: Int32(s.fullKVHeads),
                slide_head_dim: Int32(s.slideHeadDim),
                full_head_dim: Int32(s.fullHeadDim),
                shared_ff: Int32(s.sharedFF),
                moe_ff: Int32(s.moeFF),
                experts: Int32(s.experts),
                top_k: Int32(s.topK),
                slide_window: Int32(s.slideWindow),
                canvas_length: Int32(s.canvasLength),
                eps: w.eps,
                softcap: w.softcap,
                embed_scale: w.embedScale,
                inv_slide: w.invSlide,
                inv_global: w.invGlobal,
                final_norm: w.finalNorm,
                sc_pre_norm: w.scPreNorm,
                head: headDesc,
                sc_gate_up: scGateUpDesc,
                sc_down: scDownDesc,
                layer_descs: lbp.baseAddress,
                cpu_moe_cb: dgCPUMoECallback,
                cpu_moe_ctx: Unmanaged.passUnretained(helper).toOpaque()
            )
            return al_dg_open(Int32(deviceIndex), &desc, &code, &err, Int32(err.count))
        }
        guard let handle = h else {
            let msg = err.withUnsafeBufferPointer { buf -> String in
                let len = buf.firstIndex(of: 0) ?? buf.count
                return String(decoding: buf.prefix(len).map { UInt8(bitPattern: $0) }, as: UTF8.self)
            }
            throw AntKernelsError.format("DiffusionGemma Vulkan init failed (\(code)): \(msg)")
        }
        self.handle = handle
        self.cpuHelper = helper
        self.deviceName = String(cString: al_dg_device_name(handle))
        self.hostHead = al_dg_host_head(handle) != 0
        self.cpuMoELayers = Int(al_dg_cpu_moe_layers(handle))
        let maxChunk = min(clampedCtx, max(256, s.canvasLength))
        self.embBuf = [Float](repeating: 0, count: maxChunk * s.width)
        if self.hostHead {
            self.hostHnBuf = [Float](repeating: 0, count: s.canvasLength * s.width)
        }
    }

    deinit {
        al_dg_close(handle)
    }

    public func reset() {
        al_dg_reset(handle)
    }

    package func resetKVCapacityForTesting(_ cap: Int) throws {
        guard position == 0 else {
            throw AntKernelsError.format("cannot set test KV capacity when position != 0")
        }
        let st = al_dg_set_kv_capacity_for_testing(handle, Int32(cap))
        guard st == AG_OK else {
            let detail = String(cString: al_dg_last_error(handle))
            let suffix = detail.isEmpty ? "" : ": \(detail)"
            throw AntKernelsError.format("DiffusionGemma Vulkan resetKVCapacityForTesting(\(cap)) failed (\(st))\(suffix)")
        }
    }

    public func rewind(to newPosition: Int) throws {
        var err = [CChar](repeating: 0, count: 256)
        let st = al_dg_rewind(handle, Int32(newPosition), &err, Int32(err.count))
        guard st == AG_OK else {
            let msg = err.withUnsafeBufferPointer { buf -> String in
                let len = buf.firstIndex(of: 0) ?? buf.count
                return String(decoding: buf.prefix(len).map { UInt8(bitPattern: $0) }, as: UTF8.self)
            }
            throw AntKernelsError.format(msg.isEmpty ? "DiffusionGemma Vulkan rewind(\(newPosition)) failed (\(st))" : msg)
        }
    }

    private func fillEmbeddings(_ tokens: ArraySlice<Int>) throws {
        let s = weights.shape
        let W = s.width
        let embScale = weights.embedScale
        let T = tokens.count
        let start = tokens.startIndex
        for t in 0..<T {
            let tok = tokens[start + t]
            guard tok >= 0 && tok < s.vocab else {
                throw AntKernelsError.format("token \(tok) outside vocab 0..<\(s.vocab)")
            }
        }
        if embBuf.count < T * W { embBuf = [Float](repeating: 0, count: T * W) }
        var headC = weights.head.cMat()
        embBuf.withUnsafeMutableBufferPointer { ep in
            let base = ep.baseAddress!
            for t in 0..<T {
                let row = base + t * W
                ant_llm_dequant_row(&headC, Int32(tokens[start + t]), row)
                for j in 0..<W { row[j] *= embScale }
            }
        }
    }

    /// Causal encoder pass: embeds `tokens`, runs all layers causally, writes KV cache, advances `position`.
    public func encode(tokens: [Int]) throws {
        guard !tokens.isEmpty else { return }
        let s = weights.shape
        let maxChunk = min(maxContext, max(256, s.canvasLength))
        var idx = 0
        while idx < tokens.count {
            let end = min(tokens.count, idx + maxChunk)
            let T = end - idx
            guard position + T <= maxContext else {
                throw AntKernelsError.format("position \(position + T) exceeds maxContext \(maxContext)")
            }
            try fillEmbeddings(tokens[idx..<end])
            let st: Int32 = embBuf.withUnsafeBufferPointer { ep in
                al_dg_encode(handle, ep.baseAddress!, Int32(T))
            }
            guard st == AG_OK else {
                let detail = String(cString: al_dg_last_error(handle))
                let suffix = detail.isEmpty ? "" : ": \(detail)"
                throw AntKernelsError.format("DiffusionGemma Vulkan encode failed (\(st))\(suffix)")
            }
            idx = end
        }
    }

    /// Alias for `encode(tokens:)` to match prompt prefill naming.
    public func prefill(tokens: [Int]) throws {
        try encode(tokens: tokens)
    }

    /// Return the normalized final hidden state for verification after `encode` or `denoiseStep`.
    public func readFinalNormedHidden(T: Int) throws -> [Float] {
        let W = weights.shape.width
        var out = [Float](repeating: 0, count: T * W)
        let st: Int32 = out.withUnsafeMutableBufferPointer { op in
            al_dg_read_final_normed_hidden(handle, Int32(T), op.baseAddress!)
        }
        guard st == AG_OK else {
            throw AntKernelsError.format("DiffusionGemma Vulkan readFinalNormedHidden failed (\(st))")
        }
        return out
    }

    /// One bidirectional diffusion denoising step on a canvas of length `<= weights.shape.canvasLength`.
    public func denoiseStep(
        canvas: [Int],
        hasSelfCond: Bool,
        temperature: Float,
        rngSeed: UInt64,
        computeNextSoftEmbed: Bool = true,
        materializeLogits: Bool = false
    ) throws -> (argmax: [Int], sampled: [Int], entropies: [Float]) {
        let s = weights.shape
        let T = canvas.count
        let W = s.width
        let V = s.vocab
        guard T > 0, T <= s.canvasLength else {
            throw AntKernelsError.format("canvas length \(T) must be in 1...\(s.canvasLength)")
        }
        guard position + T <= maxContext else {
            throw AntKernelsError.format("position \(position) + canvas \(T) exceeds maxContext \(maxContext)")
        }
        try fillEmbeddings(canvas[0..<T])

        if hostHead {
            if hostHnBuf.count < T * W { hostHnBuf = [Float](repeating: 0, count: T * W) }
            let st: Int32 = embBuf.withUnsafeBufferPointer { ep in
                cpuHelper.softEmbBuf.withUnsafeBufferPointer { sep in
                    hostHnBuf.withUnsafeMutableBufferPointer { hnp in
                        al_dg_denoise_step(
                            handle, ep.baseAddress!, Int32(T),
                            hasSelfCond ? 1 : 0, hasSelfCond ? sep.baseAddress! : nil,
                            temperature, rngSeed, 0,
                            nil, nil, nil, nil, hnp.baseAddress!
                        )
                    }
                }
            }
            guard st == AG_OK else {
                let detail = String(cString: al_dg_last_error(handle))
                let suffix = detail.isEmpty ? "" : ": \(detail)"
                throw AntKernelsError.format("DiffusionGemma Vulkan denoiseStep (hostHead) failed (\(st))\(suffix)")
            }
            return cpuHelper.computeHeadAndSample(
                hn: hostHnBuf, T: T, temperature: temperature, rngSeed: rngSeed,
                computeNextSoftEmbed: computeNextSoftEmbed,
                materializeLogits: materializeLogits, lastLogits: &lastLogits
            )
        }

        var argmax32 = [Int32](repeating: 0, count: T)
        var sampled32 = [Int32](repeating: 0, count: T)
        var entropies = [Float](repeating: 0, count: T)
        if materializeLogits && lastLogits.count < T * V {
            lastLogits = [Float](repeating: 0, count: T * V)
        }

        let st: Int32 = embBuf.withUnsafeBufferPointer { ep in
            argmax32.withUnsafeMutableBufferPointer { ap in
                sampled32.withUnsafeMutableBufferPointer { sp in
                    entropies.withUnsafeMutableBufferPointer { enp in
                        if materializeLogits {
                            return lastLogits.withUnsafeMutableBufferPointer { lp in
                                al_dg_denoise_step(
                                    handle, ep.baseAddress!, Int32(T),
                                    hasSelfCond ? 1 : 0, nil,
                                    temperature, rngSeed,
                                    computeNextSoftEmbed ? 1 : 0,
                                    ap.baseAddress!, sp.baseAddress!, enp.baseAddress!,
                                    lp.baseAddress!, nil
                                )
                            }
                        } else {
                            return al_dg_denoise_step(
                                handle, ep.baseAddress!, Int32(T),
                                hasSelfCond ? 1 : 0, nil,
                                temperature, rngSeed,
                                computeNextSoftEmbed ? 1 : 0,
                                ap.baseAddress!, sp.baseAddress!, enp.baseAddress!,
                                nil, nil
                            )
                        }
                    }
                }
            }
        }
        guard st == AG_OK else {
            let detail = String(cString: al_dg_last_error(handle))
            let suffix = detail.isEmpty ? "" : ": \(detail)"
            throw AntKernelsError.format("DiffusionGemma Vulkan denoiseStep failed (\(st))\(suffix)")
        }
        return (argmax32.map(Int.init), sampled32.map(Int.init), entropies)
    }

    /// Read top-k logits for position `pos` (call after `denoiseStep(..., materializeLogits: true)`).
    public func topLogits(at pos: Int, k: Int = 5) -> [(Int, Float)] {
        let V = weights.shape.vocab
        guard pos >= 0, (pos + 1) * V <= lastLogits.count, k > 0 else { return [] }
        var best = [(Int, Float)](repeating: (-1, -Float.infinity), count: k)
        let base = pos * V
        for v in 0..<V {
            let val = lastLogits[base + v]
            if val > best[k - 1].1 {
                best[k - 1] = (v, val)
                var j = k - 1
                while j > 0 && best[j].1 > best[j - 1].1 {
                    best.swapAt(j, j - 1)
                    j -= 1
                }
            }
        }
        return best
    }

    /// Full multi-canvas block-diffusion generation matching ABI_CONTRACT.md and Google's Entropy-Bound sampler.
    public func generate(
        prompt: [Int],
        maxTokens: Int,
        sampling: Sampling = .greedy,
        stop: Set<Int>? = nil,
        resetCache: Bool = true,
        diffusion: DiffusionGemmaOptions = .init(),
        onDiffusionStep: ((DiffusionGemmaStepEvent) -> Bool)? = nil,
        onToken: ((Int) -> Bool)? = nil
    ) throws -> Generation {
        let (gen, stats) = try runDiffusionGemmaGenerate(
            shape: weights.shape,
            prompt: prompt,
            maxTokens: maxTokens,
            sampling: sampling,
            stop: stop,
            resetCache: resetCache,
            diffusion: diffusion,
            onDiffusionStep: onDiffusionStep,
            onToken: onToken,
            resetFn: { self.reset() },
            encodeFn: { try self.encode(tokens: $0) },
            denoiseStepFn: { canvas, hasSC, temp, seed, computeSE in
                try self.denoiseStep(
                    canvas: canvas, hasSelfCond: hasSC, temperature: temp,
                    rngSeed: seed, computeNextSoftEmbed: computeSE
                )
            }
        )
        self.lastDiffusionStats = stats
        return gen
    }
}
#endif
