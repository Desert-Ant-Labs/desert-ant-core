#if canImport(CAntGPU)
import AntKernels
import CAntGPU
import CAntKernels

public final class MuseGlimmerVulkanModel: @unchecked Sendable {
    public let weights: MuseGlimmerWeights
    public let deviceName: String
    private let handle: OpaquePointer
    public let maxContext: Int
    public var useDFlash: Bool = true
    public var dflashMaxDraft: Int = 7
    public private(set) var lastSpeculationStats: SpeculationStats? = nil

    public var position: Int { Int(al_mg_position(handle)) }
    public var hasDFlash: Bool { al_mg_has_dflash(handle) != 0 }

    private static func makeMatDesc(_ m: AntLLMMatrix) throws -> al_mg_mat_desc {
        let codesBytes: Int
        let scalesBytes: Int
        let kindCode: Int32
        switch m.kind {
        case .nv4:
            kindCode = 8
            codesBytes = m.rows * m.cols / 2
            scalesBytes = m.rows * (m.cols / 16)
        case .nl4:
            kindCode = 5
            codesBytes = m.rows * m.cols / 2
            scalesBytes = m.rows * (m.cols / 32) * 2
        case .q8:
            kindCode = 1
            codesBytes = m.rows * m.cols
            scalesBytes = m.rows * (m.cols / 32) * 2
        case .f16:
            kindCode = 2
            codesBytes = m.rows * m.cols * 2
            scalesBytes = 0
        default:
            throw AntKernelsError.format("MuseGlimmer Vulkan unsupported matrix kind \(m.kind)")
        }
        return al_mg_mat_desc(
            kind: kindCode,
            rows: Int32(m.rows),
            cols: Int32(m.cols),
            codes: m.codes,
            codes_bytes: codesBytes,
            scales: m.scales,
            scales_bytes: scalesBytes,
            outer_scale: m.outerScales?.pointee ?? 1.0
        )
    }

    public init(path: String, context: Int = 4096, deviceIndex: Int = -1) throws {
        let w = try MuseGlimmerWeights(path: path)
        self.weights = w
        let s = w.shape
        let ctx = min(max(1, context), s.maxPositions)
        self.maxContext = ctx

        let layerDescs: [al_mg_layer_desc] = try w.layers.map { ly in
            al_mg_layer_desc(
                is_global: ly.isGlobal ? 1 : 0,
                in_norm: ly.inNorm,
                post_att_norm: ly.postAttNorm,
                pre_ff_norm: ly.preFFNorm,
                post_ff_norm: ly.postFFNorm,
                qkv: try Self.makeMatDesc(ly.qkv),
                o: try Self.makeMatDesc(ly.o),
                gate_up: try Self.makeMatDesc(ly.gateUp),
                down: try Self.makeMatDesc(ly.down)
            )
        }

        let dfLayerDescs: [al_mg_df_layer_desc]
        let dfTaps32: [Int32]
        let dfFcDesc: al_mg_mat_desc
        let dfSelProjDesc: al_mg_mat_desc
        if let df = w.dflash {
            dfTaps32 = df.taps.map { Int32(df.shape.tapsDirect ? $0 : ($0 + 1)) }
            dfFcDesc = try Self.makeMatDesc(df.fc)
            dfSelProjDesc = try df.selProj.map { try Self.makeMatDesc($0) } ?? al_mg_mat_desc()
            dfLayerDescs = try df.layers.enumerated().map { (i, ly) in
                al_mg_df_layer_desc(
                    is_causal: df.shape.isCausal(i) ? 1 : 0,
                    is_sliding: df.shape.isSliding(i) ? 1 : 0,
                    in_norm: ly.inNorm,
                    post_norm: ly.postNorm,
                    q_norm: ly.qNorm,
                    k_norm: ly.kNorm,
                    q: try Self.makeMatDesc(ly.q),
                    k: try Self.makeMatDesc(ly.k),
                    v: try Self.makeMatDesc(ly.v),
                    o: try Self.makeMatDesc(ly.o),
                    gate: try Self.makeMatDesc(ly.gate),
                    up: try Self.makeMatDesc(ly.up),
                    down: try Self.makeMatDesc(ly.down),
                    aconv_base: ly.aconvBase,
                    aconv_proj: try ly.aconvProj.map { try Self.makeMatDesc($0) } ?? al_mg_mat_desc(),
                    mconv_base: ly.mconvBase,
                    mconv_proj: try ly.mconvProj.map { try Self.makeMatDesc($0) } ?? al_mg_mat_desc()
                )
            }
        } else {
            dfTaps32 = []
            dfLayerDescs = []
            dfFcDesc = al_mg_mat_desc()
            dfSelProjDesc = al_mg_mat_desc()
        }
        let embedDesc = try Self.makeMatDesc(w.embed)
        let headDesc = try Self.makeMatDesc(w.head)

        var code: Int32 = 0
        var err = [CChar](repeating: 0, count: 256)

        let h: OpaquePointer? = layerDescs.withUnsafeBufferPointer { lbp in
            dfLayerDescs.withUnsafeBufferPointer { dfbp in
                dfTaps32.withUnsafeBufferPointer { tbp in
                    var dfDesc: al_mg_dflash_desc? = nil
                    if let df = w.dflash {
                        let ds = df.shape
                        dfDesc = al_mg_dflash_desc(
                            layers: Int32(ds.layers), hidden: Int32(ds.hidden),
                            heads: Int32(ds.heads), kv_heads: Int32(ds.kvHeads),
                            head_dim: Int32(ds.headDim), ff: Int32(ds.ff),
                            block: Int32(ds.block), n_taps: Int32(ds.nTaps),
                            mask_token: Int32(ds.maskToken), conv_kernel: Int32(ds.convKernel),
                            conv_group: Int32(ds.convGroup), sel_rank: Int32(ds.selRank),
                            sel_topk: Int32(ds.selTopK), window: Int32(ds.window),
                            vocab: Int32(ds.vocab), is_dflash2: ds.isDFlash2 ? 1 : 0,
                            softcap_mode: Int32(ds.softcapMode), input_norm: ds.inputNorm ? 1 : 0,
                            eps: df.eps, rope_theta: df.ropeTheta, embed_scale: df.embedScale,
                            output_multiplier: df.outputMultiplier, softcap: df.softcap,
                            taps: tbp.baseAddress,
                            fc: dfFcDesc,
                            hidden_norm: df.hiddenNorm,
                            norm: df.norm,
                            layer_descs: dfbp.baseAddress,
                            sel_proj: dfSelProjDesc,
                            sel_pred: df.selPred.map { UnsafeRawPointer($0) },
                            sel_pred_bytes: ds.isDFlash2 ? df.codebookRows * ds.selRank * 2 : 0,
                            sel_succ: df.selSucc.map { UnsafeRawPointer($0) },
                            sel_succ_bytes: ds.isDFlash2 ? df.codebookRows * ds.selRank * 2 : 0
                        )
                    }
                    func openWith(_ dfPtr: UnsafePointer<al_mg_dflash_desc>?) -> OpaquePointer? {
                        var desc = al_mg_desc(
                            layers: Int32(s.layers), width: Int32(s.width), vocab: Int32(s.vocab),
                            max_ctx: Int32(ctx), heads: Int32(s.heads), kv_heads: Int32(s.kvHeads),
                            head_dim: Int32(s.headDim), rope_dims: Int32(s.ropeDims), ff: Int32(s.ff),
                            slide_window: Int32(s.slideWindow), eos: Int32(s.eos),
                            rms_eps: w.rmsEps, post_eps: w.postNormEps, rope_theta: w.ropeTheta,
                            qk_scale: w.qkScaleFactor, output_multiplier: w.outputMultiplier, softcap: w.softcap,
                            inv_freq: w.invFreq, final_norm: w.finalNorm,
                            embed: embedDesc, head: headDesc,
                            layer_descs: lbp.baseAddress, dflash: dfPtr
                        )
                        return al_mg_open(Int32(deviceIndex), &desc, &code, &err, Int32(err.count))
                    }
                    if var dfv = dfDesc {
                        return withUnsafePointer(to: &dfv) { openWith($0) }
                    } else {
                        return openWith(nil)
                    }
                }
            }
        }

        guard let handle = h else {
            let msg = err.withUnsafeBufferPointer { buf -> String in
                let len = buf.firstIndex(of: 0) ?? buf.count
                return String(decoding: buf.prefix(len).map { UInt8(bitPattern: $0) }, as: UTF8.self)
            }
            throw AntKernelsError.format("MuseGlimmer Vulkan open failed (\(code)): \(msg)")
        }
        self.handle = handle
        self.deviceName = String(cString: al_mg_device_name(handle))
    }

    deinit { al_mg_close(handle) }

    public func reset() { al_mg_reset(handle) }

    public func prefill(_ tokens: [Int]) throws -> Int {
        let toks = tokens.map { Int32($0) }
        var argmax: Int32 = -1
        let st = toks.withUnsafeBufferPointer { bp in
            al_mg_prefill(handle, bp.baseAddress, Int32(toks.count), useDFlash ? 1 : 0, &argmax, nil)
        }
        guard st == AG_OK else { throw AntKernelsError.format("MuseGlimmer Vulkan prefill failed (\(st))") }
        guard argmax >= 0 && Int(argmax) < weights.shape.vocab else { throw NonFiniteLogits(step: 0) }
        return Int(argmax)
    }

    public func prefillLogits(_ tokens: [Int]) throws -> [Float] {
        let toks = tokens.map { Int32($0) }
        var argmax: Int32 = 0
        var logits = [Float](repeating: 0, count: weights.shape.vocab)
        let st = toks.withUnsafeBufferPointer { bp in
            logits.withUnsafeMutableBufferPointer { lp in
                al_mg_prefill(handle, bp.baseAddress, Int32(toks.count), useDFlash ? 1 : 0, &argmax, lp.baseAddress)
            }
        }
        guard st == AG_OK else { throw AntKernelsError.format("MuseGlimmer Vulkan prefillLogits failed (\(st))") }
        return logits
    }

    public func forwardArgmax(_ tokenId: Int) throws -> Int {
        var argmax: Int32 = -1
        let st = al_mg_step(handle, Int32(tokenId), useDFlash ? 1 : 0, &argmax, nil)
        guard st == AG_OK else { throw AntKernelsError.format("MuseGlimmer Vulkan step failed (\(st))") }
        guard argmax >= 0 && Int(argmax) < weights.shape.vocab else { throw NonFiniteLogits(step: 0) }
        return Int(argmax)
    }

    public func forward(_ tokenId: Int) throws -> [Float] {
        var argmax: Int32 = -1
        var logits = [Float](repeating: 0, count: weights.shape.vocab)
        let st = logits.withUnsafeMutableBufferPointer { lp in
            al_mg_step(handle, Int32(tokenId), useDFlash ? 1 : 0, &argmax, lp.baseAddress)
        }
        guard st == AG_OK else { throw AntKernelsError.format("MuseGlimmer Vulkan forward failed (\(st))") }
        return logits
    }

    public func generate(prompt: [Int], maxTokens: Int, eos: Int? = nil) throws -> [Int] {
        guard maxTokens > 0, !prompt.isEmpty else { return [] }
        let stop = eos ?? weights.shape.eos
        var next = try prefill(prompt)
        var out: [Int] = []
        out.reserveCapacity(maxTokens)
        lastSpeculationStats = nil

        if !hasDFlash || !useDFlash || al_mg_dflash_ready(handle) == 0 {
            while out.count < maxTokens {
                out.append(next)
                if next == stop || out.count == maxTokens { break }
                next = try forwardArgmax(next)
            }
            return out
        }

        var stats = SpeculationStats()
        var roundBuf = [Int32](repeating: 0, count: max(16, weights.dflash?.shape.block ?? 16))
        while out.count < maxTokens {
            out.append(next)
            if next == stop || out.count == maxTokens { break }
            let rem = min(maxTokens - out.count, maxContext - position)
            if rem <= 1 {
                next = try forwardArgmax(next)
                continue
            }
            let maxD = dflashMaxDraft > 0 ? min(dflashMaxDraft, rem) : rem
            var acc: Int32 = 0
            var drafted: Int32 = 0
            let st = roundBuf.withUnsafeMutableBufferPointer { rp in
                al_mg_dflash_verify(handle, Int32(next), Int32(maxD), rp.baseAddress, &acc, &drafted)
            }
            guard st == AG_OK else { throw AntKernelsError.format("MuseGlimmer Vulkan dflash verify failed (\(st))") }
            if drafted == 0 {
                let tok = Int(roundBuf[0])
                guard tok >= 0 && tok < weights.shape.vocab else { throw NonFiniteLogits(step: out.count) }
                next = tok
                continue
            }
            let accepted = Int(acc)
            let bonus = Int(roundBuf[accepted])
            guard bonus >= 0 && bonus < weights.shape.vocab else { throw NonFiniteLogits(step: out.count + accepted) }
            stats.rounds += 1
            stats.drafted += Int(drafted)
            var hitStop = false
            var emittedDrafts = 0
            var nCommit = accepted + 1
            for j in 0..<accepted {
                let tok = Int(roundBuf[j])
                out.append(tok)
                emittedDrafts = j + 1
                if tok == stop || out.count == maxTokens {
                    nCommit = j + 1
                    hitStop = true
                    break
                }
            }
            stats.accepted += emittedDrafts
            let cst = al_mg_dflash_commit(handle, Int32(nCommit))
            guard cst == AG_OK else { throw AntKernelsError.format("MuseGlimmer Vulkan dflash commit failed (\(cst))") }
            if hitStop { break }
            next = bonus
        }
        lastSpeculationStats = stats
        return out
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
        var picker = Picker(sampling)
        var out: [Int] = []
        out.reserveCapacity(maxTokens)
        var stopped = false
        lastSpeculationStats = nil

        let t0 = ant_now()
        var next: Int
        if sampling == .greedy {
            next = try prefill(prompt)
            guard next >= 0 && next < weights.shape.vocab else { throw NonFiniteLogits(step: 0) }
        } else {
            let logits = try prefillLogits(prompt)
            guard logits.withUnsafeBufferPointer({ Picker.allFinite($0) }) else { throw NonFiniteLogits(step: 0) }
            next = logits.withUnsafeBufferPointer { picker.pick($0) }
        }
        let t1 = ant_now()
        guard maxTokens > 0 else {
            return Generation(tokens: [], stopped: false, promptTokens: prompt.count,
                              prefillSeconds: t1 - t0, decodeSeconds: 0)
        }

        if hasDFlash && useDFlash && sampling == .greedy && al_mg_dflash_ready(handle) != 0 {
            var stats = SpeculationStats()
            var roundBuf = [Int32](repeating: 0, count: max(16, weights.dflash?.shape.block ?? 16))
            while out.count < maxTokens {
                if stops.contains(next) { stopped = true; break }
                out.append(next)
                if let cb = onToken, !cb(next) { break }
                if out.count == maxTokens { break }
                let rem = min(maxTokens - out.count, maxContext - position)
                if rem <= 1 {
                    next = try forwardArgmax(next)
                    continue
                }
                let maxD = dflashMaxDraft > 0 ? min(dflashMaxDraft, rem) : rem
                var acc: Int32 = 0
                var drafted: Int32 = 0
                let st = roundBuf.withUnsafeMutableBufferPointer { rp in
                    al_mg_dflash_verify(handle, Int32(next), Int32(maxD), rp.baseAddress, &acc, &drafted)
                }
                guard st == AG_OK else { throw AntKernelsError.format("MuseGlimmer Vulkan dflash verify failed (\(st))") }
                if drafted == 0 {
                    let tok = Int(roundBuf[0])
                    guard tok >= 0 && tok < weights.shape.vocab else { throw NonFiniteLogits(step: out.count) }
                    next = tok
                    continue
                }
                let accepted = Int(acc)
                let bonus = Int(roundBuf[accepted])
                guard bonus >= 0 && bonus < weights.shape.vocab else { throw NonFiniteLogits(step: out.count + accepted) }
                stats.rounds += 1
                stats.drafted += Int(drafted)
                var hitStop = false
                var emittedDrafts = 0
                var nCommit = accepted + 1
                for j in 0..<accepted {
                    let tok = Int(roundBuf[j])
                    if stops.contains(tok) {
                        stopped = true
                        hitStop = true
                        nCommit = j + 1
                        break
                    }
                    out.append(tok)
                    emittedDrafts = j + 1
                    if let cb = onToken, !cb(tok) {
                        hitStop = true
                        nCommit = j + 1
                        break
                    }
                    if out.count == maxTokens {
                        hitStop = true
                        nCommit = j + 1
                        break
                    }
                }
                stats.accepted += emittedDrafts
                let cst = al_mg_dflash_commit(handle, Int32(nCommit))
                guard cst == AG_OK else { throw AntKernelsError.format("MuseGlimmer Vulkan dflash commit failed (\(cst))") }
                if hitStop { break }
                next = bonus
            }
            lastSpeculationStats = stats
        } else {
            while out.count < maxTokens {
                if stops.contains(next) { stopped = true; break }
                out.append(next)
                if let cb = onToken, !cb(next) { break }
                if out.count == maxTokens { break }
                if sampling == .greedy {
                    next = try forwardArgmax(next)
                } else {
                    let logits = try forward(next)
                    guard logits.withUnsafeBufferPointer({ Picker.allFinite($0) }) else {
                        throw NonFiniteLogits(step: out.count)
                    }
                    next = logits.withUnsafeBufferPointer { picker.pick($0) }
                }
            }
        }
        let t2 = ant_now()
        return Generation(tokens: out, stopped: stopped, promptTokens: prompt.count,
                          prefillSeconds: t1 - t0, decodeSeconds: t2 - t1)
    }
}
#endif
