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

public final class Gemma4VulkanModel: @unchecked Sendable {
    public let weights: Gemma4Weights
    public let deviceName: String
    private let handle: OpaquePointer
    private let maxContext: Int
    private var hBuf: [Float]
    private var pleBuf: [Float]

    public var position: Int { Int(al_g4_position(handle)) }

    private static func makeMatDesc(_ m: AntLLMMatrix) throws -> al_g4_mat_desc {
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
        return al_g4_mat_desc(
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

    public var hasEagle3: Bool { al_g4_has_eagle3(handle) != 0 }
    public var hasAssistant: Bool { al_g4_has_assistant(handle) != 0 }
    public private(set) var lastEagle3Rounds: Int = 0
    public private(set) var lastEagle3Accepted: Int = 0
    public private(set) var lastEagle3Emitted: Int = 0

    public func loadAssistant(path: String) throws {
        var err = [CChar](repeating: 0, count: 256)
        let st = path.withCString { cpath in
            al_g4_load_assistant_file(handle, cpath, &err, Int32(err.count))
        }
        guard st == AG_OK else {
            let msg = err.withUnsafeBufferPointer { buf -> String in
                let len = buf.firstIndex(of: 0) ?? buf.count
                return String(decoding: buf.prefix(len).map { UInt8(bitPattern: $0) }, as: UTF8.self)
            }
            throw AntKernelsError.format("Gemma4 Vulkan Assistant load failed (\(st)): \(msg)")
        }
    }

    public func loadEagle3(path: String) throws {
        if (try? loadAssistant(path: path)) != nil { return }
        var err = [CChar](repeating: 0, count: 256)
        let st = path.withCString { cpath in
            al_g4_load_eagle3_file(handle, cpath, &err, Int32(err.count))
        }
        guard st == AG_OK else {
            let msg = err.withUnsafeBufferPointer { buf -> String in
                let len = buf.firstIndex(of: 0) ?? buf.count
                return String(decoding: buf.prefix(len).map { UInt8(bitPattern: $0) }, as: UTF8.self)
            }
            throw AntKernelsError.format("Gemma4 Vulkan EAGLE-3 load failed (\(st)): \(msg)")
        }
    }

    public init(path: String, context: Int = 2048, deviceIndex: Int = -1) throws {
        let w = try Gemma4Weights(path: path)
        self.weights = w
        let s = w.shape
        let ctx = min(max(1, context), s.maxPositions)
        self.maxContext = ctx

        let layerDescs: [al_g4_layer_desc] = try w.layers.map { ly in
            let qkvMat = ly.hasKV ? ly.qkv! : ly.q!
            return try al_g4_layer_desc(
                is_global: ly.isGlobal ? 1 : 0,
                has_kv: ly.hasKV ? 1 : 0,
                prev_kv: Int32(ly.prevKV),
                head_dim: Int32(ly.headDim),
                layer_ff: Int32(ly.layerFF),
                scalar: ly.scalar,
                in_norm: ly.inNorm,
                q_norm: ly.qNorm,
                k_norm: ly.kNorm,
                post_att_norm: ly.postAttNorm,
                pre_ff_norm: ly.preFFNorm,
                post_ff_norm: ly.postFFNorm,
                post_ple_norm: ly.postPLENorm,
                qkv_or_q: Self.makeMatDesc(qkvMat),
                o: Self.makeMatDesc(ly.o),
                gate_up: Self.makeMatDesc(ly.gateUp),
                down: Self.makeMatDesc(ly.down),
                ple_gate: Self.makeMatDesc(ly.pleGate),
                ple_proj: Self.makeMatDesc(ly.pleProj)
            )
        }

        let pleProjGlobalDesc = try Self.makeMatDesc(w.pleProj)
        let headDesc = try Self.makeMatDesc(w.head)

        var code: Int32 = 0
        var err = [CChar](repeating: 0, count: 256)
        let h: OpaquePointer? = layerDescs.withUnsafeBufferPointer { lbp in
            var desc = al_g4_desc(
                layers: Int32(s.layers),
                width: Int32(s.width),
                vocab: Int32(s.vocab),
                max_ctx: Int32(ctx),
                heads: Int32(s.heads),
                kv_heads: Int32(s.kvHeads),
                slide_hd: Int32(s.slideHeadDim),
                global_hd: Int32(s.globalHeadDim),
                slide_window: Int32(s.slideWindow),
                ple_dim: Int32(s.pleDim),
                first_kv_shared: Int32(s.firstKVShared),
                eps: w.eps,
                softcap: w.softcap,
                inv_slide: w.invSlide,
                inv_global: w.invGlobal,
                ple_norm: w.pleNorm,
                final_norm: w.finalNorm,
                ple_proj_global: pleProjGlobalDesc,
                head: headDesc,
                ple_embed_q8: w.pleEmbedQ8,
                ple_embed_scales: w.pleEmbedScales,
                layer_descs: lbp.baseAddress
            )
            return al_g4_open(Int32(deviceIndex), &desc, &code, &err, Int32(err.count))
        }
        guard let handle = h else {
            let msg = err.withUnsafeBufferPointer { buf -> String in
                let len = buf.firstIndex(of: 0) ?? buf.count
                return String(decoding: buf.prefix(len).map { UInt8(bitPattern: $0) }, as: UTF8.self)
            }
            throw AntKernelsError.format("Gemma4 Vulkan init failed (\(code)): \(msg)")
        }
        self.handle = handle
        self.deviceName = String(cString: al_g4_device_name(handle))
        self.hBuf = [Float](repeating: 0, count: s.width)
        self.pleBuf = [Float](repeating: 0, count: s.layers * s.pleDim)
        try? loadAssistant(path: path)
        try? loadEagle3(path: path)
    }

    deinit {
        al_g4_close(handle)
    }

    public func reset() {
        al_g4_reset(handle)
    }

    private func fillInputs(tokenId: Int) {
        let s = weights.shape
        let W = s.width, pleTot = s.layers * s.pleDim
        let embScale = sqrtf(Float(W))
        let pleScale = sqrtf(Float(s.pleDim))

        var headC = weights.head.cMat()
        hBuf.withUnsafeMutableBufferPointer { hp in
            ant_llm_dequant_row(&headC, Int32(tokenId), hp.baseAddress!)
            for i in 0..<W { hp[i] *= embScale }
        }
        pleBuf.withUnsafeMutableBufferPointer { pp in
            ant_llm_dequant_row_q8(weights.pleEmbedQ8, weights.pleEmbedScales, Int32(pleTot), Int32(tokenId), pp.baseAddress!)
            for i in 0..<pleTot { pp[i] *= pleScale }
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
        fillInputs(tokenId: tokenId)
        var logits = computeLogits ? [Float](repeating: 0, count: s.vocab) : []
        let st: Int32 = hBuf.withUnsafeBufferPointer { hp in
            pleBuf.withUnsafeBufferPointer { pp in
                if computeLogits {
                    return logits.withUnsafeMutableBufferPointer { lp in
                        al_g4_step(handle, hp.baseAddress!, pp.baseAddress!, 1, lp.baseAddress!, nil)
                    }
                } else {
                    return al_g4_step(handle, hp.baseAddress!, pp.baseAddress!, 0, nil, nil)
                }
            }
        }
        guard st == AG_OK else { throw AntKernelsError.format("Gemma4 Vulkan step failed (\(st))") }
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
        fillInputs(tokenId: tokenId)
        var nextTok: Int32 = 0
        let st: Int32 = hBuf.withUnsafeBufferPointer { hp in
            pleBuf.withUnsafeBufferPointer { pp in
                if computeLogits {
                    return al_g4_step(handle, hp.baseAddress!, pp.baseAddress!, 1, nil, &nextTok)
                } else {
                    return al_g4_step(handle, hp.baseAddress!, pp.baseAddress!, 0, nil, nil)
                }
            }
        }
        guard st == AG_OK else { throw AntKernelsError.format("Gemma4 Vulkan step failed (\(st))") }
        return Int(nextTok)
    }

    private func prefillBatch(_ tokens: [Int]) throws {
        guard !tokens.isEmpty else { return }
        let s = weights.shape
        for tok in tokens {
            guard tok >= 0 && tok < s.vocab else {
                throw AntKernelsError.format("token \(tok) outside vocab 0..<\(s.vocab)")
            }
        }
        guard position + tokens.count <= maxContext else {
            throw AntKernelsError.format("position \(position) + \(tokens.count) exceeds context \(maxContext)")
        }
        if tokens.count >= 2 {
            let tok32 = tokens.map { Int32($0) }
            let st: Int32 = tok32.withUnsafeBufferPointer { tp in
                al_g4_prefill_tokens(handle, tp.baseAddress!, Int32(tok32.count))
            }
            if st == AG_OK { return }
            if st != AG_UNSUPPORTED {
                throw AntKernelsError.format("Gemma4 Vulkan prefill failed (\(st))")
            }
        }
        let W = s.width, pleTot = s.layers * s.pleDim
        let embScale = sqrtf(Float(W))
        let pleScale = sqrtf(Float(s.pleDim))
        var hBatch = [Float](repeating: 0, count: tokens.count * W)
        var pleBatch = [Float](repeating: 0, count: tokens.count * pleTot)
        var headC = weights.head.cMat()
        hBatch.withUnsafeMutableBufferPointer { hp in
            pleBatch.withUnsafeMutableBufferPointer { pp in
                for (t, tok) in tokens.enumerated() {
                    let hPtr = hp.baseAddress! + t * W
                    ant_llm_dequant_row(&headC, Int32(tok), hPtr)
                    for i in 0..<W { hPtr[i] *= embScale }
                    let pPtr = pp.baseAddress! + t * pleTot
                    ant_llm_dequant_row_q8(weights.pleEmbedQ8, weights.pleEmbedScales, Int32(pleTot), Int32(tok), pPtr)
                    for i in 0..<pleTot { pPtr[i] *= pleScale }
                }
            }
        }
        let st: Int32 = hBatch.withUnsafeBufferPointer { hp in
            pleBatch.withUnsafeBufferPointer { pp in
                al_g4_prefill_batch(handle, hp.baseAddress!, pp.baseAddress!, Int32(tokens.count))
            }
        }
        guard st == AG_OK else { throw AntKernelsError.format("Gemma4 Vulkan prefill failed (\(st))") }
    }

    public func generateAssistant(prompt: [Int], maxTokens: Int, draftK: Int = 4,
                                  stop: Set<Int>? = nil, resetCache: Bool = true,
                                  onToken: ((Int) -> Bool)? = nil) throws -> Generation {
        guard hasAssistant else {
            return try generate(prompt: prompt, maxTokens: maxTokens, sampling: .greedy, stop: stop,
                                resetCache: resetCache, onToken: onToken)
        }
        guard !prompt.isEmpty else { throw AntKernelsError.format("an empty prompt") }
        let basePos = resetCache ? 0 : position
        guard maxTokens >= 0, basePos + prompt.count + maxTokens <= maxContext else {
            throw AntKernelsError.format("\(basePos + prompt.count) prompt tokens + \(maxTokens) decode exceeds context \(maxContext)")
        }
        if resetCache { reset() }
        let stops = stop ?? [weights.shape.eos]
        var out: [Int] = [], stopped = false
        let prompt32 = prompt.map { Int32($0) }
        var firstTok: Int32 = 0
        let t0 = ant_now()
        let pst = prompt32.withUnsafeBufferPointer { pp in
            al_g4_assistant_prefill(handle, pp.baseAddress!, Int32(prompt32.count), &firstTok)
        }
        guard pst == AG_OK else { throw AntKernelsError.format("Gemma4 Vulkan Assistant prefill failed (\(pst))") }
        let t1 = ant_now()
        var anchor = Int(firstTok)
        if maxTokens > 0 {
            if stops.contains(anchor) {
                stopped = true
            } else {
                out.append(anchor)
                if let onToken, !onToken(anchor) {
                    return Generation(tokens: out, stopped: false, promptTokens: prompt.count,
                                      prefillSeconds: t1 - t0, decodeSeconds: ant_now() - t1)
                }
            }
        }
        var emitted = [Int32](repeating: 0, count: 16)
        var rounds = 0, accepted = 0, emittedTotal = 0
        while !stopped && out.count < maxTokens {
            var nOut: Int32 = 0
            var stStats = al_e3_stats()
            let sst = emitted.withUnsafeMutableBufferPointer { ep in
                al_g4_assistant_step(handle, Int32(anchor), Int32(draftK), ep.baseAddress!, &nOut, &stStats)
            }
            guard sst == AG_OK else { throw AntKernelsError.format("Gemma4 Vulkan Assistant step failed (\(sst))") }
            rounds += 1
            accepted += Int(stStats.draft_accepted)
            emittedTotal += Int(nOut)
            var stopCb = false
            for j in 0..<Int(nOut) {
                let tok = Int(emitted[j])
                if stops.contains(tok) { stopped = true; break }
                out.append(tok)
                if let onToken, !onToken(tok) { stopCb = true; break }
                if out.count == maxTokens { break }
            }
            if stopCb || stopped { break }
            anchor = Int(emitted[Int(nOut) - 1])
        }
        lastEagle3Rounds = rounds
        lastEagle3Accepted = accepted
        lastEagle3Emitted = emittedTotal
        return Generation(tokens: out, stopped: stopped, promptTokens: prompt.count,
                          prefillSeconds: t1 - t0, decodeSeconds: ant_now() - t1)
    }

    public func generateEagle3(prompt: [Int], maxTokens: Int, draftK: Int = 2, treeNodes: Int = 0,
                               maxDepth: Int = 5, beamWidth: Int = 4, stop: Set<Int>? = nil,
                               resetCache: Bool = true, onToken: ((Int) -> Bool)? = nil) throws -> Generation {
        if hasAssistant && treeNodes == 0 {
            return try generateAssistant(prompt: prompt, maxTokens: maxTokens, draftK: draftK,
                                         stop: stop, resetCache: resetCache, onToken: onToken)
        }
        guard hasEagle3 else {
            return try generate(prompt: prompt, maxTokens: maxTokens, sampling: .greedy, stop: stop,
                                resetCache: resetCache, onToken: onToken)
        }
        guard !prompt.isEmpty else { throw AntKernelsError.format("an empty prompt") }
        let basePos = resetCache ? 0 : position
        guard maxTokens >= 0, basePos + prompt.count + maxTokens <= maxContext else {
            throw AntKernelsError.format("\(basePos + prompt.count) prompt tokens + \(maxTokens) decode exceeds context \(maxContext)")
        }
        if resetCache { reset() }
        let stops = stop ?? [weights.shape.eos]
        var out: [Int] = [], stopped = false
        let prompt32 = prompt.map { Int32($0) }
        var firstTok: Int32 = 0
        let t0 = ant_now()
        let pst = prompt32.withUnsafeBufferPointer { pp in
            al_g4_eagle3_prefill(handle, pp.baseAddress!, Int32(prompt32.count), &firstTok)
        }
        guard pst == AG_OK else { throw AntKernelsError.format("Gemma4 Vulkan EAGLE-3 prefill failed (\(pst))") }
        let t1 = ant_now()
        var anchor = Int(firstTok)
        if maxTokens > 0 {
            if stops.contains(anchor) {
                stopped = true
            } else {
                out.append(anchor)
                if let onToken, !onToken(anchor) {
                    return Generation(tokens: out, stopped: false, promptTokens: prompt.count,
                                      prefillSeconds: t1 - t0, decodeSeconds: ant_now() - t1)
                }
            }
        }
        var emitted = [Int32](repeating: 0, count: 16)
        var rounds = 0, accepted = 0, emittedTotal = 0
        while !stopped && out.count < maxTokens {
            var nOut: Int32 = 0
            var stStats = al_e3_stats()
            let sst = emitted.withUnsafeMutableBufferPointer { ep in
                al_g4_eagle3_step(handle, Int32(anchor), Int32(draftK), Int32(treeNodes),
                                  Int32(maxDepth), Int32(beamWidth), ep.baseAddress!, &nOut, &stStats)
            }
            guard sst == AG_OK else { throw AntKernelsError.format("Gemma4 Vulkan EAGLE-3 step failed (\(sst))") }
            rounds += 1
            accepted += Int(stStats.draft_accepted)
            emittedTotal += Int(nOut)
            var stopCb = false
            for j in 0..<Int(nOut) {
                let tok = Int(emitted[j])
                if stops.contains(tok) { stopped = true; break }
                out.append(tok)
                if let onToken, !onToken(tok) { stopCb = true; break }
                if out.count == maxTokens { break }
            }
            if stopCb || stopped { break }
            anchor = Int(emitted[Int(nOut) - 1])
        }
        lastEagle3Rounds = rounds
        lastEagle3Accepted = accepted
        lastEagle3Emitted = emittedTotal
        return Generation(tokens: out, stopped: stopped, promptTokens: prompt.count,
                          prefillSeconds: t1 - t0, decodeSeconds: ant_now() - t1)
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
        if prompt.count > 1 {
            try prefillBatch(Array(prompt.dropLast()))
        }
        if case .greedy = sampling {
            var next = try stepGreedy(tokenId: prompt.last!, computeLogits: true)
            let t1 = ant_now()
            while out.count < maxTokens {
                if stops.contains(next) { stopped = true; break }
                out.append(next)
                if let onToken, !onToken(next) { break }
                if out.count == maxTokens { break }
                next = try stepGreedy(tokenId: next, computeLogits: true)
            }
            return Generation(tokens: out, stopped: stopped, promptTokens: prompt.count,
                              prefillSeconds: t1 - t0, decodeSeconds: ant_now() - t1)
        } else {
            var picker = Picker(sampling)
            var logits = try step(tokenId: prompt.last!, computeLogits: true)
            let t1 = ant_now()
            while out.count < maxTokens {
                guard logits.allSatisfy({ $0.isFinite }) else { throw NonFiniteLogits(step: out.count) }
                let next = logits.withUnsafeBufferPointer { picker.pick($0) }
                if stops.contains(next) { stopped = true; break }
                out.append(next)
                if let onToken, !onToken(next) { break }
                if out.count == maxTokens { break }
                logits = try step(tokenId: next, computeLogits: true)
            }
            return Generation(tokens: out, stopped: stopped, promptTokens: prompt.count,
                              prefillSeconds: t1 - t0, decodeSeconds: ant_now() - t1)
        }
    }
}
#endif
