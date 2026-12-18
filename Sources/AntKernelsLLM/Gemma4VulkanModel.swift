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

    /// al_g4_open takes every matrix here.
    private static func makeMatDesc(_ m: AntLLMMatrix) throws -> al_g4_mat_desc {
        try m.requireVulkanReadable(by: "Gemma 4")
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
    public private(set) var lastEagle3Proposed: Int = 0
    public private(set) var lastEagle3Emitted: Int = 0
    /// The sampled step whose logits the model treats as non-finite, for tests.
    package var nonFiniteStepForTesting: Int?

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

        let pleProjDesc = try Self.makeMatDesc(w.pleProj), headDesc = try Self.makeMatDesc(w.head)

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
                ple_proj_global: pleProjDesc,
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
        // A file without a draft of its own speculates with one saved next to it, the assistant first.
        if !hasAssistant && !hasEagle3 {
            if let sibling = DraftSidecar.assistant(nextTo: path, width: s.width, vocab: s.vocab) {
                try? loadAssistant(path: sibling)
            } else if let sibling = DraftSidecar.eagle3(nextTo: path, width: s.width, vocab: s.vocab) {
                try? loadEagle3(path: sibling)
            }
        }
        speculative = VulkanAutoSpeculation.drafts(deviceName: deviceName)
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
        var logits = computeLogits ? [Float](repeating: 0, count: weights.shape.vocab) : []
        try step(tokenId: tokenId, logits: &logits)
        return logits
    }

    /// One step that writes the logits into `logits`, which holds the vocabulary's floats, or skips them when it is
    /// empty. Sampled decoding passes the same array every token instead of allocating one.
    func step(tokenId: Int, logits: inout [Float]) throws {
        let s = weights.shape
        let computeLogits = !logits.isEmpty
        precondition(!computeLogits || logits.count == s.vocab)
        guard tokenId >= 0 && tokenId < s.vocab else {
            throw AntKernelsError.format("token \(tokenId) outside vocab 0..<\(s.vocab)")
        }
        guard position < maxContext else {
            throw AntKernelsError.format("position \(position) reached context limit \(maxContext)")
        }
        fillInputs(tokenId: tokenId)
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

    /// Whether `generate` drafts with a loaded assistant or EAGLE-3 file. Takes effect on the next call.
    /// On by default only where drafting has measured faster (`VulkanAutoSpeculation`: NVIDIA discrete GPUs and the
    /// Radeon 780M on RADV). When on, every call drafts to its end, whatever its drafts accept; `lastSpeculationStats`
    /// reports each call.
    public var speculative = false
    /// What speculative decoding did in the last call, or nil when no verify round ran.
    public private(set) var lastSpeculationStats: SpeculationStats?
    /// Tests' drafts by cache position, written over each round's before the target verifies them.
    package var draftsForTesting: [Int: Int]?
    /// Tests only: the chain length `generate` drafts, in place of the default.
    package var draftKForTesting: Int?

    private func checkStatus(_ st: Int32, _ what: String) throws {
        guard st == AG_OK else { throw AntKernelsError.format("Gemma4 Vulkan \(what) failed (\(st))") }
    }

    private func speculate(prompt: [Int], maxTokens: Int, sampling: Sampling, stop: Set<Int>?, resetCache: Bool,
                           onToken: ((Int) -> Bool)?, assistant: Bool, draftK: Int, treeNodes: Int,
                           maxDepth: Int, beamWidth: Int) throws -> Generation {
        lastSpeculationStats = nil
        guard !prompt.isEmpty else { throw AntKernelsError.format("an empty prompt") }
        let s = weights.shape
        for tok in prompt where tok < 0 || tok >= s.vocab {
            throw AntKernelsError.format("token \(tok) outside vocab 0..<\(s.vocab)")
        }
        let basePos = resetCache ? 0 : position
        guard maxTokens >= 0, basePos + prompt.count + maxTokens <= maxContext else {
            throw AntKernelsError.format("\(basePos + prompt.count) prompt tokens + \(maxTokens) decode exceeds context \(maxContext)")
        }
        if resetCache { reset() }
        let k = assistant ? max(1, min(draftK, Int(AL_G4A_MAX_DRAFT_K))) : draftK
        let hooks = HostSpeculationHooks(
            vocab: s.vocab, maxContext: maxContext,
            position: { [self] in position },
            prefill: { [self] lp in
                var first: Int32 = -1
                let st = prompt.map { Int32($0) }.withUnsafeBufferPointer { pp in
                    assistant
                        ? al_g4_assistant_prefill_begin(handle, pp.baseAddress!, Int32(pp.count), lp, &first)
                        : al_g4_eagle3_prefill_begin(handle, pp.baseAddress!, Int32(pp.count), lp, &first)
                }
                try checkStatus(st, "speculative prefill")
                return Int(first)
            },
            draft: { [self] anchor, toks, parents in
                if assistant {
                    let n = al_g4_assistant_draft(handle, Int32(anchor), Int32(k), toks)
                    guard n > 0 else { throw AntKernelsError.format("Gemma4 Vulkan assistant draft failed (\(n))") }
                    for j in 0..<Int(n) { parents[j] = Int32(j - 1) }
                    return Int(n)
                }
                var n: Int32 = 0
                try checkStatus(al_g4_eagle3_draft(handle, Int32(anchor), Int32(k), Int32(treeNodes), Int32(maxDepth),
                                                   Int32(beamWidth), toks, parents, &n), "EAGLE-3 draft")
                return Int(n)
            },
            verify: { [self] toks, n, wantLogits, argmax in
                try checkStatus(al_g4_verify_nodes(handle, toks, Int32(n), wantLogits ? 1 : 0, argmax), "verify")
            },
            logitsRow: { [self] row, out in
                try checkStatus(al_g4_verify_logits_row(handle, Int32(row), out), "verify logits")
            },
            commit: { [self] path, tokens in
                let st = assistant
                    ? al_g4_assistant_commit(handle, Int32(path.count))
                    : al_g4_eagle3_commit(handle, path, tokens, Int32(path.count))
                try checkStatus(st, "speculative commit")
            },
            plainStep: { [self] tok, lp in
                var next: Int32 = -1
                let st = assistant
                    ? al_g4_assistant_plain_step(handle, Int32(tok), lp, &next)
                    : al_g4_eagle3_plain_step(handle, Int32(tok), lp, &next)
                try checkStatus(st, "speculative step")
                return Int(next)
            },
            finish: { [self] in
                if !assistant { try checkStatus(al_g4_eagle3_finish(handle), "EAGLE-3 finish") }
            },
            roundNodes: assistant ? k + 1 : (treeNodes > 0 ? treeNodes : draftK + 1),
            overrideDrafts: draftsForTesting.map { tokens in
                { toks, children, position in
                    SpeculativeSampling.overrideDrafts(toks, children: children, position: position, tokens: tokens,
                                                       vocab: s.vocab)
                }
            },
            nonFiniteStep: nonFiniteStepForTesting)
        let (gen, stats) = try HostSpeculation.run(prompt: prompt, maxTokens: maxTokens, sampling: sampling,
                                                   stops: stop ?? [s.eos], onToken: onToken, hooks: hooks)
        lastSpeculationStats = stats
        lastEagle3Rounds = stats?.rounds ?? 0
        lastEagle3Accepted = stats?.accepted ?? 0
        lastEagle3Proposed = stats?.drafted ?? 0
        lastEagle3Emitted = gen.tokens.count
        return gen
    }

    /// Logits plain decoding computes for `prompt` then each of `tokens`, against what speculation's prefill and one
    /// verify round over `tokens` compute: row 0 is the prompt's last position, row j + 1 follows `tokens[j]`.
    package func verifyRowsForTesting(prompt: [Int], tokens: [Int]) throws -> (plain: [[Float]], spec: [[Float]]) {
        let vocab = weights.shape.vocab
        reset()
        try prefillBatch(Array(prompt.dropLast()))
        var plain = [try step(tokenId: prompt.last!)]
        for t in tokens { plain.append(try step(tokenId: t)) }
        reset()
        var row = [Float](repeating: 0, count: vocab)
        var first: Int32 = 0
        let p32 = prompt.map { Int32($0) }
        try checkStatus(p32.withUnsafeBufferPointer { pp in
            hasAssistant
                ? al_g4_assistant_prefill_begin(handle, pp.baseAddress!, Int32(pp.count), &row, &first)
                : al_g4_eagle3_prefill_begin(handle, pp.baseAddress!, Int32(pp.count), &row, &first)
        }, "prefill")
        var spec = [row]
        var toks = [Int32](repeating: 0, count: 32), parents = [Int32](repeating: 0, count: 32)
        var n: Int32 = 0
        if hasAssistant {
            n = al_g4_assistant_draft(handle, Int32(tokens[0]), Int32(tokens.count - 1), &toks)
        } else {
            try checkStatus(al_g4_eagle3_draft(handle, Int32(tokens[0]), Int32(tokens.count - 1), 0, 0, 0, &toks,
                                               &parents, &n), "draft")
        }
        guard Int(n) == tokens.count else { throw AntKernelsError.format("draft laid out \(n) nodes") }
        let t32 = tokens.map { Int32($0) }
        var am = [Int32](repeating: 0, count: 32)
        try checkStatus(al_g4_verify_nodes(handle, t32, n, 1, &am), "verify")
        for r in 0..<Int(n) {
            try checkStatus(al_g4_verify_logits_row(handle, Int32(r), &row), "row")
            spec.append(row)
        }
        reset()
        return (plain, spec)
    }

    /// The assistant's draft length `generate` uses: 4 tokens on E2B, 5 on E4B, and one more on the Radeon 780M on
    /// RADV, where verifying a longer chain costs little. There, greedy, 4 prompts of 256 tokens, medians of 3: E2B
    /// ran 69.5, 80.0 and 83.7 tok/s at K 3, 4 and 5; E4B 40.0, 43.2 and 44.7 at K 4, 5 and 6. On the RTX 5090, E2B
    /// ran 2.37x plain at K 4 and 2.34x at K 5.
    public var assistantDraftK: Int {
        (weights.shape.width <= 1536 ? 4 : 5) + (deviceName == "AMD Radeon 780M Graphics (RADV PHOENIX)" ? 1 : 0)
    }

    public func generateAssistant(prompt: [Int], maxTokens: Int, draftK: Int? = nil, sampling: Sampling = .greedy,
                                  stop: Set<Int>? = nil, resetCache: Bool = true,
                                  onToken: ((Int) -> Bool)? = nil) throws -> Generation {
        clearEagle3Stats()
        guard hasAssistant else {
            return try plainGenerate(prompt: prompt, maxTokens: maxTokens, sampling: sampling, stop: stop,
                                     resetCache: resetCache, onToken: onToken)
        }
        return try speculate(prompt: prompt, maxTokens: maxTokens, sampling: sampling, stop: stop,
                             resetCache: resetCache, onToken: onToken, assistant: true,
                             draftK: draftK ?? assistantDraftK, treeNodes: 0, maxDepth: 0, beamWidth: 0)
    }

    public func generateEagle3(prompt: [Int], maxTokens: Int, draftK: Int = 2, treeNodes: Int = 0,
                               maxDepth: Int = 5, beamWidth: Int = 4, sampling: Sampling = .greedy,
                               stop: Set<Int>? = nil, resetCache: Bool = true,
                               onToken: ((Int) -> Bool)? = nil) throws -> Generation {
        clearEagle3Stats()
        if hasAssistant && treeNodes == 0 {
            return try generateAssistant(prompt: prompt, maxTokens: maxTokens, draftK: draftK, sampling: sampling,
                                         stop: stop, resetCache: resetCache, onToken: onToken)
        }
        guard hasEagle3 else {
            return try plainGenerate(prompt: prompt, maxTokens: maxTokens, sampling: sampling, stop: stop,
                                     resetCache: resetCache, onToken: onToken)
        }
        // An EAGLE-3 chain drafts at most 5 tokens.
        return try speculate(prompt: prompt, maxTokens: maxTokens, sampling: sampling, stop: stop,
                             resetCache: resetCache, onToken: onToken, assistant: false, draftK: max(1, min(draftK, 5)),
                             treeNodes: treeNodes, maxDepth: maxDepth, beamWidth: beamWidth)
    }

    /// Decodes with the loaded assistant or EAGLE-3 draft when `speculative` is on, plainly otherwise; either way a seed
    /// draws the same tokens.
    public func generate(prompt: [Int], maxTokens: Int, sampling: Sampling = .greedy, stop: Set<Int>? = nil,
                         resetCache: Bool = true, onToken: ((Int) -> Bool)? = nil) throws -> Generation {
        clearEagle3Stats()
        if speculative && (hasAssistant || hasEagle3) {
            if hasAssistant {
                return try generateAssistant(prompt: prompt, maxTokens: maxTokens, draftK: draftKForTesting,
                                             sampling: sampling, stop: stop, resetCache: resetCache, onToken: onToken)
            }
            return try generateEagle3(prompt: prompt, maxTokens: maxTokens, draftK: draftKForTesting ?? 2,
                                      sampling: sampling, stop: stop, resetCache: resetCache, onToken: onToken)
        }
        return try plainGenerate(prompt: prompt, maxTokens: maxTokens, sampling: sampling, stop: stop,
                                 resetCache: resetCache, onToken: onToken)
    }

    /// Every call starts from zero counts, so a call that throws, stops at its first token or decodes plainly never
    /// reports the one before it.
    private func clearEagle3Stats() {
        lastSpeculationStats = nil
        lastEagle3Rounds = 0
        lastEagle3Accepted = 0
        lastEagle3Proposed = 0
        lastEagle3Emitted = 0
    }

    private func plainGenerate(prompt: [Int], maxTokens: Int, sampling: Sampling, stop: Set<Int>?,
                               resetCache: Bool, onToken: ((Int) -> Bool)?) throws -> Generation {
        lastSpeculationStats = nil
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
                guard logits.withUnsafeBufferPointer({
                    SpeculativeSampling.pickable($0, step: out.count, poison: nonFiniteStepForTesting)
                }) else { throw NonFiniteLogits(step: out.count) }
                let next = logits.withUnsafeBufferPointer { picker.pick($0) }
                if stops.contains(next) { stopped = true; break }
                out.append(next)
                if let onToken, !onToken(next) { break }
                if out.count == maxTokens { break }
                try step(tokenId: next, logits: &logits)
            }
            return Generation(tokens: out, stopped: stopped, promptTokens: prompt.count,
                              prefillSeconds: t1 - t0, decodeSeconds: ant_now() - t1)
        }
    }
}
#endif
