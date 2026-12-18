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

public final class DenseVulkanModel: @unchecked Sendable {
    public let weights: DenseLLMWeights
    public let deviceName: String
    private let handle: OpaquePointer
    private let maxContext: Int
    private var hBuf: [Float]

    public var position: Int { Int(al_dense_position(handle)) }

    /// Every matrix here is read on the GPU, the embedding table too when the file has its own.
    private static func makeMatDesc(_ m: AntLLMMatrix) throws -> al_dense_mat_desc {
        try m.requireVulkanReadable(by: "dense")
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
        return al_dense_mat_desc(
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

    public var hasEagle3: Bool { al_dense_has_eagle3(handle) != 0 }
    public private(set) var lastEagle3Rounds: Int = 0
    public private(set) var lastEagle3Accepted: Int = 0
    public private(set) var lastEagle3Proposed: Int = 0
    public private(set) var lastEagle3Emitted: Int = 0
    /// The sampled step whose logits the model treats as non-finite, for tests.
    package var nonFiniteStepForTesting: Int?

    public func loadEagle3(path: String) throws {
        var err = [CChar](repeating: 0, count: 256)
        let st = path.withCString { cpath in
            al_dense_load_eagle3_file(handle, cpath, &err, Int32(err.count))
        }
        guard st == AG_OK else {
            let msg = err.withUnsafeBufferPointer { buf -> String in
                let len = buf.firstIndex(of: 0) ?? buf.count
                return String(decoding: buf.prefix(len).map { UInt8(bitPattern: $0) }, as: UTF8.self)
            }
            throw AntKernelsError.format("Dense Vulkan EAGLE-3 load failed (\(st)): \(msg)")
        }
    }

    public init(path: String, context: Int = 2048, deviceIndex: Int = -1) throws {
        let w = try DenseLLMWeights(path: path)
        self.weights = w
        let s = w.shape
        let ctx = min(max(1, context), s.maxPositions)
        self.maxContext = ctx

        let layerDescs: [al_dense_layer_desc] = try w.layers.map { ly in
            try al_dense_layer_desc(
                in_norm: ly.inNorm,
                ff_norm: ly.ffNorm,
                qkv: Self.makeMatDesc(ly.qkv),
                o: Self.makeMatDesc(ly.o),
                gate_up: Self.makeMatDesc(ly.gateUp),
                down: Self.makeMatDesc(ly.down)
            )
        }

        let headDesc = try Self.makeMatDesc(w.head), embedDesc = try Self.makeMatDesc(w.embed)

        var code: Int32 = 0
        var err = [CChar](repeating: 0, count: 256)
        let h: OpaquePointer? = layerDescs.withUnsafeBufferPointer { lbp in
            var desc = al_dense_desc(
                layers: Int32(s.layers),
                width: Int32(s.width),
                vocab: Int32(s.vocab),
                max_ctx: Int32(ctx),
                heads: Int32(s.heads),
                kv_heads: Int32(s.kvHeads),
                head_dim: Int32(s.headDim),
                rope_dims: Int32(s.ropeDims),
                ff: Int32(s.ff),
                has_log_attn_scale: s.hasLogAttnScale ? 1 : 0,
                eps: w.eps,
                rope_mscale: w.ropeMscale,
                attn_scale_beta: w.attnScaleBeta,
                attn_scale_floor: w.attnScaleFloor,
                inv_freq: w.invFreq,
                final_norm: w.finalNorm,
                head: headDesc,
                embed: embedDesc,
                layer_descs: lbp.baseAddress
            )
            return al_dense_open(Int32(deviceIndex), &desc, &code, &err, Int32(err.count))
        }
        guard let handle = h else {
            let msg = err.withUnsafeBufferPointer { buf -> String in
                let len = buf.firstIndex(of: 0) ?? buf.count
                return String(decoding: buf.prefix(len).map { UInt8(bitPattern: $0) }, as: UTF8.self)
            }
            throw AntKernelsError.format("Dense Vulkan init failed (\(code)): \(msg)")
        }
        self.handle = handle
        self.deviceName = String(cString: al_dense_device_name(handle))
        self.hBuf = [Float](repeating: 0, count: s.width)
        try? loadEagle3(path: path)
        // A file without a draft of its own speculates with one saved next to it.
        if !hasEagle3, let sibling = DraftSidecar.eagle3(nextTo: path, width: s.width, vocab: s.vocab) {
            try? loadEagle3(path: sibling)
        }
        speculative = VulkanAutoSpeculation.drafts(deviceName: deviceName)
    }

    deinit {
        al_dense_close(handle)
    }

    public func reset() {
        al_dense_reset(handle)
    }

    private func fillInput(tokenId: Int) {
        var embC = weights.embed.cMat()
        hBuf.withUnsafeMutableBufferPointer { hp in
            ant_llm_dequant_row(&embC, Int32(tokenId), hp.baseAddress!)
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
        fillInput(tokenId: tokenId)
        let st: Int32 = hBuf.withUnsafeBufferPointer { hp in
            if computeLogits {
                return logits.withUnsafeMutableBufferPointer { lp in
                    al_dense_step(handle, hp.baseAddress!, 1, lp.baseAddress!, nil)
                }
            } else {
                return al_dense_step(handle, hp.baseAddress!, 0, nil, nil)
            }
        }
        guard st == AG_OK else { throw AntKernelsError.format("Dense Vulkan step failed (\(st))") }
    }

    public func stepGreedy(tokenId: Int, computeLogits: Bool = true) throws -> Int {
        let s = weights.shape
        guard tokenId >= 0 && tokenId < s.vocab else {
            throw AntKernelsError.format("token \(tokenId) outside vocab 0..<\(s.vocab)")
        }
        guard position < maxContext else {
            throw AntKernelsError.format("position \(position) reached context limit \(maxContext)")
        }
        fillInput(tokenId: tokenId)
        var nextTok: Int32 = 0
        let st: Int32 = hBuf.withUnsafeBufferPointer { hp in
            if computeLogits {
                return al_dense_step(handle, hp.baseAddress!, 1, nil, &nextTok)
            } else {
                return al_dense_step(handle, hp.baseAddress!, 0, nil, nil)
            }
        }
        guard st == AG_OK else { throw AntKernelsError.format("Dense Vulkan step failed (\(st))") }
        return Int(nextTok)
    }

    private func prefillBatch(_ tokens: [Int]) throws {
        guard !tokens.isEmpty else { return }
        let s = weights.shape
        let W = s.width
        for tok in tokens {
            guard tok >= 0 && tok < s.vocab else {
                throw AntKernelsError.format("token \(tok) outside vocab 0..<\(s.vocab)")
            }
        }
        guard position + tokens.count <= maxContext else {
            throw AntKernelsError.format("position \(position) + \(tokens.count) exceeds context \(maxContext)")
        }
        var hBatch = [Float](repeating: 0, count: tokens.count * W)
        var embC = weights.embed.cMat()
        hBatch.withUnsafeMutableBufferPointer { hp in
            for (t, tok) in tokens.enumerated() {
                ant_llm_dequant_row(&embC, Int32(tok), hp.baseAddress! + t * W)
            }
        }
        let st: Int32 = hBatch.withUnsafeBufferPointer { hp in
            al_dense_prefill_batch(handle, hp.baseAddress!, Int32(tokens.count))
        }
        guard st == AG_OK else { throw AntKernelsError.format("Dense Vulkan prefill failed (\(st))") }
    }

    /// Whether `generate` drafts with a loaded EAGLE-3 file. Takes effect on the next call.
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
        guard st == AG_OK else { throw AntKernelsError.format("Dense Vulkan \(what) failed (\(st))") }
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
            al_dense_eagle3_prefill_begin(handle, pp.baseAddress!, Int32(pp.count), &row, &first)
        }, "prefill")
        var spec = [row]
        var toks = [Int32](repeating: 0, count: 32), parents = [Int32](repeating: 0, count: 32)
        var n: Int32 = 0
        try checkStatus(al_dense_eagle3_draft(handle, Int32(tokens[0]), Int32(tokens.count - 1), 0, 0, 0, &toks,
                                              &parents, &n), "draft")
        guard Int(n) == tokens.count else { throw AntKernelsError.format("draft laid out \(n) nodes") }
        let t32 = tokens.map { Int32($0) }
        var am = [Int32](repeating: 0, count: 32)
        try checkStatus(al_dense_verify_nodes(handle, t32, n, 1, &am), "verify")
        for r in 0..<Int(n) {
            try checkStatus(al_dense_verify_logits_row(handle, Int32(r), &row), "row")
            spec.append(row)
        }
        reset()
        return (plain, spec)
    }

    /// Milliseconds per verify matvec of `rows` rows; see al_dense_time_matvec. Negative when the mode can't run.
    /// Tests only: whether this device and driver may run verify's multi-row twins, and whether the loaded draft's
    /// verify runs them, having passed the load-time check against decode's shader.
    package var multiRowStateForTesting: (allowed: Bool, on: Bool) {
        let s = al_dense_test_mr_state(handle)
        return (s & 1 != 0, s & 2 != 0)
    }

    /// Tests only: makes later draft loads on this thread check a twin that is off by one rounding, so the twins turn
    /// off. Loads on other threads check as usual.
    package static func breakMultiRowCheckForTesting(_ on: Bool) { al_dense_test_break_mr_check(on ? 1 : 0) }

    package func timeMatvecForTesting(op: Int, kind: Int, outRows: Int, cols: Int, rows: Int, mode: Int,
                                      reps: Int) -> Double {
        al_dense_time_matvec(handle, Int32(op), Int32(kind), Int32(outRows), Int32(cols), Int32(rows), Int32(mode),
                             Int32(reps))
    }

    /// One matvec op over `rows` rows of x through decode's shader a row at a time and through the verify path; see
    /// al_dense_test_matvec. Nil when the device can't pin decode's subgroup size.
    package func matvecRowsForTesting(op: Int, kind: Int, outRows: Int, cols: Int, rows: Int, codes: [UInt8],
                                      scales: [UInt8], high: [UInt8]?, x: [Float], ple: [Float]?,
                                      mode: Int) throws -> (decode: [Float], verify: [Float])? {
        var yd = [Float](repeating: 0, count: rows * (op == 1 || op == 2 ? outRows / 2 : outRows))
        var yv = yd
        let st = codes.withUnsafeBytes { c in scales.withUnsafeBytes { s in
            (high ?? []).withUnsafeBytes { h in (ple ?? []).withUnsafeBufferPointer { pl in
                al_dense_test_matvec(handle, Int32(op), Int32(kind), Int32(outRows), Int32(cols), Int32(rows),
                                     c.baseAddress, c.count, s.baseAddress, s.count,
                                     high == nil ? nil : h.baseAddress, h.count, x, ple == nil ? nil : pl.baseAddress,
                                     &yd, &yv, Int32(mode))
            } }
        } }
        if st == AG_UNSUPPORTED { return nil }
        try checkStatus(st, "test matvec")
        return (yd, yv)
    }

    public func generateEagle3(prompt: [Int], maxTokens: Int, draftK: Int = 2, treeNodes: Int = 0,
                               maxDepth: Int = 5, beamWidth: Int = 4, sampling: Sampling = .greedy,
                               stop: Set<Int>? = nil, resetCache: Bool = true,
                               onToken: ((Int) -> Bool)? = nil) throws -> Generation {
        // An EAGLE-3 chain drafts at most 5 tokens.
        let draftK = max(1, min(draftK, 5))
        clearEagle3Stats()
        guard hasEagle3 else {
            return try plainGenerate(prompt: prompt, maxTokens: maxTokens, sampling: sampling, stop: stop,
                                     resetCache: resetCache, onToken: onToken)
        }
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
        let hooks = HostSpeculationHooks(
            vocab: s.vocab, maxContext: maxContext,
            position: { [self] in position },
            prefill: { [self] lp in
                var first: Int32 = -1
                let st = prompt.map { Int32($0) }.withUnsafeBufferPointer { pp in
                    al_dense_eagle3_prefill_begin(handle, pp.baseAddress!, Int32(pp.count), lp, &first)
                }
                try checkStatus(st, "EAGLE-3 prefill")
                return Int(first)
            },
            draft: { [self] anchor, toks, parents in
                var n: Int32 = 0
                try checkStatus(al_dense_eagle3_draft(handle, Int32(anchor), Int32(draftK), Int32(treeNodes),
                                                      Int32(maxDepth), Int32(beamWidth), toks, parents, &n), "EAGLE-3 draft")
                return Int(n)
            },
            verify: { [self] toks, n, wantLogits, argmax in
                try checkStatus(al_dense_verify_nodes(handle, toks, Int32(n), wantLogits ? 1 : 0, argmax), "verify")
            },
            logitsRow: { [self] row, out in
                try checkStatus(al_dense_verify_logits_row(handle, Int32(row), out), "verify logits")
            },
            commit: { [self] path, tokens in
                try checkStatus(al_dense_eagle3_commit(handle, path, tokens, Int32(path.count)), "EAGLE-3 commit")
            },
            plainStep: { [self] tok, lp in
                var next: Int32 = -1
                try checkStatus(al_dense_eagle3_plain_step(handle, Int32(tok), lp, &next), "EAGLE-3 step")
                return Int(next)
            },
            finish: { [self] in
                try checkStatus(al_dense_eagle3_finish(handle), "EAGLE-3 finish")
            },
            roundNodes: treeNodes > 0 ? treeNodes : draftK + 1,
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

    /// Decodes with the loaded EAGLE-3 draft when `speculative` is on, plainly otherwise; either way a seed draws the
    /// same tokens.
    public func generate(prompt: [Int], maxTokens: Int, sampling: Sampling = .greedy, stop: Set<Int>? = nil,
                         resetCache: Bool = true, onToken: ((Int) -> Bool)? = nil) throws -> Generation {
        clearEagle3Stats()
        if speculative && hasEagle3 {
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
