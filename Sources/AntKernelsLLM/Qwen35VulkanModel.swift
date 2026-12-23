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

public final class Qwen35VulkanModel: @unchecked Sendable {
    public let weights: Qwen35Weights
    public let deviceName: String
    private let handle: OpaquePointer
    private let maxContext: Int
    private var hBuf: [Float]
    private var mtpMultimodalStale = false
    private var mropeDelta: Int = 0

    public var position: Int { Int(al_q35_position(handle)) }

    /// Whether generate drafts tokens with the file's MTP head and verifies them in one pass. Takes effect on the next
    /// call. Output is the same either way: greedy gives the same tokens, sampled the same tokens for a seed. Left to
    /// the model (init's `speculative` nil), it is on where drafting measured faster (`Qwen35VulkanAutoSpeculation`)
    /// and off elsewhere. On, every call drafts every round to its end, whatever its drafts accept;
    /// `lastSpeculationStats` reports each call.
    public var speculative: Bool
    /// Rounds, drafted tokens and accepted drafts of the last generate call; nil when it ran no verify round.
    public private(set) var lastSpeculationStats: SpeculationStats?
    /// Whether this model can speculate on this GPU: the file has an MTP head that runs here.
    public var canSpeculate: Bool { al_q35_has_mtp(handle) != 0 }
    /// Drafts a round, 1 to 4: two on the 4B, where a third costs more verify time than it earns on the 780M, three on
    /// wider models.
    package var draftK: Int
    /// A step the tests treat as having non-finite logits.
    package var nonFiniteStepForTesting: Int?
    /// The token groups (token / 4) the draft head proposes from: the first `draftVocab` tokens, then those the
    /// conversation used.
    private var shortlist: [Int32] = []
    private var shortlistSeen = Set<Int32>()
    /// The tokens the draft head always proposes from, before the conversation's own: up to 32768.
    package var draftVocab: Int

    private static var emptyMat: al_q35_mat_desc {
        al_q35_mat_desc(
            kind: 0, rows: 0, cols: 0, codes: nil, codes_bytes: 0, scales: nil, scales_bytes: 0, high: nil, high_bytes: 0
        )
    }

    private static func makeMatDesc(_ m: AntLLMMatrix?) -> al_q35_mat_desc {
        guard let m else { return emptyMat }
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
        return al_q35_mat_desc(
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

    /// A matrix the model's own passes read on the GPU. The MTP head's descriptor, the embedding table included, takes
    /// `makeMatDesc` unchecked: al_q35_open turns off a head it can't run, and the model decodes a token at a time.
    private static func gpuMatDesc(_ m: AntLLMMatrix?) throws -> al_q35_mat_desc {
        try m?.requireVulkanReadable(by: "Qwen3.5")
        return makeMatDesc(m)
    }

    /// `speculative` nil leaves the choice to the GPU: `Qwen35VulkanAutoSpeculation`.
    public init(path: String, context: Int = 2048, deviceIndex: Int = -1, speculative: Bool? = nil) throws {
        let w = try Qwen35Weights(path: path)
        self.weights = w
        self.speculative = false
        let s = w.shape
        let ctx = min(max(1, context), s.maxPositions)
        self.maxContext = ctx
        self.draftVocab = min(s.vocab, 32768)
        self.draftK = s.width <= 2560 ? 2 : 3

        let layerDescs: [al_q35_layer_desc] = try w.layers.map { ly in
            try al_q35_layer_desc(
                is_full_attn: ly.isFullAttention ? 1 : 0,
                norm1: ly.norm1,
                norm2: ly.norm2,
                qkv: Self.gpuMatDesc(ly.qkv),
                z: Self.gpuMatDesc(ly.z),
                ba: Self.gpuMatDesc(ly.ba),
                out: Self.gpuMatDesc(ly.out),
                conv: ly.conv,
                decay: ly.decay,
                dt_bias: ly.dtBias,
                gnorm: ly.gnorm,
                q: Self.gpuMatDesc(ly.q),
                kv: Self.gpuMatDesc(ly.kv),
                o: Self.gpuMatDesc(ly.o),
                q_norm: ly.qNorm,
                k_norm: ly.kNorm,
                gate_up: Self.gpuMatDesc(ly.gateUp),
                down: Self.gpuMatDesc(ly.down)
            )
        }
        var mtpDesc: al_q35_mtp_desc? = w.mtp.flatMap { m in
            guard let q = m.layer.q, let kv = m.layer.kv, let o = m.layer.o,
                  let qn = m.layer.qNorm, let kn = m.layer.kNorm else { return nil }
            return al_q35_mtp_desc(
                enorm: m.enorm, hnorm: m.hnorm, norm: m.norm, fc: Self.makeMatDesc(m.fc),
                norm1: m.layer.norm1, norm2: m.layer.norm2, q_norm: qn, k_norm: kn,
                q: Self.makeMatDesc(q), kv: Self.makeMatDesc(kv), o: Self.makeMatDesc(o),
                gate_up: Self.makeMatDesc(m.layer.gateUp), down: Self.makeMatDesc(m.layer.down),
                embed: Self.makeMatDesc(w.embed))
        }

        let headDesc = try Self.gpuMatDesc(w.head)

        var code: Int32 = 0
        var err = [CChar](repeating: 0, count: 256)
        let h: OpaquePointer? = layerDescs.withUnsafeBufferPointer { lbp in
          Self.withOptionalPointer(&mtpDesc) { mtpPtr in
            var desc = al_q35_desc(
                layers: Int32(s.layers),
                width: Int32(s.width),
                vocab: Int32(s.vocab),
                max_ctx: Int32(ctx),
                heads: Int32(s.heads),
                kv_heads: Int32(s.kvHeads),
                head_dim: Int32(s.headDim),
                rope_dims: Int32(s.ropeDims),
                lin_k_heads: Int32(s.linKHeads),
                lin_v_heads: Int32(s.linVHeads),
                lin_k_dim: Int32(s.linKDim),
                lin_v_dim: Int32(s.linVDim),
                conv_kernel: Int32(s.convKernel),
                ff: Int32(s.ff),
                eps: w.eps,
                inv_freq: w.invFreq,
                final_norm: w.finalNorm,
                head: headDesc,
                layer_descs: lbp.baseAddress,
                mtp: mtpPtr
            )
            return al_q35_open(Int32(deviceIndex), &desc, &code, &err, Int32(err.count))
          }
        }
        guard let handle = h else {
            let msg = err.withUnsafeBufferPointer { buf -> String in
                let len = buf.firstIndex(of: 0) ?? buf.count
                return String(decoding: buf.prefix(len).map { UInt8(bitPattern: $0) }, as: UTF8.self)
            }
            throw AntKernelsError.format("Qwen3.5 Vulkan init failed (\(code)): \(msg)")
        }
        self.handle = handle
        self.deviceName = String(cString: al_q35_device_name(handle))
        self.speculative = speculative ?? Qwen35VulkanAutoSpeculation.drafts(on: deviceName)
        self.hBuf = [Float](repeating: 0, count: s.width)
    }

    deinit {
        al_q35_close(handle)
    }

    private static func withOptionalPointer<T, R>(_ v: inout T?, _ body: (UnsafePointer<T>?) -> R) -> R {
        guard var value = v else { return body(nil) }
        return withUnsafePointer(to: &value) { body($0) }
    }

    public func reset() {
        mtpMultimodalStale = false
        mropeDelta = 0
        al_q35_reset(handle)
    }

    private func fillInput(tokenId: Int) {
        var embedC = weights.embed.cMat()
        hBuf.withUnsafeMutableBufferPointer { hp in
            ant_llm_dequant_row(&embedC, Int32(tokenId), hp.baseAddress!)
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
                    al_q35_step(handle, hp.baseAddress!, 1, lp.baseAddress!, nil)
                }
            } else {
                return al_q35_step(handle, hp.baseAddress!, 0, nil, nil)
            }
        }
        guard st == AG_OK else { throw AntKernelsError.format("Qwen3.5 Vulkan step failed (\(st))") }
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
                return al_q35_step(handle, hp.baseAddress!, 1, nil, &nextTok)
            } else {
                return al_q35_step(handle, hp.baseAddress!, 0, nil, nil)
            }
        }
        guard st == AG_OK else { throw AntKernelsError.format("Qwen3.5 Vulkan step failed (\(st))") }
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
        var embedC = weights.embed.cMat()
        hBatch.withUnsafeMutableBufferPointer { hp in
            for (t, tok) in tokens.enumerated() {
                ant_llm_dequant_row(&embedC, Int32(tok), hp.baseAddress! + t * W)
            }
        }
        let st: Int32 = hBatch.withUnsafeBufferPointer { hp in
            al_q35_prefill_batch(handle, hp.baseAddress!, Int32(tokens.count))
        }
        guard st == AG_OK else { throw AntKernelsError.format("Qwen3.5 Vulkan prefill failed (\(st))") }
    }

    private func recordRound(drafted: Int, accepted: Int) {
        var st = lastSpeculationStats ?? SpeculationStats()
        st.rounds += 1
        st.drafted += drafted
        st.accepted += accepted
        lastSpeculationStats = st
    }

    /// Adds a token's group to the draft shortlist; true when it was new.
    private func addToShortlist(_ tok: Int) -> Bool {
        guard draftVocab < weights.shape.vocab, tok >= draftVocab, tok < weights.shape.vocab else { return false }
        let g = Int32(tok >> 2)
        guard shortlistSeen.insert(g).inserted else { return false }
        shortlist.append(g)
        return true
    }

    private func sendShortlist() {
        shortlist.withUnsafeBufferPointer { sp in
            _ = al_q35_mtp_set_shortlist(handle, sp.baseAddress, Int32(sp.count))
        }
    }

    /// The shortlist for a call: the first `draftVocab` tokens, the chat template's special tokens, the prompt.
    private func startShortlist(prompt: [Int]) {
        shortlist = (0..<Int32(draftVocab >> 2)).map { $0 }
        shortlistSeen = []
        let vocab = weights.shape.vocab
        for t in stride(from: 248044, to: min(248076, vocab), by: 4) { _ = addToShortlist(t) }
        for tok in prompt { _ = addToShortlist(tok) }
        sendShortlist()
    }

    /// One round: the draft head proposes up to `k` tokens after `root`, and the model runs over the root and the
    /// drafts in one pass. `prev` is the token fed before the root. Returns the drafts with, for greedy, the argmax at
    /// each verified position, else a pointer to each position's logits.
    private func round(prev: Int, root: Int, k: Int, logits: Bool, drafts: inout [Int32], argmax: inout [Int32])
        throws -> (k: Int, logits: UnsafePointer<Float>?, stride: Int)? {
        let W = weights.shape.width
        var embedC = weights.embed.cMat()
        var rows = [Float](repeating: 0, count: 2 * W)
        rows.withUnsafeMutableBufferPointer { rp in
            ant_llm_dequant_row(&embedC, Int32(prev), rp.baseAddress!)
            ant_llm_dequant_row(&embedC, Int32(root), rp.baseAddress! + W)
        }
        var kOut: Int32 = 0, stride: Int32 = 0
        var lp: UnsafePointer<Float>?
        let st: Int32 = rows.withUnsafeBufferPointer { rp in
            drafts.withUnsafeMutableBufferPointer { dp in
                argmax.withUnsafeMutableBufferPointer { ap in
                    al_q35_mtp_round(handle, rp.baseAddress!, rp.baseAddress! + W, Int32(k), logits ? 1 : 0,
                                     dp.baseAddress!, &kOut, ap.baseAddress!, &lp, &stride)
                }
            }
        }
        if st == AG_UNSUPPORTED { return nil }
        guard st == AG_OK else { throw AntKernelsError.format("Qwen3.5 Vulkan MTP round failed (\(st))") }
        return (Int(kOut), lp, Int(stride))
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

        // With speculation on, the draft head takes every position, prefill included, so the next turn drafts from
        // the whole conversation.
        let keepHead = canSpeculate && speculative && !mtpMultimodalStale
        al_q35_mtp_set_enabled(handle, keepHead ? 1 : 0)
        lastSpeculationStats = nil
        var speculate = keepHead && maxTokens > 1
        let greedy = sampling == .greedy
        let vocab = weights.shape.vocab
        let maxK = max(1, min(draftK, 4))
        var drafts = [Int32](repeating: 0, count: 8)
        var argmax = [Int32](repeating: 0, count: 8)
        defer { _ = al_q35_mtp_flush(handle) }

        let t0 = ant_now()
        if prompt.count > 1 {
            try prefillBatch(Array(prompt.dropLast()))
        }
        var picker = Picker(sampling)
        var logits: [Float] = []
        let poison = nonFiniteStepForTesting
        func pickPlain() throws -> Int {
            guard logits.withUnsafeBufferPointer({ pickable($0, step: out.count, poison: poison) }) else {
                throw NonFiniteLogits(step: out.count)
            }
            return logits.withUnsafeBufferPointer { picker.pick($0) }
        }
        var next = 0
        if greedy {
            next = try stepGreedy(tokenId: prompt.last!, computeLogits: true)
        } else {
            logits = try step(tokenId: prompt.last!, computeLogits: true)
        }
        let t1 = ant_now()
        func done() -> Generation {
            Generation(tokens: out, stopped: stopped, promptTokens: prompt.count,
                       prefillSeconds: t1 - t0, decodeSeconds: ant_now() - t1)
        }
        guard maxTokens > 0 else { return done() }
        if !greedy { next = try pickPlain() }
        if speculate {
            startShortlist(prompt: prompt)
            if addToShortlist(next) { sendShortlist() }
        }
        var fed = prompt.last!
        // Whether `next` still has to be written: a round writes its own picks, the last one included.
        var unwritten = true
        func emit(_ tok: Int) -> Bool {
            if stops.contains(tok) { stopped = true; return false }
            out.append(tok)
            if let onToken, !onToken(tok) { return false }
            return out.count < maxTokens
        }
        while true {
            if unwritten {
                if stops.contains(next) { stopped = true; break }
                out.append(next)
                if let onToken, !onToken(next) { break }
                if out.count == maxTokens { break }
            }
            unwritten = true
            let curK = min(maxK, maxTokens - out.count - 1, maxContext - position - 1)
            var verified: (k: Int, logits: UnsafePointer<Float>?, stride: Int)?
            // A GPU without the draft head's kernels decodes the rest of the call plainly; the call's stats count only
            // the rounds it ran.
            if speculate && curK > 0 {
                verified = try round(prev: fed, root: next, k: curK, logits: !greedy, drafts: &drafts, argmax: &argmax)
                if verified == nil { speculate = false }
            }
            guard let verified else {
                fed = next
                if greedy {
                    next = try stepGreedy(tokenId: next, computeLogits: true)
                } else {
                    try step(tokenId: next, logits: &logits)
                    next = try pickPlain()
                }
                continue
            }
            let anchor = next, written = out.count, k = verified.k
            let node: (Int) -> Int = { $0 == 0 ? anchor : Int(drafts[$0 - 1]) }
            var m = 0, ended = false, nonFinite: Int?
            if let lp = verified.logits {
                let walk = SampledDraftWalk.chain(
                    count: k + 1, drafted: node, written: written, picker: &picker, poison: poison,
                    logits: { UnsafeBufferPointer(start: lp + $0 * verified.stride, count: vocab) },
                    emit: emit)
                m = walk.nodes.count
                ended = walk.ended
                nonFinite = walk.nonFiniteStep
                next = walk.last
            } else {
                // The argmax at each position in order; one equal to the next draft accepts it.
                for j in 0...k {
                    let pick = Int(argmax[j])
                    m += 1
                    next = pick
                    if !emit(pick) { ended = true; break }
                    if j == k || pick != node(j + 1) { break }
                }
            }
            guard al_q35_mtp_accept(handle, Int32(m)) == AG_OK else {
                throw AntKernelsError.format("Qwen3.5 Vulkan MTP accept failed")
            }
            recordRound(drafted: k, accepted: m - 1)
            fed = node(m - 1)
            // A verified position's logits were not finite: the cache holds what plain decoding has fed when it throws.
            if let step = nonFinite {
                _ = al_q35_mtp_flush(handle)
                throw NonFiniteLogits(step: step)
            }
            if ended { break }
            var added = false
            for tok in out[written...] { added = addToShortlist(tok) || added }
            if added { sendShortlist() }
            unwritten = false
        }
        return done()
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
        if al_q35_has_mtp(handle) != 0 { al_q35_mtp_set_enabled(handle, 0) }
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
        var embC = weights.embed.cMat()
        hBatch.withUnsafeMutableBufferPointer { hp in
            for (t, tok) in tokens.enumerated() {
                let row = hp.baseAddress! + t * W
                if let hit = lookup[t] {
                    let sp = input.spans[hit.spanIndex]
                    sp.embeddings.withUnsafeBufferPointer { ep in
                        _ = memcpy(row, ep.baseAddress! + hit.rowInSpan * W, W * 4)
                    }
                } else {
                    ant_llm_dequant_row(&embC, Int32(tok), row)
                }
            }
        }

        let t0 = ant_now()
        if tokens.count > 1 {
            let st: Int32 = hBatch.withUnsafeBufferPointer { hp in
                if let p3 = pos3Interleaved {
                    return p3.withUnsafeBufferPointer { pp in
                        al_q35_prefill_batch_mrope(handle, hp.baseAddress!, Int32(tokens.count - 1), pp.baseAddress!)
                    }
                }
                return al_q35_prefill_batch(handle, hp.baseAddress!, Int32(tokens.count - 1))
            }
            guard st == AG_OK else { throw AntKernelsError.format("Qwen3.5 Vulkan multimodal prefill failed (\(st))") }
        }
        let lastH = (tokens.count - 1) * W
        let lastP3Off = (tokens.count - 1) * 3
        var next = 0
        if case .greedy = sampling {
            var tok32: Int32 = 0
            let st: Int32 = hBatch.withUnsafeBufferPointer { hp in
                if let p3 = pos3Interleaved {
                    return p3.withUnsafeBufferPointer { pp in
                        al_q35_step_mrope(handle, hp.baseAddress! + lastH, 1, nil, &tok32, pp.baseAddress! + lastP3Off)
                    }
                }
                return al_q35_step(handle, hp.baseAddress! + lastH, 1, nil, &tok32)
            }
            guard st == AG_OK else { throw AntKernelsError.format("Qwen3.5 Vulkan multimodal step failed (\(st))") }
            next = Int(tok32)
        } else {
            var logits = [Float](repeating: 0, count: s.vocab)
            let st: Int32 = hBatch.withUnsafeBufferPointer { hp in
                logits.withUnsafeMutableBufferPointer { lp in
                    if let p3 = pos3Interleaved {
                        return p3.withUnsafeBufferPointer { pp in
                            al_q35_step_mrope(handle, hp.baseAddress! + lastH, 1, lp.baseAddress!, nil, pp.baseAddress! + lastP3Off)
                        }
                    }
                    return al_q35_step(handle, hp.baseAddress! + lastH, 1, lp.baseAddress!, nil)
                }
            }
            guard st == AG_OK else { throw AntKernelsError.format("Qwen3.5 Vulkan multimodal step failed (\(st))") }
            guard logits.withUnsafeBufferPointer({ pickable($0, step: 0, poison: nonFiniteStepForTesting) }) else {
                throw NonFiniteLogits(step: 0)
            }
            next = logits.withUnsafeBufferPointer { picker.pick($0) }
        }
        mropeDelta = input.mropePositionDelta
        al_q35_set_mrope_delta(handle, Int32(input.mropePositionDelta))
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

/// Whether a GPU drafts by default. A device class drafts once it measures faster with drafts than without on the
/// v0.2.1 Silver files, greedy and sampled (0.6/40/0.95), 256 tokens, 3-run medians: the Radeon 780M on RADV (Phoenix)
/// ran the 4B at 1.74-1.79x and the 9B at 2.2-2.5x, the GeForce RTX 5090 the 4B at 1.68x and the 9B at 1.62x. Every
/// other GPU, other RTX cards and the other Phoenix GPUs (760M, 740M) included, decodes plainly until it is measured. The
/// names are exact, so a driver that renames a measured GPU decodes plainly too.
public enum Qwen35VulkanAutoSpeculation {
    public static func drafts(on deviceName: String) -> Bool {
        deviceName == "AMD Radeon 780M Graphics (RADV PHOENIX)" || deviceName == "NVIDIA GeForce RTX 5090"
    }
}
#endif
