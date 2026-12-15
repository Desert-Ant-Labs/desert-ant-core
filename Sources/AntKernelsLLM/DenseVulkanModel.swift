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

    private static func makeMatDesc(_ m: AntLLMMatrix) throws -> al_dense_mat_desc {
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
    public private(set) var lastEagle3Emitted: Int = 0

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

        let headDesc = try Self.makeMatDesc(w.head)
        let embedDesc = try Self.makeMatDesc(w.embed)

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
        let s = weights.shape
        guard tokenId >= 0 && tokenId < s.vocab else {
            throw AntKernelsError.format("token \(tokenId) outside vocab 0..<\(s.vocab)")
        }
        guard position < maxContext else {
            throw AntKernelsError.format("position \(position) reached context limit \(maxContext)")
        }
        fillInput(tokenId: tokenId)
        var logits = computeLogits ? [Float](repeating: 0, count: s.vocab) : []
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

    public func generateEagle3(prompt: [Int], maxTokens: Int, draftK: Int = 2, treeNodes: Int = 0,
                               maxDepth: Int = 5, beamWidth: Int = 4, stop: Set<Int>? = nil,
                               resetCache: Bool = true, onToken: ((Int) -> Bool)? = nil) throws -> Generation {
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
            al_dense_eagle3_prefill(handle, pp.baseAddress!, Int32(prompt32.count), &firstTok)
        }
        guard pst == AG_OK else { throw AntKernelsError.format("Dense Vulkan EAGLE-3 prefill failed (\(pst))") }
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
                al_dense_eagle3_step(handle, Int32(anchor), Int32(draftK), Int32(treeNodes),
                                     Int32(maxDepth), Int32(beamWidth), ep.baseAddress!, &nOut, &stStats)
            }
            guard sst == AG_OK else { throw AntKernelsError.format("Dense Vulkan EAGLE-3 step failed (\(sst))") }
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
