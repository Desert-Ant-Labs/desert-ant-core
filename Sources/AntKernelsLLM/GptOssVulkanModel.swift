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

public final class GptOssVulkanModel: @unchecked Sendable {
    public let weights: GptOssWeights
    public let deviceName: String
    private let handle: OpaquePointer
    private let maxContext: Int
    private var hBuf: [Float]

    public var position: Int { Int(al_gpt_position(handle)) }

    private static func makeMatDesc(_ m: AntLLMMatrix) -> al_gpt_mat_desc {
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
        case .q5, .nl3: highBytes = m.rows * (m.cols / 8)
        default: highBytes = 0
        }
        return al_gpt_mat_desc(
            kind: m.kind.rawValue,
            rows: Int32(m.rows),
            cols: Int32(m.cols),
            codes: m.codes,
            codes_bytes: codesBytes,
            scales: m.scales,
            scales_bytes: scalesBytes,
            high: m.high,
            high_bytes: highBytes,
            outer_scales: m.outerScales,
            outer_count: Int32(m.expertCount)
        )
    }

    public init(path: String, context: Int = 2048, deviceIndex: Int = -1) throws {
        let w = try GptOssWeights(path: path)
        self.weights = w
        let s = w.shape
        let ctx = min(max(1, context), s.maxPositions)
        self.maxContext = ctx

        let layerDescs: [al_gpt_layer_desc] = w.layers.map { ly in
            al_gpt_layer_desc(
                is_global: ly.isGlobal ? 1 : 0,
                in_norm: ly.inNorm,
                qkv_bias: ly.qkvBias,
                sinks: ly.sinks,
                o_bias: ly.oBias,
                ff_norm: ly.ffNorm,
                router_bias: ly.routerBias,
                gate_up_bias: ly.gateUpBias,
                down_bias: ly.downBias,
                qkv: Self.makeMatDesc(ly.qkv),
                o: Self.makeMatDesc(ly.o),
                router: Self.makeMatDesc(ly.router),
                gate_up: Self.makeMatDesc(ly.gateUp),
                down: Self.makeMatDesc(ly.down)
            )
        }

        var code: Int32 = 0
        var err = [CChar](repeating: 0, count: 256)
        let h: OpaquePointer? = layerDescs.withUnsafeBufferPointer { lbp in
            var desc = al_gpt_desc(
                layers: Int32(s.layers),
                width: Int32(s.width),
                vocab: Int32(s.vocab),
                max_ctx: Int32(ctx),
                heads: Int32(s.heads),
                kv_heads: Int32(s.kvHeads),
                head_dim: Int32(s.headDim),
                ff: Int32(s.ff),
                experts: Int32(s.experts),
                top_k: Int32(s.topK),
                slide_window: Int32(s.slideWindow),
                eps: w.eps,
                swiglu_alpha: w.swigluAlpha,
                swiglu_limit: w.swigluLimit,
                rope_mscale: w.ropeMscale,
                inv_freq: w.invFreq,
                final_norm: w.finalNorm,
                head: Self.makeMatDesc(w.head),
                layer_descs: lbp.baseAddress
            )
            return al_gpt_open(Int32(deviceIndex), &desc, &code, &err, Int32(err.count))
        }
        guard let handle = h else {
            let msg = err.withUnsafeBufferPointer { buf -> String in
                let len = buf.firstIndex(of: 0) ?? buf.count
                return String(decoding: buf.prefix(len).map { UInt8(bitPattern: $0) }, as: UTF8.self)
            }
            throw AntKernelsError.format("GPT-OSS Vulkan init failed (\(code)): \(msg)")
        }
        self.handle = handle
        self.deviceName = String(cString: al_gpt_device_name(handle))
        self.hBuf = [Float](repeating: 0, count: s.width)
    }

    deinit {
        al_gpt_close(handle)
    }

    public func reset() {
        al_gpt_reset(handle)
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
                    al_gpt_step(handle, hp.baseAddress!, 1, lp.baseAddress!, nil)
                }
            } else {
                return al_gpt_step(handle, hp.baseAddress!, 0, nil, nil)
            }
        }
        guard st == AG_OK else { throw AntKernelsError.format("GPT-OSS Vulkan step failed (\(st))") }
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
                return al_gpt_step(handle, hp.baseAddress!, 1, nil, &nextTok)
            } else {
                return al_gpt_step(handle, hp.baseAddress!, 0, nil, nil)
            }
        }
        guard st == AG_OK else { throw AntKernelsError.format("GPT-OSS Vulkan step failed (\(st))") }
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
            al_gpt_prefill_batch(handle, hp.baseAddress!, Int32(tokens.count))
        }
        guard st == AG_OK else { throw AntKernelsError.format("GPT-OSS Vulkan prefill failed (\(st))") }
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
                guard logits.withUnsafeBufferPointer(Picker.allFinite) else { throw NonFiniteLogits(step: out.count) }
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
