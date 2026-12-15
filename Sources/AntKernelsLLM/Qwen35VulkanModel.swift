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

    public var position: Int { Int(al_q35_position(handle)) }

    private static var emptyMat: al_q35_mat_desc {
        al_q35_mat_desc(
            kind: 0, rows: 0, cols: 0, codes: nil, codes_bytes: 0, scales: nil, scales_bytes: 0, high: nil, high_bytes: 0
        )
    }

    private static func makeMatDesc(_ m: AntLLMMatrix?) throws -> al_q35_mat_desc {
        guard let m else { return emptyMat }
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

    public init(path: String, context: Int = 2048, deviceIndex: Int = -1) throws {
        let w = try Qwen35Weights(path: path)
        self.weights = w
        let s = w.shape
        let ctx = min(max(1, context), s.maxPositions)
        self.maxContext = ctx

        let layerDescs: [al_q35_layer_desc] = try w.layers.map { ly in
            try al_q35_layer_desc(
                is_full_attn: ly.isFullAttention ? 1 : 0,
                norm1: ly.norm1,
                norm2: ly.norm2,
                qkv: Self.makeMatDesc(ly.qkv),
                z: Self.makeMatDesc(ly.z),
                ba: Self.makeMatDesc(ly.ba),
                out: Self.makeMatDesc(ly.out),
                conv: ly.conv,
                decay: ly.decay,
                dt_bias: ly.dtBias,
                gnorm: ly.gnorm,
                q: Self.makeMatDesc(ly.q),
                kv: Self.makeMatDesc(ly.kv),
                o: Self.makeMatDesc(ly.o),
                q_norm: ly.qNorm,
                k_norm: ly.kNorm,
                gate_up: Self.makeMatDesc(ly.gateUp),
                down: Self.makeMatDesc(ly.down)
            )
        }

        let headDesc = try Self.makeMatDesc(w.head)

        var code: Int32 = 0
        var err = [CChar](repeating: 0, count: 256)
        let h: OpaquePointer? = layerDescs.withUnsafeBufferPointer { lbp in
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
                layer_descs: lbp.baseAddress
            )
            return al_q35_open(Int32(deviceIndex), &desc, &code, &err, Int32(err.count))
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
        self.hBuf = [Float](repeating: 0, count: s.width)
    }

    deinit {
        al_q35_close(handle)
    }

    public func reset() {
        al_q35_reset(handle)
    }

    private func fillInput(tokenId: Int) {
        var embedC = weights.embed.cMat()
        hBuf.withUnsafeMutableBufferPointer { hp in
            ant_llm_dequant_row(&embedC, Int32(tokenId), hp.baseAddress!)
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
                    al_q35_step(handle, hp.baseAddress!, 1, lp.baseAddress!, nil)
                }
            } else {
                return al_q35_step(handle, hp.baseAddress!, 0, nil, nil)
            }
        }
        guard st == AG_OK else { throw AntKernelsError.format("Qwen3.5 Vulkan step failed (\(st))") }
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
