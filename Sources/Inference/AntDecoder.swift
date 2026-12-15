// Text decoders (family 4) behind AntSession.
#if canImport(AntKernels) && (os(Linux) || os(Android) || os(Windows) || DAL_WASM_ANT || DAL_ANT_NATIVE)
import AntKernels
import PlatformSupport
import Synchronization

/// A step's logits held a NaN or an infinity, so the text should be written again on another runtime.
public struct AntNonFiniteLogits: Error, Sendable {
    public let step: Int
}

/// A text the decoder wrote: its tokens (the stop token left out), whether a stop token ended it, and its prefill and
/// decode seconds.
public struct AntGeneration: Sendable {
    public let tokens: [Int]
    public let stopped: Bool
    public let promptTokens: Int
    public let prefillSeconds: Double, decodeSeconds: Double
}

/// A text decoder: `ids` int32 [n] after the first `position` int32 [1] tokens of the cache give `logits` float32
/// [1, vocab], the last token's. Position 0 starts a new text; any other must be the count the cache holds. A caller
/// that writes whole texts uses `encode`, `generate` and `decode` through `AntSession.runner`.
public final class AntDecoderRunner: AntRunner {
    let model: DecoderModel
    private let running = Mutex(())

    init(path: String, options o: AntOptions) throws {
        model = try DecoderModel(path: path, threads: o.threads, pinBase: o.pinBase)
        let d = model.decoder
        dimensions = ["vocab": d.vocab, "width": d.width, "layers": d.layers, "positions": d.maxPositions]
    }

    public func inputWidth(_ name: String) -> Int? { name == "ids" ? model.decoder.maxPositions : nil }

    public let dimensions: [String: Int]

    /// The most tokens, prompt and reply, a cache within the memory budget holds.
    public var cachePositions: Int { model.cachePositions }

    /// The file's tokenizer, with no start token.
    public func encode(_ text: String) -> [Int] { model.tokenizer.encode(text) }
    public func decode(_ ids: [Int]) -> String { model.tokenizer.decode(ids) }

    /// Greedy decoding after `prompt` (or top-k, top-p sampling at a temperature, seeded) until the file's stop tokens or
    /// `maxTokens`, on a cache sized for both and freed after. Throws `AntNonFiniteLogits` when a step's logits are not
    /// all finite.
    public func generate(prompt: [Int], maxTokens: Int, topK: Int = 1, topP: Float = 1, temperature: Float = 1,
                         seed: UInt64 = 0) throws -> AntGeneration {
        let sampling: Sampling = topK > 1 ? .topP(k: topK, p: topP, temperature: temperature, seed: seed) : .greedy
        #if canImport(CAntGPU)
        if topK <= 1, let g = try gpuGenerate(prompt: prompt, maxTokens: maxTokens) { return g }
        #endif
        do {
            let g = try running.withLock { _ in try model.generate(prompt: prompt, maxTokens: maxTokens, sampling: sampling) }
            return AntGeneration(tokens: g.tokens, stopped: g.stopped, promptTokens: g.promptTokens, prefillSeconds: g.prefillSeconds,
                                 decodeSeconds: g.decodeSeconds)
        } catch let e as NonFiniteLogits {
            throw AntNonFiniteLogits(step: e.step)
        } catch let e as AntKernelsError {
            throw InferenceError.runFailed("\(e)")
        }
    }

    #if canImport(CAntGPU)
    /// The GPU decoder greedy texts run on, once selection attached it; nil runs every text on the CPU kernels.
    private let gpu = Mutex<VulkanDecoderModel?>(nil)
    /// Where the texts run: the GPU's name, or nil for the CPU kernels.
    public var gpuName: String? { gpu.withLock { $0?.deviceName } }

    /// Opens this file's decoder on Vulkan device `device` (GPUDevice.list's index) for `context` positions, for selection
    /// to self-test and attach.
    public func openGPU(device: Int, context: Int) throws -> VulkanDecoderModel {
        try VulkanDecoderModel(path: model.decoder.path, device: device, context: context)
    }

    /// The self-test: the cosine of the GPU's logits after `prompt` and the CPU kernels', nil when it reaches `tolerance`,
    /// else what differs. The two don't share bits (the CPU's products take int8 inputs, the GPU's float), so the test
    /// holds them to a cosine, and to finite values, not to equal tokens. Then the GPU's decode path against its own
    /// prefill on the same tokens, so the decode kernels are tested too.
    public func selfTest(_ g: VulkanDecoderModel, prompt: [Int], tolerance: Double) throws -> String? {
        switch try selfTestCheck(g, prompt: prompt, tolerance: tolerance) {
        case .passed: nil
        case .mismatch(let m), .nearFloor(let m): m
        }
    }

    /// As selfTest, as a verdict: .nearFloor when the logits sit just under the floor (RuntimePolicy.Numerics.check).
    public func selfTestCheck(_ g: VulkanDecoderModel, prompt: [Int], tolerance: Double) throws -> RuntimeCheck {
        let mine = try g.logits(after: prompt)
        guard mine.allSatisfy({ $0.isFinite }) else { return .mismatch("the GPU's logits are not all finite") }
        let reference: [Float] = try running.withLock { _ in
            try model.reserve(prompt.count)
            defer { model.release() }
            return try model.logits(after: prompt)
        }
        let verdict = RuntimePolicy.Numerics.approximate.check(mine, reference, tolerance: tolerance)
        if case .mismatch = verdict { return verdict }
        return try g.decodeMatchesPrefill(prompt: prompt).map { .mismatch($0) } ?? verdict
    }

    /// Greedy texts run on `g` from now on.
    public func attach(_ g: VulkanDecoderModel) { gpu.withLock { $0 = g } }

    /// The text on the GPU, or nil when there is none or it failed: a failure detaches it for good (a lost or stuck device,
    /// a non-finite step), and the caller writes the text on the CPU kernels. A prompt the GPU's context can't hold runs on
    /// the CPU too, the GPU kept.
    private func gpuGenerate(prompt: [Int], maxTokens: Int) throws -> AntGeneration? {
        guard let g = gpu.withLock({ $0 }), prompt.count + maxTokens <= g.context else { return nil }
        do {
            let r = try running.withLock { _ in try g.generate(prompt: prompt, maxTokens: maxTokens) }
            return AntGeneration(tokens: r.tokens, stopped: r.stopped, promptTokens: r.promptTokens, prefillSeconds: r.prefillSeconds,
                                 decodeSeconds: r.decodeSeconds)
        } catch let e as AntKernelsError {
            throw InferenceError.runFailed("\(e)")
        } catch {
            Log.info("\(g.deviceName): \(error); the CPU kernels write the text, and every text after it", source: "decoder")
            gpu.withLock { $0 = nil }
            return nil
        }
    }
    #endif

    public func run(inputs: [String: Tensor], outputs: [String]) throws -> [Tensor] {
        guard outputs == ["logits"] else { throw InferenceError.invalidTensor("a decoder gives [logits], not \(outputs)") }
        guard let ids = inputs["ids"]?.int32Values, !ids.isEmpty, let p = inputs["position"]?.int32Values?.first else {
            throw InferenceError.invalidTensor("ids int32 [n] and position int32 [1]")
        }
        let logits: [Float] = try running.withLock { _ in
            guard p == 0 || Int(p) == model.position else {
                throw InferenceError.invalidTensor("position \(p), the cache holds \(model.position)")
            }
            do {
                if p == 0 { try model.reserve(ids.count) }
                return try model.logits(after: ids.map { Int($0) })
            } catch let e as AntKernelsError {
                throw InferenceError.invalidTensor("\(e)")
            }
        }
        return [Tensor(float32: logits, shape: [1, logits.count])]
    }
}
#endif
