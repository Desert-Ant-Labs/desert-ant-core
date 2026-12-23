#if canImport(AntKernels)
import AntKernels
#if canImport(AntKernelsLLM)
import AntKernelsLLM
#endif
#if os(Android)
// Not Foundation on Android: it links ICU into the library. The tokenizer and chat templates use the host's regex
// and JSON there instead.
import FoundationEssentials
#else
import Foundation
#endif
import ModelStore
import PlatformSupport
import Usage
#if canImport(Metal)
import Metal
#endif
#if canImport(CAntCUDAShim)
import CAntCUDAShim
#endif

public enum LLMError: Error, LocalizedError, Equatable, CustomStringConvertible {
    case unsupportedFamily(String)
    case unsupportedBackend(String)
    case invalidInput(String)
    case loadFailed(String)
    case missingTokenizer(String)
    case incompatibleHardware(String)
    case nonFiniteLogits(step: Int)

    public var description: String {
        switch self {
        case .unsupportedFamily(let m): "LLM unsupported family: \(m)"
        case .unsupportedBackend(let m): "LLM unsupported backend: \(m)"
        case .invalidInput(let m): "LLM invalid input: \(m)"
        case .loadFailed(let m): "LLM load failed: \(m)"
        case .missingTokenizer(let m): "LLM missing tokenizer: \(m)"
        case .incompatibleHardware(let m): "LLM incompatible hardware: \(m)"
        case .nonFiniteLogits(let step): "LLM produced non-finite logits at step \(step)"
        }
    }

    public var errorDescription: String? { description }
}

/// Controls how `LLM.load` and `LLMSession.open` size the KV-cache context window.
public enum LLMContextPolicy: Sendable, Equatable {
    /// Target the model's full context window on 16GB+ desktop Macs (using SSD paging on supported
    /// hybrid models when full context exceeds GPU memory), or the static device default elsewhere.
    case auto
    /// Use the largest context window that fits in memory without SSD paging on desktop Mac Metal
    /// and on CUDA or Vulkan for curated descriptors (staying wholly in GPU memory on shared-memory
    /// Vulkan when at least 4K fits whole, or staying at the static default with host expert spill
    /// when it does not); uses the static device table on mobile platforms, CPU, and local
    /// `load(path:)` on non-Metal GPUs.
    case inMemoryMax
    /// Cap the context window at `tokens` (clamped to `info.maxPositions`), sizing against GPU
    /// memory on desktop Mac Metal and on CUDA or Vulkan for curated descriptors (stepping down
    /// cleanly instead of throwing if the cap does not fit, without SSD paging). On mobile
    /// platforms, CPU, and local `load(path:)` on non-Metal GPUs, clamps the static device default
    /// to `tokens`.
    case upTo(Int)
    /// Require an exact context window of `tokens`, using SSD paging on supported hybrid models
    /// when needed. Throws `LLMError.incompatibleHardware` when an explicit GPU backend cannot hold
    /// it, or falls back to the CPU under `backend: .auto`.
    case exact(Int)

    /// Whether this policy permits sparse-indexed SSD-paged KV when in-RAM GPU memory is exceeded.
    public var allowsPagedKV: Bool {
        switch self {
        case .auto, .exact: return true
        case .inMemoryMax, .upTo: return false
        }
    }
}

public struct LLMDownloadProgress: Sendable, Equatable {
    public let completedBytes: Int64
    public let totalBytes: Int64

    public var fraction: Double {
        if totalBytes > 0 { return min(1, Double(completedBytes) / Double(totalBytes)) }
        return completedBytes > 0 ? 1 : 0
    }

    public init(completedBytes: Int64, totalBytes: Int64) {
        self.completedBytes = completedBytes
        self.totalBytes = totalBytes
    }
}

public struct LLMOptions: Sendable, Equatable {
    /// The most tokens a call generates, 256 unless set. Left unset, `respond` and `stream` on Inkling-2-Mini allow
    /// `inklingMaxTokens`, or what the context has left if that is less: Inkling reasons before it answers even with
    /// thinking off, and 256 tokens cut off most of its replies before the answer.
    public var maxTokens: Int {
        didSet { maxTokensIsSet = true }
    }
    /// Whether the caller chose `maxTokens`.
    private(set) var maxTokensIsSet: Bool
    public var sampling: Sampling
    public var stopTokens: Set<Int>?
    public var diffusion: LLMDiffusionOptions?
    public var thinking: Bool?
    /// Whether channel-routed decoders (such as Muse Glimmer) pass native tool-call blocks through to visible output.
    public var allowToolCalls: Bool
    /// Whether a model with a draft (its own MTP head, an EAGLE-3 draft or a Gemma 4 assistant) drafts tokens ahead
    /// and checks them in one pass. With a Standard file, drafting never changes a reply. With a Silver file, drafting
    /// is chosen for speed and checked for quality: a drafted reply can differ from plain decoding with the same seed,
    /// and the same seed, device and settings always give the same reply. Turn it off for a call with `false`;
    /// `LLMGenerationStats.usedSpeculation` says whether it ran.
    public var speculative: Bool
    /// Optional per-image pixel ceiling for multimodal inputs (for example `4_194_304` for high-resolution OCR on
    /// large contexts). When `nil`, `LLMSession` caps each image to a safe default that fits the session's context.
    public var maxImagePixels: Int?

    public static let `default` = LLMOptions()

    /// The token limit an Inkling-2-Mini reply gets from `respond` and `stream` when `maxTokens` is left unset.
    public static let inklingMaxTokens = 4096

    public init(
        maxTokens: Int? = nil,
        sampling: Sampling = .greedy,
        stopTokens: Set<Int>? = nil,
        diffusion: LLMDiffusionOptions? = nil,
        thinking: Bool? = nil,
        allowToolCalls: Bool = false,
        speculative: Bool = true,
        maxImagePixels: Int? = nil
    ) {
        self.maxTokens = maxTokens ?? 256
        self.maxTokensIsSet = maxTokens != nil
        self.sampling = sampling
        self.stopTokens = stopTokens
        self.diffusion = diffusion
        self.thinking = thinking
        self.allowToolCalls = allowToolCalls
        self.speculative = speculative
        self.maxImagePixels = maxImagePixels
    }

    public init(
        maxTokens: Int? = nil,
        temperature: Float,
        topP: Float = 0.95,
        topK: Int = 40,
        seed: UInt64 = 0,
        stopTokens: Set<Int>? = nil,
        diffusion: LLMDiffusionOptions? = nil,
        thinking: Bool? = nil,
        allowToolCalls: Bool = false,
        speculative: Bool = true,
        maxImagePixels: Int? = nil
    ) {
        self.maxTokens = maxTokens ?? 256
        self.maxTokensIsSet = maxTokens != nil
        self.sampling = temperature <= 0
            ? .greedy
            : .topP(k: topK, p: topP, temperature: temperature, seed: seed)
        self.stopTokens = stopTokens
        self.diffusion = diffusion
        self.thinking = thinking
        self.allowToolCalls = allowToolCalls
        self.speculative = speculative
        self.maxImagePixels = maxImagePixels
    }
}

public struct LLMModelInfo: Sendable, Equatable {
    public let family: AntLLMFamily
    public let familyID: UInt32
    public let vocab: Int
    public let layers: Int
    public let width: Int
    public let maxPositions: Int
    public let eos: Int
    public let backend: LLMBackend
    public let isDiffusion: Bool
    public let canvasLength: Int?
    public let supportsVision: Bool

    /// Canonical container family name (`"muse_glimmer"`, `"diffusion_gemma"`, etc.), accurate even when the linked
    /// `AntKernels` binary does not yet define a dedicated `AntLLMFamily` enum case.
    public var familyName: String {
        if familyID == museGlimmerFamilyID { return "muse_glimmer" }
        if familyID == diffusionGemmaFamilyID { return "diffusion_gemma" }
        return family.description
    }

    public init(
        family: AntLLMFamily,
        vocab: Int,
        layers: Int,
        width: Int,
        maxPositions: Int,
        eos: Int,
        backend: LLMBackend,
        familyID: UInt32? = nil,
        isDiffusion: Bool = false,
        canvasLength: Int? = nil,
        supportsVision: Bool = false
    ) {
        self.family = family
        self.familyID = familyID ?? family.rawValue
        self.vocab = vocab
        self.layers = layers
        self.width = width
        self.maxPositions = maxPositions
        self.eos = eos
        self.backend = backend
        self.isDiffusion = isDiffusion
        self.canvasLength = canvasLength
        self.supportsVision = supportsVision
    }
}

private func cStringFrom(_ buf: [CChar]) -> String {
    let len = buf.firstIndex(of: 0) ?? buf.count
    return String(decoding: buf.prefix(len).map { UInt8(bitPattern: $0) }, as: UTF8.self)
}

#if canImport(CAntCUDAShim) && (os(Linux) || os(Windows))
final class CUDALLMHandle: @unchecked Sendable {
    let lib: OpaquePointer
    let model: OpaquePointer
    let info: akc_llm_info
    private(set) var position: Int = 0

    static func probeAvailable() -> Bool {
        var lib: OpaquePointer?
        var err = [CChar](repeating: 0, count: 256)
        let st = acs_open_llm_library(nil, &lib, &err, Int32(err.count))
        guard st == AKC_OK.rawValue, let opened = lib else { return false }
        let hasLLM = acs_has_llm(opened) != 0
        acs_release(opened)
        guard hasLLM else { return false }
        #if os(Linux)
        var drv = [CChar](repeating: 0, count: 64)
        if acs_driver_build(&drv, Int32(drv.count)) != 0 { return true }
        return FileManager.default.fileExists(atPath: "/dev/nvidiactl")
            || FileManager.default.fileExists(atPath: "/dev/nvidia0")
        #else
        return true
        #endif
    }

    /// Whether the installed library draws top-k, top-p tokens on the GPU (kernels releases after v0.1.1). Older libraries
    /// pick the argmax only, so a sampled request opens on Vulkan or the CPU instead.
    static let librarySamples: Bool = {
        var lib: OpaquePointer?
        var err = [CChar](repeating: 0, count: 256)
        guard acs_open_llm_library(nil, &lib, &err, Int32(err.count)) == AKC_OK.rawValue, let opened = lib else {
            return false
        }
        defer { acs_release(opened) }
        return acs_has_llm_sampling(opened) != 0
    }()

    /// Whether a request with `sampling` can run on CUDA, before a model is open. Settings past the library's limits
    /// are refused here, so they never load weights into VRAM only to switch backends; whether the model's family
    /// samples is known only once it is open (`canSample`).
    static func mayRun(_ sampling: Sampling, isDiffusion: Bool, librarySamples: Bool = librarySamples) -> Bool {
        if isDiffusion { return true }
        guard let s = cSampling(sampling) else { return true }
        return librarySamples && s.top_k <= AKC_LLM_MAX_TOP_K && s.temperature.isFinite
    }

    /// Whether this model draws with `sampling` on the GPU: greedy always, a sampled request when the library and
    /// the model's family support it.
    func canSample(_ sampling: Sampling) -> Bool {
        guard var s = Self.cSampling(sampling) else { return true }
        return acs_llm_can_sample(lib, model, &s) != 0
    }

    private static func cSampling(_ sampling: Sampling) -> akc_llm_sampling? {
        guard case .topP(let k, let p, let temperature, let seed) = sampling, k > 1, temperature > 0 else { return nil }
        return akc_llm_sampling(struct_size: Int32(MemoryLayout<akc_llm_sampling>.size), top_k: Int32(clamping: k),
                                top_p: p, temperature: temperature, seed: seed)
    }

    static func probeDeviceInfo() -> (memoryBytes: UInt64, name: String)? {
        var lib: OpaquePointer?
        var err = [CChar](repeating: 0, count: 256)
        guard acs_open_library(nil, &lib, &err, Int32(err.count)) == AKC_OK.rawValue,
              let opened = lib else {
            return nil
        }
        defer { acs_release(opened) }
        var info = akc_device_info()
        guard acs_device_info(opened, 0, &info, &err, Int32(err.count)) == AKC_OK.rawValue else {
            return nil
        }
        let name = withUnsafeBytes(of: &info.name) { raw -> String in
            let bytes = raw.bindMemory(to: UInt8.self)
            let len = bytes.firstIndex(of: 0) ?? bytes.count
            return String(decoding: bytes.prefix(len), as: UTF8.self)
        }
        return (info.memory_bytes, name)
    }

    convenience init(path: String, context: Int, device: Int = 0) throws {
        var lib: OpaquePointer?
        var err = [CChar](repeating: 0, count: 512)
        let st = acs_open_llm_library(nil, &lib, &err, Int32(err.count))
        guard st == AKC_OK.rawValue, let opened = lib else {
            throw LLMError.loadFailed(cStringFrom(err))
        }
        try self.init(library: opened, path: path, context: context, device: device)
    }

    /// Opens a model in `opened`, which the handle owns from here on, released on failure too.
    init(library opened: OpaquePointer, path: String, context: Int, device: Int = 0) throws {
        var err = [CChar](repeating: 0, count: 512)
        var modelPtr: OpaquePointer?
        var cInfo = akc_llm_info()
        let openStatus = path.withCString { cPath -> Int32 in
            var opts = akc_llm_options(
                struct_size: Int32(MemoryLayout<akc_llm_options>.size),
                device: Int32(device),
                path: cPath,
                context: Int32(context),
                open_timeout_ms: 0
            )
            return acs_llm_open(opened, &opts, &modelPtr, &cInfo, &err, Int32(err.count))
        }
        guard openStatus == AKC_OK.rawValue, let m = modelPtr else {
            acs_release(opened)
            throw LLMError.loadFailed(cStringFrom(err))
        }
        self.lib = opened
        self.model = m
        self.info = cInfo
    }

    deinit {
        acs_llm_close(lib, model)
        acs_release(lib)
    }

    func reset() {
        var err = [CChar](repeating: 0, count: 256)
        _ = acs_llm_reset(lib, model, &err, Int32(err.count))
        position = 0
    }

    func rewind(to newPosition: Int) throws {
        var err = [CChar](repeating: 0, count: 512)
        let st = acs_llm_rewind(lib, model, Int32(newPosition), &err, Int32(err.count))
        guard st == AKC_OK.rawValue else {
            throw LLMError.invalidInput(cStringFrom(err))
        }
        position = newPosition
    }

    /// What speculative decoding did in the last generate call, or nil when it didn't run or the library can't say.
    private(set) var lastSpeculationCounts: LLMSpeculationCounts?
    /// Whether the library answered when asked what the last call drafted. When it didn't, nil counts mean "can't say".
    private(set) var lastSpeculationReadOK = false

    /// Whether the last call's counts can be trusted to say what it drafted: the library reports speculation and
    /// answered this time.
    var reportsSpeculation: Bool { canSwitchSpeculation && lastSpeculationReadOK }

    /// Whether the library switches speculation per call and reports what it did (kernels releases after v0.1.1).
    /// Older libraries speculate with a model's draft whenever they can and say nothing about it.
    var canSwitchSpeculation: Bool { acs_has_llm_speculation(lib) != 0 }

    /// The draft to name when the library reports rounds, since it doesn't say which draft ran them.
    var defaultSpeculationMethod: LLMSpeculativeMethod? { LLMSpeculativeMethod(cudaFamily: info.family) }

    private final class CallbackBox {
        let fn: ((Int) -> Bool)?
        var firstTokenTime: ContinuousClock.Instant?
        init(_ fn: ((Int) -> Bool)?) { self.fn = fn }
    }

    private static func seconds(_ duration: Duration) -> Double {
        let c = duration.components
        return Double(c.seconds) + Double(c.attoseconds) / 1e18
    }

    /// Splits monotonic CUDA generation timestamps into prefill (start to first emitted token)
    /// and decode (first emitted token to end), matching Metal, Vulkan, and CPU timing.
    static func splitGenerationTiming(
        t0: Double,
        firstTokenTime: Double?,
        tEnd: Double
    ) -> (prefillSeconds: Double, decodeSeconds: Double) {
        let clampedEnd = max(t0, tEnd)
        guard let t1 = firstTokenTime else {
            return (clampedEnd - t0, 0)
        }
        let clampedT1 = min(max(t1, t0), clampedEnd)
        return (clampedT1 - t0, clampedEnd - clampedT1)
    }

    /// Maps an optional stop-token set to the C array passed to `libantcuda`.
    /// `nil` falls back to the model's EOS token. An explicit empty set passes `[]` on
    /// autoregressive models (where `nstops == 0` disables stops) and `[-1]` on CUDA
    /// diffusion (which otherwise substitutes its default stop set when `nstops == 0`).
    static func cStops(_ stop: Set<Int>?, eos: Int, isDiffusion: Bool) -> [Int32] {
        guard let stop else { return [Int32(eos)] }
        if stop.isEmpty { return isDiffusion ? [-1] : [] }
        return stop.map { Int32($0) }
    }

    private func prepareSpeculation(resetCache: Bool, speculative: Bool) throws {
        if resetCache { reset() }
        lastSpeculationCounts = nil
        lastSpeculationReadOK = false
        if canSwitchSpeculation {
            var specErr = [CChar](repeating: 0, count: 256)
            guard acs_llm_set_speculative(lib, model, speculative ? 1 : 0, &specErr, Int32(specErr.count)) == AKC_OK.rawValue
            else { throw LLMError.invalidInput(cStringFrom(specErr)) }
        }
    }

    private func finishGeneration(
        status: Int32,
        err: [CChar],
        promptCount: Int,
        outTokens: [Int32],
        count: Int32,
        stopped: Int32,
        t0: ContinuousClock.Instant,
        firstTokenTime: ContinuousClock.Instant?,
        tEnd: ContinuousClock.Instant
    ) throws -> Generation {
        guard status == AKC_OK.rawValue else {
            throw LLMError.invalidInput(cStringFrom(err))
        }
        let produced = Int(count)
        position += promptCount + (stopped != 0 ? produced : max(0, produced - 1))
        if canSwitchSpeculation {
            var spec = akc_llm_spec_stats()
            var specErr = [CChar](repeating: 0, count: 256)
            if acs_llm_last_spec_stats(lib, model, &spec, &specErr, Int32(specErr.count)) == AKC_OK.rawValue {
                lastSpeculationReadOK = true
                lastSpeculationCounts = .ran(rounds: Int(spec.rounds), drafted: Int(spec.drafted),
                                             accepted: Int(spec.accepted),
                                             method: defaultSpeculationMethod)
            }
        }
        let total = Self.seconds(t0.duration(to: tEnd))
        let first = firstTokenTime.map { Self.seconds(t0.duration(to: $0)) }
        let timing = Self.splitGenerationTiming(t0: 0, firstTokenTime: first, tEnd: total)
        return Generation(tokens: outTokens.prefix(produced).map { Int($0) }, stopped: stopped != 0,
                          promptTokens: promptCount,
                          prefillSeconds: timing.prefillSeconds,
                          decodeSeconds: timing.decodeSeconds)
    }

    private static func makeCallbackBox(_ onToken: ((Int) -> Bool)?) -> (CallbackBox, UnsafeMutableRawPointer, akc_llm_token_cb) {
        let b = CallbackBox(onToken)
        let ptr = Unmanaged.passUnretained(b).toOpaque()
        let cb: akc_llm_token_cb = { tok, ctx in
            guard let ctx else { return 1 }
            let b = Unmanaged<CallbackBox>.fromOpaque(ctx).takeUnretainedValue()
            if b.firstTokenTime == nil {
                b.firstTokenTime = ContinuousClock.now
            }
            return (b.fn?(Int(tok)) ?? true) ? 1 : 0
        }
        return (b, ptr, cb)
    }

    func generate(prompt: [Int], maxTokens: Int, sampling: Sampling = .greedy, stop: Set<Int>?, resetCache: Bool,
                  speculative: Bool = true, onToken: ((Int) -> Bool)?) throws -> Generation {
        try prepareSpeculation(resetCache: resetCache, speculative: speculative)
        let cSampling = Self.cSampling(sampling)
        let cPrompt = prompt.map { Int32($0) }
        let stops = Self.cStops(stop, eos: Int(info.eos), isDiffusion: isDiffusion)
        var outTokens = [Int32](repeating: 0, count: max(1, maxTokens))
        var count: Int32 = 0
        var stopped: Int32 = 0
        var err = [CChar](repeating: 0, count: 512)
        let (box, boxPtr, cCallback) = Self.makeCallbackBox(onToken)
        let t0 = ContinuousClock.now
        let status: Int32 = withExtendedLifetime(box) {
            cPrompt.withUnsafeBufferPointer { pp in
                stops.withUnsafeBufferPointer { sp in
                    outTokens.withUnsafeMutableBufferPointer { op in
                        if var s = cSampling {
                            return acs_llm_generate_sampled(
                                lib, model,
                                pp.baseAddress, Int32(cPrompt.count), Int32(maxTokens),
                                sp.baseAddress, Int32(stops.count), &s,
                                op.baseAddress, &count, &stopped,
                                cCallback, boxPtr, 0, &err, Int32(err.count)
                            )
                        }
                        return acs_llm_generate(
                            lib, model,
                            pp.baseAddress, Int32(cPrompt.count), Int32(maxTokens),
                            sp.baseAddress, Int32(stops.count),
                            op.baseAddress, &count, &stopped,
                            cCallback, boxPtr, 0, &err, Int32(err.count)
                        )
                    }
                }
            }
        }
        return try finishGeneration(
            status: status, err: err, promptCount: prompt.count,
            outTokens: outTokens, count: count, stopped: stopped,
            t0: t0, firstTokenTime: box.firstTokenTime,
            tEnd: ContinuousClock.now
        )
    }

    var hasVision: Bool {
        acs_llm_has_vision(lib, model) != 0
    }

    func encodeVision(patches: [Float], totalPatches: Int, gridTHW: [(t: Int, h: Int, w: Int)], outFloats: Int) throws -> [Float] {
        var flatGrid: [Int32] = []
        flatGrid.reserveCapacity(gridTHW.count * 3)
        for g in gridTHW {
            flatGrid.append(Int32(g.t)); flatGrid.append(Int32(g.h)); flatGrid.append(Int32(g.w))
        }
        var out = [Float](repeating: 0, count: outFloats)
        var err = [CChar](repeating: 0, count: 512)
        let st: Int32 = patches.withUnsafeBufferPointer { pp in
            flatGrid.withUnsafeBufferPointer { gp in
                out.withUnsafeMutableBufferPointer { op in
                    acs_llm_encode_vision(
                        lib, model, pp.baseAddress, Int32(totalPatches),
                        gp.baseAddress, Int32(gridTHW.count),
                        op.baseAddress, Int32(outFloats), &err, Int32(err.count)
                    )
                }
            }
        }
        guard st == AKC_OK.rawValue else {
            throw LLMError.invalidInput(cStringFrom(err))
        }
        return out
    }

    func generateMultimodal(
        prompt: [Int],
        spans: [(offset: Int, count: Int, embeddings: [Float], bidirectional: Bool)],
        mropePositionIDs: [Int32]?,
        mropePositionDelta: Int,
        maxTokens: Int,
        sampling: Sampling = .greedy,
        stop: Set<Int>?,
        resetCache: Bool,
        speculative: Bool = true,
        onToken: ((Int) -> Bool)?
    ) throws -> Generation {
        try prepareSpeculation(resetCache: resetCache, speculative: speculative)
        let cSampling = Self.cSampling(sampling)
        let cPrompt = prompt.map { Int32($0) }
        let stops = Self.cStops(stop, eos: Int(info.eos), isDiffusion: isDiffusion)
        var outTokens = [Int32](repeating: 0, count: max(1, maxTokens))
        var count: Int32 = 0
        var stopped: Int32 = 0
        var err = [CChar](repeating: 0, count: 512)
        let (box, boxPtr, cCallback) = Self.makeCallbackBox(onToken)

        // Pin all span embedding buffers across the C call.
        var cSpans: [akc_llm_mm_span] = []
        cSpans.reserveCapacity(spans.count)
        let totalEmbFloats = spans.reduce(0) { $0 + $1.embeddings.count }
        var flatEmbeddings = [Float]()
        flatEmbeddings.reserveCapacity(totalEmbFloats)
        var spanFloatOffsets: [Int] = []
        for sp in spans {
            spanFloatOffsets.append(flatEmbeddings.count)
            flatEmbeddings.append(contentsOf: sp.embeddings)
        }

        let t0 = ContinuousClock.now
        let status: Int32 = withExtendedLifetime(box) {
            flatEmbeddings.withUnsafeBufferPointer { embBuf in
                for (i, sp) in spans.enumerated() {
                    cSpans.append(akc_llm_mm_span(
                        token_offset: Int32(sp.offset),
                        token_count: Int32(sp.count),
                        embeddings: embBuf.baseAddress.map { $0 + spanFloatOffsets[i] },
                        bidirectional: sp.bidirectional ? 1 : 0
                    ))
                }
                return cPrompt.withUnsafeBufferPointer { pp in
                    cSpans.withUnsafeBufferPointer { spPtr in
                        stops.withUnsafeBufferPointer { stPtr in
                            outTokens.withUnsafeMutableBufferPointer { op in
                                let outBase = op.baseAddress
                                func callWithMRoPE(_ mrPtr: UnsafePointer<Int32>?) -> Int32 {
                                    var mm = akc_llm_mm_input(
                                        struct_size: Int32(MemoryLayout<akc_llm_mm_input>.size),
                                        prompt: pp.baseAddress,
                                        prompt_len: Int32(cPrompt.count),
                                        spans: spPtr.baseAddress,
                                        nspans: Int32(cSpans.count),
                                        mrope_pos: mrPtr,
                                        mrope_delta: Int32(mropePositionDelta)
                                    )
                                    if var s = cSampling {
                                        return acs_llm_generate_multimodal(
                                            self.lib, self.model, &mm, Int32(maxTokens),
                                            stPtr.baseAddress, Int32(stops.count), &s,
                                            outBase, &count, &stopped,
                                            cCallback, boxPtr, 0, &err, Int32(err.count)
                                        )
                                    }
                                    return acs_llm_generate_multimodal(
                                        self.lib, self.model, &mm, Int32(maxTokens),
                                        stPtr.baseAddress, Int32(stops.count), nil,
                                        outBase, &count, &stopped,
                                        cCallback, boxPtr, 0, &err, Int32(err.count)
                                    )
                                }
                                if let mropePositionIDs {
                                    return mropePositionIDs.withUnsafeBufferPointer { mp in callWithMRoPE(mp.baseAddress) }
                                }
                                return callWithMRoPE(nil)
                            }
                        }
                    }
                }
            }
        }
        return try finishGeneration(
            status: status, err: err, promptCount: prompt.count,
            outTokens: outTokens, count: count, stopped: stopped,
            t0: t0, firstTokenTime: box.firstTokenTime,
            tEnd: ContinuousClock.now
        )
    }

    var isDiffusion: Bool { info.family == AKC_LLM_FAMILY_DIFFUSION_GEMMA }

    func generateDiffusion(
        prompt: [Int],
        maxTokens: Int,
        stop: Set<Int>?,
        resetCache: Bool,
        options: LLMDiffusionOptions,
        tokenizer: LLMTokenizer?,
        onDiffusionStep: ((LLMDiffusionEvent) -> Bool)?,
        onToken: ((Int) -> Bool)?
    ) throws -> (generation: Generation, metrics: LLMDiffusionMetrics) {
        if resetCache { reset() }
        let cPrompt = prompt.map { Int32($0) }
        let stops = Self.cStops(stop, eos: Int(info.eos), isDiffusion: true)
        var outTokens = [Int32](repeating: 0, count: max(1, maxTokens))
        var count: Int32 = 0
        var stopped: Int32 = 0
        var cStats = akc_llm_diffusion_stats(
            struct_size: Int32(MemoryLayout<akc_llm_diffusion_stats>.size),
            canvases_completed: 0,
            denoising_steps: 0,
            prefill_seconds: 0,
            decode_seconds: 0
        )
        var err = [CChar](repeating: 0, count: 512)

        guard acs_has_llm_diffusion(lib) != 0 else {
            throw LLMError.unsupportedBackend("loaded CUDA LLM library does not export akc_llm_generate_diffusion")
        }

        final class DiffusionCallbackBox {
            let onToken: ((Int) -> Bool)?
            let onStep: ((LLMDiffusionEvent) -> Bool)?
            let canvasFilter: LLMDiffusionCanvasFilter
            init(
                onToken: ((Int) -> Bool)?,
                onStep: ((LLMDiffusionEvent) -> Bool)?,
                tokenizer: LLMTokenizer?,
                promptTokens: [Int]
            ) {
                self.onToken = onToken
                self.onStep = onStep
                self.canvasFilter = LLMDiffusionCanvasFilter(tokenizer: tokenizer, promptTokens: promptTokens)
            }
        }

        let box = DiffusionCallbackBox(
            onToken: onToken,
            onStep: onDiffusionStep,
            tokenizer: tokenizer,
            promptTokens: prompt
        )
        let boxPtr = Unmanaged.passUnretained(box).toOpaque()
        let cTokenCB: akc_llm_token_cb? = onToken == nil ? nil : { tok, ctx in
            guard let ctx else { return 1 }
            let b = Unmanaged<DiffusionCallbackBox>.fromOpaque(ctx).takeUnretainedValue()
            return (b.onToken?(Int(tok)) ?? true) ? 1 : 0
        }
        let cStepCB: akc_llm_diffusion_step_cb? = onDiffusionStep == nil ? nil : { evPtr, ctx in
            guard let ctx, let evPtr else { return 1 }
            let b = Unmanaged<DiffusionCallbackBox>.fromOpaque(ctx).takeUnretainedValue()
            guard let onStep = b.onStep else { return 1 }
            let ev = evPtr.pointee
            let cLen = max(0, Int(ev.canvas_length))
            let commLen = max(0, Int(ev.committed_count))
            let committed: [Int] = (ev.committed_tokens != nil && commLen > 0)
                ? (0..<commLen).map { Int(ev.committed_tokens![$0]) } : []
            let draft: [Int] = (ev.draft_tokens != nil && cLen > 0)
                ? (0..<cLen).map { Int(ev.draft_tokens![$0]) } : []
            let mask: [Bool] = (ev.accepted_mask != nil && cLen > 0)
                ? (0..<cLen).map { ev.accepted_mask![$0] != 0 } : []
            let canvasIndex = Int(ev.canvas_index)
            let isFinal = ev.is_final_step != 0
            let (committedText, draftText) = b.canvasFilter.decode(
                committedTokens: committed,
                draftTokens: draft,
                canvasIndex: canvasIndex,
                isFinalStep: isFinal
            )
            let event = LLMDiffusionEvent(
                canvasIndex: canvasIndex,
                step: Int(ev.step),
                maxSteps: Int(ev.max_steps),
                committedTokens: committed,
                committedText: committedText,
                draftTokens: draft,
                draftText: draftText,
                acceptedMask: mask,
                meanEntropy: ev.mean_entropy,
                tokensAcceptedThisStep: Int(ev.tokens_accepted_this_step),
                isFinalStep: isFinal
            )
            return onStep(event) ? 1 : 0
        }

        var cOpts = akc_llm_diffusion_options(
            struct_size: Int32(MemoryLayout<akc_llm_diffusion_options>.size),
            canvas_length: Int32(options.canvasLength),
            max_denoising_steps: Int32(options.maxDenoisingSteps),
            entropy_bound: options.entropyBound,
            temperature_start: options.temperatureStart,
            temperature_end: options.temperatureEnd,
            confidence_threshold: options.confidenceThreshold,
            stability_threshold: Int32(options.stabilityThreshold),
            early_eos_stop: options.earlyEosStop ? 1 : 0,
            seed: options.seed
        )
        let t0 = Date().timeIntervalSinceReferenceDate
        let status: Int32 = withExtendedLifetime(box) {
            cPrompt.withUnsafeBufferPointer { pp in
                stops.withUnsafeBufferPointer { sp in
                    outTokens.withUnsafeMutableBufferPointer { op in
                        acs_llm_generate_diffusion(
                            lib, model,
                            pp.baseAddress, Int32(cPrompt.count), Int32(maxTokens),
                            sp.baseAddress, Int32(stops.count),
                            &cOpts,
                            op.baseAddress, &count, &stopped,
                            &cStats,
                            cTokenCB, cStepCB, boxPtr, 0,
                            &err, Int32(err.count)
                        )
                    }
                }
            }
        }
        let elapsed = Date().timeIntervalSinceReferenceDate - t0
        guard status == AKC_OK.rawValue else {
            throw LLMError.invalidInput(cStringFrom(err))
        }
        let produced = Int(count)
        let prefillSec = cStats.prefill_seconds
        let decodeSec = cStats.decode_seconds > 0 ? cStats.decode_seconds : max(0, elapsed - prefillSec)
        let steps = Int(cStats.denoising_steps)
        let canvases = Int(cStats.canvases_completed)
        let tpf = steps > 0 ? Double(produced) / Double(steps) : 0
        let msStep = steps > 0 ? (decodeSec * 1000.0) / Double(steps) : 0
        position += prompt.count + produced
        let gen = Generation(
            tokens: outTokens.prefix(produced).map { Int($0) },
            stopped: stopped != 0,
            promptTokens: prompt.count,
            prefillSeconds: prefillSec,
            decodeSeconds: decodeSec
        )
        let metrics = LLMDiffusionMetrics(
            tokensPerForward: tpf,
            denoisingSteps: steps,
            canvasesCompleted: canvases,
            meanStepMilliseconds: msStep
        )
        return (gen, metrics)
    }
}
#endif

public final class LLM: @unchecked Sendable {
    public let path: String
    private let baseInfo: LLMModelInfo
    private let infoLock = LLMLock()
    private var resolvedBackend: LLMBackend?
    private var _lastBackendFallbackReason: String?
    /// Why the load put the model on the CPU in place of the GPU `.auto` would have used.
    private var loadFallbackReason: String?
    private var hasOpenedSession = false
    private var _defaultContextNote: String?
    public let preferredBackend: LLMBackendPreference
    public let tokenizer: LLMTokenizer?
    public let chatFormat: LLMChatFormat
    public let chatTemplate: LLMChatTemplate?
    public let defaultContext: Int
    /// Default context for non-Metal sessions (e.g. explicit `.cpu` or `.auto` fallback after GPU fails),
    /// kept at `recommendedDefaultContext` so CPU FP32 KV caches never inherit a GPU-sized ceiling.
    package let nonMetalDefaultContext: Int
    /// Pure-GPU Metal fitting context saved when `defaultContext` relied on SSD-paged KV, so a later
    /// `session()` with no explicit context can still open on Metal if free disk space drops.
    private let metalInMemoryDefaultContext: Int?
    /// Whether sessions opened from this model may use sparse-indexed SSD-paged KV on Metal.
    package let allowPagedKV: Bool
    public let threads: Int
    /// The load's `checkHardware`, which every session's open honors too.
    private let checkHardware: Bool
    /// The model identity reported to licensing on load and on every run.
    package let licenseSDK: SDKInfo

    public var info: LLMModelInfo {
        infoLock.lock()
        let backend = resolvedBackend ?? baseInfo.backend
        infoLock.unlock()
        if backend == baseInfo.backend { return baseInfo }
        return LLMModelInfo(family: baseInfo.family, vocab: baseInfo.vocab, layers: baseInfo.layers,
                            width: baseInfo.width, maxPositions: baseInfo.maxPositions, eos: baseInfo.eos,
                            backend: backend, familyID: baseInfo.familyID, isDiffusion: baseInfo.isDiffusion,
                            canvasLength: baseInfo.canvasLength, supportsVision: baseInfo.supportsVision)
    }

    /// Reason why the most recent session fell back from a GPU backend to CPU under `.auto`, or `nil` when no fallback occurred.
    /// Before any session, and for every session after a load that put the model on the CPU because the GPU can't
    /// hold it, the load's reason.
    public var lastBackendFallbackReason: String? {
        infoLock.lock(); defer { infoLock.unlock() }
        return hasOpenedSession ? _lastBackendFallbackReason : loadFallbackReason
    }

    /// Why `defaultContext` came out smaller than the model's default on this device's GPU (a discrete GPU's memory,
    /// or a Mac GPU's working set, can't hold the KV caches at the default), or why it couldn't be checked against the
    /// GPU's memory; nil otherwise. For apps and the CLI to show.
    public var defaultContextNote: String? {
        infoLock.lock(); defer { infoLock.unlock() }
        return _defaultContextNote
    }

    private func recordSessionOutcome(_ session: LLMSession) {
        infoLock.lock()
        resolvedBackend = session.backend
        _lastBackendFallbackReason = session.backendFallbackReason
        hasOpenedSession = true
        infoLock.unlock()
    }

    /// Records why the load runs the model on the CPU in place of the GPU; each session that runs on the load's
    /// choice reports it too.
    package func setLoadFallbackReason(_ reason: String?) {
        infoLock.lock(); loadFallbackReason = reason; infoLock.unlock()
    }

    fileprivate func setDefaultContextNote(_ note: String?) {
        infoLock.lock(); _defaultContextNote = note; infoLock.unlock()
    }

    private init(path: String, info: LLMModelInfo, preferredBackend: LLMBackendPreference,
                 tokenizer: LLMTokenizer?, chatFormat: LLMChatFormat, chatTemplate: LLMChatTemplate?,
                 defaultContext: Int, nonMetalDefaultContext: Int? = nil,
                 metalInMemoryDefaultContext: Int? = nil, allowPagedKV: Bool = true,
                 defaultContextNote: String? = nil, threads: Int, checkHardware: Bool,
                 licenseSDK: SDKInfo) {
        self.path = path
        self.checkHardware = checkHardware
        self.licenseSDK = licenseSDK
        self.baseInfo = info
        self.preferredBackend = preferredBackend
        self.tokenizer = tokenizer
        self.chatFormat = chatFormat
        self.chatTemplate = chatTemplate
        self.defaultContext = defaultContext
        self.nonMetalDefaultContext = nonMetalDefaultContext ?? defaultContext
        self.metalInMemoryDefaultContext = metalInMemoryDefaultContext
        self.allowPagedKV = allowPagedKV
        self._defaultContextNote = defaultContextNote
        self.threads = threads
        LLMLicensing.onLoad(licenseSDK)
    }

    package static func resolveContextPolicy(
        context: Int?,
        contextPolicy: LLMContextPolicy?
    ) throws -> LLMContextPolicy {
        if context != nil && contextPolicy != nil {
            throw LLMError.invalidInput("pass either context or contextPolicy, not both")
        }
        let policy = contextPolicy ?? context.map(LLMContextPolicy.exact) ?? .auto
        switch policy {
        case .upTo(let n) where n < 1:
            throw LLMError.invalidInput("contextPolicy .upTo(\(n)) must be at least 1")
        case .exact(let n) where n < 1:
            throw LLMError.invalidInput("contextPolicy .exact(\(n)) must be at least 1")
        default:
            return policy
        }
    }

    /// `requested`, at least 1, when the model's file allows that many positions (`maxPositions` 0 means unknown).
    /// A longer context is refused rather than cut to the maximum, because a cut drops the start of a long prompt
    /// without saying so.
    package static func checkedContext(_ requested: Int, maxPositions: Int) throws -> Int {
        if maxPositions > 0, requested > maxPositions {
            throw LLMError.invalidInput(
                "a context of \(requested) tokens is more than this model's maximum of \(maxPositions) tokens")
        }
        return max(1, requested)
    }

    /// Target default context for a Metal model before clamping against `LLMMetalBudget`.
    /// Lazy-growing Metal models (`growsFrom != nil`, starting at 4K) allocate zero extra RAM at startup for a larger
    /// ceiling, so on desktop Macs (>= 16GB) we aim for the model's full `maxPositions` (for example 1M on Qwen4 and
    /// Muse Glimmer, 256K on Qwen3.5 and Gemma 4) and let `LLMMetalBudget` clamp cleanly to the largest 4K-aligned
    /// context that safely fits in the GPU working set.
    package static func metalDefaultContextTarget(
        forFamilyID familyID: UInt32,
        maxPositions: Int,
        growsFrom: Int?,
        capabilities: LLMDeviceCapabilities = .current()
    ) -> Int {
        let cap = max(1, maxPositions)
        let base = recommendedDefaultContext(
            forFamilyID: familyID,
            maxPositions: cap,
            capabilities: capabilities
        )
        let gib: UInt64 = 1_073_741_824
        guard growsFrom != nil, !capabilities.isConstrainedMobileOS, capabilities.totalMemoryBytes >= 16 * gib else {
            return min(base, cap)
        }
        return cap
    }

    /// Computes a model-aware and memory-aware default context window, clamped to `maxPositions`.
    public static func recommendedDefaultContext(
        for family: AntLLMFamily,
        maxPositions: Int,
        capabilities: LLMDeviceCapabilities = .current()
    ) -> Int {
        recommendedDefaultContext(forFamilyID: family.rawValue, maxPositions: maxPositions, capabilities: capabilities)
    }

    /// Computes a model-aware and memory-aware default context window for a container family ID, clamped to `maxPositions`.
    public static func recommendedDefaultContext(
        forFamilyID familyID: UInt32,
        maxPositions: Int,
        capabilities: LLMDeviceCapabilities = .current()
    ) -> Int {
        let isSlidingWindow: Bool
        let isHybrid: Bool
        if familyID == diffusionGemmaFamilyID || familyID == museGlimmerFamilyID {
            isSlidingWindow = true
            isHybrid = false
        } else if let family = AntLLMFamily(rawValue: familyID) {
            switch family {
            case .gemma4:
                isSlidingWindow = true
                isHybrid = false
            #if ANTKERNELS_HAS_DIFFUSION_GEMMA
            case .diffusionGemma:
                isSlidingWindow = true
                isHybrid = false
            #endif
            #if ANTKERNELS_HAS_MUSE_GLIMMER
            case .museGlimmer:
                isSlidingWindow = true
                isHybrid = false
            #endif
            case .qwen35, .hybrid, .inkling:
                isSlidingWindow = false
                isHybrid = true
            case .dense, .gptoss:
                isSlidingWindow = false
                isHybrid = false
            @unknown default:
                isSlidingWindow = false
                isHybrid = false
            }
        } else {
            isSlidingWindow = false
            isHybrid = false
        }

        let gib: UInt64 = 1_073_741_824
        let target: Int
        if capabilities.isConstrainedMobileOS {
            target = (isSlidingWindow || isHybrid) ? 8_192 : 4_096
        } else if capabilities.totalMemoryBytes >= 32 * gib {
            if isSlidingWindow {
                target = 131_072
            } else if isHybrid {
                target = 65_536
            } else {
                target = 32_768
            }
        } else if capabilities.totalMemoryBytes >= 16 * gib {
            if isSlidingWindow {
                target = 65_536
            } else if isHybrid {
                target = 32_768
            } else {
                target = 16_384
            }
        } else {
            target = (isSlidingWindow || isHybrid) ? 16_384 : 8_192
        }

        return min(max(1, target), max(1, maxPositions))
    }

    /// Formats messages using the resolved Jinja chat template when present, falling back to `chatFormat`.
    public func formatPrompt(
        messages: [LLMMessage],
        addGenerationPrompt: Bool = true,
        thinking: Bool? = nil
    ) throws -> String {
        if let chatTemplate {
            return try chatTemplate.render(
                messages: messages,
                addGenerationPrompt: addGenerationPrompt,
                thinking: thinking
            )
        }
        return chatFormat.format(messages: messages, addGenerationPrompt: addGenerationPrompt, thinking: thinking)
    }

    internal static var isCUDAAvailable: Bool {
        #if canImport(CAntCUDAShim) && (os(Linux) || os(Windows))
        return CUDALLMHandle.probeAvailable()
        #else
        return false
        #endif
    }

    internal static func probeCUDADeviceInfo() -> (memoryBytes: UInt64, name: String)? {
        #if canImport(CAntCUDAShim) && (os(Linux) || os(Windows))
        return CUDALLMHandle.probeDeviceInfo()
        #else
        return nil
        #endif
    }

    public static func checkCompatibility(
        for descriptor: LLMDescriptor,
        preferredBackend: LLMBackendPreference = .auto,
        cacheRoot: String? = nil,
        context: Int? = nil
    ) -> LLMCompatibility {
        let caps = LLMDeviceCapabilities.current(cacheRoot: cacheRoot)
        #if canImport(Foundation) && !os(WASI)
        let cached: Bool
        if let repo = descriptor.repo, let rev = descriptor.revision, let file = descriptor.file,
           let store = try? LLMDescriptor.modelStore(cacheRoot: cacheRoot) {
            let shaMap = descriptor.sha256.map { [file: $0] } ?? [:]
            cached = store.isDownloaded(ModelSpec(repo: repo, revision: rev, files: descriptor.downloadFiles(file), sha256: shaMap))
        } else {
            cached = false
        }
        return descriptor.checkCompatibility(on: caps, preferredBackend: preferredBackend, alreadyDownloaded: cached,
                                             context: context)
        #else
        return descriptor.checkCompatibility(on: caps, preferredBackend: preferredBackend, alreadyDownloaded: false,
                                             context: context)
        #endif
    }

    #if canImport(Foundation) && !os(WASI)
    public static func load(
        _ descriptor: LLMDescriptor,
        context: Int? = nil,
        contextPolicy: LLMContextPolicy? = nil,
        threads: Int = 0,
        cacheRoot: String? = nil,
        checkHardware: Bool = true,
        backend: LLMBackendPreference = .auto,
        onProgress: (@Sendable (LLMDownloadProgress) -> Void)? = nil
    ) async throws -> LLM {
        let policy = try resolveContextPolicy(context: context, contextPolicy: contextPolicy)
        let exactContext: Int? = if case .exact(let n) = policy { n } else { nil }
        guard let repo = descriptor.repo,
              let revision = descriptor.revision,
              let file = descriptor.file else {
            throw LLMError.loadFailed("\(descriptor.id) has no download coordinates")
        }
        // Refused before the download, which can be many gigabytes.
        if let exactContext { _ = try checkedContext(exactContext, maxPositions: descriptor.maxPositions) }
        let store = try LLMDescriptor.modelStore(cacheRoot: cacheRoot)
        let shaMap = descriptor.sha256.map { [file: $0] } ?? [:]
        let weightSpec = ModelSpec(repo: repo, revision: revision, files: descriptor.downloadFiles(file), sha256: shaMap)
        if checkHardware {
            let caps = LLMDeviceCapabilities.current(cacheRoot: cacheRoot)
            let compat = descriptor.checkCompatibility(
                on: caps,
                preferredBackend: backend,
                alreadyDownloaded: store.isDownloaded(weightSpec),
                context: exactContext
            )
            if case .unsupported(let reason) = compat {
                throw LLMError.incompatibleHardware(reason)
            }
        }
        let stored = try await store.download(weightSpec) { p in
            onProgress?(LLMDownloadProgress(completedBytes: p.completedBytes, totalBytes: p.totalBytes))
        }
        let weightPath = URL(fileURLWithPath: stored.rootPath).appendingPathComponent(file).path

        var tokPath: String? = nil
        if let tf = descriptor.tokenizerFile, weightSpec.files.contains(tf) {
            tokPath = URL(fileURLWithPath: stored.rootPath).appendingPathComponent(tf).path
        } else if let tf = descriptor.tokenizerFile {
            let tokSpec = ModelSpec(repo: repo, revision: revision, files: [tf])
            if let tokStored = try? await store.download(tokSpec) {
                tokPath = URL(fileURLWithPath: tokStored.rootPath).appendingPathComponent(tf).path
            }
        }
        // Under .auto, a discrete GPU that can't hold the model at the context leaves it to the CPU, and
        // `lastBackendFallbackReason` says why.
        let loadCaps = LLMDeviceCapabilities.current(cacheRoot: cacheRoot)
        if backend == .auto, let why = descriptor.autoCPUReason(on: loadCaps, context: exactContext) {
            let llm = try load(path: weightPath, tokenizerPath: tokPath, chatFormat: descriptor.chatFormat,
                               contextPolicy: policy, threads: threads, backend: .cpu, checkHardware: checkHardware,
                               licenseSDK: descriptor.sdkInfo)
            llm.setLoadFallbackReason(why)
            return llm
        }
        // With no exact context set, size the policy against discrete or shared CUDA/Vulkan GPU memory
        // so `.auto` steps down when needed and `.inMemoryMax`/`.upTo` can grow to what VRAM holds,
        // without changing `policy` or letting CPU sessions inherit the GPU-sized context.
        var nonMetalGPUContext: Int?
        var note: String?
        if exactContext == nil,
           let gpu = descriptor.checkCompatibility(on: loadCaps, preferredBackend: backend, alreadyDownloaded: true).backend,
           gpu == .cuda || gpu == .vulkan {
            #if canImport(CAntCUDAShim) && (os(Linux) || os(Windows))
            let cudaSamples = CUDALLMHandle.librarySamples
            #else
            let cudaSamples = false
            #endif
            let backends = fitBackends(gpu: gpu, preference: backend, hasVulkan: loadCaps.hasVulkan,
                                       isDiffusion: descriptor.isDiffusion, cudaSamples: cudaSamples)
            let (gpuCtx, gpuNote) = descriptor.policyContextAndNote(policy: policy, on: loadCaps, backends: backends)
            nonMetalGPUContext = gpuCtx
            note = gpuNote
        }
        let llm = try load(path: weightPath, tokenizerPath: tokPath, chatFormat: descriptor.chatFormat,
                           contextPolicy: policy, nonMetalGPUContext: nonMetalGPUContext,
                           threads: threads, backend: backend, checkHardware: checkHardware,
                           licenseSDK: descriptor.sdkInfo)
        if let note { llm.setDefaultContextNote(note) }
        return llm
    }
    #endif

    /// The GPUs a load's context has to fit: the one it opens, and under `.auto` or `.gpu` the Vulkan GPU a sampled call
    /// moves to when the CUDA library can't sample. A pinned `.cuda` never moves, so it sizes for CUDA alone.
    package static func fitBackends(gpu: LLMBackend, preference: LLMBackendPreference, hasVulkan: Bool,
                                    isDiffusion: Bool, cudaSamples: Bool) -> [LLMBackend] {
        guard gpu == .cuda, preference == .auto || preference == .gpu, hasVulkan, !isDiffusion, !cudaSamples else {
            return [gpu]
        }
        return [.cuda, .vulkan]
    }

    package static func checkLocalFileMemory(
        atPath path: String,
        totalMemoryBytes: UInt64 = ProcessInfo.processInfo.physicalMemory
    ) throws {
        guard totalMemoryBytes > 0, let fileSize = fileBytes(atPath: path) else {
            return
        }
        guard fileSize > 0 else { return }
        let headroom: UInt64 = 512 * 1_048_576
        let (withHeadroom, overflow) = fileSize.addingReportingOverflow(headroom)
        if fileSize > totalMemoryBytes || (fileSize > 1_073_741_824 && (overflow || withHeadroom > totalMemoryBytes)) {
            let fileStr = LLMDescriptor.formatMemory(fileSize)
            let ramStr = LLMDescriptor.formatDeviceMemory(totalMemoryBytes)
            throw LLMError.incompatibleHardware(
                "Model file is \(fileStr), which does not fit in this device's \(ramStr) memory"
            )
        }
    }

    #if canImport(Metal)
    /// A Metal working set to budget against in place of this GPU's, for tests.
    @TaskLocal package static var metalWorkingSetForTesting: UInt64?

    /// What a Metal model of the file at `path` needs from this Mac's GPU, and the GPU's working set; nil on a phone,
    /// without a Metal GPU, or when the file can't be read.
    static func metalBudget(path: String) -> (budget: LLMMetalBudget, workingSet: UInt64)? {
        guard !LLMDeviceCapabilities.defaultIsConstrainedMobileOS,
              let workingSet = metalWorkingSetForTesting ?? MTLCreateSystemDefaultDevice()?.recommendedMaxWorkingSetSize,
              workingSet > 0,
              let resident = metalResidentBytes(path: path),
              let budget = LLMMetalBudget(path: path, residentBytes: resident) else { return nil }
        return (budget, workingSet)
    }

    /// Hot GPU token pool size for sparse-indexed SSD-paged KV on `.hybrid` models when `context` does not fit
    /// purely in GPU memory, or nil when in-RAM KV already fits, SSD paging is unavailable, or disk headroom is tight.
    static func metalPagedKVHotTokens(path: String, context: Int) -> Int? {
        #if ANTKERNELS_HAS_HYBRID_PAGED_KV
        guard let (budget, workingSet) = metalBudget(path: path),
              let freeDisk = LLMDeviceCapabilities.current(cacheRoot: NSTemporaryDirectory()).freeDiskBytes else {
            return nil
        }
        return budget.pagedHotTokens(forContext: context, workingSet: workingSet, freeDiskBytes: freeDisk)
        #else
        return nil
        #endif
    }

    /// Why this Mac's Metal GPU can't run the model file at `path` with a context of `context` tokens: its weights, its
    /// KV caches at that context and 512MiB of headroom are larger than the GPU's working set. Nil when they fit
    /// (either in GPU memory alone or via sparse-indexed SSD-paged KV).
    static func metalContextRefusal(path: String, context: Int, allowPagedKV: Bool = true) -> String? {
        guard let (budget, workingSet) = metalBudget(path: path),
              !budget.fits(context: context, workingSet: workingSet) else { return nil }
        if allowPagedKV, metalPagedKVHotTokens(path: path, context: context) != nil { return nil }
        return budget.refusal(context: min(max(1, context), budget.maxPositions), workingSet: workingSet,
                              contextWasSet: true)
    }

    /// The bytes of the file at `path` that its Metal model keeps in GPU buffers: the whole file, except for Gemma 4,
    /// which leaves its per-layer embedding tables (from `ple_embed.q8` to the end) on the CPU side when they don't fit.
    package static func metalResidentBytes(path: String) -> UInt64? {
        if AntContainer.header(atPath: path).flatMap({ AntLLMFamily(rawValue: $0.family) }) == .gemma4,
           let w = try? Gemma4Weights(path: path) {
            return UInt64(w.gpuPrefixSize)
        }
        return fileBytes(atPath: path)
    }
    #endif

    /// The size of the file at `path`, through any symbolic links to it; a link's own size is a few bytes.
    package static func fileBytes(atPath path: String) -> UInt64? {
        let target = URL(fileURLWithPath: path).resolvingSymlinksInPath().path
        return LLMPlatform.number((try? FileManager.default.attributesOfItem(atPath: target))?[.size])
    }

    private static func resolveBackendForLoad(
        preference: LLMBackendPreference,
        isDiffusion: Bool,
        supportsMetal: Bool,
        supportsVulkan: Bool,
        autoUsesVulkan: Bool,
        hasCUDA: Bool
    ) throws -> LLMBackend {
        var available: [String] = []
        if supportsMetal { available.append(LLMBackend.metal.displayName) }
        if hasCUDA { available.append(LLMBackend.cuda.displayName) }
        if supportsVulkan { available.append(LLMBackend.vulkan.displayName) }
        available.append(LLMBackend.cpu.displayName)
        let availText = available.isEmpty ? "none" : available.joined(separator: ", ")

        switch preference {
        case .auto:
            if supportsMetal { return .metal }
            if hasCUDA { return .cuda }
            if supportsVulkan && autoUsesVulkan { return .vulkan }
            return .cpu

        case .cpu:
            return .cpu

        case .metal:
            #if canImport(Metal)
            if supportsMetal { return .metal }
            if MTLCreateSystemDefaultDevice() == nil {
                throw LLMError.unsupportedBackend("Metal backend requested, but no Metal GPU is available on this device (available: \(availText))")
            }
            throw LLMError.unsupportedBackend("Metal backend requested, but this model shape is not supported on Metal (available: \(availText))")
            #else
            throw LLMError.unsupportedBackend("Metal backend is only available on Apple platforms (available: \(availText))")
            #endif

        case .cuda:
            #if canImport(CAntCUDAShim) && (os(Linux) || os(Windows))
            if hasCUDA { return .cuda }
            throw LLMError.unsupportedBackend("CUDA backend requested, but no CUDA runtime or NVIDIA GPU is available on this device (available: \(availText))")
            #else
            throw LLMError.unsupportedBackend("CUDA backend is not available on this platform (available: \(availText))")
            #endif

        case .vulkan:
            #if canImport(CAntGPU)
            if supportsVulkan { return .vulkan }
            if let why = LLMVulkanHealth.vulkanRequestRefusal(available: availText) {
                throw LLMError.unsupportedBackend(why)
            }
            throw LLMError.unsupportedBackend("Vulkan backend requested, but this model shape is not supported on Vulkan (available: \(availText))")
            #else
            throw LLMError.unsupportedBackend("Vulkan backend is not available on this platform (available: \(availText))")
            #endif

        case .gpu:
            if hasCUDA { return .cuda }
            if supportsMetal { return .metal }
            if supportsVulkan { return .vulkan }
            throw LLMError.unsupportedBackend("GPU backend requested, but no supported GPU backend is available for this model on this device (available: \(availText))")
        }
    }

    /// Resolves the backend for Muse Glimmer when Swift kernels (`ANTKERNELS_HAS_MUSE_GLIMMER`) are not linked and
    /// only CUDA is available.
    package static func resolveCUDAOnlyMuseGlimmerBackend(
        preference: LLMBackendPreference,
        hasCUDA: Bool
    ) throws -> LLMBackend {
        guard hasCUDA else {
            throw LLMError.unsupportedFamily(
                "Muse Glimmer requires Ant Kernels built with Muse Glimmer support, or CUDA"
            )
        }
        switch preference {
        case .auto, .gpu, .cuda:
            return .cuda
        case .cpu:
            throw LLMError.unsupportedBackend("Muse Glimmer CPU backend is not linked in this build")
        case .metal:
            throw LLMError.unsupportedBackend("Muse Glimmer Metal backend is not linked in this build")
        case .vulkan:
            throw LLMError.unsupportedBackend("Muse Glimmer Vulkan backend is not linked in this build")
        }
    }

    public static func load(
        path: String,
        tokenizerPath: String? = nil,
        chatFormat: LLMChatFormat? = nil,
        chatTemplate: LLMChatTemplate? = nil,
        context: Int? = nil,
        contextPolicy: LLMContextPolicy? = nil,
        threads: Int = 0,
        backend: LLMBackendPreference = .auto,
        checkHardware: Bool = true
    ) throws -> LLM {
        try load(
            path: path,
            tokenizerPath: tokenizerPath,
            chatFormat: chatFormat,
            chatTemplate: chatTemplate,
            context: context,
            contextPolicy: contextPolicy,
            threads: threads,
            backend: backend,
            checkHardware: checkHardware,
            licenseSDK: nil
        )
    }

    private static func load(
        path: String,
        tokenizerPath: String? = nil,
        chatFormat: LLMChatFormat? = nil,
        chatTemplate: LLMChatTemplate? = nil,
        context: Int? = nil,
        contextPolicy: LLMContextPolicy? = nil,
        nonMetalGPUContext: Int? = nil,
        threads: Int = 0,
        backend: LLMBackendPreference = .auto,
        checkHardware: Bool = true,
        licenseSDK: SDKInfo?
    ) throws -> LLM {
        let policy = try resolveContextPolicy(context: context, contextPolicy: contextPolicy)
        let exactContext: Int? = if case .exact(let n) = policy { n } else { nil }
        let allowPagedKV = policy.allowsPagedKV
        guard let hdr = AntContainer.header(atPath: path) else {
            throw LLMError.loadFailed("cannot read container header at \(path)")
        }
        if checkHardware {
            try Self.checkLocalFileMemory(atPath: path)
        }
        let hasCUDA: Bool
        #if canImport(CAntCUDAShim) && (os(Linux) || os(Windows))
        hasCUDA = CUDALLMHandle.probeAvailable()
        #else
        hasCUDA = false
        #endif
        #if canImport(Metal)
        var hasMetalDevice = MTLCreateSystemDefaultDevice() != nil
        // The context a Metal model runs at when not given an exact context, or when capped by working set.
        var metalDefaultContext: Int?
        var metalInMemoryDefaultContext: Int?
        var metalContextNote: String?
        if hasMetalDevice, let (budget, workingSet) = Self.metalBudget(path: path) {
            if let exactContext { _ = try checkedContext(exactContext, maxPositions: budget.maxPositions) }
            let targetDef: Int
            switch policy {
            case .auto, .exact:
                targetDef = Self.metalDefaultContextTarget(
                    forFamilyID: hdr.family,
                    maxPositions: budget.maxPositions,
                    growsFrom: budget.growsFrom
                )
            case .inMemoryMax:
                targetDef = budget.maxPositions
            case .upTo(let cap):
                targetDef = min(max(1, cap), budget.maxPositions)
            }
            let targetCtx = exactContext.map { min(max(1, $0), budget.maxPositions) } ?? targetDef
            if let fits = budget.context(requested: exactContext, defaultContext: targetDef, workingSet: workingSet) {
                if exactContext == nil {
                    if allowPagedKV, fits < targetDef, let hot = Self.metalPagedKVHotTokens(path: path, context: targetDef) {
                        metalDefaultContext = targetDef
                        metalInMemoryDefaultContext = fits
                        metalContextNote = budget.pagedKVNote(context: targetDef, hotTokens: hot, workingSet: workingSet)
                    } else {
                        metalDefaultContext = fits
                        if fits < targetDef {
                            let isRequestedLimit: Bool = if case .upTo(let cap) = policy {
                                cap < budget.maxPositions
                            } else {
                                false
                            }
                            metalContextNote = budget.cappedNote(
                                context: fits,
                                defaultContext: targetDef,
                                workingSet: workingSet,
                                isRequestedLimit: isRequestedLimit
                            )
                        }
                    }
                }
            } else if allowPagedKV, let hot = Self.metalPagedKVHotTokens(path: path, context: targetCtx) {
                if exactContext == nil {
                    metalDefaultContext = targetCtx
                }
                metalContextNote = budget.pagedKVNote(context: targetCtx, hotTokens: hot, workingSet: workingSet)
            } else {
                // Explicit Metal is refused; .auto runs on the CPU.
                let refused = exactContext.map { max(1, $0) } ?? min(LLMMetalBudget.minimumContext, targetDef)
                let why = budget.refusal(context: refused, workingSet: workingSet, contextWasSet: exactContext != nil)
                if checkHardware && (backend == .metal || backend == .gpu) { throw LLMError.incompatibleHardware(why) }
                if backend == .auto { hasMetalDevice = false }
            }
        }
        #else
        let hasMetalDevice = false
        let metalDefaultContext: Int? = nil
        let metalInMemoryDefaultContext: Int? = nil
        let metalContextNote: String? = nil
        #endif
        #if canImport(CAntGPU)
        let hasVulkanDevice = LLMVulkanContext.isAvailable
        // Under .auto: not on Android (where Vulkan LLMs are opt-in), not a GPU that stopped responding earlier in
        // this process, nor a shared-memory GPU that can't hold the model (LLMVulkanHealth.autoCPUReason).
        let autoUsesVulkan = hasVulkanDevice && LLMVulkanHealth.autoConsidersVulkan
            && LLMVulkanHealth.refusedReason == nil && LLMVulkanHealth.autoCPUReason(path: path, context: exactContext) == nil
        #else
        let hasVulkanDevice = false
        let autoUsesVulkan = false
        #endif

        let info: LLMModelInfo
        if hdr.family == diffusionGemmaFamilyID {
            do {
                #if ANTKERNELS_HAS_DIFFUSION_GEMMA
                let w = try DiffusionGemmaWeights(path: path)
                let s = w.shape
                let fam: AntLLMFamily = .diffusionGemma
                #else
                let s = try DiffusionGemmaContainerShape.read(atPath: path)
                let fam: AntLLMFamily = .gemma4
                #endif
                let resolved = try Self.resolveBackendForLoad(
                    preference: backend,
                    isDiffusion: true,
                    supportsMetal: hasMetalDevice,
                    supportsVulkan: hasVulkanDevice,
                    autoUsesVulkan: autoUsesVulkan,
                    hasCUDA: hasCUDA
                )
                info = LLMModelInfo(
                    family: fam,
                    vocab: s.vocab,
                    layers: s.layers,
                    width: s.width,
                    maxPositions: s.maxPositions,
                    eos: s.eos,
                    backend: resolved,
                    familyID: diffusionGemmaFamilyID,
                    isDiffusion: true,
                    canvasLength: s.canvasLength
                )
            } catch let e as LLMError {
                throw e
            } catch {
                throw LLMError.loadFailed("\(error)")
            }
        } else if hdr.family == museGlimmerFamilyID {
            do {
                #if ANTKERNELS_HAS_MUSE_GLIMMER
                let w = try MuseGlimmerWeights(path: path)
                let s = w.shape
                let fam: AntLLMFamily = .museGlimmer
                let supportsMetal = hasMetalDevice && s.headDim > 0 && s.headDim <= 128 && s.headDim % 2 == 0
                    && s.width % 32 == 0
                let supportsVulkan = hasVulkanDevice
                let resolved = try Self.resolveBackendForLoad(
                    preference: backend,
                    isDiffusion: false,
                    supportsMetal: supportsMetal,
                    supportsVulkan: supportsVulkan,
                    autoUsesVulkan: autoUsesVulkan,
                    hasCUDA: hasCUDA
                )
                #else
                let resolved = try Self.resolveCUDAOnlyMuseGlimmerBackend(preference: backend, hasCUDA: hasCUDA)
                let s = try MuseGlimmerContainerShape.read(atPath: path)
                let fam: AntLLMFamily = .dense
                #endif
                info = LLMModelInfo(
                    family: fam,
                    vocab: s.vocab,
                    layers: s.layers,
                    width: s.width,
                    maxPositions: s.maxPositions,
                    eos: s.eos,
                    backend: resolved,
                    familyID: museGlimmerFamilyID
                )
            } catch let e as LLMError {
                throw e
            } catch {
                throw LLMError.loadFailed("\(error)")
            }
        } else {
            guard let family = AntLLMFamily(rawValue: hdr.family) else {
                throw LLMError.unsupportedFamily("family 0x\(String(hdr.family, radix: 16)) (version \(hdr.version)) is not an LLM family")
            }
            do {
                switch family {
                case .qwen35:
                    let w = try Qwen35Weights(path: path)
                    let s = w.shape
                    let supportsMetal = hasMetalDevice && s.linKDim == 128 && s.linVDim == 128 && s.convKernel == 4
                        && s.headDim == 256 && s.ropeDims == 64
                    let resolved = try Self.resolveBackendForLoad(
                        preference: backend,
                        isDiffusion: false,
                        supportsMetal: supportsMetal,
                        supportsVulkan: hasVulkanDevice,
                        autoUsesVulkan: autoUsesVulkan,
                        hasCUDA: hasCUDA
                    )
                    info = LLMModelInfo(family: .qwen35, vocab: s.vocab, layers: s.layers, width: s.width,
                                        maxPositions: s.maxPositions, eos: s.eos, backend: resolved)
                case .gemma4:
                    let w = try Gemma4Weights(path: path)
                    let s = w.shape
                    let supportsMetal = hasMetalDevice && (s.slideHeadDim == 256 || s.slideHeadDim == 512)
                        && (s.globalHeadDim == 256 || s.globalHeadDim == 512)
                    let resolved = try Self.resolveBackendForLoad(
                        preference: backend,
                        isDiffusion: false,
                        supportsMetal: supportsMetal,
                        supportsVulkan: hasVulkanDevice,
                        autoUsesVulkan: autoUsesVulkan,
                        hasCUDA: hasCUDA
                    )
                    info = LLMModelInfo(family: .gemma4, vocab: s.vocab, layers: s.layers, width: s.width,
                                        maxPositions: s.maxPositions, eos: s.eos, backend: resolved)
                case .hybrid:
                    let w = try HybridWeights(path: path)
                    let s = w.shape
                    let supportsMetal = hasMetalDevice && s.layers > 0 && s.experts <= 256
                    #if canImport(CAntGPU)
                    let supportsVulkan = hasVulkanDevice && w.full != nil
                    #else
                    let supportsVulkan = false
                    #endif
                    let resolved = try Self.resolveBackendForLoad(
                        preference: backend,
                        isDiffusion: false,
                        supportsMetal: supportsMetal,
                        supportsVulkan: supportsVulkan,
                        autoUsesVulkan: autoUsesVulkan,
                        hasCUDA: hasCUDA
                    )
                    info = LLMModelInfo(family: .hybrid, vocab: s.vocab, layers: s.layers, width: s.width,
                                        maxPositions: s.maxPositions, eos: s.eos, backend: resolved)
                case .inkling:
                    let w = try InklingWeights(path: path)
                    let s = w.shape
                    let supportsMetal = hasMetalDevice && s.layers > 0 && s.headDim == 128 && s.sconvK == 4
                        && s.width % 32 == 0 && s.experts <= 256
                    #if canImport(CAntGPU)
                    let supportsVulkan = hasVulkanDevice && !w.layers.isEmpty
                    #else
                    let supportsVulkan = false
                    #endif
                    let resolved = try Self.resolveBackendForLoad(
                        preference: backend,
                        isDiffusion: false,
                        supportsMetal: supportsMetal,
                        supportsVulkan: supportsVulkan,
                        autoUsesVulkan: autoUsesVulkan,
                        hasCUDA: hasCUDA
                    )
                    info = LLMModelInfo(family: .inkling, vocab: s.vocabUnpad, layers: s.layers, width: s.width,
                                        maxPositions: s.maxPositions, eos: s.eos, backend: resolved)
                case .dense:
                    let w = try DenseLLMWeights(path: path)
                    let s = w.shape
                    let supportsMetal = hasMetalDevice && s.headDim <= 256
                    let resolved = try Self.resolveBackendForLoad(
                        preference: backend,
                        isDiffusion: false,
                        supportsMetal: supportsMetal,
                        supportsVulkan: hasVulkanDevice,
                        autoUsesVulkan: autoUsesVulkan,
                        hasCUDA: hasCUDA
                    )
                    info = LLMModelInfo(family: .dense, vocab: s.vocab, layers: s.layers, width: s.width,
                                        maxPositions: s.maxPositions, eos: s.eos, backend: resolved)
                case .gptoss:
                    let w = try GptOssWeights(path: path)
                    let s = w.shape
                    let supportsMetal = hasMetalDevice && s.headDim <= 256 && s.experts <= 128 && s.topK <= 16
                    let supportsVulkan = hasVulkanDevice && s.topK <= 16
                    let resolved = try Self.resolveBackendForLoad(
                        preference: backend,
                        isDiffusion: false,
                        supportsMetal: supportsMetal,
                        supportsVulkan: supportsVulkan,
                        autoUsesVulkan: autoUsesVulkan,
                        hasCUDA: hasCUDA
                    )
                    info = LLMModelInfo(family: .gptoss, vocab: s.vocab, layers: s.layers, width: s.width,
                                        maxPositions: s.maxPositions, eos: s.eos, backend: resolved)
                #if ANTKERNELS_HAS_DIFFUSION_GEMMA
                case .diffusionGemma:
                    throw LLMError.loadFailed("unreachable diffusionGemma dispatch")
                #endif
                #if ANTKERNELS_HAS_MUSE_GLIMMER
                case .museGlimmer:
                    throw LLMError.loadFailed("unreachable museGlimmer dispatch")
                #endif
                @unknown default:
                    throw LLMError.unsupportedFamily("unknown family \(family.rawValue)")
                }
            } catch let e as LLMError {
                throw e
            } catch {
                throw LLMError.loadFailed("\(error)")
            }
        }

        let tokenizer = try Self.resolveTokenizer(weightPath: path, explicitPath: tokenizerPath)
        let format = chatFormat ?? LLMChatFormat.defaultFormat(forFamilyID: info.familyID)
        let resolvedTemplate = Self.resolveChatTemplate(
            weightPath: path,
            tokenizerPath: tokenizerPath,
            explicitTemplate: chatTemplate,
            explicitFormat: chatFormat,
            resolvedFormat: format
        )
        var resolvedContext: Int
        var nonMetalContext: Int
        var contextNote: String?
        if let exactContext {
            resolvedContext = try checkedContext(exactContext, maxPositions: info.maxPositions)
            nonMetalContext = resolvedContext
            if info.backend == .metal, let metalContextNote {
                contextNote = metalContextNote
            }
        } else {
            let recommended = Self.recommendedDefaultContext(
                forFamilyID: info.familyID,
                maxPositions: info.maxPositions
            )
            let (gpuCtx, cpuCtx, note) = Self.resolveDefaultContexts(
                backend: info.backend,
                policy: policy,
                maxPositions: info.maxPositions,
                recommended: recommended,
                metalDefaultContext: metalDefaultContext,
                metalContextNote: metalContextNote,
                nonMetalGPUContext: nonMetalGPUContext
            )
            resolvedContext = gpuCtx
            nonMetalContext = cpuCtx
            contextNote = note
            #if canImport(CAntGPU)
            // On a GPU that shares system memory, the largest context at which the model still fits beside it.
            if info.backend == .vulkan, nonMetalGPUContext == nil,
               let (fits, vkNote) = LLMVulkanHealth.sharedGPUContext(path: path, defaultContext: resolvedContext) {
                resolvedContext = fits
                nonMetalContext = min(cpuCtx, fits)
                contextNote = vkNote
            }
            #endif
        }
        #if canImport(CAntGPU)
        if checkHardware, (backend == .vulkan || backend == .gpu), info.backend == .vulkan,
           let why = LLMVulkanHealth.vulkanMemoryRefusal(path: path, context: exactContext ?? resolvedContext) {
            throw LLMError.incompatibleHardware(why)
        }
        #endif
        let resolvedLicenseSDK = licenseSDK ?? Self.licenseSDKInfo(forPath: path, familyID: info.familyID)
        let supportsVision = AntContainer.entryBytes(atPath: path, name: "vis.shape") != nil
        let finalInfo = supportsVision
            ? LLMModelInfo(
                family: info.family, vocab: info.vocab, layers: info.layers, width: info.width,
                maxPositions: info.maxPositions, eos: info.eos, backend: info.backend,
                familyID: info.familyID, isDiffusion: info.isDiffusion,
                canvasLength: info.canvasLength, supportsVision: true
            )
            : info
        return LLM(path: path, info: finalInfo, preferredBackend: backend, tokenizer: tokenizer,
                   chatFormat: format, chatTemplate: resolvedTemplate,
                   defaultContext: resolvedContext, nonMetalDefaultContext: nonMetalContext,
                   metalInMemoryDefaultContext: info.backend == .metal ? metalInMemoryDefaultContext : nil,
                   allowPagedKV: allowPagedKV, defaultContextNote: contextNote, threads: threads,
                   checkHardware: checkHardware, licenseSDK: resolvedLicenseSDK)
    }

    package static func resolveDefaultContexts(
        backend: LLMBackend,
        policy: LLMContextPolicy,
        maxPositions: Int,
        recommended: Int,
        metalDefaultContext: Int?,
        metalContextNote: String?,
        nonMetalGPUContext: Int?
    ) -> (defaultContext: Int, nonMetalDefaultContext: Int, note: String?) {
        let cap = max(1, maxPositions)
        let cappedRecommended: Int
        if case .upTo(let limit) = policy {
            cappedRecommended = min(recommended, max(1, limit))
        } else {
            cappedRecommended = recommended
        }
        if backend == .metal, let metalDefaultContext {
            let clamped = min(max(1, metalDefaultContext), cap)
            return (clamped, min(cappedRecommended, clamped), metalContextNote)
        }
        if (backend == .cuda || backend == .vulkan), let nonMetalGPUContext {
            let clamped = min(max(1, nonMetalGPUContext), cap)
            return (clamped, min(cappedRecommended, clamped), nil)
        }
        return (cappedRecommended, cappedRecommended, nil)
    }

    private static func resolveChatTemplate(
        weightPath: String,
        tokenizerPath: String?,
        explicitTemplate: LLMChatTemplate?,
        explicitFormat: LLMChatFormat?,
        resolvedFormat: LLMChatFormat
    ) -> LLMChatTemplate? {
        if let explicitTemplate { return explicitTemplate }
        if explicitFormat == .plain { return nil }

        // 1. Embedded chat_template.jinja or tokenizer_config.json inside .antk.
        if let embeddedJinja = AntContainer.entryBytes(atPath: weightPath, name: "chat_template.jinja"),
           let text = String(data: Data(embeddedJinja), encoding: .utf8), !text.isEmpty,
           let parsed = try? LLMJinjaTemplate(template: text) {
            var bos = resolvedFormat.bosTokenString
            var eos = resolvedFormat.eosTokenString
            if let cfgBytes = AntContainer.entryBytes(atPath: weightPath, name: "tokenizer_config.json"),
               let cfg = try? LLMJSON.object(from: Data(cfgBytes)) as? [String: Any] {
                bos = LLMJinjaTemplate.extractTokenString(cfg["bos_token"]) ?? bos
                eos = LLMJinjaTemplate.extractTokenString(cfg["eos_token"]) ?? eos
            }
            return LLMChatTemplate(jinja: parsed, bosToken: bos, eosToken: eos, format: resolvedFormat)
        }
        if let embeddedCfg = AntContainer.entryBytes(atPath: weightPath, name: "tokenizer_config.json"),
           let loaded = try? LLMJinjaTemplate.loadFromTokenizerConfig(data: Data(embeddedCfg)) {
            return LLMChatTemplate(
                jinja: loaded.template,
                bosToken: loaded.bosToken ?? resolvedFormat.bosTokenString,
                eosToken: loaded.eosToken ?? resolvedFormat.eosTokenString,
                format: resolvedFormat
            )
        }

        // 2. Sibling chat_template.jinja or tokenizer_config.json beside tokenizerPath or weightPath.
        var searchDirs: [URL] = []
        if let tokenizerPath {
            searchDirs.append(URL(fileURLWithPath: tokenizerPath).deletingLastPathComponent())
        }
        let weightDir = URL(fileURLWithPath: weightPath).deletingLastPathComponent()
        if !searchDirs.contains(weightDir) { searchDirs.append(weightDir) }

        let fm = FileManager.default
        for dir in searchDirs {
            let jinjaFile = dir.appendingPathComponent("chat_template.jinja").path
            let cfgFile = dir.appendingPathComponent("tokenizer_config.json").path
            if fm.fileExists(atPath: jinjaFile),
               let parsed = try? LLMJinjaTemplate.load(contentsOfFile: jinjaFile) {
                var bos = resolvedFormat.bosTokenString
                var eos = resolvedFormat.eosTokenString
                if fm.fileExists(atPath: cfgFile),
                   let data = try? Data(contentsOf: URL(fileURLWithPath: cfgFile)),
                   let cfg = try? LLMJSON.object(from: data) as? [String: Any] {
                    bos = LLMJinjaTemplate.extractTokenString(cfg["bos_token"]) ?? bos
                    eos = LLMJinjaTemplate.extractTokenString(cfg["eos_token"]) ?? eos
                }
                return LLMChatTemplate(jinja: parsed, bosToken: bos, eosToken: eos, format: resolvedFormat)
            }
            if fm.fileExists(atPath: cfgFile),
               let loaded = try? LLMJinjaTemplate.loadFromTokenizerConfig(contentsOfFile: cfgFile) {
                return LLMChatTemplate(
                    jinja: loaded.template,
                    bosToken: loaded.bosToken ?? resolvedFormat.bosTokenString,
                    eosToken: loaded.eosToken ?? resolvedFormat.eosTokenString,
                    format: resolvedFormat
                )
            }
        }

        // 3. Fall back to the audited bundled canonical Jinja template for the resolved family/format.
        return LLMChatTemplate.bundled(for: resolvedFormat)
    }

    private static func resolveTokenizer(weightPath: String, explicitPath: String?) throws -> LLMTokenizer? {
        if let explicitPath {
            return try LLMTokenizer(contentsOfFile: explicitPath)
        }
        if let embedded = AntContainer.entryBytes(atPath: weightPath, name: "tokenizer.json") {
            return try LLMTokenizer(data: Data(embedded))
        }
        let dir = URL(fileURLWithPath: weightPath).deletingLastPathComponent()
        let sibling = dir.appendingPathComponent("tokenizer.json").path
        if FileManager.default.fileExists(atPath: sibling) {
            return try LLMTokenizer(contentsOfFile: sibling)
        }
        if dir.lastPathComponent == "ant" {
            let root = dir.deletingLastPathComponent().appendingPathComponent("tokenizer.json").path
            if FileManager.default.fileExists(atPath: root) {
                return try LLMTokenizer(contentsOfFile: root)
            }
        }
        return nil
    }

    public func session(
        instructions: String? = nil,
        context: Int? = nil,
        backend: LLMBackendPreference? = nil
    ) throws -> LLMSession {
        let s = try openSession(instructions: instructions, context: context,
                                backend: backend ?? preferredBackend, allowCUDA: true)
        recordSessionOutcome(s)
        return s
    }

    /// Resolves the session context when opening from an `LLM`: honors an explicit `requestedContext`,
    /// keeps `.cpu` on `nonMetalDefaultContext`, and falls back from a paged Metal default to
    /// `metalInMemoryFallback` if free disk space dropped since load so Metal can still open in GPU memory.
    package static func resolveSessionDefaultContext(
        requestedContext: Int?,
        chosenBackend: LLMBackendPreference,
        defaultContext: Int,
        nonMetalDefaultContext: Int,
        metalInMemoryFallback: Int?,
        metalContextRefused: () -> Bool
    ) -> Int {
        if let requestedContext { return requestedContext }
        if chosenBackend == .cpu { return nonMetalDefaultContext }
        if let fallback = metalInMemoryFallback,
           (chosenBackend == .auto || chosenBackend == .metal || chosenBackend == .gpu),
           metalContextRefused() {
            return fallback
        }
        return defaultContext
    }

    private func openSession(
        instructions: String? = nil,
        context: Int? = nil,
        backend: LLMBackendPreference? = nil,
        allowCUDA: Bool
    ) throws -> LLMSession {
        let chosenBackend = backend ?? preferredBackend
        let requested = Self.resolveSessionDefaultContext(
            requestedContext: context,
            chosenBackend: chosenBackend,
            defaultContext: defaultContext,
            nonMetalDefaultContext: nonMetalDefaultContext,
            metalInMemoryFallback: metalInMemoryDefaultContext,
            metalContextRefused: {
                #if canImport(Metal)
                Self.metalContextRefusal(path: path, context: defaultContext) != nil
                #else
                false
                #endif
            }
        )
        if context == nil, let fallback = metalInMemoryDefaultContext, requested == fallback, requested < defaultContext {
            Log.warning(
                "Metal paged KV disk headroom dropped; opening session in GPU memory at \(requested) tokens instead of \(defaultContext)",
                source: "llm"
            )
        }
        let ctx = try Self.checkedContext(requested, maxPositions: baseInfo.maxPositions)
        let cpuFallbackCtx = context == nil ? nonMetalDefaultContext : nil
        infoLock.lock(); let loadReason = loadFallbackReason; infoLock.unlock()
        return try LLMSession(path: path, family: baseInfo.family, familyID: baseInfo.familyID,
                              isDiffusion: baseInfo.isDiffusion, canvasLength: baseInfo.canvasLength,
                              eos: baseInfo.eos, tokenizer: tokenizer,
                              chatFormat: chatFormat, chatTemplate: chatTemplate,
                              instructions: instructions, context: ctx,
                              cpuFallbackContext: cpuFallbackCtx, allowPagedKV: allowPagedKV,
                              threads: threads, backend: chosenBackend,
                              allowCUDA: allowCUDA || baseInfo.isDiffusion, checkHardware: checkHardware,
                              inheritedFallbackReason: chosenBackend == preferredBackend
                                  ? loadReason : nil,
                              licenseSDK: licenseSDK)
    }

    /// Whether a one-shot request may open on CUDA: greedy and diffusion always, sampled ones when the library draws
    /// on the GPU.
    private func cudaAllowed(_ options: LLMOptions) -> Bool {
        #if canImport(CAntCUDAShim) && (os(Linux) || os(Windows))
        return CUDALLMHandle.mayRun(options.sampling, isDiffusion: baseInfo.isDiffusion)
        #else
        return baseInfo.isDiffusion || options.sampling == .greedy
        #endif
    }

    public func respond(to prompt: String, instructions: String? = nil, options: LLMOptions = .init()) async throws -> String {
        let allowCUDA = cudaAllowed(options)
        let s = try openSession(instructions: instructions, allowCUDA: allowCUDA)
        if allowCUDA { recordSessionOutcome(s) }
        defer { if allowCUDA { recordSessionOutcome(s) } }
        return try await s.respond(to: prompt, options: options)
    }

    public func respond(to prompt: String, images: [LLMImage], instructions: String? = nil, options: LLMOptions = .init()) async throws -> String {
        if images.isEmpty {
            return try await respond(to: prompt, instructions: instructions, options: options)
        }
        var messages: [LLMMessage] = []
        if let instructions, !instructions.isEmpty { messages.append(.system(instructions)) }
        messages.append(.user(prompt, images: images))
        return try await respond(to: messages, options: options)
    }

    public func respond(to messages: [LLMMessage], options: LLMOptions = .init()) async throws -> String {
        let allowCUDA = cudaAllowed(options)
        let s = try openSession(allowCUDA: allowCUDA)
        if allowCUDA { recordSessionOutcome(s) }
        defer { if allowCUDA { recordSessionOutcome(s) } }
        return try await s.respond(to: messages, options: options)
    }

    public func stream(
        _ prompt: String,
        instructions: String? = nil,
        options: LLMOptions = .init(),
        onDiffusionStep: (@Sendable (LLMDiffusionEvent) -> Bool)? = nil
    ) -> AsyncThrowingStream<String, Error> {
        return AsyncThrowingStream { continuation in
            let work = LLMLicensing.detached {
                let allowCUDA = self.cudaAllowed(options)
                var opened: LLMSession?
                do {
                    let s = try self.openSession(instructions: instructions, allowCUDA: allowCUDA)
                    opened = s
                    if allowCUDA { self.recordSessionOutcome(s) }
                    for try await chunk in s.stream(prompt, options: options, onDiffusionStep: onDiffusionStep) {
                        if Task.isCancelled { break }
                        continuation.yield(chunk)
                    }
                    if allowCUDA { self.recordSessionOutcome(s) }
                    continuation.finish()
                } catch {
                    if allowCUDA, let s = opened { self.recordSessionOutcome(s) }
                    continuation.finish(throwing: error)
                }
            }
            continuation.onTermination = { _ in work.cancel() }
        }
    }

    public func stream(
        _ prompt: String,
        images: [LLMImage],
        instructions: String? = nil,
        options: LLMOptions = .init(),
        onDiffusionStep: (@Sendable (LLMDiffusionEvent) -> Bool)? = nil
    ) -> AsyncThrowingStream<String, Error> {
        if images.isEmpty {
            return stream(prompt, instructions: instructions, options: options, onDiffusionStep: onDiffusionStep)
        }
        var messages: [LLMMessage] = []
        if let instructions, !instructions.isEmpty { messages.append(.system(instructions)) }
        messages.append(.user(prompt, images: images))
        return stream(messages, options: options, onDiffusionStep: onDiffusionStep)
    }

    public func stream(
        _ messages: [LLMMessage],
        options: LLMOptions = .init(),
        onDiffusionStep: (@Sendable (LLMDiffusionEvent) -> Bool)? = nil
    ) -> AsyncThrowingStream<String, Error> {
        return AsyncThrowingStream { continuation in
            let work = LLMLicensing.detached {
                let allowCUDA = self.cudaAllowed(options)
                var opened: LLMSession?
                do {
                    let s = try self.openSession(allowCUDA: allowCUDA)
                    opened = s
                    if allowCUDA { self.recordSessionOutcome(s) }
                    for try await chunk in s.stream(messages, options: options, onDiffusionStep: onDiffusionStep) {
                        if Task.isCancelled { break }
                        continuation.yield(chunk)
                    }
                    if allowCUDA { self.recordSessionOutcome(s) }
                    continuation.finish()
                } catch {
                    if allowCUDA, let s = opened { self.recordSessionOutcome(s) }
                    continuation.finish(throwing: error)
                }
            }
            continuation.onTermination = { _ in work.cancel() }
        }
    }

    public func generate(
        prompt: [Int],
        options: LLMOptions = .init(),
        onDiffusionStep: (@Sendable (LLMDiffusionEvent) -> Bool)? = nil
    ) throws -> Generation {
        let allowCUDA = cudaAllowed(options)
        let s = try openSession(allowCUDA: allowCUDA)
        if allowCUDA { recordSessionOutcome(s) }
        defer { if allowCUDA { recordSessionOutcome(s) } }
        return try s.generate(prompt: prompt, options: options, onDiffusionStep: onDiffusionStep)
    }

    public func stream(
        prompt: [Int],
        options: LLMOptions = .init(),
        onDiffusionStep: (@Sendable (LLMDiffusionEvent) -> Bool)? = nil
    ) -> AsyncThrowingStream<Int, Error> {
        return AsyncThrowingStream { continuation in
            let work = LLMLicensing.detached {
                let allowCUDA = self.cudaAllowed(options)
                var opened: LLMSession?
                do {
                    let s = try self.openSession(allowCUDA: allowCUDA)
                    opened = s
                    if allowCUDA { self.recordSessionOutcome(s) }
                    _ = try s.generate(prompt: prompt, options: options, onDiffusionStep: onDiffusionStep) { tok in
                        if Task.isCancelled { return false }
                        continuation.yield(tok)
                        return true
                    }
                    if allowCUDA { self.recordSessionOutcome(s) }
                    continuation.finish()
                } catch {
                    if allowCUDA, let s = opened { self.recordSessionOutcome(s) }
                    continuation.finish(throwing: error)
                }
            }
            continuation.onTermination = { _ in work.cancel() }
        }
    }
}

public final class LLMSession: @unchecked Sendable {
    private enum Engine {
        case qwen35(Qwen35Model)
        case gemma4(Gemma4Model)
        case hybrid(HybridModel)
        case inkling(InklingModel)
        case dense(DenseLLMModel)
        case gptoss(GptOssModel)
        #if ANTKERNELS_HAS_DIFFUSION_GEMMA
        case diffusionGemma(DiffusionGemmaModel)
        #endif
        #if ANTKERNELS_HAS_MUSE_GLIMMER
        case museGlimmer(MuseGlimmerModel)
        #endif
        #if canImport(Metal)
        case qwen35Metal(Qwen35MetalModel)
        case gemma4Metal(Gemma4MetalModel)
        case hybridMetal(HybridMetalModel)
        case inklingMetal(InklingMetalModel)
        case denseMetal(DenseMetalModel)
        case gptossMetal(GptOssMetalModel)
        #if ANTKERNELS_HAS_DIFFUSION_GEMMA
        case diffusionGemmaMetal(DiffusionGemmaMetalModel)
        #endif
        #if ANTKERNELS_HAS_MUSE_GLIMMER
        case museGlimmerMetal(MuseGlimmerMetalModel)
        #endif
        #endif
        #if canImport(CAntGPU)
        case qwen35Vulkan(Qwen35VulkanModel)
        case gemma4Vulkan(Gemma4VulkanModel)
        case hybridVulkan(HybridVulkanModel)
        case inklingVulkan(InklingVulkanModel)
        case denseVulkan(DenseVulkanModel)
        case gptossVulkan(GptOssVulkanModel)
        #if ANTKERNELS_HAS_DIFFUSION_GEMMA
        case diffusionGemmaVulkan(DiffusionGemmaVulkanModel)
        #endif
        #if ANTKERNELS_HAS_MUSE_GLIMMER
        case museGlimmerVulkan(MuseGlimmerVulkanModel)
        #endif
        #endif
        #if canImport(CAntCUDAShim) && (os(Linux) || os(Windows))
        case cuda(CUDALLMHandle)
        #endif
        case diffusionCoordinator(DiffusionGenerationCoordinator)
    }

    public let family: AntLLMFamily
    public let familyID: UInt32
    public let isDiffusion: Bool
    public let canvasLength: Int?
    public let supportsVision: Bool
    public let tokenizer: LLMTokenizer?
    public let chatFormat: LLMChatFormat
    public let chatTemplate: LLMChatTemplate?
    public let instructions: String?
    private let path: String
    private let maxContext: Int

    /// Active KV-cache context window in tokens for this session.
    public var contextLength: Int { maxContext }
    package var _debugLastTurnPromptTokens: [Int] {
        lock.lock(); defer { lock.unlock() }
        return lastTurnTokens
    }
    private let threads: Int
    private let defaultEOS: Int
    private let preferredBackend: LLMBackendPreference
    private let checkHardware: Bool
    package let licenseSDK: SDKInfo
    private var engine: Engine?
    #if ANTKERNELS_HAS_VISION_ENCODER
    private enum CachedVisionEncoder {
        #if canImport(Metal)
        case metal(AntVisionWeights, AntVisionMetal)
        #endif
        #if canImport(CAntGPU)
        case vulkan(AntVisionWeights, AntVisionVulkan)
        #endif
        case cpu(AntVisionWeights, AntVisionCPU)

        var weights: AntVisionWeights {
            switch self {
            #if canImport(Metal)
            case .metal(let w, _): return w
            #endif
            #if canImport(CAntGPU)
            case .vulkan(let w, _): return w
            #endif
            case .cpu(let w, _): return w
            }
        }

        func encode(patches: [Float], gridTHW: (t: Int, h: Int, w: Int)) throws -> [Float] {
            switch self {
            #if canImport(Metal)
            case .metal(_, let m): return try m.encode(patches: patches, gridTHW: gridTHW)
            #endif
            #if canImport(CAntGPU)
            case .vulkan(_, let v): return try v.encode(patches: patches, gridTHW: gridTHW)
            #endif
            case .cpu(_, let c): return try c.encode(patches: patches, gridTHW: gridTHW)
            }
        }
    }
    private var cachedVisionEncoder: CachedVisionEncoder?
    #endif
    private struct CachedImageEmbedding {
        let width: Int
        let height: Int
        let rgbDigest: [UInt8]
        let gridTHW: (t: Int, h: Int, w: Int)
        let arch: UInt32
        let embedding: [Float]
    }
    private static let maxCachedImageEmbeddings = 8
    private var cachedImageEmbeddings: [CachedImageEmbedding] = []
    private var cachedCUDAVisShapeWords: [UInt32]?
    #if os(Android)
    private let lock = LLMLock(recursive: true)
    #else
    private let lock = NSRecursiveLock()
    #endif
    private var hasTurns = false
    private(set) var turnMessages: [LLMMessage] = []
    private var lastTurnTokens: [Int] = []
    private var lastUnexpandedTurnTokens: [Int] = []
    private var pendingToken: Int?
    private var unalignedMTPPrefix: [Int]?
    /// Tests set this to run CPU MTP whatever the host's CPU; nil follows CPUMTPPolicy.
    var cpuMTPDraftLengthOverride: Int??
    private var _lastGenerationStats: LLMGenerationStats?
    private var _lastThought: String?
    private var _backendFallbackReason: String?
    /// Whether a call on the current engine has finished; until one has, a GPU that stops answering under `.auto` hands
    /// the session to the CPU.
    private var engineHasRun = false

    /// Reason why this session fell back from a GPU backend to CPU under `.auto`, or `nil` when no fallback occurred.
    public var backendFallbackReason: String? {
        lock.lock(); defer { lock.unlock() }
        return _backendFallbackReason
    }

    /// Where a Qwen4 or Inkling Vulkan engine put the model, as the kernels report it: which layers' experts and
    /// whether the head run on the CPU, and why. Nil on DiffusionGemma and on every other engine.
    public var placement: String? {
        lock.lock(); defer { lock.unlock() }
        return Self.placement(of: engine)
    }

    private static func placement(of engine: Engine?) -> String? {
        #if canImport(CAntGPU)
        switch engine {
        case .hybridVulkan(let m)?: return m.placement
        case .inklingVulkan(let m)?: return m.placement
        default: return nil
        }
        #else
        return nil
        #endif
    }

    /// Timing and throughput stats from the most recent generation on this session.
    public var lastGenerationStats: LLMGenerationStats? {
        lock.lock(); defer { lock.unlock() }
        return _lastGenerationStats
    }

    /// The reasoning in the most recent `respond` or `stream` reply, or `nil` when it had none. Inkling reasons even
    /// with `thinking: false`; its reply is then the answer alone, and its reasoning is here.
    public var lastThought: String? {
        lock.lock(); defer { lock.unlock() }
        return _lastThought
    }

    /// Diffusion metrics from the most recent generation, or `nil` for autoregressive models.
    public var lastDiffusionMetrics: LLMDiffusionMetrics? {
        lock.lock(); defer { lock.unlock() }
        return _lastGenerationStats?.diffusion
    }

    public var backend: LLMBackend {
        lock.lock(); defer { lock.unlock() }
        guard let engine else { return .cpu }
        return Self.backendOf(engine)
    }

    private static func backendOf(_ engine: Engine) -> LLMBackend {
        switch engine {
        case .qwen35, .gemma4, .hybrid, .inkling, .dense, .gptoss:
            return .cpu
        #if ANTKERNELS_HAS_DIFFUSION_GEMMA
        case .diffusionGemma:
            return .cpu
        #endif
        #if ANTKERNELS_HAS_MUSE_GLIMMER
        case .museGlimmer:
            return .cpu
        #endif
        #if canImport(Metal)
        case .qwen35Metal, .gemma4Metal, .hybridMetal, .inklingMetal, .denseMetal, .gptossMetal:
            return .metal
        #if ANTKERNELS_HAS_DIFFUSION_GEMMA
        case .diffusionGemmaMetal:
            return .metal
        #endif
        #if ANTKERNELS_HAS_MUSE_GLIMMER
        case .museGlimmerMetal:
            return .metal
        #endif
        #endif
        #if canImport(CAntGPU)
        case .qwen35Vulkan, .gemma4Vulkan, .hybridVulkan, .inklingVulkan, .denseVulkan, .gptossVulkan:
            return .vulkan
        #if ANTKERNELS_HAS_DIFFUSION_GEMMA
        case .diffusionGemmaVulkan:
            return .vulkan
        #endif
        #if ANTKERNELS_HAS_MUSE_GLIMMER
        case .museGlimmerVulkan:
            return .vulkan
        #endif
        #endif
        #if canImport(CAntCUDAShim) && (os(Linux) || os(Windows))
        case .cuda:
            return .cuda
        #endif
        case .diffusionCoordinator(let coord):
            return coord.backend
        }
    }

    #if canImport(Foundation) && !os(WASI)
    public static func open(
        _ descriptor: LLMDescriptor,
        instructions: String? = nil,
        context: Int? = nil,
        contextPolicy: LLMContextPolicy? = nil,
        threads: Int = 0,
        cacheRoot: String? = nil,
        checkHardware: Bool = true,
        backend: LLMBackendPreference = .auto,
        onProgress: (@Sendable (LLMDownloadProgress) -> Void)? = nil
    ) async throws -> LLMSession {
        let llm = try await LLM.load(descriptor, context: context, contextPolicy: contextPolicy,
                                     threads: threads, cacheRoot: cacheRoot,
                                     checkHardware: checkHardware, backend: backend, onProgress: onProgress)
        // The load's backend, which is the CPU when the GPU can't hold the model at the context.
        return try llm.session(instructions: instructions, context: context)
    }
    #endif

    fileprivate init(path: String, family: AntLLMFamily, familyID: UInt32, isDiffusion: Bool,
                     canvasLength: Int?, eos: Int, tokenizer: LLMTokenizer?,
                     chatFormat: LLMChatFormat, chatTemplate: LLMChatTemplate? = nil,
                     instructions: String?, context: Int, cpuFallbackContext: Int? = nil,
                     allowPagedKV: Bool = true, threads: Int,
                     backend: LLMBackendPreference = .auto, allowCUDA: Bool = true,
                     checkHardware: Bool = true, inheritedFallbackReason: String? = nil,
                     licenseSDK: SDKInfo) throws {
        self.path = path
        self.family = family
        self.familyID = familyID
        self.isDiffusion = isDiffusion
        self.canvasLength = canvasLength
        self.supportsVision = AntContainer.entryBytes(atPath: path, name: "vis.shape") != nil
        self.threads = threads
        self.defaultEOS = eos
        self.preferredBackend = backend
        self.checkHardware = checkHardware
        self.licenseSDK = licenseSDK
        self.tokenizer = tokenizer
        self.chatFormat = chatFormat
        self.chatTemplate = chatTemplate
        self.instructions = instructions
        let opened = try Self.openEngine(path: path, family: family, familyID: familyID, isDiffusion: isDiffusion,
                                         context: context, cpuFallbackContext: cpuFallbackContext,
                                         allowPagedKV: allowPagedKV, threads: threads,
                                         backend: backend, allowCUDA: allowCUDA, checkHardware: checkHardware)
        self.maxContext = opened.resolvedContext
        self.engine = opened.engine
        self._backendFallbackReason = opened.fallbackReason ?? inheritedFallbackReason
        if let placement = Self.placement(of: opened.engine) { Log.debug("Vulkan placement: \(placement)", source: "llm") }
    }

    package init(
        diffusionRunner: any DiffusionStepRunner,
        eos: Int,
        tokenizer: LLMTokenizer?,
        chatFormat: LLMChatFormat = .gemma4,
        chatTemplate: LLMChatTemplate? = nil,
        instructions: String? = nil,
        licenseSDK: SDKInfo = LLM.genericLicenseSDKInfo
    ) {
        self.path = ""
        #if ANTKERNELS_HAS_DIFFUSION_GEMMA
        self.family = .diffusionGemma
        #else
        self.family = .gemma4
        #endif
        self.familyID = diffusionGemmaFamilyID
        self.isDiffusion = true
        self.canvasLength = diffusionRunner.maxCanvasLength
        self.supportsVision = false
        self.maxContext = diffusionRunner.maxContext
        self.threads = 0
        self.defaultEOS = eos
        self.preferredBackend = .auto
        self.checkHardware = true
        self.licenseSDK = licenseSDK
        self.tokenizer = tokenizer
        self.chatFormat = chatFormat
        self.chatTemplate = chatTemplate ?? LLMChatTemplate.bundled(for: chatFormat)
        self.instructions = instructions
        self.engine = .diffusionCoordinator(DiffusionGenerationCoordinator(runner: diffusionRunner))
        self._backendFallbackReason = nil
    }

    private static func availableBackendSummary(isDiffusion: Bool) -> String {
        var names: [String] = []
        #if canImport(Metal)
        if MTLCreateSystemDefaultDevice() != nil {
            names.append(LLMBackend.metal.displayName)
        }
        #endif
        #if canImport(CAntCUDAShim) && (os(Linux) || os(Windows))
        if CUDALLMHandle.probeAvailable() {
            names.append(LLMBackend.cuda.displayName)
        }
        #endif
        #if canImport(CAntGPU)
        if LLMVulkanContext.isAvailable {
            names.append(LLMBackend.vulkan.displayName)
        }
        #endif
        names.append(LLMBackend.cpu.displayName)
        return names.isEmpty ? "none" : names.joined(separator: ", ")
    }

    #if canImport(Metal)
    private static func openMetalEngine(path: String, family: AntLLMFamily, familyID: UInt32, isDiffusion: Bool, context: Int,
                                        allowPagedKV: Bool = true, checkHardware: Bool) throws -> Engine {
        // The open would succeed and the first command buffer fail out of GPU memory, unless the caller turned the
        // hardware checks off.
        if checkHardware, let why = LLM.metalContextRefusal(path: path, context: context, allowPagedKV: allowPagedKV) {
            throw LLMError.incompatibleHardware(why)
        }
        if isDiffusion {
            #if ANTKERNELS_HAS_DIFFUSION_GEMMA
            return .diffusionGemmaMetal(try DiffusionGemmaMetalModel(path: path, context: context))
            #else
            throw LLMError.unsupportedBackend(
                "DiffusionGemma requires Metal (AntKernels v0.1.0 or newer) or CUDA; no supported diffusion backend is linked in this build"
            )
            #endif
        }
        if familyID == museGlimmerFamilyID {
            #if ANTKERNELS_HAS_MUSE_GLIMMER
            return .museGlimmerMetal(try MuseGlimmerMetalModel(path: path, context: context))
            #else
            throw LLMError.unsupportedBackend("Muse Glimmer Metal backend is not linked in this build")
            #endif
        }
        switch family {
        case .qwen35: return .qwen35Metal(try Qwen35MetalModel(path: path, context: context))
        case .gemma4: return .gemma4Metal(try Gemma4MetalModel(path: path, context: context))
        case .hybrid:
            #if ANTKERNELS_HAS_HYBRID_PAGED_KV
            let hot = allowPagedKV ? LLM.metalPagedKVHotTokens(path: path, context: context) : nil
            return .hybridMetal(try HybridMetalModel(path: path, context: context, pagedKVHotTokens: hot))
            #else
            return .hybridMetal(try HybridMetalModel(path: path, context: context))
            #endif
        case .dense: return .denseMetal(try DenseMetalModel(path: path, context: context))
        case .gptoss: return .gptossMetal(try GptOssMetalModel(path: path, context: context))
        case .inkling: return .inklingMetal(try InklingMetalModel(path: path, context: context))
        #if ANTKERNELS_HAS_DIFFUSION_GEMMA
        case .diffusionGemma:
            return .diffusionGemmaMetal(try DiffusionGemmaMetalModel(path: path, context: context))
        #endif
        #if ANTKERNELS_HAS_MUSE_GLIMMER
        case .museGlimmer:
            return .museGlimmerMetal(try MuseGlimmerMetalModel(path: path, context: context))
        #endif
        @unknown default:
            throw LLMError.unsupportedFamily("unknown family \(family.rawValue)")
        }
    }
    #endif

    #if canImport(CAntGPU)
    private static func openVulkanEngine(path: String, family: AntLLMFamily, familyID: UInt32, isDiffusion: Bool, context: Int, threads: Int,
                                         checkHardware: Bool) throws -> Engine {
        if checkHardware, let why = LLMVulkanHealth.vulkanMemoryRefusal(path: path, context: context) {
            throw LLMError.incompatibleHardware(why)
        }
        if isDiffusion {
            #if ANTKERNELS_HAS_DIFFUSION_GEMMA
            return .diffusionGemmaVulkan(try DiffusionGemmaVulkanModel(path: path, context: context, threads: threads))
            #else
            throw LLMError.unsupportedBackend("DiffusionGemma Vulkan backend is not linked in this build")
            #endif
        }
        if familyID == museGlimmerFamilyID {
            #if ANTKERNELS_HAS_MUSE_GLIMMER
            return .museGlimmerVulkan(try MuseGlimmerVulkanModel(path: path, context: context))
            #else
            throw LLMError.unsupportedBackend("Muse Glimmer Vulkan backend is not linked in this build")
            #endif
        }
        switch family {
        case .qwen35: return .qwen35Vulkan(try Qwen35VulkanModel(path: path, context: context))
        case .gemma4: return .gemma4Vulkan(try Gemma4VulkanModel(path: path, context: context))
        case .hybrid: return .hybridVulkan(try HybridVulkanModel(path: path, context: context))
        case .dense: return .denseVulkan(try DenseVulkanModel(path: path, context: context))
        case .gptoss: return .gptossVulkan(try GptOssVulkanModel(path: path, context: context))
        case .inkling: return .inklingVulkan(try InklingVulkanModel(path: path, context: context))
        #if ANTKERNELS_HAS_DIFFUSION_GEMMA
        case .diffusionGemma:
            return .diffusionGemmaVulkan(try DiffusionGemmaVulkanModel(path: path, context: context, threads: threads))
        #endif
        #if ANTKERNELS_HAS_MUSE_GLIMMER
        case .museGlimmer:
            return .museGlimmerVulkan(try MuseGlimmerVulkanModel(path: path, context: context))
        #endif
        @unknown default:
            throw LLMError.unsupportedFamily("unknown family \(family.rawValue)")
        }
    }
    #endif

    private static func openCPUEngine(path: String, family: AntLLMFamily, familyID: UInt32, isDiffusion: Bool, context: Int, threads: Int) throws -> Engine {
        if isDiffusion {
            #if ANTKERNELS_HAS_DIFFUSION_GEMMA
            return .diffusionGemma(try DiffusionGemmaModel(path: path, context: context, threads: threads))
            #else
            throw LLMError.unsupportedBackend("DiffusionGemma CPU backend is not linked in this build")
            #endif
        }
        if familyID == museGlimmerFamilyID {
            #if ANTKERNELS_HAS_MUSE_GLIMMER
            return .museGlimmer(try MuseGlimmerModel(path: path, context: context, threads: threads))
            #else
            throw LLMError.unsupportedBackend("Muse Glimmer CPU backend is not linked in this build")
            #endif
        }
        switch family {
        case .qwen35: return .qwen35(try Qwen35Model(path: path, context: context, threads: threads))
        case .gemma4: return .gemma4(try Gemma4Model(path: path, context: context, threads: threads))
        case .hybrid: return .hybrid(try HybridModel(path: path, context: context, threads: threads))
        case .dense: return .dense(try DenseLLMModel(path: path, context: context, threads: threads))
        case .gptoss: return .gptoss(try GptOssModel(path: path, context: context, threads: threads))
        case .inkling: return .inkling(try InklingModel(path: path, context: context, threads: threads))
        #if ANTKERNELS_HAS_DIFFUSION_GEMMA
        case .diffusionGemma:
            return .diffusionGemma(try DiffusionGemmaModel(path: path, context: context, threads: threads))
        #endif
        #if ANTKERNELS_HAS_MUSE_GLIMMER
        case .museGlimmer:
            return .museGlimmer(try MuseGlimmerModel(path: path, context: context, threads: threads))
        #endif
        @unknown default:
            throw LLMError.unsupportedFamily("unknown family \(family.rawValue)")
        }
    }

    /// Why a session runs on `backend` after the backends tried before it failed to open; nil when none failed, so
    /// no move is left unreported.
    package static func fallbackReason(_ failures: [String], to backend: LLMBackend) -> String? {
        failures.isEmpty ? nil : "\(failures.joined(separator: "; ")); falling back to \(backend.displayName)"
    }

    /// Whether this build only supports Muse Glimmer through CUDA (Swift Metal, Vulkan, and CPU kernels are not linked).
    package static func isCUDAOnlyMuseGlimmer(familyID: UInt32) -> Bool {
        #if ANTKERNELS_HAS_MUSE_GLIMMER
        return false
        #else
        return familyID == museGlimmerFamilyID
        #endif
    }

    /// Error to surface when a CUDA-only Muse Glimmer open fails under `.auto` or `.gpu`, preserving CUDA failure notes.
    package static func cudaOnlyMuseGlimmerAutoFailure(fallbackNotes: [String], allowCUDA: Bool) -> LLMError {
        if !allowCUDA {
            return .unsupportedBackend(
                "Muse Glimmer only has a CUDA backend in this build, and CUDA cannot sample with these settings; pass temperature 0, or a top-k of at most 1024"
            )
        }
        if !fallbackNotes.isEmpty {
            return .loadFailed(
                "Muse Glimmer CUDA backend failed (\(fallbackNotes.joined(separator: "; "))); no other Muse Glimmer backend is linked in this build"
            )
        }
        return .unsupportedBackend("Muse Glimmer requires Ant Kernels built with Muse Glimmer support, or CUDA")
    }

    /// Error to throw before releasing a live CUDA engine when sampling cannot fall back to another backend.
    package static func cudaSamplingFallbackError(
        preferredBackend: LLMBackendPreference,
        isCUDAOnlyMuseGlimmer: Bool
    ) -> LLMError? {
        if preferredBackend == .cuda {
            return .unsupportedBackend(
                "CUDA backend requested, but this model cannot sample on CUDA with these settings; pass temperature 0, or a top-k of at most 1024"
            )
        }
        if isCUDAOnlyMuseGlimmer {
            return .unsupportedBackend(
                "Muse Glimmer only has a CUDA backend in this build, and CUDA cannot sample with these settings; pass temperature 0, or a top-k of at most 1024"
            )
        }
        return nil
    }

    private static func openEngine(
        path: String,
        family: AntLLMFamily,
        familyID: UInt32,
        isDiffusion: Bool,
        context: Int,
        cpuFallbackContext: Int? = nil,
        allowPagedKV: Bool = true,
        threads: Int,
        backend: LLMBackendPreference,
        allowCUDA: Bool,
        checkHardware: Bool = true
    ) throws -> (engine: Engine, fallbackReason: String?, resolvedContext: Int) {
        let avail = availableBackendSummary(isDiffusion: isDiffusion)
        let cudaOnlyMG = isCUDAOnlyMuseGlimmer(familyID: familyID)
        do {
            switch backend {
            case .cpu:
                return (try openCPUEngine(path: path, family: family, familyID: familyID, isDiffusion: isDiffusion, context: context, threads: threads), nil, context)

            case .metal:
                if cudaOnlyMG {
                    throw LLMError.unsupportedBackend("Muse Glimmer Metal backend is not linked in this build")
                }
                #if canImport(Metal)
                guard MTLCreateSystemDefaultDevice() != nil else {
                    throw LLMError.unsupportedBackend("Metal backend requested, but no Metal GPU is available on this device (available: \(avail))")
                }
                do {
                    return (try openMetalEngine(path: path, family: family, familyID: familyID, isDiffusion: isDiffusion, context: context,
                                                   allowPagedKV: allowPagedKV, checkHardware: checkHardware), nil, context)
                } catch let e as LLMError {
                    throw e
                } catch {
                    throw LLMError.unsupportedBackend("Metal backend requested, but opening the Metal engine failed: \(error)")
                }
                #else
                throw LLMError.unsupportedBackend("Metal backend is only available on Apple platforms (available: \(avail))")
                #endif

            case .cuda:
                #if canImport(CAntCUDAShim) && (os(Linux) || os(Windows))
                if !isDiffusion && !allowCUDA {
                    throw LLMError.unsupportedBackend("CUDA backend requested with sampling, but this CUDA library picks the most likely token only: update libantcuda_llm, or pass temperature 0")
                }
                guard CUDALLMHandle.probeAvailable() else {
                    throw LLMError.unsupportedBackend("CUDA backend requested, but no CUDA runtime or NVIDIA GPU is available on this device (available: \(avail))")
                }
                do {
                    return (.cuda(try CUDALLMHandle(path: path, context: context)), nil, context)
                } catch let e as LLMError {
                    throw LLMError.unsupportedBackend("CUDA backend requested, but opening the CUDA engine failed: \(e.description)")
                } catch {
                    throw LLMError.unsupportedBackend("CUDA backend requested, but opening the CUDA engine failed: \(error)")
                }
                #else
                throw LLMError.unsupportedBackend("CUDA backend is not available on this platform (available: \(avail))")
                #endif

            case .vulkan:
                if cudaOnlyMG {
                    throw LLMError.unsupportedBackend("Muse Glimmer Vulkan backend is not linked in this build")
                }
                #if canImport(CAntGPU)
                if let why = LLMVulkanHealth.vulkanRequestRefusal(available: avail) {
                    throw LLMError.unsupportedBackend(why)
                }
                do {
                    return (try openVulkanEngine(path: path, family: family, familyID: familyID, isDiffusion: isDiffusion, context: context, threads: threads,
                                                 checkHardware: checkHardware), nil, context)
                } catch let e as LLMError {
                    throw e
                } catch {
                    throw LLMError.unsupportedBackend("Vulkan backend requested, but opening the Vulkan engine failed: \(error)")
                }
                #else
                throw LLMError.unsupportedBackend("Vulkan backend is not available on this platform (available: \(avail))")
                #endif

            case .gpu:
                var gpuFailures: [String] = []
                var hardwareRefusals: [String] = []
                #if canImport(CAntCUDAShim) && (os(Linux) || os(Windows))
                if allowCUDA && CUDALLMHandle.probeAvailable() {
                    do {
                        return (.cuda(try CUDALLMHandle(path: path, context: context)), nil, context)
                    } catch {
                        gpuFailures.append("CUDA failed (\(error))")
                    }
                }
                #endif
                if cudaOnlyMG {
                    throw Self.cudaOnlyMuseGlimmerAutoFailure(fallbackNotes: gpuFailures, allowCUDA: allowCUDA)
                }
                #if canImport(Metal)
                if MTLCreateSystemDefaultDevice() != nil {
                    do {
                        return (try openMetalEngine(path: path, family: family, familyID: familyID, isDiffusion: isDiffusion, context: context,
                                                   allowPagedKV: allowPagedKV, checkHardware: checkHardware),
                                fallbackReason(gpuFailures + hardwareRefusals, to: .metal), context)
                    } catch LLMError.incompatibleHardware(let why) {
                        hardwareRefusals.append(why)
                    } catch let e as LLMError {
                        gpuFailures.append("Metal failed (\(e.description))")
                    } catch {
                        gpuFailures.append("Metal failed (\(error))")
                    }
                }
                #endif
                var skipped: [String] = []
                #if canImport(CAntGPU)
                if LLMVulkanContext.isAvailable {
                    do {
                        return (try openVulkanEngine(path: path, family: family, familyID: familyID, isDiffusion: isDiffusion, context: context, threads: threads,
                                                     checkHardware: checkHardware),
                                fallbackReason(gpuFailures + hardwareRefusals, to: .vulkan), context)
                    } catch LLMError.incompatibleHardware(let why) {
                        hardwareRefusals.append(why)
                    } catch {
                        gpuFailures.append("Vulkan failed (\(error))")
                    }
                } else if let failure = LLMVulkanHealth.vulkanOpenFailure() {
                    skipped.append(LLMVulkanHealth.vulkanSkipNote(failure))
                }
                #endif
                if gpuFailures.isEmpty && !hardwareRefusals.isEmpty {
                    throw LLMError.incompatibleHardware(hardwareRefusals.joined(separator: "; "))
                }
                let allFailures = gpuFailures + hardwareRefusals
                if !allFailures.isEmpty {
                    throw LLMError.unsupportedBackend("GPU backend requested, but opening the GPU engine failed (\(allFailures.joined(separator: "; ")))")
                }
                throw LLMError.unsupportedBackend("GPU backend requested, but no supported GPU backend is available on this device ("
                                                  + skipped.map { "\($0); " }.joined() + "available: \(avail))")

            case .auto:
                var fallbackNotes: [String] = []
                #if canImport(CAntCUDAShim) && (os(Linux) || os(Windows))
                if allowCUDA && CUDALLMHandle.probeAvailable() {
                    do {
                        return (.cuda(try CUDALLMHandle(path: path, context: context)), nil, context)
                    } catch {
                        fallbackNotes.append("CUDA failed (\(error))")
                    }
                }
                #endif
                if cudaOnlyMG {
                    throw Self.cudaOnlyMuseGlimmerAutoFailure(fallbackNotes: fallbackNotes, allowCUDA: allowCUDA)
                }
                #if canImport(Metal)
                if let refusal = LLM.metalContextRefusal(path: path, context: context, allowPagedKV: allowPagedKV) {
                    fallbackNotes.append(refusal)
                } else if MTLCreateSystemDefaultDevice() != nil {
                    do {
                        return (try openMetalEngine(path: path, family: family, familyID: familyID, isDiffusion: isDiffusion, context: context,
                                                   allowPagedKV: allowPagedKV, checkHardware: checkHardware),
                                fallbackReason(fallbackNotes, to: .metal), context)
                    } catch {
                        fallbackNotes.append("Metal failed (\(error))")
                    }
                }
                #elseif canImport(CAntGPU)
                if !LLMVulkanHealth.autoConsidersVulkan {
                    // Android phone GPUs aren't validated for LLMs yet, so .auto uses CPU silently unless .vulkan opts in.
                } else if let refused = LLMVulkanHealth.refusedReason {
                    fallbackNotes.append("earlier in this process, \(refused)")
                } else if let why = LLMVulkanHealth.autoCPUReason(path: path, context: context) {
                    fallbackNotes.append(why)
                } else if LLMVulkanContext.isAvailable {
                    do {
                        return (try openVulkanEngine(path: path, family: family, familyID: familyID, isDiffusion: isDiffusion, context: context, threads: threads,
                                                     checkHardware: checkHardware),
                                fallbackReason(fallbackNotes, to: .vulkan), context)
                    } catch {
                        fallbackNotes.append("Vulkan failed (\(error))")
                    }
                }
                #endif
                let cpuCtx = cpuFallbackContext ?? context
                let cpuEngine = try openCPUEngine(path: path, family: family, familyID: familyID, isDiffusion: isDiffusion, context: cpuCtx, threads: threads)
                return (cpuEngine, fallbackReason(fallbackNotes, to: .cpu), cpuCtx)
            }
        } catch let e as LLMError {
            throw e
        } catch {
            throw LLMError.loadFailed("\(error)")
        }
    }

    public var position: Int {
        lock.lock(); defer { lock.unlock() }
        if let mtpPrefix = unalignedMTPPrefix { return mtpPrefix.count }
        guard let engine else { return 0 }
        return Self.enginePosition(engine)
    }

    private static func enginePosition(_ engine: Engine) -> Int {
        switch engine {
        case .qwen35(let m): return m.position
        case .gemma4(let m): return m.position
        case .hybrid(let m): return m.position
        case .inkling(let m): return m.position
        case .dense(let m): return m.position
        case .gptoss(let m): return m.position
        #if ANTKERNELS_HAS_DIFFUSION_GEMMA
        case .diffusionGemma(let m): return m.position
        #endif
        #if ANTKERNELS_HAS_MUSE_GLIMMER
        case .museGlimmer(let m): return m.position
        #endif
        #if canImport(Metal)
        case .qwen35Metal(let m): return m.position
        case .gemma4Metal(let m): return m.position
        case .hybridMetal(let m): return m.position
        case .inklingMetal(let m): return m.position
        case .denseMetal(let m): return m.position
        case .gptossMetal(let m): return m.position
        #if ANTKERNELS_HAS_DIFFUSION_GEMMA
        case .diffusionGemmaMetal(let m): return m.position
        #endif
        #if ANTKERNELS_HAS_MUSE_GLIMMER
        case .museGlimmerMetal(let m): return m.position
        #endif
        #endif
        #if canImport(CAntGPU)
        case .qwen35Vulkan(let m): return m.position
        case .gemma4Vulkan(let m): return m.position
        case .hybridVulkan(let m): return m.position
        case .inklingVulkan(let m): return m.position
        case .denseVulkan(let m): return m.position
        case .gptossVulkan(let m): return m.position
        #if ANTKERNELS_HAS_DIFFUSION_GEMMA
        case .diffusionGemmaVulkan(let m): return m.position
        #endif
        #if ANTKERNELS_HAS_MUSE_GLIMMER
        case .museGlimmerVulkan(let m): return m.position
        #endif
        #endif
        #if canImport(CAntCUDAShim) && (os(Linux) || os(Windows))
        case .cuda(let m): return m.position
        #endif
        case .diffusionCoordinator(let coord): return coord.position
        }
    }

    public func reset() {
        lock.lock(); defer { lock.unlock() }
        hasTurns = false
        turnMessages = []
        lastTurnTokens = []
        lastUnexpandedTurnTokens = []
        pendingToken = nil
        unalignedMTPPrefix = nil
        _lastGenerationStats = nil
        _lastThought = nil
        cachedImageEmbeddings.removeAll(keepingCapacity: false)
        #if os(iOS) && ANTKERNELS_HAS_VISION_ENCODER
        // Free ~350-500MB of cached GPU vision buffers between conversations on memory-constrained iOS devices.
        cachedVisionEncoder = nil
        #endif
        guard let engine else { return }
        switch engine {
        case .qwen35(let m): m.reset()
        case .gemma4(let m): m.reset()
        case .hybrid(let m): m.reset()
        case .inkling(let m): m.reset()
        case .dense(let m): m.reset()
        case .gptoss(let m): m.reset()
        #if ANTKERNELS_HAS_DIFFUSION_GEMMA
        case .diffusionGemma(let m): m.reset()
        #endif
        #if ANTKERNELS_HAS_MUSE_GLIMMER
        case .museGlimmer(let m): m.reset()
        #endif
        #if canImport(Metal)
        case .qwen35Metal(let m): m.reset()
        case .gemma4Metal(let m): m.reset()
        case .hybridMetal(let m): m.reset()
        case .inklingMetal(let m): m.reset()
        case .denseMetal(let m): m.reset()
        case .gptossMetal(let m): m.reset()
        #if ANTKERNELS_HAS_DIFFUSION_GEMMA
        case .diffusionGemmaMetal(let m): m.reset()
        #endif
        #if ANTKERNELS_HAS_MUSE_GLIMMER
        case .museGlimmerMetal(let m): m.reset()
        #endif
        #endif
        #if canImport(CAntGPU)
        case .qwen35Vulkan(let m): m.reset()
        case .gemma4Vulkan(let m): m.reset()
        case .hybridVulkan(let m): m.reset()
        case .inklingVulkan(let m): m.reset()
        case .denseVulkan(let m): m.reset()
        case .gptossVulkan(let m): m.reset()
        #if ANTKERNELS_HAS_DIFFUSION_GEMMA
        case .diffusionGemmaVulkan(let m): m.reset()
        #endif
        #if ANTKERNELS_HAS_MUSE_GLIMMER
        case .museGlimmerVulkan(let m): m.reset()
        #endif
        #endif
        #if canImport(CAntCUDAShim) && (os(Linux) || os(Windows))
        case .cuda(let m): m.reset()
        #endif
        case .diffusionCoordinator(let coord): coord.reset()
        }
    }

    public struct PrefixSnapshot: @unchecked Sendable {
        public let position: Int
        fileprivate enum Payload {
            case qwen35CPU(Qwen35Model.PrefixSnapshot)
            case hybridCPU(HybridModel.PrefixSnapshot)
            case inklingCPU(InklingModel.PrefixSnapshot)
            #if canImport(Metal)
            case qwen35Metal(Qwen35MetalModel.PrefixSnapshot)
            case hybridMetal(HybridMetalModel.PrefixSnapshot)
            case inklingMetal(InklingMetalModel.PrefixSnapshot)
            #endif
        }
        fileprivate let payload: Payload
        fileprivate let pendingToken: Int?
        fileprivate let unalignedMTPPrefix: [Int]?
        fileprivate let hasTurns: Bool
        fileprivate let turnMessages: [LLMMessage]
        fileprivate let lastTurnTokens: [Int]
        fileprivate let lastUnexpandedTurnTokens: [Int]
    }

    public var supportsRewind: Bool {
        lock.lock(); defer { lock.unlock() }
        return supportsRewindLocked()
    }

    public func rewind(to newPosition: Int) throws {
        lock.lock(); defer { lock.unlock() }
        try rewindLocked(to: newPosition)
    }

    private func supportsRewindLocked() -> Bool {
        switch engine {
        case .dense, .gemma4, .gptoss: return true
        #if ANTKERNELS_HAS_MUSE_GLIMMER
        case .museGlimmer: return true
        #endif
        #if canImport(Metal)
        case .denseMetal, .gemma4Metal, .gptossMetal: return true
        #if ANTKERNELS_HAS_MUSE_GLIMMER
        case .museGlimmerMetal: return true
        #endif
        #endif
        #if canImport(CAntCUDAShim) && (os(Linux) || os(Windows))
        case .cuda(let h): return !h.isDiffusion && acs_has_llm_rewind(h.lib) != 0
        #endif
        default: return false
        }
    }

    private func rewindLocked(to newPosition: Int) throws {
        guard let engine else { return }
        do {
            switch engine {
            case .dense(let m): try m.rewind(to: newPosition)
            case .gemma4(let m): try m.rewind(to: newPosition)
            case .gptoss(let m): try m.rewind(to: newPosition)
            #if ANTKERNELS_HAS_MUSE_GLIMMER
            case .museGlimmer(let m): try m.rewind(to: newPosition)
            #endif
            #if canImport(Metal)
            case .denseMetal(let m): try m.rewind(to: newPosition)
            case .gemma4Metal(let m): try m.rewind(to: newPosition)
            case .gptossMetal(let m): try m.rewind(to: newPosition)
            #if ANTKERNELS_HAS_MUSE_GLIMMER
            case .museGlimmerMetal(let m): try m.rewind(to: newPosition)
            #endif
            #endif
            #if canImport(CAntCUDAShim) && (os(Linux) || os(Windows))
            case .cuda(let h): try h.rewind(to: newPosition)
            #endif
            default:
                throw LLMError.unsupportedBackend("rewind(to:) is only supported on pure-KV engines; use savePrefixSnapshot()/restorePrefixSnapshot(_:) for hybrid engines")
            }
            pendingToken = nil
            unalignedMTPPrefix = nil
            turnMessages = []
            lastTurnTokens = []
            lastUnexpandedTurnTokens = []
        } catch let e as LLMError {
            throw e
        } catch {
            if let failure = LLMVulkanHealth.deviceFailure(in: error) {
                throw LLMError.unsupportedBackend("the Vulkan GPU stopped responding: \(failure)")
            }
            throw LLMError.invalidInput("\(error)")
        }
    }

    public func savePrefixSnapshot() -> PrefixSnapshot? {
        lock.lock(); defer { lock.unlock() }
        guard let engine else { return nil }
        let pos: Int
        let payload: PrefixSnapshot.Payload
        switch engine {
        case .qwen35(let m): let s = m.savePrefixSnapshot(); pos = s.position; payload = .qwen35CPU(s)
        case .hybrid(let m): let s = m.savePrefixSnapshot(); pos = s.position; payload = .hybridCPU(s)
        case .inkling(let m): let s = m.savePrefixSnapshot(); pos = s.position; payload = .inklingCPU(s)
        #if canImport(Metal)
        case .qwen35Metal(let m): let s = m.savePrefixSnapshot(); pos = s.position; payload = .qwen35Metal(s)
        case .hybridMetal(let m): let s = m.savePrefixSnapshot(); pos = s.position; payload = .hybridMetal(s)
        case .inklingMetal(let m): let s = m.savePrefixSnapshot(); pos = s.position; payload = .inklingMetal(s)
        #endif
        default: return nil
        }
        return PrefixSnapshot(
            position: pos,
            payload: payload,
            pendingToken: pendingToken,
            unalignedMTPPrefix: unalignedMTPPrefix,
            hasTurns: hasTurns,
            turnMessages: turnMessages,
            lastTurnTokens: lastTurnTokens,
            lastUnexpandedTurnTokens: lastUnexpandedTurnTokens
        )
    }

    public func restorePrefixSnapshot(_ snapshot: PrefixSnapshot) throws {
        lock.lock(); defer { lock.unlock() }
        guard let engine else { throw LLMError.invalidInput("session engine not initialized") }
        do {
            switch (engine, snapshot.payload) {
            case (.qwen35(let m), .qwen35CPU(let s)): try m.restorePrefixSnapshot(s)
            case (.hybrid(let m), .hybridCPU(let s)): try m.restorePrefixSnapshot(s)
            case (.inkling(let m), .inklingCPU(let s)): try m.restorePrefixSnapshot(s)
            #if canImport(Metal)
            case (.qwen35Metal(let m), .qwen35Metal(let s)): try m.restorePrefixSnapshot(s)
            case (.hybridMetal(let m), .hybridMetal(let s)): try m.restorePrefixSnapshot(s)
            case (.inklingMetal(let m), .inklingMetal(let s)): try m.restorePrefixSnapshot(s)
            #endif
            default: throw LLMError.invalidInput("prefix snapshot does not match active engine")
            }
            pendingToken = snapshot.pendingToken
            unalignedMTPPrefix = snapshot.unalignedMTPPrefix
            hasTurns = snapshot.hasTurns
            turnMessages = snapshot.turnMessages
            lastTurnTokens = snapshot.lastTurnTokens
            lastUnexpandedTurnTokens = snapshot.lastUnexpandedTurnTokens
        } catch let e as LLMError {
            throw e
        } catch {
            throw LLMError.invalidInput("\(error)")
        }
    }

    /// Whether this session's active engine supports saving and resuming persistent SSD checkpoints.
    public var supportsSessionCache: Bool {
        lock.lock(); defer { lock.unlock() }
        #if canImport(Metal) && ANTKERNELS_HAS_HYBRID_PAGED_KV
        if case .hybridMetal = engine { return true }
        #endif
        return false
    }

    /// Inspects a persistent session checkpoint directory on disk without loading its KV pages.
    public static func inspectSessionCache(at directory: URL) throws -> LLMSessionCacheInfo {
        #if canImport(Metal) && ANTKERNELS_HAS_HYBRID_PAGED_KV
        do {
            let info = try HybridMetalModel.inspectSessionCache(at: directory)
            return LLMSessionCacheInfo(
                position: info.position,
                maxContext: info.maxContext,
                pageTokens: info.pageTokens,
                tokenIDs: info.tokenIDs,
                hasMtpState: info.hasMtpState,
                stateBytes: info.stateBytes,
                kvBytes: info.kvBytes
            )
        } catch let e as LLMError {
            throw e
        } catch {
            throw LLMError.invalidInput("\(error)")
        }
        #else
        throw LLMError.unsupportedBackend("persistent session cache requires Hybrid Metal with paged KV support")
        #endif
    }

    /// Rejects saving checkpoints for sessions that contain multimodal turns, since the sidecar only
    /// persists text chat turns and cannot restore image parts or expanded visual soft tokens.
    package static func validateSessionCacheSave(
        turnMessages: [LLMMessage],
        lastTurnTokens: [Int],
        lastUnexpandedTurnTokens: [Int]
    ) throws {
        if turnMessages.contains(where: \.hasMultimodalParts)
            || (!lastUnexpandedTurnTokens.isEmpty && lastUnexpandedTurnTokens != lastTurnTokens) {
            throw LLMError.invalidInput("persistent session cache does not support multimodal sessions")
        }
    }

    /// Persists the session's KV cache, sparse indexer state, recurrent states, and chat turn metadata
    /// atomically to `directory`.
    @discardableResult
    public func saveSessionCache(to directory: URL, tokenIDs: [Int32] = []) throws -> LLMSessionCacheInfo {
        lock.lock(); defer { lock.unlock() }
        #if canImport(Metal) && ANTKERNELS_HAS_HYBRID_PAGED_KV
        guard case .hybridMetal(let m) = engine else {
            throw LLMError.unsupportedBackend("persistent session cache is only supported on Hybrid Metal models")
        }
        try Self.validateSessionCacheSave(
            turnMessages: turnMessages,
            lastTurnTokens: lastTurnTokens,
            lastUnexpandedTurnTokens: lastUnexpandedTurnTokens
        )
        do {
            let info = try m.saveSessionCache(to: directory, tokenIDs: tokenIDs)
            let sidecar = LLMSessionCacheSidecar(
                position: info.position,
                pendingToken: pendingToken,
                unalignedMTPPrefix: unalignedMTPPrefix,
                hasTurns: hasTurns,
                turnMessages: turnMessages,
                lastTurnTokens: lastTurnTokens
            )
            try sidecar.writeAtomically(to: directory)
            return LLMSessionCacheInfo(
                position: info.position,
                maxContext: info.maxContext,
                pageTokens: info.pageTokens,
                tokenIDs: info.tokenIDs,
                hasMtpState: info.hasMtpState,
                stateBytes: info.stateBytes,
                kvBytes: info.kvBytes
            )
        } catch let e as LLMError {
            throw e
        } catch {
            throw LLMError.invalidInput("\(error)")
        }
        #else
        throw LLMError.unsupportedBackend("persistent session cache requires Hybrid Metal with paged KV support")
        #endif
    }

    /// Restores a persistent session checkpoint from `directory` into this session.
    @discardableResult
    public func loadSessionCache(from directory: URL) throws -> LLMSessionCacheInfo {
        lock.lock(); defer { lock.unlock() }
        #if canImport(Metal) && ANTKERNELS_HAS_HYBRID_PAGED_KV
        guard case .hybridMetal(let m) = engine else {
            throw LLMError.unsupportedBackend("persistent session cache is only supported on Hybrid Metal models")
        }
        do {
            let info = try m.loadSessionCache(from: directory)
            if let sidecar = LLMSessionCacheSidecar.readIfPresent(from: directory),
               sidecar.position == info.position {
                pendingToken = sidecar.pendingToken
                unalignedMTPPrefix = sidecar.unalignedMTPPrefix
                hasTurns = sidecar.hasTurns
                turnMessages = sidecar.decodedMessages()
                lastTurnTokens = sidecar.lastTurnTokens
                lastUnexpandedTurnTokens = sidecar.lastTurnTokens
            } else {
                pendingToken = nil
                unalignedMTPPrefix = nil
                hasTurns = false
                turnMessages = []
                lastTurnTokens = []
                lastUnexpandedTurnTokens = []
            }
            cachedImageEmbeddings.removeAll(keepingCapacity: false)
            return LLMSessionCacheInfo(
                position: info.position,
                maxContext: info.maxContext,
                pageTokens: info.pageTokens,
                tokenIDs: info.tokenIDs,
                hasMtpState: info.hasMtpState,
                stateBytes: info.stateBytes,
                kvBytes: info.kvBytes
            )
        } catch let e as LLMError {
            throw e
        } catch {
            throw LLMError.invalidInput("\(error)")
        }
        #else
        throw LLMError.unsupportedBackend("persistent session cache requires Hybrid Metal with paged KV support")
        #endif
    }

    public func prefill(tokens: [Int], resetCache: Bool = false) throws {
        lock.lock(); defer { lock.unlock() }
        guard !tokens.isEmpty else { throw LLMError.invalidInput("prefill tokens cannot be empty") }
        _ = try runLocked(tokens: tokens, options: LLMOptions(maxTokens: 0), resetCache: resetCache,
                          onDiffusionStep: nil, onToken: nil)
    }

    /// A chat turn's token limit: Inkling's when the caller left `maxTokens` unset, cut to what the context has left
    /// after `promptTokens`, keeping a few slots for drafted tokens.
    internal func chatMaxTokens(_ options: LLMOptions, promptTokens: Int) -> Int {
        guard !options.maxTokensIsSet, chatFormat == .inkling else { return options.maxTokens }
        let room = maxContext - promptTokens - 4
        return room > 0 ? min(LLMOptions.inklingMaxTokens, room) : options.maxTokens
    }

    private func resolvedStopTokens(_ options: LLMOptions, tokenizer: LLMTokenizer) -> Set<Int> {
        if let explicit = options.stopTokens { return explicit }
        var stops: Set<Int> = [defaultEOS]
        for s in chatFormat.stopTokenStrings() {
            if let id = tokenizer.tokenID(for: s) { stops.insert(id) }
        }
        return stops
    }

    private func formatMessages(_ messages: [LLMMessage], thinking: Bool?) throws -> String {
        if let chatTemplate {
            do {
                return try chatTemplate.render(messages: messages, addGenerationPrompt: true, thinking: thinking)
            } catch {
                throw LLMError.invalidInput("chat template render failed: \(error)")
            }
        }
        return chatFormat.format(messages: messages, addGenerationPrompt: true, thinking: thinking)
    }

    private func formatSessionTurn(user: String, isFirstTurn: Bool, thinking: Bool?) throws -> String {
        if isFirstTurn {
            var msgs: [LLMMessage] = []
            if let instructions, !instructions.isEmpty {
                msgs.append(.system(instructions))
            }
            msgs.append(.user(user))
            return try formatMessages(msgs, thinking: thinking)
        }
        return chatFormat.formatTurn(user: user, instructions: instructions, isFirstTurn: false, thinking: thinking)
    }

    private func prepareSessionTurnLocked(
        user: String,
        thinking: Bool?,
        tokenizer: LLMTokenizer
    ) throws -> (nextMessages: [LLMMessage], fullTokens: [Int], fullUnexpandedTokens: [Int], runTokens: [Int], resetCache: Bool) {
        let isFirst = !hasTurns
        var nextMessages: [LLMMessage] = []
        if isFirst {
            if let instructions, !instructions.isEmpty {
                nextMessages.append(.system(instructions))
            }
            nextMessages.append(.user(user))
        } else {
            nextMessages = turnMessages + [.user(user)]
        }
        let hasMultimodalHistory = !isFirst && turnMessages.contains(where: { $0.hasMultimodalParts })

        if chatTemplate == nil {
            let formatted = try formatSessionTurn(user: user, isFirstTurn: isFirst, thinking: thinking)
            let ids = tokenizer.encode(formatted)
            let full = isFirst ? ids : (lastTurnTokens + ids)
            let fullUnexp = isFirst ? ids : (lastUnexpandedTurnTokens + ids)
            return (nextMessages, full, fullUnexp, ids, isFirst)
        }

        let fullRendered = try formatMessages(nextMessages, thinking: thinking)
        let fullTokens = tokenizer.encode(fullRendered)
        if isFirst || lastTurnTokens.isEmpty || isDiffusion {
            return (nextMessages, fullTokens, fullTokens, fullTokens, true)
        }

        if hasMultimodalHistory {
            // Compare against the unexpanded token sequence so visual soft-token expansions in
            // `lastTurnTokens` stay intact in the KV cache when appending a follow-up text turn.
            let prevUnexp = lastUnexpandedTurnTokens
            let lcp = zip(prevUnexp, fullTokens).prefix(while: ==).count
            if lcp == prevUnexp.count, lcp < fullTokens.count {
                let delta = Array(fullTokens.dropFirst(lcp))
                return (nextMessages, lastTurnTokens + delta, fullTokens, delta, false)
            }
            // Prefix diverged (e.g. template stripped a prior thinking block): caller must re-run
            // through runMultimodalMessagesLocked so earlier images are re-encoded rather than dropped.
            return (nextMessages, fullTokens, fullTokens, fullTokens, true)
        }

        let lcp = zip(lastTurnTokens, fullTokens).prefix(while: ==).count
        if lcp == lastTurnTokens.count, lcp < fullTokens.count {
            return (nextMessages, fullTokens, fullTokens, Array(fullTokens.dropFirst(lcp)), false)
        }
        if lcp > 0, lcp < fullTokens.count, supportsRewindLocked() {
            let savedMessages = turnMessages
            let savedTokens = lastTurnTokens
            let savedUnexp = lastUnexpandedTurnTokens
            if (try? rewindLocked(to: lcp)) != nil {
                turnMessages = savedMessages
                lastTurnTokens = savedTokens
                lastUnexpandedTurnTokens = savedUnexp
                return (nextMessages, fullTokens, fullTokens, Array(fullTokens.dropFirst(lcp)), false)
            }
            turnMessages = savedMessages
            lastTurnTokens = savedTokens
            lastUnexpandedTurnTokens = savedUnexp
        }
        // When a non-rewinding backend (such as Muse Glimmer on Vulkan) diverges from full-history
        // re-rendering because the previous turn emitted private `to=self` reasoning, keep the live
        // KV cache by appending the matching turn delta rather than resetting and re-prefilling.
        if !supportsRewindLocked(), chatFormat == .museGlimmer, chatTemplate?.format == .museGlimmer {
            let initialPromptMessages = Array(nextMessages.prefix(while: { $0.role != .assistant }))
            let initialPromptTokens = try tokenizer.encode(formatMessages(initialPromptMessages, thinking: thinking))
            let delta = chatFormat.formatTurn(user: user, instructions: instructions, isFirstTurn: false, thinking: thinking)
            let deltaIds = tokenizer.encode(delta)
            if !initialPromptTokens.isEmpty,
               !deltaIds.isEmpty,
               lcp >= initialPromptTokens.count,
               fullTokens.suffix(deltaIds.count).elementsEqual(deltaIds) {
                return (nextMessages, lastTurnTokens + deltaIds, fullTokens, deltaIds, false)
            }
        }
        return (nextMessages, fullTokens, fullTokens, fullTokens, true)
    }

    /// Decodes a whole reply the way `stream` hands it out, and keeps its reasoning for `lastThought`. Call with the
    /// lock held.
    private func decodeReply(
        _ tokens: [Int],
        tokenizer: LLMTokenizer,
        thinking: Bool?,
        allowToolCalls: Bool
    ) -> (text: String, answer: String) {
        var decoder = LLMReplyDecoder(
            tokenizer: tokenizer,
            format: chatFormat,
            thinking: thinking,
            allowToolCalls: allowToolCalls
        )
        for tok in tokens { _ = decoder.push(tok) }
        _ = decoder.finish()
        _lastThought = decoder.thought
        return (decoder.text, decoder.answer)
    }

    private func respondSync(to prompt: String, options: LLMOptions) throws -> String {
        guard let tokenizer else {
            throw LLMError.missingTokenizer("no tokenizer.json found in the model or its directory")
        }
        var opts = options
        opts.stopTokens = resolvedStopTokens(options, tokenizer: tokenizer)
        lock.lock(); defer { lock.unlock() }
        let prep = try prepareSessionTurnLocked(user: prompt, thinking: options.thinking, tokenizer: tokenizer)
        let gen: Generation
        let finalPromptTokens: [Int]
        if prep.resetCache && prep.nextMessages.contains(where: { $0.hasMultimodalParts }) {
            let mm = try runMultimodalMessagesLocked(
                messages: prep.nextMessages,
                unexpandedTokens: prep.fullUnexpandedTokens,
                options: opts,
                tokenizer: tokenizer,
                onToken: nil
            )
            gen = mm.generation
            finalPromptTokens = mm.expandedTokens
        } else {
            opts.maxTokens = chatMaxTokens(options, promptTokens: prep.fullTokens.count)
            gen = try runLocked(tokens: prep.runTokens, options: opts, resetCache: prep.resetCache, onDiffusionStep: nil, onToken: nil)
            finalPromptTokens = prep.fullTokens
        }
        let reply = decodeReply(
            gen.tokens,
            tokenizer: tokenizer,
            thinking: options.thinking,
            allowToolCalls: options.allowToolCalls
        )
        hasTurns = true
        turnMessages = prep.nextMessages + [.assistant(reply.answer)]
        lastTurnTokens = finalPromptTokens + gen.tokens
        lastUnexpandedTurnTokens = prep.fullUnexpandedTokens + gen.tokens
        return reply.text
    }

    public func respond(to prompt: String, options: LLMOptions = .init()) async throws -> String {
        return try await LLMLicensing.detached {
            try self.respondSync(to: prompt, options: options)
        }.value
    }

    private func buildMultimodalTurnMessagesLocked(prompt: String, images: [LLMImage]) -> [LLMMessage] {
        var messages: [LLMMessage] = []
        if !hasTurns {
            if let instructions, !instructions.isEmpty {
                messages.append(.system(instructions))
            }
        } else {
            messages.append(contentsOf: turnMessages)
        }
        messages.append(.user(prompt, images: images))
        return messages
    }

    public func respond(to prompt: String, images: [LLMImage], options: LLMOptions = .init()) async throws -> String {
        if images.isEmpty {
            return try await respond(to: prompt, options: options)
        }
        return try await LLMLicensing.detached {
            try self.respondSync(to: prompt, images: images, options: options)
        }.value
    }

    public func stream(
        _ prompt: String,
        images: [LLMImage],
        options: LLMOptions = .init(),
        onDiffusionStep: (@Sendable (LLMDiffusionEvent) -> Bool)? = nil
    ) -> AsyncThrowingStream<String, Error> {
        if images.isEmpty {
            return stream(prompt, options: options, onDiffusionStep: onDiffusionStep)
        }
        return AsyncThrowingStream { continuation in
            let work = LLMLicensing.detached {
                do {
                    try self.streamSync(prompt: prompt, images: images, options: options, onDiffusionStep: onDiffusionStep) { piece in
                        if Task.isCancelled { return false }
                        if !piece.isEmpty { continuation.yield(piece) }
                        return true
                    }
                    continuation.finish()
                } catch {
                    continuation.finish(throwing: error)
                }
            }
            continuation.onTermination = { _ in work.cancel() }
        }
    }

    private static func imageDigest(_ image: LLMImage) -> [UInt8] {
        var hasher = SHA256()
        hasher.update(image.rgb)
        return hasher.finalize()
    }

    private func lookupCachedEmbedding(image: LLMImage, digest: [UInt8], gridTHW: (t: Int, h: Int, w: Int), arch: UInt32) -> [Float]? {
        guard let idx = cachedImageEmbeddings.firstIndex(where: {
            $0.arch == arch && $0.gridTHW == gridTHW && $0.width == image.width && $0.height == image.height && $0.rgbDigest == digest
        }) else { return nil }
        let entry = cachedImageEmbeddings.remove(at: idx)
        cachedImageEmbeddings.append(entry)
        return entry.embedding
    }

    private func storeCachedEmbedding(image: LLMImage, digest: [UInt8], gridTHW: (t: Int, h: Int, w: Int), arch: UInt32, embedding: [Float]) {
        cachedImageEmbeddings.removeAll(where: {
            $0.arch == arch && $0.gridTHW == gridTHW && $0.width == image.width && $0.height == image.height && $0.rgbDigest == digest
        })
        cachedImageEmbeddings.append(CachedImageEmbedding(
            width: image.width, height: image.height, rgbDigest: digest,
            gridTHW: gridTHW, arch: arch, embedding: embedding
        ))
        if cachedImageEmbeddings.count > Self.maxCachedImageEmbeddings {
            cachedImageEmbeddings.removeFirst(cachedImageEmbeddings.count - Self.maxCachedImageEmbeddings)
        }
    }

    /// Reuses the live KV cache on stateless `messages:` calls (such as `da serve` multi-turn chat) whenever
    /// `messages` extends `turnMessages` with text-only follow-up messages and the unexpanded prefix matches.
    internal func prepareMessagesTurnLocked(
        messages: [LLMMessage],
        thinking: Bool?,
        tokenizer: LLMTokenizer
    ) throws -> (fullTokens: [Int], fullUnexpandedTokens: [Int], runTokens: [Int], resetCache: Bool, needsMultimodalPrefill: Bool) {
        let formatted = try formatMessages(messages, thinking: thinking)
        let ids = tokenizer.encode(formatted)
        if hasTurns, !isDiffusion, !lastTurnTokens.isEmpty,
           messages.count > turnMessages.count,
           Array(messages.prefix(turnMessages.count)) == turnMessages,
           !messages.dropFirst(turnMessages.count).contains(where: { $0.hasMultimodalParts }) {
            let prevUnexp = lastUnexpandedTurnTokens.isEmpty ? lastTurnTokens : lastUnexpandedTurnTokens
            let lcp = zip(prevUnexp, ids).prefix(while: ==).count
            if lcp == prevUnexp.count, lcp < ids.count {
                let delta = Array(ids.dropFirst(lcp))
                return (lastTurnTokens + delta, ids, delta, false, false)
            }
        }
        return (ids, ids, ids, true, messages.contains(where: { $0.hasMultimodalParts }))
    }

    private func respondSyncLocked(to messages: [LLMMessage], options: LLMOptions, tokenizer: LLMTokenizer) throws -> String {
        var opts = options
        opts.stopTokens = resolvedStopTokens(options, tokenizer: tokenizer)
        let prep = try prepareMessagesTurnLocked(messages: messages, thinking: options.thinking, tokenizer: tokenizer)
        let gen: Generation
        let finalPromptTokens: [Int]
        if prep.needsMultimodalPrefill {
            let mm = try runMultimodalMessagesLocked(
                messages: messages,
                unexpandedTokens: prep.fullUnexpandedTokens,
                options: opts,
                tokenizer: tokenizer,
                onToken: nil
            )
            gen = mm.generation
            finalPromptTokens = mm.expandedTokens
        } else {
            opts.maxTokens = chatMaxTokens(options, promptTokens: prep.fullTokens.count)
            gen = try runLocked(tokens: prep.runTokens, options: opts, resetCache: prep.resetCache, onDiffusionStep: nil, onToken: nil)
            finalPromptTokens = prep.fullTokens
        }
        let reply = decodeReply(
            gen.tokens,
            tokenizer: tokenizer,
            thinking: options.thinking,
            allowToolCalls: options.allowToolCalls
        )
        hasTurns = true
        turnMessages = messages + [.assistant(reply.answer)]
        lastTurnTokens = finalPromptTokens + gen.tokens
        lastUnexpandedTurnTokens = prep.fullUnexpandedTokens + gen.tokens
        return reply.text
    }

    private func respondSync(to prompt: String, images: [LLMImage], options: LLMOptions) throws -> String {
        guard let tokenizer else {
            throw LLMError.missingTokenizer("no tokenizer.json found in the model or its directory")
        }
        lock.lock(); defer { lock.unlock() }
        let messages = buildMultimodalTurnMessagesLocked(prompt: prompt, images: images)
        return try respondSyncLocked(to: messages, options: options, tokenizer: tokenizer)
    }

    private func respondSync(to messages: [LLMMessage], options: LLMOptions) throws -> String {
        guard let tokenizer else {
            throw LLMError.missingTokenizer("no tokenizer.json found in the model or its directory")
        }
        lock.lock(); defer { lock.unlock() }
        return try respondSyncLocked(to: messages, options: options, tokenizer: tokenizer)
    }

    public func respond(to messages: [LLMMessage], options: LLMOptions = .init()) async throws -> String {
        return try await LLMLicensing.detached {
            try self.respondSync(to: messages, options: options)
        }.value
    }

    private func streamSyncLocked(
        messages: [LLMMessage],
        options: LLMOptions,
        tokenizer: LLMTokenizer,
        onDiffusionStep: ((LLMDiffusionEvent) -> Bool)?,
        onPiece: @escaping (String) -> Bool
    ) throws {
        var opts = options
        opts.stopTokens = resolvedStopTokens(options, tokenizer: tokenizer)
        var decoder = LLMReplyDecoder(
            tokenizer: tokenizer,
            format: chatFormat,
            thinking: options.thinking,
            allowToolCalls: options.allowToolCalls
        )
        let prep = try prepareMessagesTurnLocked(messages: messages, thinking: options.thinking, tokenizer: tokenizer)
        let gen: Generation
        let finalPromptTokens: [Int]
        if prep.needsMultimodalPrefill {
            let mm = try runMultimodalMessagesLocked(
                messages: messages,
                unexpandedTokens: prep.fullUnexpandedTokens,
                options: opts,
                tokenizer: tokenizer
            ) { tok in
                onPiece(decoder.push(tok))
            }
            gen = mm.generation
            finalPromptTokens = mm.expandedTokens
        } else {
            opts.maxTokens = chatMaxTokens(options, promptTokens: prep.fullTokens.count)
            gen = try runLocked(tokens: prep.runTokens, options: opts, resetCache: prep.resetCache, onDiffusionStep: onDiffusionStep) { tok in
                onPiece(decoder.push(tok))
            }
            finalPromptTokens = prep.fullTokens
        }
        let tail = decoder.finish()
        hasTurns = true
        turnMessages = messages + [.assistant(decoder.answer)]
        lastTurnTokens = finalPromptTokens + gen.tokens
        lastUnexpandedTurnTokens = prep.fullUnexpandedTokens + gen.tokens
        _lastThought = decoder.thought
        if !tail.isEmpty { _ = onPiece(tail) }
    }

    private func streamSync(
        prompt: String,
        images: [LLMImage],
        options: LLMOptions,
        onDiffusionStep: ((LLMDiffusionEvent) -> Bool)?,
        onPiece: @escaping (String) -> Bool
    ) throws {
        guard let tokenizer else {
            throw LLMError.missingTokenizer("no tokenizer.json found in the model or its directory")
        }
        lock.lock(); defer { lock.unlock() }
        let messages = buildMultimodalTurnMessagesLocked(prompt: prompt, images: images)
        try streamSyncLocked(messages: messages, options: options, tokenizer: tokenizer, onDiffusionStep: onDiffusionStep, onPiece: onPiece)
    }

    private func streamSync(
        messages: [LLMMessage],
        options: LLMOptions,
        onDiffusionStep: ((LLMDiffusionEvent) -> Bool)?,
        onPiece: @escaping (String) -> Bool
    ) throws {
        guard let tokenizer else {
            throw LLMError.missingTokenizer("no tokenizer.json found in the model or its directory")
        }
        lock.lock(); defer { lock.unlock() }
        try streamSyncLocked(messages: messages, options: options, tokenizer: tokenizer, onDiffusionStep: onDiffusionStep, onPiece: onPiece)
    }

    private func prepareMultimodalPlanLocked(
        images: [LLMImage],
        unexpandedTokens: [Int],
        arch: UInt32,
        patchSize: Int,
        temporalPatch: Int,
        mergeSize: Int,
        imageTokenID: Int,
        options: LLMOptions,
        tokenizer: LLMTokenizer
    ) throws -> (preprocessed: [LLMPreprocessedImage], plan: LLMMultimodalPromptPlan, effectiveMaxTokens: Int) {
        let decodeReserve = options.maxTokensIsSet ? options.maxTokens : 512
        let reserveTokens = max(256, unexpandedTokens.count + decodeReserve)
        let availableVisualTokens = max(64, maxContext - reserveTokens)
        let perImageVisualTokens = max(64, availableVisualTokens / max(1, images.count))
        let cell = max(1, patchSize * mergeSize)
        let pixelsPerToken = cell * cell

        var preprocessed: [LLMPreprocessedImage] = []
        preprocessed.reserveCapacity(images.count)
        for img in images {
            if arch == 1 {
                let maxPx = LLMVisionPreprocessor.effectiveMaxPixels(
                    requested: options.maxImagePixels,
                    availableVisualTokens: perImageVisualTokens,
                    pixelsPerToken: pixelsPerToken,
                    defaultMaxPixels: LLMVisionPreprocessor.defaultQwenMaxPixels
                )
                preprocessed.append(LLMVisionPreprocessor.preprocessQwenVL(
                    img, patchSize: patchSize, temporalPatchSize: temporalPatch, mergeSize: mergeSize,
                    maxPixels: maxPx
                ))
            } else if arch == 2 {
                let maxPx = LLMVisionPreprocessor.effectiveMaxPixels(
                    requested: options.maxImagePixels,
                    availableVisualTokens: perImageVisualTokens,
                    pixelsPerToken: pixelsPerToken,
                    defaultMaxPixels: LLMVisionPreprocessor.defaultInklingMaxPixels
                )
                preprocessed.append(LLMVisionPreprocessor.preprocessInkling2(
                    img, patchSize: patchSize, mergeSize: mergeSize,
                    maxLongEdge: options.maxImagePixels != nil ? 4096 : LLMVisionPreprocessor.defaultInklingMaxLongEdge,
                    maxPixels: maxPx
                ))
            } else {
                throw LLMError.unsupportedBackend("vision arch \(arch) is not yet wired into LLMSession")
            }
        }

        let placeholderID: Int
        if imageTokenID > 0 && imageTokenID != Int(UInt32.max) {
            placeholderID = imageTokenID
        } else if let qwenPad = tokenizer.tokenID(for: "<|image_pad|>") {
            placeholderID = qwenPad
        } else if let inklingPad = tokenizer.tokenID(for: "<|unused_200054|>") {
            placeholderID = inklingPad
        } else {
            throw LLMError.invalidInput("could not resolve image placeholder token ID for this model")
        }

        let plan = try LLMMultimodalInterleaver.expandImagePlaceholders(
            unexpandedTokens: unexpandedTokens,
            placeholderTokenID: placeholderID,
            imageTokenCounts: preprocessed.map(\.softTokenCount),
            qwenGridTHWs: arch == 1 ? preprocessed.map(\.gridTHW) : nil,
            spatialMergeSize: mergeSize
        )
        let effectiveMaxTokens = chatMaxTokens(options, promptTokens: plan.tokens.count)
        guard plan.tokens.count + effectiveMaxTokens <= maxContext else {
            throw LLMError.invalidInput("\(plan.tokens.count) multimodal prompt tokens + \(effectiveMaxTokens) decode exceeds context \(maxContext)")
        }
        return (preprocessed, plan, effectiveMaxTokens)
    }

    private func recordMultimodalStatsLocked(
        gen: Generation,
        speculation: LLMSpeculationCounts?,
        speculationReported: Bool
    ) {
        let effectiveSpec = (speculation?.rounds ?? 0) > 0 ? speculation : nil
        hasTurns = false
        unalignedMTPPrefix = nil
        pendingToken = gen.stopped ? nil : gen.tokens.last
        _lastGenerationStats = LLMGenerationStats(
            promptTokens: gen.promptTokens,
            generatedTokens: gen.tokens.count,
            prefillSeconds: gen.prefillSeconds,
            decodeSeconds: gen.decodeSeconds,
            diffusion: nil,
            verifySteps: effectiveSpec?.rounds ?? 0,
            draftedTokens: effectiveSpec?.drafted ?? 0,
            acceptedDraftTokens: effectiveSpec?.accepted ?? 0,
            speculativeMethod: effectiveSpec?.method,
            speculationReported: speculationReported
        )
        engineHasRun = true
    }

    private func runMultimodalMessagesLocked(
        messages: [LLMMessage],
        unexpandedTokens: [Int],
        options: LLMOptions,
        tokenizer: LLMTokenizer,
        onToken callerOnToken: ((Int) -> Bool)?,
        licenseChecked: Bool = false
    ) throws -> (generation: Generation, expandedTokens: [Int]) {
        guard options.maxTokens >= 0 else {
            throw LLMError.invalidInput("maxTokens must be non-negative")
        }
        var images: [LLMImage] = []
        for msg in messages {
            for part in msg.parts {
                switch part {
                case .text:
                    break
                case .image(let img):
                    images.append(img)
                }
            }
        }
        guard !images.isEmpty else {
            var textOpts = options
            textOpts.maxTokens = chatMaxTokens(options, promptTokens: unexpandedTokens.count)
            let gen = try runLocked(tokens: unexpandedTokens, options: textOpts, resetCache: true,
                                    onDiffusionStep: nil, onToken: callerOnToken, licenseChecked: licenseChecked)
            return (gen, unexpandedTokens)
        }
        guard supportsVision else {
            throw LLMError.unsupportedBackend("this model does not contain embedded vision weights (vis.shape)")
        }
        if !licenseChecked {
            LLMLicensing.onRun(licenseSDK, deviceId: InferenceContext.deviceId)
        }

        var delivered = 0
        let onToken: ((Int) -> Bool)? = callerOnToken.map { callback in
            { token in delivered += 1; return callback(token) }
        }

        // Cross-platform CUDA path (Linux & Windows NVIDIA): reads vis.shape header directly and runs GPU vision
        // encoding + multimodal generation through CAntCUDAShim without requiring AntVision Swift symbols.
        #if canImport(CAntCUDAShim) && (os(Linux) || os(Windows))
        if case .cuda(let cudaHandle) = engine {
            if !cudaHandle.isDiffusion && !cudaHandle.canSample(options.sampling) {
                if let err = Self.cudaSamplingFallbackError(
                    preferredBackend: preferredBackend,
                    isCUDAOnlyMuseGlimmer: Self.isCUDAOnlyMuseGlimmer(familyID: familyID)
                ) {
                    throw err
                }
                self.engine = nil
                let opened = try Self.openEngine(path: path, family: family, familyID: familyID, isDiffusion: isDiffusion,
                                                 context: maxContext, threads: threads,
                                                 backend: preferredBackend, allowCUDA: false,
                                                 checkHardware: checkHardware)
                self.engine = opened.engine
                self.engineHasRun = false
                self.hasTurns = false
                self.pendingToken = nil
                self.unalignedMTPPrefix = nil
                self.turnMessages = []
                self.lastTurnTokens = []
                self.lastUnexpandedTurnTokens = []
                self._backendFallbackReason = opened.fallbackReason ?? (
                    Self.backendOf(opened.engine) == .cpu
                        ? "CUDA cannot sample this model with these settings; falling back to CPU"
                        : nil
                )
            }
        }
        if case .cuda(let cudaHandle) = engine {
            guard cudaHandle.hasVision else {
                throw LLMError.unsupportedBackend("loaded CUDA library or model family does not support multimodal vision yet")
            }
            let words: [UInt32]
            if let cached = cachedCUDAVisShapeWords {
                words = cached
            } else {
                guard let shapeBytes = AntContainer.entryBytes(atPath: path, name: "vis.shape"), shapeBytes.count >= 80 else {
                    throw LLMError.loadFailed("could not read vis.shape header from \(path)")
                }
                let parsed: [UInt32] = shapeBytes.withUnsafeBytes { raw in
                    let p = raw.bindMemory(to: UInt32.self)
                    return (0..<20).map { UInt32(littleEndian: p[$0]) }
                }
                cachedCUDAVisShapeWords = parsed
                words = parsed
            }
            let arch = words[0]
            let outWidth = Int(words[7])
            let prepared = try prepareMultimodalPlanLocked(
                images: images,
                unexpandedTokens: unexpandedTokens,
                arch: arch,
                patchSize: Int(words[8]),
                temporalPatch: Int(words[9]),
                mergeSize: Int(words[10]),
                imageTokenID: Int(words[16]),
                options: options,
                tokenizer: tokenizer
            )
            var spans: [(offset: Int, count: Int, embeddings: [Float], bidirectional: Bool)] = []
            spans.reserveCapacity(prepared.preprocessed.count)
            for (i, prep) in prepared.preprocessed.enumerated() {
                let digest = Self.imageDigest(images[i])
                let emb: [Float]
                if let cached = lookupCachedEmbedding(image: images[i], digest: digest, gridTHW: prep.gridTHW, arch: arch) {
                    emb = cached
                } else {
                    let totalPatches = prep.gridTHW.t * prep.gridTHW.h * prep.gridTHW.w
                    emb = try cudaHandle.encodeVision(
                        patches: prep.pixelValues,
                        totalPatches: totalPatches,
                        gridTHW: [prep.gridTHW],
                        outFloats: prep.softTokenCount * outWidth
                    )
                    storeCachedEmbedding(image: images[i], digest: digest, gridTHW: prep.gridTHW, arch: arch, embedding: emb)
                }
                spans.append((offset: prepared.plan.spans[i].offset, count: prepared.plan.spans[i].count, embeddings: emb, bidirectional: false))
            }
            do {
                let gen = try cudaHandle.generateMultimodal(
                    prompt: prepared.plan.tokens,
                    spans: spans,
                    mropePositionIDs: prepared.plan.mropePositionIDs,
                    mropePositionDelta: prepared.plan.mropePositionDelta,
                    maxTokens: prepared.effectiveMaxTokens,
                    sampling: options.sampling,
                    stop: options.stopTokens,
                    resetCache: true,
                    speculative: options.speculative,
                    onToken: onToken
                )
                recordMultimodalStatsLocked(
                    gen: gen,
                    speculation: cudaHandle.lastSpeculationCounts,
                    speculationReported: cudaHandle.reportsSpeculation
                )
                return (gen, prepared.plan.tokens)
            } catch {
                pendingToken = nil
                unalignedMTPPrefix = nil
                hasTurns = false
                throw error
            }
        }
        #endif

        #if ANTKERNELS_HAS_VISION_ENCODER
        var didInvokeEngine = false
        do {
            let visionEncoder: CachedVisionEncoder
            if let existing = cachedVisionEncoder {
                visionEncoder = existing
            } else {
                let vw = try AntVisionWeights(path: path)
                let created: CachedVisionEncoder
                if backend == .metal {
                    #if canImport(Metal)
                    created = .metal(vw, try AntVisionMetal(weights: vw, context: try LLMMetalContext()))
                    #else
                    created = .cpu(vw, AntVisionCPU(weights: vw, threads: threads))
                    #endif
                } else if backend == .vulkan {
                    #if canImport(CAntGPU)
                    do {
                        created = .vulkan(vw, try AntVisionVulkan(weights: vw, threads: threads))
                    } catch {
                        let reason = "Vulkan vision encoder failed to open (\(error)); falling back to CPU"
                        LLMPlatform.writeToStandardError("Desert Ant LLM: \(reason)\n")
                        if self._backendFallbackReason == nil {
                            self._backendFallbackReason = reason
                        }
                        created = .cpu(vw, AntVisionCPU(weights: vw, threads: threads))
                    }
                    #else
                    created = .cpu(vw, AntVisionCPU(weights: vw, threads: threads))
                    #endif
                } else {
                    created = .cpu(vw, AntVisionCPU(weights: vw, threads: threads))
                }
                cachedVisionEncoder = created
                visionEncoder = created
            }
            let vs = visionEncoder.weights.shape
            let archRaw = vs.arch.rawValue
            let prepared = try prepareMultimodalPlanLocked(
                images: images,
                unexpandedTokens: unexpandedTokens,
                arch: archRaw,
                patchSize: vs.patchSize,
                temporalPatch: vs.temporalPatchSize,
                mergeSize: vs.spatialMergeSize,
                imageTokenID: vs.imageTokenID == UInt32.max ? Int(UInt32.max) : Int(vs.imageTokenID),
                options: options,
                tokenizer: tokenizer
            )

            var encodedImages: [[Float]] = []
            encodedImages.reserveCapacity(prepared.preprocessed.count)
            for (i, prep) in prepared.preprocessed.enumerated() {
                let digest = Self.imageDigest(images[i])
                if let cached = lookupCachedEmbedding(image: images[i], digest: digest, gridTHW: prep.gridTHW, arch: archRaw) {
                    encodedImages.append(cached)
                } else {
                    let emb = try visionEncoder.encode(patches: prep.pixelValues, gridTHW: prep.gridTHW)
                    storeCachedEmbedding(image: images[i], digest: digest, gridTHW: prep.gridTHW, arch: archRaw, embedding: emb)
                    encodedImages.append(emb)
                }
            }

            var spans: [AntLLMEmbeddingSpan] = []
            spans.reserveCapacity(prepared.plan.spans.count)
            for (i, sp) in prepared.plan.spans.enumerated() {
                spans.append(AntLLMEmbeddingSpan(
                    tokenOffset: sp.offset,
                    tokenCount: sp.count,
                    embeddings: encodedImages[i]
                ))
            }
            let mmInput = AntLLMMultimodalInput(
                tokens: prepared.plan.tokens,
                spans: spans,
                mropePositionIDs: prepared.plan.mropePositionIDs,
                mropePositionDelta: prepared.plan.mropePositionDelta
            )

            guard let activeEngine = engine else {
                throw LLMError.loadFailed("session engine is not initialized")
            }
            let effectiveMaxTokens = prepared.effectiveMaxTokens
            let gen: Generation
            var speculation: LLMSpeculationCounts? = nil
            var speculationReported = true
            didInvokeEngine = true
            switch activeEngine {
            case .inkling(let m):
                gen = try m.generate(multimodal: mmInput, maxTokens: effectiveMaxTokens,
                                     sampling: options.sampling, stop: options.stopTokens,
                                     resetCache: true, onToken: onToken)
            case .hybrid(let m):
                gen = try m.generate(multimodal: mmInput, maxTokens: effectiveMaxTokens,
                                     sampling: options.sampling, stop: options.stopTokens,
                                     resetCache: true, onToken: onToken)
            case .qwen35(let m):
                gen = try m.generate(multimodal: mmInput, maxTokens: effectiveMaxTokens,
                                     sampling: options.sampling, stop: options.stopTokens,
                                     resetCache: true, onToken: onToken)
            #if canImport(Metal)
            case .inklingMetal(let m):
                #if ANTKERNELS_HAS_SPECULATION_CONTROL
                m.setSpeculating(options.speculative)
                #endif
                gen = try m.generate(multimodal: mmInput, maxTokens: effectiveMaxTokens,
                                     sampling: options.sampling, stop: options.stopTokens,
                                     resetCache: true, onToken: onToken)
                #if ANTKERNELS_HAS_SPECULATION_CONTROL
                speculation = m.speculationCounts
                speculationReported = m.reportsSpeculation
                #endif
            case .hybridMetal(let m):
                #if ANTKERNELS_HAS_SPECULATION_CONTROL
                m.setSpeculating(options.speculative)
                #endif
                gen = try m.generate(multimodal: mmInput, maxTokens: effectiveMaxTokens,
                                     sampling: options.sampling, stop: options.stopTokens,
                                     resetCache: true, onToken: onToken)
                #if ANTKERNELS_HAS_SPECULATION_CONTROL
                speculation = m.speculationCounts
                speculationReported = m.reportsSpeculation
                #endif
            case .qwen35Metal(let m):
                #if ANTKERNELS_HAS_SPECULATION_CONTROL
                m.setSpeculating(options.speculative)
                #endif
                gen = try m.generate(multimodal: mmInput, maxTokens: effectiveMaxTokens,
                                     sampling: options.sampling, stop: options.stopTokens,
                                     resetCache: true, onToken: onToken)
                #if ANTKERNELS_HAS_SPECULATION_CONTROL
                speculation = m.speculationCounts
                speculationReported = m.reportsSpeculation
                #endif
            #endif
            #if canImport(CAntGPU)
            case .inklingVulkan(let m):
                #if ANTKERNELS_HAS_VULKAN_SPECULATION
                m.setSpeculating(options.speculative)
                #endif
                gen = try m.generate(multimodal: mmInput, maxTokens: effectiveMaxTokens,
                                     sampling: options.sampling, stop: options.stopTokens,
                                     resetCache: true, onToken: onToken)
                #if ANTKERNELS_HAS_VULKAN_SPECULATION
                speculation = m.speculationCounts
                speculationReported = m.reportsSpeculation
                #else
                speculationReported = false
                #endif
            case .hybridVulkan(let m):
                #if ANTKERNELS_HAS_VULKAN_SPECULATION
                m.setSpeculating(options.speculative)
                #endif
                gen = try m.generate(multimodal: mmInput, maxTokens: effectiveMaxTokens,
                                     sampling: options.sampling, stop: options.stopTokens,
                                     resetCache: true, onToken: onToken)
                #if ANTKERNELS_HAS_VULKAN_SPECULATION
                speculation = m.speculationCounts
                speculationReported = m.reportsSpeculation
                #endif
            case .qwen35Vulkan(let m):
                #if ANTKERNELS_HAS_VULKAN_SPECULATION
                m.setSpeculating(options.speculative)
                #endif
                gen = try m.generate(multimodal: mmInput, maxTokens: effectiveMaxTokens,
                                     sampling: options.sampling, stop: options.stopTokens,
                                     resetCache: true, onToken: onToken)
                #if ANTKERNELS_HAS_VULKAN_SPECULATION
                speculation = m.speculationCounts
                speculationReported = m.reportsSpeculation
                #endif
            #endif
            default:
                throw LLMError.unsupportedBackend("multimodal prefill is not yet enabled on backend \(backend.displayName) for family \(family)")
            }
            recordMultimodalStatsLocked(
                gen: gen,
                speculation: speculation,
                speculationReported: speculationReported
            )
            return (gen, prepared.plan.tokens)
        } catch {
            if didInvokeEngine {
                pendingToken = nil
                unalignedMTPPrefix = nil
                hasTurns = false
            }
            if let e = error as? LLMError { throw e }
            if let e = error as? NonFiniteLogits { throw LLMError.nonFiniteLogits(step: e.step) }
            if let failure = LLMVulkanHealth.deviceFailure(in: error) {
                if let activeEngine = engine, preferredBackend == .auto,
                   Self.backendOf(activeEngine) == .vulkan, !engineHasRun, delivered == 0 {
                    let cause = "the Vulkan GPU stopped responding (\(failure))"
                    let reason = "\(cause); falling back to CPU"
                    if LLMVulkanHealth.refuse(cause) {
                        LLMPlatform.writeToStandardError("Desert Ant LLM: \(reason) for the rest of this process\n")
                    }
                    self.cachedVisionEncoder = nil
                    self.engine = nil
                    cpuFallbackWillOpenForTesting?()
                    self.engine = try Self.openCPUEngine(path: path, family: family, familyID: familyID,
                                                         isDiffusion: isDiffusion, context: maxContext, threads: threads)
                    self.engineHasRun = false
                    self._backendFallbackReason = reason
                    return try runMultimodalMessagesLocked(
                        messages: messages,
                        unexpandedTokens: unexpandedTokens,
                        options: options,
                        tokenizer: tokenizer,
                        onToken: callerOnToken,
                        licenseChecked: true
                    )
                }
                throw LLMError.unsupportedBackend("the Vulkan GPU stopped responding: \(failure)")
            }
            throw LLMError.invalidInput("\(error)")
        }
        #else
        throw LLMError.unsupportedBackend("this build links an AntKernels binary without vision encoder support; rebuild with AntKernels vision support")
        #endif
    }

    public func stream(
        _ messages: [LLMMessage],
        options: LLMOptions = .init(),
        onDiffusionStep: (@Sendable (LLMDiffusionEvent) -> Bool)? = nil
    ) -> AsyncThrowingStream<String, Error> {
        return AsyncThrowingStream { continuation in
            let work = LLMLicensing.detached {
                do {
                    try self.streamSync(messages: messages, options: options, onDiffusionStep: onDiffusionStep) { piece in
                        if Task.isCancelled { return false }
                        if !piece.isEmpty { continuation.yield(piece) }
                        return true
                    }
                    continuation.finish()
                } catch {
                    continuation.finish(throwing: error)
                }
            }
            continuation.onTermination = { _ in work.cancel() }
        }
    }

    private func streamSync(
        prompt: String,
        options: LLMOptions,
        onDiffusionStep: ((LLMDiffusionEvent) -> Bool)?,
        onPiece: @escaping (String) -> Bool
    ) throws {
        guard let tokenizer else {
            throw LLMError.missingTokenizer("no tokenizer.json found in the model or its directory")
        }
        var opts = options
        opts.stopTokens = resolvedStopTokens(options, tokenizer: tokenizer)
        var decoder = LLMReplyDecoder(
            tokenizer: tokenizer,
            format: chatFormat,
            thinking: options.thinking,
            allowToolCalls: options.allowToolCalls
        )
        lock.lock(); defer { lock.unlock() }
        let prep = try prepareSessionTurnLocked(user: prompt, thinking: options.thinking, tokenizer: tokenizer)
        let gen: Generation
        let finalPromptTokens: [Int]
        if prep.resetCache && prep.nextMessages.contains(where: { $0.hasMultimodalParts }) {
            let mm = try runMultimodalMessagesLocked(
                messages: prep.nextMessages,
                unexpandedTokens: prep.fullUnexpandedTokens,
                options: opts,
                tokenizer: tokenizer
            ) { tok in
                onPiece(decoder.push(tok))
            }
            gen = mm.generation
            finalPromptTokens = mm.expandedTokens
        } else {
            opts.maxTokens = chatMaxTokens(options, promptTokens: prep.fullTokens.count)
            gen = try runLocked(tokens: prep.runTokens, options: opts, resetCache: prep.resetCache, onDiffusionStep: onDiffusionStep) { tok in
                onPiece(decoder.push(tok))
            }
            finalPromptTokens = prep.fullTokens
        }
        let tail = decoder.finish()
        hasTurns = true
        turnMessages = prep.nextMessages + [.assistant(decoder.answer)]
        lastTurnTokens = finalPromptTokens + gen.tokens
        lastUnexpandedTurnTokens = prep.fullUnexpandedTokens + gen.tokens
        _lastThought = decoder.thought
        if !tail.isEmpty { _ = onPiece(tail) }
    }

    public func stream(
        _ prompt: String,
        options: LLMOptions = .init(),
        onDiffusionStep: (@Sendable (LLMDiffusionEvent) -> Bool)? = nil
    ) -> AsyncThrowingStream<String, Error> {
        return AsyncThrowingStream { continuation in
            let work = LLMLicensing.detached {
                do {
                    try self.streamSync(prompt: prompt, options: options, onDiffusionStep: onDiffusionStep) { piece in
                        if Task.isCancelled { return false }
                        if !piece.isEmpty { continuation.yield(piece) }
                        return true
                    }
                    continuation.finish()
                } catch {
                    continuation.finish(throwing: error)
                }
            }
            continuation.onTermination = { _ in work.cancel() }
        }
    }

    public func generate(
        prompt: [Int],
        options: LLMOptions = .init(),
        onDiffusionStep: ((LLMDiffusionEvent) -> Bool)? = nil,
        onToken: ((Int) -> Bool)? = nil
    ) throws -> Generation {
        lock.lock(); defer { lock.unlock() }
        guard !prompt.isEmpty else { throw LLMError.invalidInput("prompt cannot be empty") }
        guard options.maxTokens >= 0 else { throw LLMError.invalidInput("maxTokens must be non-negative") }
        let gen = try runLocked(tokens: prompt, options: options, resetCache: true,
                                onDiffusionStep: onDiffusionStep, onToken: onToken)
        turnMessages = []
        lastTurnTokens = []
        lastUnexpandedTurnTokens = []
        return gen
    }

    public func send(
        tokens: [Int],
        options: LLMOptions = .init(),
        onDiffusionStep: ((LLMDiffusionEvent) -> Bool)? = nil,
        onToken: ((Int) -> Bool)? = nil
    ) throws -> Generation {
        lock.lock(); defer { lock.unlock() }
        guard !tokens.isEmpty else { throw LLMError.invalidInput("turn tokens cannot be empty") }
        guard options.maxTokens >= 0 else { throw LLMError.invalidInput("maxTokens must be non-negative") }
        return try runLocked(tokens: tokens, options: options, resetCache: false,
                             onDiffusionStep: onDiffusionStep, onToken: onToken)
    }

    private func runLocked(
        tokens: [Int],
        options: LLMOptions,
        resetCache: Bool,
        onDiffusionStep callerOnDiffusionStep: ((LLMDiffusionEvent) -> Bool)?,
        onToken callerOnToken: ((Int) -> Bool)?,
        licenseChecked: Bool = false
    ) throws -> Generation {
        guard !tokens.isEmpty else { throw LLMError.invalidInput("prompt cannot be empty") }
        // Counts what reached the caller, so a call is retried on the CPU only when the caller has seen nothing of it.
        var delivered = 0
        let onToken: ((Int) -> Bool)? = callerOnToken.map { callback in { token in delivered += 1; return callback(token) } }
        let onDiffusionStep: ((LLMDiffusionEvent) -> Bool)? = callerOnDiffusionStep.map { callback in
            { event in delivered += 1; return callback(event) }
        }
        guard options.maxTokens >= 0 else { throw LLMError.invalidInput("maxTokens must be non-negative") }
        if isDiffusion {
            let diffOpts = options.diffusion ?? .default
            try diffOpts.validate(maxCanvasLength: canvasLength)
        }
        if !licenseChecked {
            LLMLicensing.onRun(licenseSDK, deviceId: InferenceContext.deviceId)
        }

        #if canImport(CAntCUDAShim) && (os(Linux) || os(Windows))
        let cudaNeedsSwitch: Bool
        if case .cuda(let m) = engine, !m.isDiffusion, !m.canSample(options.sampling) {
            guard resetCache || (m.position == 0 && pendingToken == nil) else {
                throw LLMError.invalidInput("this model cannot sample on CUDA with these settings mid-session; pass temperature: 0, or start the session with these sampling settings")
            }
            cudaNeedsSwitch = true
        } else {
            cudaNeedsSwitch = false
        }
        if cudaNeedsSwitch {
            if let err = Self.cudaSamplingFallbackError(
                preferredBackend: preferredBackend,
                isCUDAOnlyMuseGlimmer: Self.isCUDAOnlyMuseGlimmer(familyID: familyID)
            ) {
                throw err
            }
            // Release the CUDA model before opening Vulkan/CPU so GPU VRAM is freed first.
            self.engine = nil
            let opened = try Self.openEngine(path: path, family: family, familyID: familyID, isDiffusion: isDiffusion,
                                             context: maxContext, threads: threads,
                                             backend: preferredBackend, allowCUDA: false,
                                             checkHardware: checkHardware)
            self.engine = opened.engine
            self.engineHasRun = false
            self._backendFallbackReason = opened.fallbackReason ?? (
                Self.backendOf(opened.engine) == .cpu
                    ? "CUDA cannot sample this model with these settings; falling back to CPU"
                    : nil
            )
        }
        #endif

        do {
            return try runOnEngine(tokens: tokens, options: options, resetCache: resetCache,
                                   onDiffusionStep: onDiffusionStep, onToken: onToken, delivered: { delivered })
        } catch let fallback as VulkanFallback {
            // runOnEngine's frame held the Vulkan model and has ended, so this drops its last reference: the GPU
            // model is freed before the CPU one opens, and a device the size of a Pi never holds both.
            self.engine = nil
            cpuFallbackWillOpenForTesting?()
            self.engine = try Self.openCPUEngine(path: path, family: family, familyID: familyID, isDiffusion: isDiffusion,
                                                 context: maxContext, threads: threads)
            self.engineHasRun = false
            self._backendFallbackReason = fallback.reason
            return try runLocked(tokens: tokens, options: options, resetCache: resetCache,
                                 onDiffusionStep: callerOnDiffusionStep, onToken: callerOnToken,
                                 licenseChecked: true)
        }
    }

    /// A Vulkan GPU that stopped responding on a session's first call, under .auto: the call runs again on the CPU.
    private struct VulkanFallback: Error { let reason: String }

    /// Called after a session drops its Vulkan model and before it opens the CPU one, for tests.
    package var cpuFallbackWillOpenForTesting: (() -> Void)?

    /// The model object the session runs on, for tests to hold weakly.
    package var engineObjectForTesting: AnyObject? {
        lock.lock(); defer { lock.unlock() }
        guard let engine else { return nil }
        return Mirror(reflecting: engine).children.first?.value as AnyObject?
    }

    /// One call on the session's current engine. `delivered` counts what reached the caller so far.
    private func runOnEngine(
        tokens: [Int],
        options: LLMOptions,
        resetCache: Bool,
        onDiffusionStep: ((LLMDiffusionEvent) -> Bool)?,
        onToken: ((Int) -> Bool)?,
        delivered: () -> Int
    ) throws -> Generation {
        guard let activeEngine = engine else {
            throw LLMError.loadFailed("session engine is unavailable after a failed backend switch")
        }

        let savedPending = pendingToken
        let savedHasTurns = hasTurns
        let savedUnalignedMTPPrefix = unalignedMTPPrefix
        let posBefore = Self.enginePosition(activeEngine)
        let effectiveResetCache: Bool
        let inputTokens: [Int]
        if resetCache {
            effectiveResetCache = true
            inputTokens = tokens
        } else if let mtpPrefix = savedUnalignedMTPPrefix {
            // The previous CPU MTP turn may have advanced KV/SSM state past the
            // returned tokens (extra accepted drafts at maxTokens or stop), so
            // replay the exact returned history from a clean cache.
            effectiveResetCache = true
            inputTokens = mtpPrefix + tokens
        } else if let pending = savedPending {
            effectiveResetCache = false
            inputTokens = [pending] + tokens
        } else {
            effectiveResetCache = false
            inputTokens = tokens
        }
        let basePos = effectiveResetCache ? 0 : posBefore
        let isDiffusionEngine: Bool
        switch activeEngine {
        case .diffusionCoordinator:
            isDiffusionEngine = true
        #if ANTKERNELS_HAS_DIFFUSION_GEMMA
        case .diffusionGemma:
            isDiffusionEngine = true
        #if canImport(Metal)
        case .diffusionGemmaMetal:
            isDiffusionEngine = true
        #endif
        #if canImport(CAntGPU)
        case .diffusionGemmaVulkan:
            isDiffusionEngine = true
        #endif
        #endif
        #if canImport(CAntCUDAShim) && (os(Linux) || os(Windows))
        case .cuda(let m):
            isDiffusionEngine = m.isDiffusion
        #endif
        default:
            isDiffusionEngine = false
        }
        let requiredDecodeSlots: Int
        if isDiffusionEngine && options.maxTokens > 0 {
            let canvasLen = max(1, (options.diffusion ?? .default).canvasLength)
            let maxCanvases = max(1, (options.maxTokens + canvasLen - 1) / canvasLen)
            requiredDecodeSlots = maxCanvases * canvasLen
        } else {
            requiredDecodeSlots = options.maxTokens
        }
        guard basePos + inputTokens.count + requiredDecodeSlots <= maxContext else {
            throw LLMError.invalidInput("\(basePos + inputTokens.count) prompt tokens + \(requiredDecodeSlots) decode exceeds context \(maxContext)")
        }

        do {
            let gen: Generation
            var diffusionMetrics: LLMDiffusionMetrics? = nil
            var speculation: LLMSpeculationCounts? = nil
            // false when the backend can't say whether it drafted, so the stats read nil rather than false.
            var speculationReported = true
            var clearPending = false
            var nextUnalignedMTPPrefix: [Int]? = nil
            switch activeEngine {
            case .qwen35(let m):
                // CPU MTP runs on a turn that starts from a clean cache. Kernels that stream CPU MTP let it stream and
                // sample as plain decoding does, and also run it on a follow-up turn after an MTP turn, which replays the
                // whole history (unalignedMTPPrefix). Before them it runs only when the caller resets the cache, greedy
                // and without onToken, so a follow-up, streaming or sampled call decodes one token at a time.
                // On a CPU where drafting measured slower than plain, it decodes one token at a time.
                let mtpK = cpuMTPDraftLengthOverride ?? CPUMTPPolicy.draftLength()
                #if ANTKERNELS_HAS_CPU_MTP_STREAMING
                let mtpFits = options.speculative && options.maxTokens > 0 && effectiveResetCache
                #else
                let mtpFits = options.speculative && options.maxTokens > 0 && options.sampling == .greedy
                    && resetCache && onToken == nil
                #endif
                if mtpFits, let mtpK, m.weights.hasMTP,
                   basePos + inputTokens.count + options.maxTokens + 3 <= maxContext {
                    #if ANTKERNELS_HAS_CPU_MTP_STREAMING
                    let stats = try m.generateMTP(prompt: inputTokens, maxTokens: options.maxTokens, mtpK: mtpK,
                                                  sampling: options.sampling, stop: options.stopTokens,
                                                  resetCache: effectiveResetCache, onToken: onToken)
                    let stopped = stats.stopped
                    #else
                    let stats = try m.generateMTP(prompt: inputTokens, maxTokens: options.maxTokens, mtpK: mtpK,
                                                  stop: options.stopTokens, resetCache: effectiveResetCache)
                    let stopped = options.maxTokens > 0 && stats.tokens.count < options.maxTokens
                    #endif
                    gen = Generation(tokens: stats.tokens, stopped: stopped, promptTokens: inputTokens.count,
                                     prefillSeconds: stats.prefillSeconds, decodeSeconds: stats.decodeSeconds)
                    speculation = .ran(rounds: stats.totalRounds, drafted: stats.totalDrafted,
                                       accepted: stats.totalAccepted, method: .mtp)
                    nextUnalignedMTPPrefix = inputTokens + stats.tokens
                    clearPending = true
                } else {
                    gen = try m.generate(prompt: inputTokens, maxTokens: options.maxTokens, sampling: options.sampling,
                                         stop: options.stopTokens, resetCache: effectiveResetCache, onToken: onToken)
                }
            case .gemma4(let m):
                gen = try m.generate(prompt: inputTokens, maxTokens: options.maxTokens, sampling: options.sampling,
                                     stop: options.stopTokens, resetCache: resetCache, onToken: onToken)
            case .hybrid(let m):
                gen = try m.generate(prompt: inputTokens, maxTokens: options.maxTokens, sampling: options.sampling,
                                     stop: options.stopTokens, resetCache: resetCache, onToken: onToken)
            case .inkling(let m):
                gen = try m.generate(prompt: inputTokens, maxTokens: options.maxTokens, sampling: options.sampling,
                                     stop: options.stopTokens, resetCache: resetCache, onToken: onToken)
            case .dense(let m):
                gen = try m.generate(prompt: inputTokens, maxTokens: options.maxTokens, sampling: options.sampling,
                                     stop: options.stopTokens, resetCache: resetCache, onToken: onToken)
            case .gptoss(let m):
                gen = try m.generate(prompt: inputTokens, maxTokens: options.maxTokens, sampling: options.sampling,
                                     stop: options.stopTokens, resetCache: resetCache, onToken: onToken)
            #if ANTKERNELS_HAS_DIFFUSION_GEMMA
            case .diffusionGemma(let m):
                let (kOpts, stepAdapter) = makeDiffusionKernelAdapters(prompt: inputTokens, options: options, onDiffusionStep: onDiffusionStep)
                gen = try m.generate(
                    prompt: inputTokens,
                    maxTokens: options.maxTokens,
                    sampling: options.sampling,
                    stop: options.stopTokens,
                    resetCache: effectiveResetCache,
                    diffusion: kOpts,
                    onDiffusionStep: stepAdapter,
                    onToken: onToken
                )
                diffusionMetrics = Self.makeDiffusionMetrics(m.lastDiffusionStats)
                nextUnalignedMTPPrefix = inputTokens + gen.tokens
                clearPending = true
            #endif
            #if ANTKERNELS_HAS_MUSE_GLIMMER
            case .museGlimmer(let m):
                m.useDFlash = options.speculative
                gen = try m.generate(prompt: inputTokens, maxTokens: options.maxTokens, sampling: options.sampling,
                                     stop: options.stopTokens, resetCache: resetCache, onToken: onToken)
                if let st = m.lastSpeculationStats {
                    speculation = .ran(rounds: st.rounds, drafted: st.drafted, accepted: st.accepted, method: .dflash)
                }
            #endif
            #if canImport(Metal)
            case .qwen35Metal(let m):
                m.setSpeculating(options.speculative)
                gen = try m.generate(prompt: inputTokens, maxTokens: options.maxTokens, sampling: options.sampling,
                                     stop: options.stopTokens, resetCache: resetCache, onToken: onToken)
                speculation = m.speculationCounts
                speculationReported = m.reportsSpeculation
            case .gemma4Metal(let m):
                m.setSpeculating(options.speculative)
                gen = try m.generate(prompt: inputTokens, maxTokens: options.maxTokens, sampling: options.sampling,
                                     stop: options.stopTokens, resetCache: resetCache, onToken: onToken)
                speculation = m.speculationCounts
                speculationReported = m.reportsSpeculation
            case .hybridMetal(let m):
                m.setSpeculating(options.speculative)
                gen = try m.generate(prompt: inputTokens, maxTokens: options.maxTokens, sampling: options.sampling,
                                     stop: options.stopTokens, resetCache: resetCache, onToken: onToken)
                speculation = m.speculationCounts
                speculationReported = m.reportsSpeculation
            case .inklingMetal(let m):
                m.setSpeculating(options.speculative)
                gen = try m.generate(prompt: inputTokens, maxTokens: options.maxTokens, sampling: options.sampling,
                                     stop: options.stopTokens, resetCache: resetCache, onToken: onToken)
                speculation = m.speculationCounts
                speculationReported = m.reportsSpeculation
            case .denseMetal(let m):
                m.setSpeculating(options.speculative)
                gen = try m.generate(prompt: inputTokens, maxTokens: options.maxTokens, sampling: options.sampling,
                                     stop: options.stopTokens, resetCache: resetCache, onToken: onToken)
                speculation = m.speculationCounts
                speculationReported = m.reportsSpeculation
            case .gptossMetal(let m):
                m.setSpeculating(options.speculative)
                gen = try m.generate(prompt: inputTokens, maxTokens: options.maxTokens, sampling: options.sampling,
                                     stop: options.stopTokens, resetCache: resetCache, onToken: onToken)
                speculation = m.speculationCounts
                speculationReported = m.reportsSpeculation
            #if ANTKERNELS_HAS_DIFFUSION_GEMMA
            case .diffusionGemmaMetal(let m):
                let (kOpts, stepAdapter) = makeDiffusionKernelAdapters(prompt: inputTokens, options: options, onDiffusionStep: onDiffusionStep)
                gen = try m.generate(
                    prompt: inputTokens,
                    maxTokens: options.maxTokens,
                    sampling: options.sampling,
                    stop: options.stopTokens,
                    resetCache: effectiveResetCache,
                    diffusion: kOpts,
                    onDiffusionStep: stepAdapter,
                    onToken: onToken
                )
                diffusionMetrics = Self.makeDiffusionMetrics(m.lastDiffusionStats)
                nextUnalignedMTPPrefix = inputTokens + gen.tokens
                clearPending = true
            #endif
            #if ANTKERNELS_HAS_MUSE_GLIMMER
            case .museGlimmerMetal(let m):
                m.setSpeculating(options.speculative)
                gen = try m.generate(prompt: inputTokens, maxTokens: options.maxTokens, sampling: options.sampling,
                                     stop: options.stopTokens, resetCache: resetCache, onToken: onToken)
                speculation = m.speculationCounts
                speculationReported = m.reportsSpeculation
            #endif
            #endif
            #if canImport(CAntGPU)
            #if ANTKERNELS_HAS_VULKAN_SPECULATION
            case .qwen35Vulkan(let m):
                m.setSpeculating(options.speculative)
                gen = try m.generate(prompt: inputTokens, maxTokens: options.maxTokens, sampling: options.sampling,
                                     stop: options.stopTokens, resetCache: resetCache, onToken: onToken)
                speculation = m.speculationCounts
                speculationReported = m.reportsSpeculation
            case .gemma4Vulkan(let m):
                m.setSpeculating(options.speculative)
                gen = try m.generate(prompt: inputTokens, maxTokens: options.maxTokens, sampling: options.sampling,
                                     stop: options.stopTokens, resetCache: resetCache, onToken: onToken)
                speculation = m.speculationCounts
                speculationReported = m.reportsSpeculation
            case .hybridVulkan(let m):
                m.setSpeculating(options.speculative)
                gen = try m.generate(prompt: inputTokens, maxTokens: options.maxTokens, sampling: options.sampling,
                                     stop: options.stopTokens, resetCache: resetCache, onToken: onToken)
                speculation = m.speculationCounts
                speculationReported = m.reportsSpeculation
            case .inklingVulkan(let m):
                m.setSpeculating(options.speculative)
                gen = try m.generate(prompt: inputTokens, maxTokens: options.maxTokens, sampling: options.sampling,
                                     stop: options.stopTokens, resetCache: resetCache, onToken: onToken)
                speculation = m.speculationCounts
                speculationReported = m.reportsSpeculation
            case .denseVulkan(let m):
                m.setSpeculating(options.speculative)
                gen = try m.generate(prompt: inputTokens, maxTokens: options.maxTokens, sampling: options.sampling,
                                     stop: options.stopTokens, resetCache: resetCache, onToken: onToken)
                speculation = m.speculationCounts
                speculationReported = m.reportsSpeculation
            #else
            // Kernels without the switch draft on Vulkan only through these two calls, greedy and from a clean cache,
            // and Inkling's MTP runs inside generate whatever the options say, without saying how it went.
            case .qwen35Vulkan(let m):
                gen = try m.generate(prompt: inputTokens, maxTokens: options.maxTokens, sampling: options.sampling,
                                     stop: options.stopTokens, resetCache: resetCache, onToken: onToken)
            case .gemma4Vulkan(let m):
                if options.speculative, options.maxTokens > 0, options.sampling == .greedy, resetCache, m.hasAssistant {
                    gen = try m.generateAssistant(prompt: inputTokens, maxTokens: options.maxTokens,
                                                  stop: options.stopTokens, resetCache: resetCache, onToken: onToken)
                    speculation = m.eagle3Counts(method: .assistant)
                } else if options.speculative, options.maxTokens > 0, options.sampling == .greedy, resetCache,
                          m.hasEagle3 {
                    gen = try m.generateEagle3(prompt: inputTokens, maxTokens: options.maxTokens,
                                               stop: options.stopTokens, resetCache: resetCache, onToken: onToken)
                    speculation = m.eagle3Counts(method: .eagle3)
                } else {
                    gen = try m.generate(prompt: inputTokens, maxTokens: options.maxTokens, sampling: options.sampling,
                                         stop: options.stopTokens, resetCache: resetCache, onToken: onToken)
                }
            case .hybridVulkan(let m):
                gen = try m.generate(prompt: inputTokens, maxTokens: options.maxTokens, sampling: options.sampling,
                                     stop: options.stopTokens, resetCache: resetCache, onToken: onToken)
            case .inklingVulkan(let m):
                gen = try m.generate(prompt: inputTokens, maxTokens: options.maxTokens, sampling: options.sampling,
                                     stop: options.stopTokens, resetCache: resetCache, onToken: onToken)
                speculationReported = false
            case .denseVulkan(let m):
                if options.speculative, options.maxTokens > 0, options.sampling == .greedy, resetCache, m.hasEagle3 {
                    gen = try m.generateEagle3(prompt: inputTokens, maxTokens: options.maxTokens,
                                               stop: options.stopTokens, resetCache: resetCache, onToken: onToken)
                    speculation = m.eagle3Counts(method: .eagle3)
                } else {
                    gen = try m.generate(prompt: inputTokens, maxTokens: options.maxTokens, sampling: options.sampling,
                                         stop: options.stopTokens, resetCache: resetCache, onToken: onToken)
                }
            #endif
            case .gptossVulkan(let m):
                gen = try m.generate(prompt: inputTokens, maxTokens: options.maxTokens, sampling: options.sampling,
                                     stop: options.stopTokens, resetCache: resetCache, onToken: onToken)
            #if ANTKERNELS_HAS_DIFFUSION_GEMMA
            case .diffusionGemmaVulkan(let m):
                let (kOpts, stepAdapter) = makeDiffusionKernelAdapters(prompt: inputTokens, options: options, onDiffusionStep: onDiffusionStep)
                gen = try m.generate(
                    prompt: inputTokens,
                    maxTokens: options.maxTokens,
                    sampling: options.sampling,
                    stop: options.stopTokens,
                    resetCache: effectiveResetCache,
                    diffusion: kOpts,
                    onDiffusionStep: stepAdapter,
                    onToken: onToken
                )
                diffusionMetrics = Self.makeDiffusionMetrics(m.lastDiffusionStats)
                nextUnalignedMTPPrefix = inputTokens + gen.tokens
                clearPending = true
            #endif
            #if ANTKERNELS_HAS_MUSE_GLIMMER
            case .museGlimmerVulkan(let m):
                #if ANTKERNELS_HAS_VULKAN_SPECULATION
                m.setSpeculating(options.speculative)
                gen = try m.generate(prompt: inputTokens, maxTokens: options.maxTokens, sampling: options.sampling,
                                     stop: options.stopTokens, resetCache: resetCache, onToken: onToken)
                speculation = m.speculationCounts
                speculationReported = m.reportsSpeculation
                #else
                m.useDFlash = options.speculative
                gen = try m.generate(prompt: inputTokens, maxTokens: options.maxTokens, sampling: options.sampling,
                                     stop: options.stopTokens, resetCache: resetCache, onToken: onToken)
                if let st = m.lastSpeculationStats {
                    speculation = .ran(rounds: st.rounds, drafted: st.drafted, accepted: st.accepted, method: .dflash)
                }
                #endif
            #endif
            #endif
            #if canImport(CAntCUDAShim) && (os(Linux) || os(Windows))
            case .cuda(let m):
                if m.isDiffusion {
                    let dOpts = options.diffusion ?? .default
                    let res = try m.generateDiffusion(
                        prompt: inputTokens,
                        maxTokens: options.maxTokens,
                        stop: options.stopTokens,
                        resetCache: effectiveResetCache,
                        options: dOpts,
                        tokenizer: tokenizer,
                        onDiffusionStep: onDiffusionStep,
                        onToken: onToken
                    )
                    gen = res.generation
                    diffusionMetrics = res.metrics
                    nextUnalignedMTPPrefix = inputTokens + gen.tokens
                    clearPending = true
                } else {
                    gen = try m.generate(prompt: inputTokens, maxTokens: options.maxTokens, sampling: options.sampling,
                                         stop: options.stopTokens, resetCache: resetCache,
                                         speculative: options.speculative, onToken: onToken)
                    speculation = m.lastSpeculationCounts
                    // A library from kernels v0.1.1 or earlier drafts on its own and says nothing about it, and a
                    // library whose report failed can't say either.
                    speculationReported = m.reportsSpeculation
                }
            #endif
            case .diffusionCoordinator(let coord):
                let dOpts = options.diffusion ?? .default
                let stops = options.stopTokens ?? [defaultEOS]
                let res = try coord.generate(
                    prompt: inputTokens,
                    maxTokens: options.maxTokens,
                    stop: stops,
                    resetCache: effectiveResetCache,
                    options: dOpts,
                    tokenizer: tokenizer,
                    onDiffusionStep: onDiffusionStep,
                    onToken: onToken
                )
                gen = res.generation
                diffusionMetrics = res.metrics
                nextUnalignedMTPPrefix = inputTokens + gen.tokens
                clearPending = true
            }
            // Every backend clears its counts when a call starts, so counts with no rounds mean no draft ran.
            if speculation?.rounds == 0 { speculation = nil }
            if resetCache { hasTurns = false }
            unalignedMTPPrefix = nextUnalignedMTPPrefix
            pendingToken = (clearPending || gen.stopped) ? nil : gen.tokens.last
            _lastGenerationStats = LLMGenerationStats(
                promptTokens: gen.promptTokens,
                generatedTokens: gen.tokens.count,
                prefillSeconds: gen.prefillSeconds,
                decodeSeconds: gen.decodeSeconds,
                diffusion: diffusionMetrics,
                verifySteps: speculation?.rounds ?? 0,
                draftedTokens: speculation?.drafted ?? 0,
                acceptedDraftTokens: speculation?.accepted ?? 0,
                speculativeMethod: speculation?.method,
                speculationReported: speculationReported
            )
            engineHasRun = true
            return gen
        } catch {
            let posAfter = Self.enginePosition(activeEngine)
            if resetCache {
                pendingToken = nil
                unalignedMTPPrefix = nil
                hasTurns = false
            } else if savedUnalignedMTPPrefix != nil {
                pendingToken = nil
                unalignedMTPPrefix = savedUnalignedMTPPrefix
                hasTurns = savedHasTurns
            } else if posAfter == posBefore {
                pendingToken = savedPending
                unalignedMTPPrefix = nil
                hasTurns = savedHasTurns
            } else {
                pendingToken = nil
                unalignedMTPPrefix = nil
                if posAfter == 0 { hasTurns = false }
            }
            if let e = error as? LLMError { throw e }
            if let e = error as? NonFiniteLogits { throw LLMError.nonFiniteLogits(step: e.step) }
            if let failure = LLMVulkanHealth.deviceFailure(in: error) {
                // Under .auto, a GPU that opened but stops answering before any call on it finished hands the session
                // to the CPU, and the call runs again there, unless the caller already saw part of it.
                if preferredBackend == .auto, Self.backendOf(activeEngine) == .vulkan, !engineHasRun, delivered() == 0 {
                    let cause = "the Vulkan GPU stopped responding (\(failure))"
                    let reason = "\(cause); falling back to CPU"
                    if LLMVulkanHealth.refuse(cause) {
                        LLMPlatform.writeToStandardError("Desert Ant LLM: \(reason) for the rest of this process\n")
                    }
                    throw VulkanFallback(reason: reason)
                }
                throw LLMError.unsupportedBackend("the Vulkan GPU stopped responding: \(failure)")
            }
            throw LLMError.invalidInput("\(error)")
        }
    }

    #if ANTKERNELS_HAS_DIFFUSION_GEMMA
    private func makeDiffusionKernelAdapters(
        prompt: [Int],
        options: LLMOptions,
        onDiffusionStep: ((LLMDiffusionEvent) -> Bool)?
    ) -> (DiffusionGemmaOptions, ((DiffusionGemmaStepEvent) -> Bool)?) {
        let dOpts = options.diffusion ?? .default
        let kOpts = DiffusionGemmaOptions(
            canvasLength: dOpts.canvasLength,
            maxDenoisingSteps: dOpts.maxDenoisingSteps,
            entropyBound: dOpts.entropyBound,
            temperatureStart: dOpts.temperatureStart,
            temperatureEnd: dOpts.temperatureEnd,
            confidenceThreshold: dOpts.confidenceThreshold,
            stabilityThreshold: dOpts.stabilityThreshold,
            earlyEosStop: dOpts.earlyEosStop,
            seed: dOpts.seed
        )
        let tok = self.tokenizer
        let stepAdapter: ((DiffusionGemmaStepEvent) -> Bool)? = onDiffusionStep.map { cb in
            let canvasFilter = LLMDiffusionCanvasFilter(tokenizer: tok, promptTokens: prompt)
            return { ev in
                let (committedText, draftText) = canvasFilter.decode(
                    committedTokens: ev.committedTokens,
                    draftTokens: ev.draftTokens,
                    canvasIndex: ev.canvasIndex,
                    isFinalStep: ev.isFinalStep
                )
                return cb(LLMDiffusionEvent(
                    canvasIndex: ev.canvasIndex,
                    step: ev.step,
                    maxSteps: ev.maxSteps,
                    committedTokens: ev.committedTokens,
                    committedText: committedText,
                    draftTokens: ev.draftTokens,
                    draftText: draftText,
                    acceptedMask: ev.acceptedMask,
                    meanEntropy: ev.meanEntropy,
                    tokensAcceptedThisStep: ev.tokensAcceptedThisStep,
                    isFinalStep: ev.isFinalStep
                ))
            }
        }
        return (kOpts, stepAdapter)
    }

    private static func makeDiffusionMetrics(_ stats: DiffusionGemmaStats?) -> LLMDiffusionMetrics? {
        guard let stats else { return nil }
        let msStep = stats.denoisingSteps > 0 ? (stats.decodeSeconds * 1000.0) / Double(stats.denoisingSteps) : 0
        return LLMDiffusionMetrics(
            tokensPerForward: stats.tokensPerForward,
            denoisingSteps: stats.denoisingSteps,
            canvasesCompleted: stats.canvasesCompleted,
            meanStepMilliseconds: msStep
        )
    }
    #endif
}
#endif
