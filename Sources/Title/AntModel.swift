#if os(Android) || os(Linux) || (os(Windows) && arch(x86_64)) || os(macOS) || os(iOS) || os(tvOS) || os(visionOS) || DAL_WASM_ANT
import DesertAnt
#if os(Android) || os(Linux) || os(Windows) || DAL_WASM_ANT || DAL_ANT_NATIVE
import Synchronization
#if DAL_ANT_NATIVE
import AntKernels
import Foundation
#endif
#else
import AntKernels
import Foundation
#endif

/// The session a page opened for AntTitle's init (the browser's); none where Title doesn't run on AntSession.
#if os(Android) || os(Linux) || os(Windows) || DAL_WASM_ANT || DAL_ANT_NATIVE
typealias TitleOpenedSession = AntSession
#else
typealias TitleOpenedSession = Never
#endif

/// Title on the Ant Kernels: the Granite prompt cut to the context, greedy decoding to `<|end_of_text|>` or 96 tokens.
///
/// On Apple platforms Metal's GPU writes the reply instead where TitleModel's runtime policy turns its Metal entry on,
/// the decoder loads (`TitleMetal.canLoad`) and its self-test holds against the CPU kernels. The CPU kernels stay
/// loaded: they tokenize, run the self-test's reference, and write every reply Metal doesn't: in the simulator, below
/// macOS 15 and iOS 18, on GPUs below Apple7, after a Metal failure or a memory warning, and for any text the GPU
/// fails on. After a memory warning Metal loads again, self-test and all, at the first text written in the foreground
/// once `metalRetryInterval` has passed, and at most once an interval after that while it fails.
///
/// On Linux an NVIDIA GPU can write the reply instead, through libantcuda.so, where TitleModel's runtime policy turns
/// its CUDA entry on and the decoder's self-test matches the CPU kernels. CUDA is selected ahead of Vulkan: where it
/// serves, Vulkan's decoder isn't opened.
final class AntTitle: @unchecked Sendable {
    static let outputTokens = 96
    /// The self-test's passage: plain prose a title is written for.
    static let selfTestPassage =
        "The council moved the vote on the new library to Thursday after residents asked for more time to read the plans."
    private let cpu: any TitleCPU
    private let placement: GraphPlacement
    private let maxTokens: Int
    /// Tokens for the prompt and the reply: Title's context, or fewer where the file's positions or the cache's memory
    /// budget hold fewer.
    let context: Int
    private let lock = TitleLock()
    private let graph: String
    #if canImport(Metal) && !DAL_ANT_NATIVE
    /// How long Title stays on the CPU kernels after a memory warning, and between failed loads after it, before Metal
    /// loads again.
    static let metalRetryInterval: TimeInterval = 600
    /// The Metal decoder while it serves; nil when selection kept the CPU kernels, after Metal failed, or after a
    /// memory warning. Under `lock`.
    private var metal: TitleMetal?
    /// Closes `metal` on the system's memory warning. Under `lock`.
    private var pressure: DispatchSourceMemoryPressure?
    /// Whether a memory warning closed `metal`. Under `lock`.
    private var closedOnMemoryWarning = false
    /// Loads Metal again and runs its self-test, nil when it fails. Set where selection opened Metal. Under `lock`.
    private var reopenMetal: (() -> TitleMetal?)?
    /// When Metal may load again after a memory warning closed it. Under `lock`.
    private var metalRetryAt: Date?
    /// The time `metalRetryAt` is held against; tests stand in another. Under `lock`.
    private var now: () -> Date = { Date() }
    /// Whether the app asked for no GPU work, as iOS asks of an app in the background. Under `suspendLock`.
    private var gpuSuspended = false
    private let suspendLock = TitleLock()
    /// Tests: runs each time Metal asks whether GPU work is suspended, between submissions of a reply. Under `lock`.
    private var betweenSubmissions: (() -> Void)?
    #endif
    #if os(Linux) && canImport(CAntCUDAShim)
    /// The CUDA decoder while it serves; nil when selection kept the CPU kernels or after CUDA failed. Under `lock`.
    private var cuda: TitleCUDA?
    #endif

    /// Whether the Metal decoder can load on this system (`TitleMetal.canLoad`); never off Apple.
    static var metalCanLoad: Bool {
        #if canImport(Metal) && !DAL_ANT_NATIVE
        TitleMetal.canLoad
        #else
        false
        #endif
    }

    /// `metalCanLoad` stands in for this system's answer in tests; off Apple it changes nothing. On Android, Linux,
    /// Windows and in the browser, throws `TitleError.unsupported` when the Ant Kernels can't run Title: their self-test
    /// fails on this CPU, the file won't load, or this CPU can't run its matrices (x86_64 without AVX2). Title has no
    /// other runtime there. `session`: one already open on `path` (the browser's, whose file the page handed over).
    init(path: String, maxTokens: Int = outputTokens, policy: RuntimePolicy = TitleModel.activeRuntimePolicy,
         metalCanLoad: Bool = AntTitle.metalCanLoad, session opened: TitleOpenedSession? = nil) throws {
        #if os(Android) || os(Linux) || os(Windows) || DAL_WASM_ANT || DAL_ANT_NATIVE
        let runner: AntDecoderRunner
        do {
            let session = try opened ?? AntSession(modelPath: path)
            guard let decoder = session.runner as? AntDecoderRunner else {
                throw TitleError.unsupported("\(path) is not a text decoder")
            }
            runner = decoder
        } catch let error as TitleError {
            throw error
        } catch let error as InferenceError {
            throw TitleError.unsupported(error.message)
        } catch {
            throw TitleError.unsupported("\(path) didn't load on the Ant Kernels: \(error)")
        }
        let cpu: any TitleCPU = runner
        #else
        let cpu: any TitleCPU = try TitleKernelsCPU(path: path)
        #endif
        self.cpu = cpu
        self.maxTokens = maxTokens
        context = min(Titles.contextTokens, cpu.positions, cpu.cachePositions)
        let graph = GraphPlacement.graphName(modelPath: path, modelBytes: nil)
        self.graph = graph
        placement = .antKernels(graph: graph)
        #if canImport(Metal) && !DAL_ANT_NATIVE
        if TitleMetal.plannedEntry(policy: policy, canLoad: metalCanLoad) != nil {
            // A file whose context can't hold the self-test's prompt keeps the CPU kernels; its texts fail there as
            // they would without a GPU.
            if let probe = try? cpu.encode(prompt(for: Self.selfTestPassage)), let kernels = cpu as? TitleKernelsCPU {
                let root = URL(fileURLWithPath: path).deletingLastPathComponent().deletingLastPathComponent()
                let open = {
                    TitleMetal.select(policy: policy, path: path, selfTestPrompt: probe,
                                      directory: RuntimeSelect.directory(cacheRoot: root)) { try kernels.promptLogits($0) }
                }
                metal = open()
                if metal != nil { reopenMetal = open }
            } else {
                Log.warning("Title stays on the CPU kernels: the self-test's prompt exceeds the context", source: TitleModel.id)
            }
        }
        if metal != nil { watchMemory() }
        #endif
        #if os(Linux) && canImport(CAntCUDAShim)
        if let runner = cpu as? AntDecoderRunner {
            let probe = try runner.encode(prompt(for: Self.selfTestPassage))
            cuda = TitleCUDA.select(policy: policy, path: path, context: context, selfTestPrompt: probe) {
                let g = try runner.generate(prompt: probe, maxTokens: TitleCUDA.selfTestTokens)
                return (g.tokens, g.stopped)
            }
        }
        #endif
        #if (os(Android) || os(Linux) || os(Windows)) && canImport(CAntGPU)
        if !onCUDA, let runner = cpu as? AntDecoderRunner {
            let budget = Titles.promptBudget(context: context, maxTokens: maxTokens)
            if let p = try? Titles.fittedAndroidPrompt(TitleGPU.selfTestText, budget: budget, tokenCount: { runner.encode($0).count }) {
                TitleGPU.select(runner: runner, path: path, context: context, prompt: runner.encode(p), policy: policy)
            }
        }
        #endif
        licenseOnLoad(TitleModel.sdkInfo)
    }

    deinit {
        #if canImport(Metal) && !DAL_ANT_NATIVE
        pressure?.cancel()
        #endif
    }

    /// The prompt for `text`, its passage cut to the context's budget.
    func prompt(for text: String) throws -> String {
        let budget = Titles.promptBudget(context: context, maxTokens: maxTokens)
        guard let prompt = try Titles.fittedAndroidPrompt(text, budget: budget, tokenCount: { cpu.encode($0).count }) else {
            throw InferenceError.runFailed("Title's instructions exceed the context budget")
        }
        return prompt
    }

    /// Whether Metal writes the replies now.
    var onMetal: Bool {
        #if canImport(Metal) && !DAL_ANT_NATIVE
        lock.withLock { metal != nil }
        #else
        false
        #endif
    }

    /// Whether CUDA writes the replies now.
    var onCUDA: Bool {
        #if os(Linux) && canImport(CAntCUDAShim)
        lock.withLock { cuda != nil }
        #else
        false
        #endif
    }

    /// Throws `InferenceError.runFailed`, naming the step, when a step's logits are not finite on the CPU kernels.
    func describe(_ text: String) throws -> Card { try write(text).card }

    /// As `describe`, with what the card came from: the prompt's ids, the reply's tokens and its text.
    func write(_ text: String) throws -> (card: Card, prompt: [Int], reply: [Int], raw: String) {
        try lock.withLock {
            try Task.checkCancellation()
            let ids = try cpu.encode(prompt(for: text))
            #if canImport(Metal) && !DAL_ANT_NATIVE
            retryMetalIfDue()
            #endif
            if let tokens = onGPU(ids) {
                try Task.checkCancellation()
                let raw = cpu.decode(tokens)
                return (Titles.parse(raw), ids, tokens, raw)
            }
            let reply = try cpu.reply(to: ids, maxTokens: maxTokens)
            #if !os(WASI)
            InferenceContext.runRecorder?.record(placement)
            #endif
            try Task.checkCancellation()
            let raw = cpu.decode(reply.tokens)
            return (Titles.parse(raw), ids, reply.tokens, raw)
        }
    }

    /// Tests: the prompt's token ids for `text`.
    func promptIDs(for text: String) throws -> [Int] { try cpu.encode(prompt(for: text)) }

    /// Tests: the reply's tokens to `ids` on the CPU kernels, or on the GPU when `gpu` is set and a GPU serves (nil when
    /// none does).
    func reply(to ids: [Int], gpu: Bool) throws -> [Int]? {
        try lock.withLock {
            if !gpu { return try cpu.reply(to: ids, maxTokens: maxTokens).tokens }
            #if canImport(Metal) && !DAL_ANT_NATIVE
            guard let g = metal else { return nil }
            return try g.generate(prompt: ids, maxTokens: maxTokens).tokens
            #elseif os(Linux) && canImport(CAntCUDAShim)
            guard let g = cuda else { return nil }
            return try g.generate(prompt: ids, maxTokens: maxTokens).tokens
            #else
            return nil
            #endif
        }
    }

    /// Tests: as `reply(to:gpu:)`, for CUDA.
    func reply(to ids: [Int], cuda: Bool) throws -> [Int]? { try reply(to: ids, gpu: cuda) }

    /// The reply from the GPU, or nil for the CPU kernels to write it. The caller holds `lock`.
    private func onGPU(_ ids: [Int]) -> [Int]? {
        #if canImport(Metal) && !DAL_ANT_NATIVE
        return onMetal(ids)
        #elseif os(Linux) && canImport(CAntCUDAShim)
        return onCUDA(ids)
        #else
        return nil
        #endif
    }

    #if os(Linux) && canImport(CAntCUDAShim)
    /// The reply from CUDA, or nil for the CPU kernels to write it. A non-finite step sends this text to the CPU; any
    /// other failure turns CUDA off for this model, and a lost device for the process (the shim's handle stays lost).
    /// The caller holds `lock`.
    private func onCUDA(_ ids: [Int]) -> [Int]? {
        guard let gpu = cuda else { return nil }
        do {
            let g = try gpu.generate(prompt: ids, maxTokens: maxTokens)
            InferenceContext.runRecorder?.record(.antKernelsGPU(graph: graph, backend: "cuda \(gpu.device.name)", cpuSlots: 0))
            return g.tokens
        } catch TitleCUDAError.nonFinite(let message) {
            Log.warning("Title writes this text on the CPU kernels: \(message)", source: TitleModel.id)
            return nil
        } catch {
            Log.warning("Title moves to the CPU kernels: \(error)", source: TitleModel.id)
            gpu.close()
            cuda = nil
            return nil
        }
    }
    #endif

    #if canImport(Metal) && !DAL_ANT_NATIVE
    /// The reply from Metal, or nil for the CPU kernels to write it. A non-finite step, or GPU work the system refuses
    /// while the app is in the background, sends this text to the CPU; any other failure turns Metal off for this model.
    /// The caller holds `lock`.
    private func onMetal(_ ids: [Int]) -> [Int]? {
        guard let gpu = metal, !suspendLock.withLock({ gpuSuspended }) else { return nil }
        do {
            let g = try gpu.generate(prompt: ids, maxTokens: maxTokens) {
                betweenSubmissions?()
                return suspendLock.withLock { gpuSuspended }
            }
            InferenceContext.runRecorder?.record(.antKernelsGPU(graph: graph, backend: "metal \(gpu.device.name)", cpuSlots: 0))
            return g.tokens
        } catch let e as TitleMetalError {
            switch e {
            case .nonFinite, .notPermitted:
                Log.warning("Title writes this text on the CPU kernels: \(e)", source: TitleModel.id)
            default:
                Log.warning("Title moves to the CPU kernels: \(e)", source: TitleModel.id)
                closeMetal()
            }
            return nil
        } catch {
            Log.warning("Title moves to the CPU kernels: \(error)", source: TitleModel.id)
            closeMetal()
            return nil
        }
    }

    /// Closes Metal on the system's memory warning. The caller holds `lock`, or is the initializer.
    private func watchMemory() {
        let source = DispatchSource.makeMemoryPressureSource(eventMask: [.warning, .critical], queue: .global(qos: .utility))
        source.setEventHandler { [weak self] in self?.memoryWarning() }
        source.resume()
        pressure = source
    }

    /// Loads Metal again when a memory warning closed it, the app is in the foreground (GPU work allowed) and
    /// `metalRetryAt` has passed. A load that fails, or whose self-test fails, keeps the CPU kernels for another
    /// interval. The caller holds `lock`.
    private func retryMetalIfDue() {
        guard metal == nil, closedOnMemoryWarning, let at = metalRetryAt, let reopen = reopenMetal,
              !suspendLock.withLock({ gpuSuspended }) else { return }
        let t = now()
        guard t >= at else { return }
        metalRetryAt = t.addingTimeInterval(Self.metalRetryInterval)
        Log.info("Title loads Metal again after a memory warning", source: TitleModel.id)
        guard let reopened = reopen() else { return }
        metal = reopened
        closedOnMemoryWarning = false
        metalRetryAt = nil
        watchMemory()
    }

    /// Tests: the time the retry after a memory warning is held against.
    func setClock(_ clock: @escaping () -> Date) {
        lock.withLock { now = clock }
    }

    /// The caller holds `lock`.
    private func closeMetal() {
        metal?.close()
        metal = nil
        pressure?.cancel()
        pressure = nil
    }

    /// The system's memory warning: frees the Metal decoder, its cache and its buffers once the text in progress, if
    /// any, ends. Later texts run on the CPU kernels until `metalRetryInterval` has passed; the first text written in
    /// the foreground after that loads Metal again.
    func memoryWarning() {
        lock.withLock {
            guard metal != nil else { return }
            Log.warning("Title moves to the CPU kernels on a memory warning", source: TitleModel.id)
            closeMetal()
            closedOnMemoryWarning = true
            metalRetryAt = now().addingTimeInterval(Self.metalRetryInterval)
        }
    }

    /// Whether Metal stopped serving on a memory warning, the system's or a test's, and hasn't loaded again since.
    var leftMetalOnMemoryWarning: Bool {
        lock.withLock { closedOnMemoryWarning }
    }

    /// Whether the GPU may take work: false while the app is in the background, where iOS refuses it. Texts written
    /// meanwhile run on the CPU kernels, and a reply Metal is writing stops at its next submission and is written again
    /// there. Never waits for `lock`, so it returns while a reply is being written.
    func allowGPU(_ allowed: Bool) {
        suspendLock.withLock { gpuSuspended = !allowed }
    }

    /// Tests: see `betweenSubmissions`.
    func setBetweenSubmissions(_ hook: (() -> Void)?) {
        lock.withLock { betweenSubmissions = hook }
    }

    /// Tests: an error Metal's next reply throws in place of running.
    func injectMetalFault(_ fault: TitleMetalError) {
        lock.withLock { metal?.fault = fault }
    }
    #endif
}

/// The CPU kernels behind AntTitle: AntSession's decoder runner on Android and Linux; on Apple platforms, where
/// AntSession isn't built, the decoder model itself.
protocol TitleCPU: AnyObject {
    func encode(_ text: String) -> [Int]
    func decode(_ ids: [Int]) -> String
    /// The greedy reply. Throws `InferenceError.runFailed`, naming the step, when a step's logits are not finite.
    func reply(to ids: [Int], maxTokens: Int) throws -> (tokens: [Int], stopped: Bool)
    /// The file's positions.
    var positions: Int { get }
    /// The most positions a cache within the memory budget holds.
    var cachePositions: Int { get }
}

func nonFiniteOnTheCPU(step: Int) -> InferenceError {
    InferenceError.runFailed("the Ant Kernels wrote non-finite logits at step \(step)")
}

#if os(Android) || os(Linux) || os(Windows) || DAL_WASM_ANT || DAL_ANT_NATIVE
extension AntDecoderRunner: TitleCPU {
    func reply(to ids: [Int], maxTokens: Int) throws -> (tokens: [Int], stopped: Bool) {
        do {
            let g = try generate(prompt: ids, maxTokens: maxTokens)
            return (g.tokens, g.stopped)
        } catch let e as AntNonFiniteLogits {
            throw nonFiniteOnTheCPU(step: e.step)
        }
    }
    var positions: Int { dimensions["positions"] ?? Titles.contextTokens }
}

/// A lock around AntTitle's state.
final class TitleLock: Sendable {
    private let m = Mutex(())
    func withLock<T>(_ body: () throws -> T) rethrows -> T { try m.withLock { _ in try body() } }
}
#else
final class TitleKernelsCPU: TitleCPU, @unchecked Sendable {
    private let model: DecoderModel
    private let calls = NSLock()

    /// Throws `InferenceError.sessionUnavailable` when the CPU kernels fail their self-test on this CPU or the file
    /// isn't a text decoder they read, as AntSession does.
    init(path: String) throws {
        if let failure = kernelSelfTest() {
            throw InferenceError.sessionUnavailable("the Ant Kernels' self-test failed on this CPU: \(failure)")
        }
        do {
            model = try DecoderModel(path: path)
        } catch let e as AntKernelsError {
            throw InferenceError.sessionUnavailable("\(path): \(e)")
        }
    }

    func encode(_ text: String) -> [Int] { model.tokenizer.encode(text) }
    func decode(_ ids: [Int]) -> String { model.tokenizer.decode(ids) }
    var positions: Int { model.decoder.maxPositions }
    var cachePositions: Int { model.cachePositions }

    /// The logits after `ids`' last token, from an empty cache, freed after.
    func promptLogits(_ ids: [Int]) throws -> [Float] {
        calls.lock(); defer { calls.unlock() }
        do {
            try model.reserve(ids.count)
            defer { model.release() }
            return try model.logits(after: ids)
        } catch let e as AntKernelsError {
            throw InferenceError.runFailed("\(e)")
        }
    }

    func reply(to ids: [Int], maxTokens: Int) throws -> (tokens: [Int], stopped: Bool) {
        calls.lock(); defer { calls.unlock() }
        do {
            let g = try model.generate(prompt: ids, maxTokens: maxTokens)
            return (g.tokens, g.stopped)
        } catch let e as NonFiniteLogits {
            throw nonFiniteOnTheCPU(step: e.step)
        } catch let e as AntKernelsError {
            throw InferenceError.runFailed("\(e)")
        }
    }
}

/// A lock around AntTitle's state.
final class TitleLock: @unchecked Sendable {
    private let l = NSLock()
    func withLock<T>(_ body: () throws -> T) rethrows -> T {
        l.lock(); defer { l.unlock() }
        return try body()
    }
}
#endif
#endif
