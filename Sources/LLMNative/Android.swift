// The LLM product's JNI entry points, behind ai.desertant:llm. The specialist models share NativeBindings' one
// run-and-return entry, but a reply streams, a download reports progress, and a model holds sessions, so the LLM has
// its own small surface: handles for a model and its sessions, and a call object that every long operation (a load,
// a reply) fills in on a background task while Kotlin waits on it from a dispatcher thread.
//
// Text and payloads cross as UTF-8 byte arrays in the FFIBuffer encoding, as the other bindings' do.

#if os(Android)
import Android
import DesertAnt
import FFIBuffer
import FoundationEssentials
import LLM
import ModelStore
import NativeBindings

// MARK: calls

/// A pthread mutex and condition variable: what NSCondition is in full Foundation, which this library doesn't link.
private final class Condition: @unchecked Sendable {
    private let mutex = UnsafeMutablePointer<pthread_mutex_t>.allocate(capacity: 1)
    private let cond = UnsafeMutablePointer<pthread_cond_t>.allocate(capacity: 1)

    init() {
        pthread_mutex_init(mutex, nil)
        pthread_cond_init(cond, nil)
    }

    deinit {
        pthread_cond_destroy(cond)
        pthread_mutex_destroy(mutex)
        cond.deallocate()
        mutex.deallocate()
    }

    func lock() { pthread_mutex_lock(mutex) }
    func unlock() { pthread_mutex_unlock(mutex) }
    func wait() { pthread_cond_wait(cond, mutex) }
    func broadcast() { pthread_cond_broadcast(cond) }
}

/// One long operation the host started: the text pieces it streams, its download progress, what it produced and why
/// it failed. Kotlin polls `next` from a dispatcher thread and cancels from any thread.
final class LLMCall: @unchecked Sendable {
    private let condition = Condition()
    private var pieces: [[UInt8]] = []
    private var finished = false
    private var task: Task<Void, Never>?
    private var cancelled = false
    private(set) var failure: (kind: Int, message: String)?
    private(set) var completedBytes: Int64 = 0
    private(set) var totalBytes: Int64 = 0
    /// The handle a load produced, retained until Kotlin takes it.
    private var produced: UnsafeMutableRawPointer?

    private func locked<T>(_ body: () -> T) -> T {
        condition.lock()
        defer { condition.unlock() }
        return body()
    }

    /// Runs `work` on a task of its own. The call is finished when it returns, with the failure it threw.
    func start(_ work: @escaping @Sendable (LLMCall) async throws -> Void) {
        let task = Task.detached(priority: .userInitiated) { [self] in
            do {
                try await work(self)
                finish(nil)
            } catch {
                finish(Self.failure(for: error))
            }
        }
        let cancel = locked { () -> Bool in
            self.task = task
            return cancelled
        }
        if cancel { task.cancel() }
    }

    func push(_ piece: String) {
        guard !piece.isEmpty else { return }
        locked {
            pieces.append(Array(piece.utf8))
            condition.broadcast()
        }
    }

    func progress(_ completed: Int64, _ total: Int64) {
        locked {
            completedBytes = completed
            totalBytes = total
        }
    }

    func produce(_ handle: UnsafeMutableRawPointer) {
        locked { produced = handle }
    }

    /// The handle the operation produced, now Kotlin's to destroy; 0 when it produced none.
    func take() -> UnsafeMutableRawPointer? {
        locked {
            defer { produced = nil }
            return produced
        }
    }

    /// Ends the call here, for an operation that ran on the caller's thread.
    func end(_ error: (any Error)?) {
        finish(error.map(Self.failure(for:)))
    }

    private func finish(_ failure: (kind: Int, message: String)?) {
        locked {
            self.failure = failure
            finished = true
            condition.broadcast()
        }
    }

    /// The next piece, waiting for it; nil once the operation is over (`failure` says how it ended).
    func next() -> [UInt8]? {
        condition.lock()
        defer { condition.unlock() }
        while pieces.isEmpty && !finished { condition.wait() }
        return pieces.isEmpty ? nil : pieces.removeFirst()
    }

    func cancel() {
        let task = locked { () -> Task<Void, Never>? in
            cancelled = true
            return self.task
        }
        task?.cancel()
    }

    var progressPayload: [UInt8] {
        locked {
            var w = FFIWriter()
            w.f64(Double(completedBytes))
            w.f64(Double(totalBytes))
            return w.bytes
        }
    }

    deinit {
        // A load Kotlin never collected, because its caller gave up on it.
        if let produced { Unmanaged<AnyObject>.fromOpaque(produced).release() }
    }

    /// The kinds the Kotlin SDK maps to its exceptions (LLMFailure.Kind there).
    enum Kind: Int {
        case failed = 0, cancelled, invalidInput, loadFailed, incompatibleHardware, unsupportedBackend, missingTokenizer,
             modelUnavailable, unreachable
    }

    static func failure(for error: any Error) -> (kind: Int, message: String) {
        if error is CancellationError { return (Kind.cancelled.rawValue, "cancelled") }
        if let llm = error as? LLMError {
            switch llm {
            case .invalidInput(let m): return (Kind.invalidInput.rawValue, m)
            case .loadFailed(let m), .unsupportedFamily(let m): return (Kind.loadFailed.rawValue, m)
            case .incompatibleHardware(let m): return (Kind.incompatibleHardware.rawValue, m)
            case .unsupportedBackend(let m): return (Kind.unsupportedBackend.rawValue, m)
            case .missingTokenizer(let m): return (Kind.missingTokenizer.rawValue, m)
            default: return (Kind.failed.rawValue, llm.description)
            }
        }
        if let store = error as? ModelStoreError {
            switch store {
            case .notInRepo, .unsupportedPlatform: return (Kind.modelUnavailable.rawValue, store.description)
            case .unreachable: return (Kind.unreachable.rawValue, store.description)
            default: return (Kind.failed.rawValue, store.description)
            }
        }
        return (Kind.failed.rawValue, "\(error)")
    }
}

// MARK: payloads

private func call(_ handle: jlong) -> LLMCall? {
    androidPointer(handle).map { Unmanaged<LLMCall>.fromOpaque($0).takeUnretainedValue() }
}

private func model(_ handle: jlong) -> LLM? {
    androidPointer(handle).map { Unmanaged<LLM>.fromOpaque($0).takeUnretainedValue() }
}

private func session(_ handle: jlong) -> LLMSession? {
    androidPointer(handle).map { Unmanaged<LLMSession>.fromOpaque($0).takeUnretainedValue() }
}

private func text(_ env: HostEnv, _ array: jbyteArray?) -> String? {
    androidOptionalBytes(env, array).map { String(decoding: $0, as: UTF8.self) }
}

/// The curated descriptor an id names: either edition of a model.
private func descriptor(_ id: String?) -> LLMDescriptor? {
    guard let id else { return nil }
    return (LLMDescriptor.silver + LLMDescriptor.standard).first { $0.id == id }
}

/// Options payload: u32 maxTokens, f64 temperature, f64 topP, u32 topK, u32 seed high and low words,
/// u32 thinking (0 the model's default, 1 off, 2 on), u32 speculative.
private func options(_ r: inout FFIReader) -> LLMOptions {
    let maxTokens = r.u32()
    let temperature = Float(r.f64())
    let topP = Float(r.f64())
    let topK = r.u32()
    let seed = UInt64(UInt32(truncatingIfNeeded: r.u32())) << 32 | UInt64(UInt32(truncatingIfNeeded: r.u32()))
    let thinking: Bool? = switch r.u32() {
    case 1: false
    case 2: true
    default: nil
    }
    let speculative = r.u32() != 0
    return LLMOptions(maxTokens: maxTokens, temperature: temperature, topP: topP, topK: topK, seed: seed,
                      thinking: thinking, speculative: speculative)
}

/// Request payload: u32 kind, then for 0 a prompt (string prompt, u32 has instructions, string instructions) and for
/// 1 a conversation (u32 count, then each message's string role and string content); then the options.
private enum Request {
    case prompt(String, instructions: String?)
    case messages([LLMMessage])

    static func read(_ r: inout FFIReader) -> Request? {
        switch r.u32() {
        case 0:
            let prompt = r.string()
            let hasInstructions = r.u32() != 0
            let instructions = r.string()
            return .prompt(prompt, instructions: hasInstructions ? instructions : nil)
        case 1:
            var messages: [LLMMessage] = []
            for _ in 0..<r.u32() {
                let role = r.string()
                let content = r.string()
                guard let role = LLMMessage.Role(rawValue: role) else { return nil }
                messages.append(LLMMessage(role: role, content: content))
            }
            return .messages(messages)
        default:
            return nil
        }
    }
}

private func statsPayload(_ stats: LLMGenerationStats?) -> [UInt8]? {
    guard let stats else { return nil }
    var w = FFIWriter()
    w.u32(stats.promptTokens)
    w.u32(stats.generatedTokens)
    w.f64(stats.prefillSeconds)
    w.f64(stats.decodeSeconds)
    w.u32(stats.usedSpeculation == true ? 1 : 0)
    w.u32(stats.draftedTokens)
    w.u32(stats.acceptedDraftTokens)
    return w.bytes
}

// MARK: entry points

@_cdecl("Java_ai_desertant_llm_LLMNative_nativeSdkVersion")
public func llmAndroidSdkVersion(_ env: HostEnv, _ cls: jclass?) -> jbyteArray? {
    androidSdkVersion(env)
}

@_cdecl("Java_ai_desertant_llm_LLMNative_newCall")
public func llmAndroidNewCall(_ env: HostEnv, _ cls: jclass?) -> jlong {
    androidHandle(Unmanaged.passRetained(LLMCall()).toOpaque())
}

@_cdecl("Java_ai_desertant_llm_LLMNative_freeCall")
public func llmAndroidFreeCall(_ env: HostEnv, _ cls: jclass?, _ handle: jlong) {
    guard let pointer = androidPointer(handle) else { return }
    let released = Unmanaged<LLMCall>.fromOpaque(pointer)
    released.takeUnretainedValue().cancel()
    released.release()
}

@_cdecl("Java_ai_desertant_llm_LLMNative_cancel")
public func llmAndroidCancel(_ env: HostEnv, _ cls: jclass?, _ handle: jlong) {
    call(handle)?.cancel()
}

/// The next streamed piece as UTF-8, waiting for it; null once the call is over.
@_cdecl("Java_ai_desertant_llm_LLMNative_next")
public func llmAndroidNext(_ env: HostEnv, _ cls: jclass?, _ handle: jlong) -> jbyteArray? {
    guard let call = call(handle) else { return nil }
    guard let piece = call.next() else { return nil }
    return hostMakeBytes(env, piece)
}

/// Why the call failed: u32 kind, string message; null when it didn't.
@_cdecl("Java_ai_desertant_llm_LLMNative_failure")
public func llmAndroidFailure(_ env: HostEnv, _ cls: jclass?, _ handle: jlong) -> jbyteArray? {
    guard let failure = call(handle)?.failure else { return nil }
    var w = FFIWriter()
    w.u32(failure.kind)
    w.string(failure.message)
    return hostMakeBytes(env, w.bytes)
}

/// f64 bytes downloaded, f64 bytes in all (0 while unknown).
@_cdecl("Java_ai_desertant_llm_LLMNative_progress")
public func llmAndroidProgress(_ env: HostEnv, _ cls: jclass?, _ handle: jlong) -> jbyteArray? {
    call(handle).flatMap { hostMakeBytes(env, $0.progressPayload) }
}

/// The model a finished load produced, for Kotlin to destroy; 0 when it produced none.
@_cdecl("Java_ai_desertant_llm_LLMNative_take")
public func llmAndroidTake(_ env: HostEnv, _ cls: jclass?, _ handle: jlong) -> jlong {
    androidHandle(call(handle)?.take())
}

/// Starts a load into the call: a curated model by id, downloaded into the app's cache when it isn't there, or a
/// `.antk` file by path. `backend` is an LLMBackendPreference raw value; `context` 0 is the model's default.
@_cdecl("Java_ai_desertant_llm_LLMNative_startLoad")
public func llmAndroidStartLoad(
    _ env: HostEnv, _ cls: jclass?, _ handle: jlong,
    _ cacheRoot: jbyteArray?, _ descriptorId: jbyteArray?, _ path: jbyteArray?, _ tokenizerPath: jbyteArray?,
    _ context: jint, _ threads: jint, _ backend: jbyteArray?, _ checkHardware: jboolean
) {
    installDesertAntHostBridge(env)
    guard let call = call(handle) else { return }
    let root = text(env, cacheRoot), id = text(env, descriptorId), file = text(env, path)
    let tokenizer = text(env, tokenizerPath)
    let preference = text(env, backend).flatMap(LLMBackendPreference.init(rawValue:)) ?? .auto
    let ctx = context > 0 ? Int(context) : nil, threadCount = Int(threads), check = checkHardware != 0
    call.start { call in
        let llm: LLM
        if let id {
            guard let descriptor = descriptor(id) else { throw LLMError.invalidInput("no curated LLM has the id \(id)") }
            llm = try await LLM.load(descriptor, context: ctx, threads: threadCount, cacheRoot: root, checkHardware: check,
                                     backend: preference) { call.progress($0.completedBytes, $0.totalBytes) }
        } else if let file {
            llm = try LLM.load(path: file, tokenizerPath: tokenizer, context: ctx, threads: threadCount,
                               backend: preference, checkHardware: check)
        } else {
            throw LLMError.invalidInput("a load needs a model id or a file path")
        }
        try Task.checkCancellation()
        call.produce(Unmanaged.passRetained(llm).toOpaque())
    }
}

@_cdecl("Java_ai_desertant_llm_LLMNative_destroy")
public func llmAndroidDestroy(_ env: HostEnv, _ cls: jclass?, _ handle: jlong) {
    guard let pointer = androidPointer(handle) else { return }
    Unmanaged<AnyObject>.fromOpaque(pointer).release()
}

/// The model's facts: string family, u32 vocab, u32 layers, u32 width, u32 maxPositions, string backend,
/// u32 defaultContext, u32 has note, string note (why the context is smaller than the default).
@_cdecl("Java_ai_desertant_llm_LLMNative_info")
public func llmAndroidInfo(_ env: HostEnv, _ cls: jclass?, _ handle: jlong) -> jbyteArray? {
    guard let llm = model(handle) else { return nil }
    let info = llm.info
    var w = FFIWriter()
    w.string(info.familyName)
    w.u32(info.vocab)
    w.u32(info.layers)
    w.u32(info.width)
    w.u32(info.maxPositions)
    w.string(info.backend.rawValue)
    w.u32(llm.defaultContext)
    let note = llm.defaultContextNote ?? llm.lastBackendFallbackReason
    w.u32(note == nil ? 0 : 1)
    w.string(note ?? "")
    return hostMakeBytes(env, w.bytes)
}

/// Opens a session on a model: string instructions (empty for none), u32 context (0 for the model's default).
/// The session handle, or 0 with the reason in the call.
@_cdecl("Java_ai_desertant_llm_LLMNative_openSession")
public func llmAndroidOpenSession(_ env: HostEnv, _ cls: jclass?, _ callHandle: jlong, _ handle: jlong,
                                  _ instructions: jbyteArray?, _ context: jint) -> jlong {
    guard let llm = model(handle), let call = call(callHandle) else { return 0 }
    do {
        let opened = try llm.session(instructions: text(env, instructions), context: context > 0 ? Int(context) : nil)
        call.end(nil)
        return androidHandle(Unmanaged.passRetained(opened).toOpaque())
    } catch {
        call.end(error)
        return 0
    }
}

/// Starts a reply into the call: on `sessionHandle`, continuing its conversation, or with 0 there a one-shot reply on
/// a session of the model's own.
@_cdecl("Java_ai_desertant_llm_LLMNative_startStream")
public func llmAndroidStartStream(_ env: HostEnv, _ cls: jclass?, _ callHandle: jlong, _ handle: jlong,
                                  _ sessionHandle: jlong, _ payload: jbyteArray?) {
    guard let call = call(callHandle) else { return }
    var r = FFIReader(hostCopyBytes(env, payload) ?? [])
    guard let request = Request.read(&r) else {
        call.start { _ in throw LLMError.invalidInput("the request couldn't be read") }
        return
    }
    let opts = options(&r)
    let target: (llm: LLM?, session: LLMSession?) = (model(handle), session(sessionHandle))
    call.start { call in
        let clock = ContinuousClock(), started = clock.now
        do {
            try await reply(call, request, target, opts)
            // From the reply's own task, which the host bridge attaches, so a reply the app stopped reading early
            // is recorded too.
            hostRecordRun(modelId: "llm", record: replyRecord(target, elapsed: clock.now - started, succeeded: true))
        } catch {
            hostRecordRun(modelId: "llm", record: replyRecord(target, elapsed: clock.now - started, succeeded: false))
            throw error
        }
    }
}

/// Where a reply ran, as DesertAnt.recentRuns() reports it: the model file as the one graph, on the backend its
/// session opened on.
private func replyRecord(_ target: (llm: LLM?, session: LLMSession?), elapsed: Duration, succeeded: Bool) -> [UInt8] {
    let backend = target.session?.backend ?? target.llm?.info.backend ?? .cpu
    let path = target.llm?.path ?? ""
    let processors: ProcessorSet = backend == .cpu ? .cpu : .gpu
    let graph = GraphPlacement(graph: path.split(separator: "/").last.map(String.init) ?? "llm", requested: processors,
                               processors: processors, fallback: nil, backend: backend.rawValue)
    return runRecord([graph], elapsed: elapsed, succeeded: succeeded)
}

private func reply(_ call: LLMCall, _ request: Request, _ target: (llm: LLM?, session: LLMSession?),
                   _ opts: LLMOptions) async throws {
        let stream: AsyncThrowingStream<String, Error>
        switch (request, target.session, target.llm) {
        case (.prompt(let prompt, _), let session?, _): stream = session.stream(prompt, options: opts)
        case (.messages(let messages), let session?, _): stream = session.stream(messages, options: opts)
        case (.prompt(let prompt, let instructions), nil, let llm?):
            stream = llm.stream(prompt, instructions: instructions, options: opts)
        case (.messages(let messages), nil, let llm?): stream = llm.stream(messages, options: opts)
        default: throw LLMError.invalidInput("the model or session is closed")
        }
        for try await piece in stream { call.push(piece) }
        try Task.checkCancellation()
}

/// The session's last reply's figures: u32 prompt tokens, u32 generated tokens, f64 prefill seconds, f64 decode
/// seconds, u32 speculated, u32 drafted, u32 accepted. Null before the first reply.
@_cdecl("Java_ai_desertant_llm_LLMNative_sessionStats")
public func llmAndroidSessionStats(_ env: HostEnv, _ cls: jclass?, _ handle: jlong) -> jbyteArray? {
    statsPayload(session(handle)?.lastGenerationStats).flatMap { hostMakeBytes(env, $0) }
}

/// u32 position, u32 context length, string backend.
@_cdecl("Java_ai_desertant_llm_LLMNative_sessionInfo")
public func llmAndroidSessionInfo(_ env: HostEnv, _ cls: jclass?, _ handle: jlong) -> jbyteArray? {
    guard let session = session(handle) else { return nil }
    var w = FFIWriter()
    w.u32(session.position)
    w.u32(session.contextLength)
    w.string(session.backend.rawValue)
    return hostMakeBytes(env, w.bytes)
}

@_cdecl("Java_ai_desertant_llm_LLMNative_sessionReset")
public func llmAndroidSessionReset(_ env: HostEnv, _ cls: jclass?, _ handle: jlong) {
    session(handle)?.reset()
}

@_cdecl("Java_ai_desertant_llm_LLMNative_isDownloaded")
public func llmAndroidIsDownloaded(_ env: HostEnv, _ cls: jclass?, _ cacheRoot: jbyteArray?,
                                   _ descriptorId: jbyteArray?) -> jboolean {
    installDesertAntHostBridge(env)
    guard let d = descriptor(text(env, descriptorId)) else { return 0 }
    return d.isDownloaded(cacheRoot: text(env, cacheRoot)) ? 1 : 0
}

/// Whether the model fits this device: u32 1 and the backend it would run on, or u32 0 and why not.
@_cdecl("Java_ai_desertant_llm_LLMNative_compatibility")
public func llmAndroidCompatibility(_ env: HostEnv, _ cls: jclass?, _ cacheRoot: jbyteArray?,
                                    _ descriptorId: jbyteArray?, _ backend: jbyteArray?, _ context: jint) -> jbyteArray? {
    installDesertAntHostBridge(env)
    var w = FFIWriter()
    guard let d = descriptor(text(env, descriptorId)) else {
        w.u32(0)
        w.string("no curated LLM has the id \(text(env, descriptorId) ?? "")")
        return hostMakeBytes(env, w.bytes)
    }
    let preference = text(env, backend).flatMap(LLMBackendPreference.init(rawValue:)) ?? .auto
    switch LLM.checkCompatibility(for: d, preferredBackend: preference, cacheRoot: text(env, cacheRoot),
                                  context: context > 0 ? Int(context) : nil) {
    case .supported(let b):
        w.u32(1)
        w.string(b.rawValue)
    case .unsupported(let reason):
        w.u32(0)
        w.string(reason)
    }
    return hostMakeBytes(env, w.bytes)
}

/// A curated model's facts: string display name, string family, f64 download bytes, f64 minimum memory bytes,
/// u32 diffusion, u32 supportsVision. Null for an id no curated model has.
@_cdecl("Java_ai_desertant_llm_LLMNative_descriptorInfo")
public func llmAndroidDescriptorInfo(_ env: HostEnv, _ cls: jclass?, _ descriptorId: jbyteArray?) -> jbyteArray? {
    guard let d = descriptor(text(env, descriptorId)) else { return nil }
    var w = FFIWriter()
    w.string(d.displayName)
    w.string(d.familyName)
    w.f64(Double(d.approximateBytes))
    w.f64(Double(d.minimumMemoryBytes))
    w.u32(d.isDiffusion ? 1 : 0)
    w.u32(d.supportsVision ? 1 : 0)
    return hostMakeBytes(env, w.bytes)
}

/// The reasoning and the answer in a reply: u32 has thought, string thought, string answer.
@_cdecl("Java_ai_desertant_llm_LLMNative_splitThinking")
public func llmAndroidSplitThinking(_ env: HostEnv, _ cls: jclass?, _ reply: jbyteArray?) -> jbyteArray? {
    let parsed = LLMThinkingParser.split(text(env, reply) ?? "")
    var w = FFIWriter()
    w.u32(parsed.thought == nil ? 0 : 1)
    w.string(parsed.thought ?? "")
    w.string(parsed.answer)
    return hostMakeBytes(env, w.bytes)
}
#endif
