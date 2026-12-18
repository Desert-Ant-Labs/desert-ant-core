#if !os(WASI)
import CStrings
import DesertAnt
import Dispatch

private final class NativeHandle: @unchecked Sendable {
    let model: any BoundModel
    /// The catalog id the host created it with, which names its run records.
    let id: String
    /// Guards the run bookkeeping below, which the host's cancel reaches from another thread.
    private let lock = DispatchSemaphore(value: 1)
    /// Runs begun on this handle, so the host can name the one it cancels.
    private var runs: Int64 = 0
    private var running: Task<Void, Never>?
    /// A run cancelled before its task started.
    private var cancelledRun: Int64 = 0
    /// Why the last run or download failed.
    private var failure: ModelFailure?

    init(_ model: any BoundModel, id: String) {
        self.model = model
        self.id = id
    }

    private func locked<T>(_ body: () -> T) -> T {
        lock.wait()
        defer { lock.signal() }
        return body()
    }

    /// The next run's number, and whether the host already cancelled it.
    func begin() -> (run: Int64, cancelled: Bool) {
        locked {
            runs += 1
            failure = nil
            return (runs, cancelledRun == runs)
        }
    }

    func started(_ task: Task<Void, Never>, run: Int64) {
        locked {
            running = task
            if cancelledRun == run { task.cancel() }
        }
    }

    func finish(_ outcome: ModelFailure?) {
        locked {
            running = nil
            failure = outcome
        }
    }

    /// Cancel run `run`: the one in flight, or the next to begin when it hasn't yet. A run already over is left alone,
    /// and so is every later one.
    func cancel(run: Int64) {
        locked {
            guard run >= runs else { return }
            cancelledRun = run
            if run == runs { running?.cancel() }
        }
    }

    var lastFailure: ModelFailure? { locked { failure } }
}

/// The kind of failure `error` is: the model's own reading first, then cancellation and the model store's errors.
func modelFailure(_ error: any Error, model: any BoundModel) -> ModelFailure {
    if let failure = error as? ModelFailure { return failure }
    if let failure = model.failure(for: error) { return failure }
    if error is CancellationError { return ModelFailure(.cancelled, "cancelled") }
    if let store = error as? ModelStoreError {
        switch store {
        case .notInRepo, .unsupportedPlatform: return ModelFailure(.modelUnavailable, store.description)
        case .localFileMissing, .pinMismatch: return ModelFailure(.invalidModel, store.description)
        case .unreachable: return ModelFailure(.unreachable, store.description)
        default: return ModelFailure(.failed, store.description)
        }
    }
    return ModelFailure(.failed, "\(error)")
}

private func nativeHandle(_ handle: UnsafeMutableRawPointer?) -> NativeHandle? {
    guard let handle else { return nil }
    return Unmanaged<NativeHandle>.fromOpaque(handle).takeUnretainedValue()
}

private func model(_ handle: UnsafeMutableRawPointer?) -> (any BoundModel)? {
    nativeHandle(handle)?.model
}

private func string(_ pointer: UnsafePointer<CChar>?) -> String? {
    pointer.map(decodeCString)
}

public func nativeCreate(
    binding: any ModelBinding.Type,
    modelId: UnsafePointer<CChar>?,
    cacheRoot: UnsafePointer<CChar>?,
    directory: UnsafePointer<CChar>?
) -> UnsafeMutableRawPointer? {
    nativeCreate(binding: binding, modelId: modelId, cacheRoot: cacheRoot, directory: directory, computeUnits: .all)
}

/// `nativeCreate`, with the compute units the host picked. The model and its variants take them when its binding is
/// a `ComputeUnitsBinding`; a model without one loads as with `.all`.
public func nativeCreate(
    binding: any ModelBinding.Type,
    modelId: UnsafePointer<CChar>?,
    cacheRoot: UnsafePointer<CChar>?,
    directory: UnsafePointer<CChar>?,
    computeUnits: ComputeUnits
) -> UnsafeMutableRawPointer? {
    let id = string(modelId)
    let instance: (any BoundModel)?
    if let units = binding as? any ComputeUnitsBinding.Type {
        instance = units.make(id: id, cacheRoot: string(cacheRoot), directory: string(directory), computeUnits: computeUnits)
    } else {
        instance = binding.make(id: id, cacheRoot: string(cacheRoot), directory: string(directory))
    }
    guard let instance else { return nil }
    return Unmanaged.passRetained(NativeHandle(instance, id: id ?? "")).toOpaque()
}

public func nativeIsDownloaded(_ handle: UnsafeMutableRawPointer?) -> Int32 {
    (model(handle)?.isDownloaded() ?? false) ? 1 : 0
}

public func nativeDownload(_ handle: UnsafeMutableRawPointer?) -> Int32 {
    guard let bound = nativeHandle(handle) else { return -1 }
    let failure: ModelFailure? = blockingValue(with: bound.model) { model in
        do {
            try await model.download(progress: { _ in })
            return nil
        } catch { return modelFailure(error, model: model) }
    }
    bound.finish(failure)
    return failure == nil ? 0 : -1
}

/// Cancel run `run` of this handle (the host counts its runs from 1): the run stops at its next cancellation check and
/// returns no payload, its failure `cancelled`. A run already over is left alone.
public func nativeCancel(_ handle: UnsafeMutableRawPointer?, run: Int64) {
    nativeHandle(handle)?.cancel(run: run)
}

/// The system is low on memory: the handle's model releases what it can load again (`BoundModel.memoryWarning`).
public func nativeMemoryWarning(_ handle: UnsafeMutableRawPointer?) {
    model(handle)?.memoryWarning()
}

/// Why the handle's last run or download failed: a `u32` kind (`ModelFailure.Kind`) and the message, or nil when it
/// didn't fail.
public func nativeLastFailure(_ handle: UnsafeMutableRawPointer?) -> [UInt8]? {
    guard let failure = nativeHandle(handle)?.lastFailure else { return nil }
    var writer = FFIWriter()
    writer.u32(Int(failure.kind.rawValue))
    writer.string(failure.message)
    return writer.bytes
}

/// Run the model over its own input and options payloads (see `ModelBinding`),
/// returning its own result payload. One entry for every modality: what the input
/// bytes mean is the model's business, so a new kind of model adds no symbol here.
public func nativeRun(
    _ handle: UnsafeMutableRawPointer?,
    input: UnsafePointer<UInt8>?,
    inputLen: Int32,
    options: UnsafePointer<UInt8>?,
    optionsLen: Int32,
    deviceId: UnsafePointer<CChar>?
) -> UnsafeMutablePointer<CChar>? {
    guard let bound = nativeHandle(handle) else { return nil }
    let inputReader = FFIReader(input, inputLen)
    let optionsReader = FFIReader(options, optionsLen)
    let device = string(deviceId)
    // The graphs each call ran and where (DesertAnt.recentRuns()): kept by the
    // Kotlin host on Android when it is new enough to take them, and here,
    // behind dal_recent_runs, everywhere else.
    #if os(Android)
    let recorder = hostRecordsRuns ? RunRecorder() : nil
    #else
    let recorder: RunRecorder? = RunRecorder()
    #endif
    let clock = ContinuousClock()
    let started = clock.now
    let (run, cancelled) = bound.begin()
    let outcome: Result<[UInt8], ModelFailure> = cancelled ? .failure(ModelFailure(.cancelled, "cancelled"))
        : blockingValue(with: bound.model, started: { bound.started($0, run: run) }) { model in
            await InferenceContext.$deviceId.withValue(device) {
                await InferenceContext.$runRecorder.withValue(recorder) {
                    do {
                        return .success(try await model.runThrowing(input: inputReader, options: optionsReader))
                    } catch {
                        return .failure(modelFailure(error, model: model))
                    }
                }
            }
        }
    let payload = try? outcome.get()
    if case .failure(let failure) = outcome { bound.finish(failure) } else { bound.finish(nil) }
    if let recorder {
        let record = runRecord(recorder.recorded, elapsed: clock.now - started, succeeded: payload != nil)
        #if os(Android)
        hostRecordRun(modelId: bound.id, record: record)
        #else
        RunHistory.shared.append(modelId: bound.id, record: record)
        #endif
    }
    return payload.flatMap(ffiEmit)
}

/// A call's record as the host reads it (DesertAntNative.recordRun): a format
/// version, whether the call succeeded, its wall time in milliseconds, then
/// each graph's name, requested and used processor bits, and fallback code.
public func runRecord(_ graphs: [GraphPlacement], elapsed: Duration, succeeded: Bool) -> [UInt8] {
    var writer = FFIWriter()
    writer.u32(1)
    writer.u32(succeeded ? 1 : 0)
    let (seconds, attoseconds) = elapsed.components
    writer.f64(Double(seconds) * 1000 + Double(attoseconds) / 1e15)
    writer.u32(graphs.count)
    for graph in graphs {
        writer.string(graph.graph)
        writer.u32(Int(graph.requested.rawValue))
        writer.u32(Int(graph.processors.rawValue))
        writer.u32(Int(graph.fallback?.rawValue ?? 0))
    }
    return writer.bytes
}

/// The last calls of every model in this process, oldest first, as `runRecord`s: the Node host's
/// `DesertAnt.recentRuns()`, as Kotlin's RunHistory keeps them on Android. In memory only.
final class RunHistory: @unchecked Sendable {
    static let shared = RunHistory()
    static let capacity = 256
    private let lock = DispatchSemaphore(value: 1)
    private var records: [(modelId: String, record: [UInt8])] = []

    func append(modelId: String, record: [UInt8]) {
        lock.wait()
        defer { lock.signal() }
        records.append((modelId, record))
        if records.count > Self.capacity { records.removeFirst(records.count - Self.capacity) }
    }

    /// `u32` count, then each record's model id and its `runRecord` bytes, oldest first; one model's when `modelId` is given.
    func payload(modelId: String?) -> [UInt8] {
        lock.wait()
        let kept = records.filter { modelId == nil || $0.modelId == modelId }
        lock.signal()
        var writer = FFIWriter()
        writer.u32(kept.count)
        for entry in kept {
            writer.string(entry.modelId)
            writer.raw(entry.record)
        }
        return writer.bytes
    }

    func clear() {
        lock.wait()
        records.removeAll()
        lock.signal()
    }
}

/// The C ABI's `dal_recent_runs`: ``RunHistory``'s payload.
public func nativeRecentRuns(_ modelId: UnsafePointer<CChar>?) -> UnsafeMutablePointer<CChar>? {
    ffiEmit(RunHistory.shared.payload(modelId: string(modelId)))
}

/// The C ABI's `dal_clear_recent_runs`.
public func nativeClearRecentRuns() {
    RunHistory.shared.clear()
}

/// Block until the license requests in flight finish. The C ABI's
/// `dal_flush_licenses`, behind the SDKs' `flushLicenses()`. False when device licenses are left.
@discardableResult
public func nativeFlushLicenses() -> Bool {
    blockingValue { await LicenseFlush.shared.flushAndWait() }
}

public func nativeDestroy(_ handle: UnsafeMutableRawPointer?) {
    guard let handle else { return }
    Unmanaged<NativeHandle>.fromOpaque(handle).release()
}

public typealias HostLog = @convention(c) (Int32, UnsafePointer<CChar>?, UnsafePointer<CChar>?) -> Void

private let hostLogLock = DispatchSemaphore(value: 1)
private nonisolated(unsafe) var hostLogCalls: Int32 = 0

public func nativeSetLogLevel(_ level: Int32) -> Int32 {
    guard let level = LogLevel(rawValue: Int(level)) else { return -1 }
    Log.level = level
    return 0
}

// Removal is refused while a call is in flight and returns that count, so an
// exiting host can drain them first (a koffi callback from a core thread waits
// for the host's event loop).
public func nativeSetLogger(_ log: HostLog?) -> Int32 {
    hostLogLock.wait()
    defer { hostLogLock.signal() }
    if log == nil, hostLogCalls > 0 { return hostLogCalls }
    guard let log else {
        Log.handler = nil
        return 0
    }
    Log.handler = { level, source, message in
        hostLogLock.wait()
        hostLogCalls += 1
        hostLogLock.signal()
        defer {
            hostLogLock.wait()
            hostLogCalls -= 1
            hostLogLock.signal()
        }
        source.withCString { source in
            message.withCString { message in
                log(Int32(level.rawValue), source, message)
            }
        }
    }
    return 0
}

public func nativeBufferFree(_ pointer: UnsafeMutablePointer<CChar>?) {
    ffiFree(pointer)
}
#endif
