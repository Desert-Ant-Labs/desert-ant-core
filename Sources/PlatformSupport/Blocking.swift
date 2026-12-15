#if !os(WASI)
import Dispatch

private final class BlockingBox<Value: Sendable>: @unchecked Sendable {
    var value: Value?
}

/// Hands one non-Sendable value to the operation `blockingValue` runs.
///
/// The unchecked claim is true because of what `blockingValue` does: the calling
/// thread blocks until the operation finishes, so the value is touched by exactly
/// one thread at a time. A model is not Sendable (an Ant Kernels runner runs one
/// call at a time, which is why Clear pools sessions), and two host threads calling
/// one handle concurrently is the host's contract to avoid. Keeping the assertion
/// here means no FFI entry point has to make it.
private struct Transferred<Value>: @unchecked Sendable {
    let value: Value
}

/// Run an async operation to completion while blocking the current host worker
/// thread, handing it `input`. Use this only at synchronous FFI boundaries, never
/// on an app's main thread.
public func blockingValue<Value: Sendable, Input>(
    with input: Input,
    _ operation: @escaping @Sendable (Input) async -> Value
) -> Value {
    let transferred = Transferred(value: input)
    return blockingValue { await operation(transferred.value) }
}

/// `blockingValue(with:_:)`, handing `started` the task that runs `operation`
/// before this thread waits on it, so another thread can cancel it.
public func blockingValue<Value: Sendable, Input>(
    with input: Input,
    started: (Task<Void, Never>) -> Void,
    _ operation: @escaping @Sendable (Input) async -> Value
) -> Value {
    let transferred = Transferred(value: input)
    return blockingValue(started: started) { await operation(transferred.value) }
}

/// Run an async operation to completion while blocking the current host worker
/// thread. Use this only at synchronous FFI boundaries, never on an app's main
/// thread.
public func blockingValue<Value: Sendable>(
    _ operation: @escaping @Sendable () async -> Value
) -> Value {
    blockingValue(started: { _ in }, operation)
}

/// `blockingValue`, handing `started` the task that runs `operation` before this
/// thread waits on it, so another thread can cancel it.
public func blockingValue<Value: Sendable>(
    started: (Task<Void, Never>) -> Void,
    _ operation: @escaping @Sendable () async -> Value
) -> Value {
    let semaphore = DispatchSemaphore(value: 0)
    let box = BlockingBox<Value>()
    let task = Task.detached {
        box.value = await operation()
        semaphore.signal()
    }
    started(task)
    semaphore.wait()
    return box.value!
}
#endif
