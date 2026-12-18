package ai.desertant.core

/**
 * A retained native pointer, released once and never while a native call is using it: the ownership rules every
 * model SDK shares ([LoadedModel] for the specialist models, `ai.desertant:llm` for its models and sessions).
 *
 * [close] marks the handle closed and the last call to return releases it. So `use { }` plus a defensive `close()`
 * releases it once, and a close from another thread never frees memory a call is still using. A call that starts
 * after close throws [closedError].
 *
 * @param release frees the native pointer, such as the model bridge's `destroy`.
 */
class NativeHandle(
    val handle: Long,
    private val closedError: () -> Exception,
    private val release: (Long) -> Unit,
) : AutoCloseable {
    private val lock = Any()
    private var closed = false
    private var released = false
    private var inFlight = 0

    val isClosed: Boolean get() = synchronized(lock) { closed }

    /** Use the pointer for one native call. It stays valid until the call returns, even when [close] comes first. */
    fun <T> withHandle(operation: (Long) -> T): T {
        synchronized(lock) {
            if (closed) throw closedError()
            inFlight += 1
        }
        try {
            return operation(handle)
        } finally {
            val free = synchronized(lock) {
                inFlight -= 1
                (closed && inFlight == 0 && !released).also { if (it) released = true }
            }
            if (free) release(handle)
        }
    }

    /**
     * Run [block] under the handle's lock, with whether it is closed, for state that has to change in step with
     * closing: a caller registers a run here, and [close]'s `onClose` finds it to cancel. Keep [block] short; it
     * mustn't make a blocking native call.
     */
    fun <T> locked(block: (closed: Boolean) -> T): T = synchronized(lock) { block(closed) }

    /** [close], running [onClose] under the handle's lock first, once. */
    fun close(onClose: () -> Unit) {
        val free = synchronized(lock) {
            if (closed) return
            closed = true
            onClose()
            (inFlight == 0 && !released).also { if (it) released = true }
        }
        if (free) release(handle)
    }

    override fun close() = close {}
}
