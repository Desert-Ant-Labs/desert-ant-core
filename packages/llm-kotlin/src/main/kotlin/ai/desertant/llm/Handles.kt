package ai.desertant.llm

import ai.desertant.core.FfiReader
import ai.desertant.core.NativeHandle
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.asExecutor
import kotlinx.coroutines.suspendCancellableCoroutine

/**
 * One long native operation (a load or a reply) that a background task fills in. [next] waits for its next text piece
 * off the caller's thread, and cancelling the waiting coroutine stops the operation.
 */
internal class NativeCall(private val native: LLMNativeApi) : AutoCloseable {
    private val call = NativeHandle(native.newCall(), { CancellationException("cancelled") }, native::freeCall)

    fun <T> withHandle(operation: (Long) -> T): T = call.withHandle(operation)

    fun cancel() {
        if (!call.isClosed) runCatching { call.withHandle(native::cancel) }
    }

    /** The next piece, or null once the operation is over. */
    suspend fun next(): String? = suspendCancellableCoroutine { continuation ->
        continuation.invokeOnCancellation { cancel() }
        Dispatchers.IO.asExecutor().execute {
            continuation.resumeWith(runCatching { call.withHandle(native::next)?.toString(Charsets.UTF_8) })
        }
    }

    /** Why the operation failed, or null when it didn't. */
    fun failure(): LLMException? = call.withHandle(native::failure)?.let(LLMException::read)

    fun progress(): LLMDownloadProgress? = call.withHandle(native::progress)?.let { bytes ->
        val r = FfiReader(bytes)
        LLMDownloadProgress(r.double().toLong(), r.double().toLong())
    }

    override fun close() {
        cancel()
        call.close()
    }
}
