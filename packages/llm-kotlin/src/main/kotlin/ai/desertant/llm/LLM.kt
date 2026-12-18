package ai.desertant.llm

import ai.desertant.core.NativeHandle
import ai.desertant.core.FfiWriter
import ai.desertant.core.HostBridge
import android.content.Context
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.coroutineScope
import kotlinx.coroutines.delay
import kotlinx.coroutines.flow.Flow
import kotlinx.coroutines.flow.flow
import kotlinx.coroutines.flow.fold
import kotlinx.coroutines.isActive
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext

/**
 * An open-weight LLM on the device's CPU kernels: one-shot replies, streamed text, and multi-turn sessions that keep
 * their KV cache. The Android counterpart of the Swift SDK's `LLM`.
 *
 * ```kotlin
 * val llm = LLM.load(context, LLMDescriptor.gemma4E2B)   // downloads on first use
 * llm.stream("List three advantages of local inference.").collect { print(it) }
 * llm.close()
 * ```
 *
 * Every call that generates text runs off the caller's thread. Cancelling the collecting coroutine stops the reply at
 * the next token. A model is safe to use from several coroutines; replies on it take turns.
 */
class LLM internal constructor(
    handle: Long,
    private val native: LLMNativeApi,
    /** The model file, or the curated model's id. */
    val path: String,
) : AutoCloseable {
    private val model = NativeHandle(handle, { LLMException("this LLM is closed") }, native::destroy)

    /** The model's shape and where it runs. */
    val info: LLMModelInfo by lazy { model.withHandle { LLMModelInfo.read(checkNotNull(native.info(it))) } }

    /**
     * A one-shot reply to [prompt], with optional system [instructions], formatted with the model's chat template.
     *
     * @throws LLMInvalidInputException when the prompt can't be run.
     */
    suspend fun respond(prompt: String, instructions: String? = null, options: LLMOptions = LLMOptions()): String =
        stream(prompt, instructions, options).join()

    /** A one-shot reply to a whole conversation, the last message usually the user's. */
    suspend fun respond(messages: List<LLMMessage>, options: LLMOptions = LLMOptions()): String =
        stream(messages, options).join()

    /** [respond], as text pieces while the model writes them. Cold: each collection generates a new reply. */
    fun stream(prompt: String, instructions: String? = null, options: LLMOptions = LLMOptions()): Flow<String> =
        reply(native, model, null, promptPayload(prompt, instructions, options))

    /** [respond] to a conversation, as text pieces while the model writes them. */
    fun stream(messages: List<LLMMessage>, options: LLMOptions = LLMOptions()): Flow<String> =
        reply(native, model, null, messagesPayload(messages, options))

    /**
     * A conversation that keeps the model's KV cache between turns, so each turn processes only its new text.
     *
     * @param instructions the system prompt for every turn.
     * @param contextLength the most tokens the conversation holds; null for [LLMModelInfo.defaultContext].
     */
    suspend fun session(instructions: String? = null, contextLength: Int? = null): LLMSession {
        // Held outside withContext, which discards its result when the caller is cancelled as it returns: a session
        // opened by then is closed here instead of keeping its KV cache.
        var opened: LLMSession? = null
        try {
            withContext(Dispatchers.IO) {
                NativeCall(native).use { call ->
                    val handle = model.withHandle { m ->
                        call.withHandle { native.openSession(it, m, instructions?.utf8(), contextLength ?: 0) }
                    }
                    if (handle == 0L) throw call.failure() ?: LLMException("the session didn't open")
                    opened = LLMSession(handle, native, model)
                }
            }
            return checkNotNull(opened)
        } catch (e: Throwable) {
            opened?.close()
            throw e
        }
    }

    /**
     * Release the model. A reply under way goes on to its end, and the memory is freed when the last one returns.
     * Sessions opened on the model can't start another turn. Calling this again is a no-op.
     */
    override fun close() = model.close()

    companion object {
        /**
         * Load a curated model, downloading it into the app's cache on first use.
         *
         * @param contextLength the KV-cache window sessions open with; null for the model's default on this device.
         * @param threads CPU threads; 0 lets the kernels choose.
         * @param backend where the model runs; [LLMBackendPreference.AUTO] is the CPU kernels on Android.
         * @param checkHardware refuse a model that doesn't fit this device before downloading it ([checkCompatibility]).
         * @param onProgress the download's progress, about four times a second while it runs.
         * @throws LLMIncompatibleHardwareException when the model doesn't fit this device.
         * @throws LLMDownloadException when the model can't be downloaded.
         */
        suspend fun load(
            context: Context,
            descriptor: LLMDescriptor,
            contextLength: Int? = null,
            threads: Int = 0,
            backend: LLMBackendPreference = LLMBackendPreference.AUTO,
            checkHardware: Boolean = true,
            onProgress: ((LLMDownloadProgress) -> Unit)? = null,
        ): LLM = load(LLMNative, context, descriptor.id, null, null, contextLength, threads, backend, checkHardware, onProgress)

        /**
         * Load an `.antk` file already on the device. The tokenizer is the one inside the file, [tokenizerPath], or a
         * `tokenizer.json` beside the file.
         */
        suspend fun load(
            context: Context,
            path: String,
            tokenizerPath: String? = null,
            contextLength: Int? = null,
            threads: Int = 0,
            backend: LLMBackendPreference = LLMBackendPreference.AUTO,
            checkHardware: Boolean = true,
        ): LLM = load(LLMNative, context, null, path, tokenizerPath, contextLength, threads, backend, checkHardware, null)

        internal suspend fun load(
            native: LLMNativeApi,
            context: Context?,
            descriptorId: String?,
            path: String?,
            tokenizerPath: String?,
            contextLength: Int?,
            threads: Int,
            backend: LLMBackendPreference,
            checkHardware: Boolean,
            onProgress: ((LLMDownloadProgress) -> Unit)?,
        ): LLM = coroutineScope {
            native.ensureLoaded()
            val cacheRoot = context?.let { HostBridge.attach(it); it.cacheDir.absolutePath }
            NativeCall(native).use { call ->
                call.withHandle {
                    native.startLoad(it, cacheRoot?.utf8(), descriptorId?.utf8(), path?.utf8(), tokenizerPath?.utf8(),
                        contextLength ?: 0, threads, backend.raw.utf8(), checkHardware)
                }
                val reporter = onProgress?.let { report ->
                    launch {
                        while (isActive) {
                            call.progress()?.let(report)
                            delay(250)
                        }
                    }
                }
                try {
                    while (call.next() != null) continue
                } finally {
                    reporter?.cancel()
                }
                call.failure()?.let { throw it }
                val handle = call.withHandle(native::take)
                if (handle == 0L) throw LLMLoadException("the model didn't load")
                val llm = LLM(handle, native, path ?: descriptorId ?: "")
                try {
                    // The last poll can miss the end of a download: report it whole. A cached model reports nothing.
                    onProgress?.let { report ->
                        call.progress()?.takeIf { it.totalBytes > 0 }?.let { report(LLMDownloadProgress(it.totalBytes, it.totalBytes)) }
                    }
                } catch (e: Throwable) {
                    llm.close()
                    throw e
                }
                llm
            }
        }

        /**
         * Whether a curated model is in the app's cache, so it loads with no network. Runs on the IO dispatcher: the
         * first check after a file changes hashes it again.
         */
        suspend fun isDownloaded(context: Context, descriptor: LLMDescriptor): Boolean = withContext(Dispatchers.IO) {
            LLMNative.ensureLoaded()
            HostBridge.attach(context)
            LLMNative.isDownloaded(context.cacheDir.absolutePath.utf8(), descriptor.id.utf8())
        }

        /**
         * Whether a curated model fits this device: its memory, its free storage for the download, and the backend.
         * Runs on the IO dispatcher, since it checks the cache too. The models that fit a device with 8GB of memory are Gemma 4 E2B and E4B, Qwen3.5 4B and Ministral 3 3B;
         * the larger ones are refused with the reason.
         */
        suspend fun checkCompatibility(
            context: Context,
            descriptor: LLMDescriptor,
            backend: LLMBackendPreference = LLMBackendPreference.AUTO,
            contextLength: Int? = null,
        ): LLMCompatibility = withContext(Dispatchers.IO) {
            LLMNative.ensureLoaded()
            HostBridge.attach(context)
            val bytes = LLMNative.compatibility(context.cacheDir.absolutePath.utf8(), descriptor.id.utf8(),
                backend.raw.utf8(), contextLength ?: 0)
            LLMCompatibility.read(checkNotNull(bytes))
        }
    }
}

/** Request payload kind 0: a prompt and its optional instructions, then the options. */
internal fun promptPayload(prompt: String, instructions: String?, options: LLMOptions): ByteArray {
    val w = FfiWriter().int(0).string(prompt).int(if (instructions == null) 0 else 1).string(instructions ?: "")
    return options.write(w).done()
}

/** Request payload kind 1: each message's role and content, then the options. */
internal fun messagesPayload(messages: List<LLMMessage>, options: LLMOptions): ByteArray {
    val w = FfiWriter().int(1).int(messages.size)
    for (m in messages) w.string(m.role.raw).string(m.content)
    return options.write(w).done()
}

/** One reply on [model] (and [session], when it continues one), as the pieces the native side streams. */
internal fun reply(native: LLMNativeApi, model: NativeHandle, session: NativeHandle?, payload: ByteArray): Flow<String> =
    flow {
        NativeCall(native).use { call ->
            model.withHandle { m ->
                val start = { s: Long -> call.withHandle { native.startStream(it, m, s, payload) } }
                if (session == null) start(0L) else session.withHandle(start)
            }
            while (true) emit(call.next() ?: break)
            call.failure()?.let { throw it }
        }
    }

internal suspend fun Flow<String>.join(): String = fold(StringBuilder()) { text, piece -> text.append(piece) }.toString()
