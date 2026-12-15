package ai.desertant.core

import android.content.ComponentCallbacks2
import android.content.Context
import android.content.res.Configuration
import java.lang.ref.WeakReference
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.asExecutor
import kotlinx.coroutines.suspendCancellableCoroutine
import kotlinx.coroutines.withContext

/**
 * A model loaded through the shared native core, behind its opaque handle: the
 * Android counterpart of the Swift SDK's `LoadedModel` and the JS SDK's. A model
 * SDK keeps only its public API and its payload schemas.
 *
 * The handle is a retained pointer, so releasing it twice over-releases the
 * model and using it after release dereferences freed memory, both easy to hit
 * with `use { }` plus a defensive `close()`; this class guards both.
 *
 * ```kotlin
 * class Emo(context: Context, directory: String? = null) : AutoCloseable {
 *     private val model = LoadedModel(MODEL_ID, "Emo", context, directory, ::EmoException, EmoNative)
 *
 *     suspend fun suggestions(text: String, limit: Int = 3): List<EmoSuggestion> {
 *         return model.run(text, FfiWriter().int(limit).done()) { r ->
 *             List(r.int()) { EmoSuggestion(r.string(), r.double()) }
 *         }
 *     }
 *
 *     override fun close() = model.close()
 * }
 * ```
 *
 * @param modelId the catalog id (`"emo"`, `"redact"`, ...), which is how the
 *   model-agnostic native ABI is asked for this model.
 * @param name the public SDK name, used in its existing creation/closed errors.
 * @param context the base of the managed model cache (its cache dir), and the
 *   source of the app identity and license store ([HostBridge.attach]).
 * @param directory the model's home. Files already there are adopted (so an app
 *   that ships the model points at the folder it unpacked it into), otherwise
 *   the model is downloaded into it. Null uses the managed cache.
 * @param fail builds the SDK's own exception type, so callers keep catching
 *   `EmoException` / `RedactException` rather than something generic.
 * @param native the model package's JNI bridge. Each model has its own native
 *   library.
 * @param computeUnits the hardware the model may run on. A model whose bridge
 *   doesn't take them loads as with [ComputeUnits.ALL].
 */
class LoadedModel internal constructor(
    modelId: String,
    private val name: String,
    cacheRoot: String,
    directory: String?,
    private val fail: (String) -> Exception,
    private val native: NativeModelApi,
    computeUnits: ComputeUnits = ComputeUnits.ALL,
    private val failure: ((ModelFailure) -> Exception)? = null,
) : AutoCloseable {
    private val handle: Long

    /** Guards the fields below. Held only briefly: never across a native run. */
    private val state = Any()
    private var closed = false
    private var destroyed = false
    /** Native calls under way, which close() lets finish before it releases the handle. */
    private var inFlight = 0
    /** Runs started on the handle (the native side counts them the same way), and the one under way. */
    private var runs = 0L
    private var current: Call? = null

    /** Serializes the native calls on the one handle, as the native model expects. */
    private val gate = Any()

    /** Registered with the app while the model is open; unregistered by close(). */
    private var memoryCallbacks: MemoryCallbacks? = null

    constructor(
        modelId: String,
        name: String,
        context: Context,
        directory: String? = null,
        fail: (String) -> Exception,
        native: NativeModelApi,
    ) : this(modelId, name, context, directory, fail, native, null)

    /**
     * @param failure builds the SDK's exception for a failure the native layer
     *   explains ([NativeModelApi.lastFailure]): a missing model folder, bad
     *   input, a model version that isn't available. Null uses [fail] with the
     *   operation's message.
     */
    constructor(
        modelId: String,
        name: String,
        context: Context,
        directory: String? = null,
        fail: (String) -> Exception,
        native: NativeModelApi,
        failure: ((ModelFailure) -> Exception)?,
    ) : this(modelId, name, context, directory, fail, native, failure, ComputeUnits.ALL)

    /** @param computeUnits the hardware the model may run on. */
    constructor(
        modelId: String,
        name: String,
        context: Context,
        directory: String? = null,
        fail: (String) -> Exception,
        native: NativeModelApi,
        failure: ((ModelFailure) -> Exception)?,
        computeUnits: ComputeUnits,
    ) : this(
        modelId,
        name,
        // Attach here, in the delegation's arguments, so it runs before the
        // primary constructor's init creates the native handle.
        context.also(HostBridge::attach).cacheDir.absolutePath,
        directory,
        fail,
        native,
        computeUnits,
        failure,
    ) {
        val app = context.applicationContext ?: context
        val callbacks = MemoryCallbacks(this, app)
        app.registerComponentCallbacks(callbacks)
        memoryCallbacks = callbacks
    }

    init {
        // The model bridge verifies the Kotlin and JNI versions before a handle exists.
        native.ensureLoaded()
        // Construction is cheap: the native side is lazy, so nothing is
        // downloaded or loaded until download() or the first run().
        val id = modelId.toByteArray(Charsets.UTF_8)
        val root = cacheRoot.toByteArray(Charsets.UTF_8)
        val dir = directory?.toByteArray(Charsets.UTF_8)
        // The default keeps the original entry point, which every model's bridge has.
        handle = if (computeUnits == ComputeUnits.ALL) {
            native.create(id, root, dir)
        } else {
            native.createWithComputeUnits(id, root, dir, computeUnits.nativeValue)
        }
        if (handle == 0L) throw fail("failed to create $name")
    }

    /** One run: its number once it starts, and whether its caller gave up on it. */
    private class Call {
        var run = 0L
        var abandoned = false
    }

    /**
     * Use the handle for one native operation. The retained pointer stays valid
     * until every operation under way returns, even when close() comes first,
     * so another thread can never destroy it while it is in use. Operations take
     * turns on the handle.
     */
    private inline fun <T> withHandle(operation: (Long) -> T): T {
        synchronized(state) {
            if (closed) throw fail("this $name is closed")
            inFlight += 1
        }
        try {
            return synchronized(gate) {
                if (synchronized(state) { closed }) throw fail("this $name is closed")
                operation(handle)
            }
        } finally {
            val destroy = synchronized(state) {
                inFlight -= 1
                (closed && inFlight == 0 && !destroyed).also { if (it) destroyed = true }
            }
            if (destroy) native.destroy(handle)
        }
    }

    /** The SDK's exception for the native layer's last failure, or [fail] with [message] when it gave no reason. */
    private fun failed(message: String): Exception {
        val reason = native.lastFailure(handle)?.let(ModelFailure::read)
        return when {
            reason == null -> fail(message)
            reason.kind == ModelFailure.Kind.CANCELLED -> CancellationException(reason.message)
            failure != null -> failure.invoke(reason)
            else -> fail(if (reason.message.isEmpty()) message else "$message: ${reason.message}")
        }
    }

    /** Whether the model is usable with no network. */
    fun isDownloaded(): Boolean = withHandle { native.isDownloaded(it) != 0 }

    /**
     * Fetch and load the model ahead of time so the first [run] is instant. A
     * no-op once available (see [isDownloaded]). Blocking work runs on the IO
     * dispatcher.
     */
    suspend fun download(): Unit = withContext(Dispatchers.IO) {
        withHandle { if (native.download(it) != 0) throw failed("model download failed") }
    }

    /**
     * Run the model over its own [input] payload with its own [options] payload
     * (null for its defaults), then [decode] the model's result payload. Both
     * inference and decoding run on the default dispatcher.
     *
     * Cancelling the calling coroutine stops the run at the model's next
     * cancellation point and throws [CancellationException] at once, without
     * waiting for the native side to get there.
     *
     * All three payloads are the model's own, so nothing here knows what kind of
     * input the model takes: an SDK writes text, audio samples, or video frames
     * with [FfiWriter] the same way it already writes its options.
     */
    suspend fun <Result> run(
        input: ByteArray,
        options: ByteArray? = null,
        failureMessage: String = "model run failed",
        decode: (FfiReader) -> Result,
    ): Result {
        val call = Call()
        val bytes = suspendCancellableCoroutine { continuation ->
            continuation.invokeOnCancellation { cancel(call) }
            Dispatchers.Default.asExecutor().execute {
                continuation.resumeWith(runCatching { runNative(call, input, options, failureMessage) })
            }
        }
        // Decode here too, rather than returning to a possibly-main caller with
        // the model's binary result still to process.
        return withContext(Dispatchers.Default) { decode(FfiReader(bytes)) }
    }

    private fun runNative(call: Call, input: ByteArray, options: ByteArray?, failureMessage: String): ByteArray =
        withHandle {
            // Checked under the same lock that registers the run, so a close() either comes first and the run
            // never starts, or comes after and finds it in `current` to cancel. The check in withHandle alone
            // left a gap between the two where close() saw no run and the native one then ran to completion.
            synchronized(state) {
                if (closed) throw fail("this $name is closed")
                if (call.abandoned) throw CancellationException("cancelled")
                runs += 1
                call.run = runs
                current = call
            }
            try {
                native.run(it, input, options) ?: throw failed(failureMessage)
            } finally {
                synchronized(state) { current = null }
            }
        }

    /**
     * The system is low on memory: the native model releases what it can load again later, such as a GPU's buffers,
     * and runs on what stays. Doesn't wait for a run under way, which goes on; a closed model ignores it.
     */
    fun memoryWarning() {
        synchronized(state) {
            if (closed) return
            inFlight += 1
        }
        try {
            native.memoryWarning(handle)
        } finally {
            val destroy = synchronized(state) {
                inFlight -= 1
                (closed && inFlight == 0 && !destroyed).also { if (it) destroyed = true }
            }
            if (destroy) native.destroy(handle)
        }
    }

    /**
     * The app's memory callbacks for one model, holding it weakly, so an app that never closes the model doesn't keep
     * it alive through them.
     */
    internal class MemoryCallbacks(model: LoadedModel, private val app: Context) : ComponentCallbacks2 {
        private val model = WeakReference(model)

        override fun onTrimMemory(level: Int) {
            if (!releases(level)) return
            val m = model.get()
            if (m == null) app.unregisterComponentCallbacks(this) else m.memoryWarning()
        }

        @Deprecated("Deprecated in Java")
        @Suppress("DEPRECATION")
        override fun onLowMemory() = onTrimMemory(ComponentCallbacks2.TRIM_MEMORY_COMPLETE)

        override fun onConfigurationChanged(newConfig: Configuration) {}

        fun unregister() = app.unregisterComponentCallbacks(this)

        companion object {
            /**
             * Whether [level] asks for memory back: running low or worse while in the foreground, and every level from
             * the UI being hidden on, the only ones Android 14 and later still send.
             */
            @Suppress("DEPRECATION")
            fun releases(level: Int): Boolean = level >= ComponentCallbacks2.TRIM_MEMORY_RUNNING_LOW
        }
    }

    /** Stop [call]: before it starts, it never does; under way, the native side stops it. */
    private fun cancel(call: Call) = synchronized(state) {
        call.abandoned = true
        if (current === call && !destroyed) native.cancel(handle, call.run)
    }

    /**
     * Release the native model. It is unusable afterwards, and calling this again
     * is a no-op. A run under way is cancelled and its caller gets
     * [CancellationException]. Returns at once: the handle is released when the
     * last native call on it returns.
     */
    override fun close() {
        val destroy = synchronized(state) {
            if (closed) return
            closed = true
            memoryCallbacks?.unregister()
            memoryCallbacks = null
            current?.let { native.cancel(handle, it.run) }
            (inFlight == 0).also { if (it) destroyed = true }
        }
        if (destroy) native.destroy(handle)
    }
}

/**
 * Why a native run or download failed, as the native layer explains it: what an
 * SDK maps to its own exception types.
 */
class ModelFailure(val kind: Kind, val message: String) {
    enum class Kind {
        FAILED,
        /** The run was cancelled. */
        CANCELLED,
        /** The model folder is missing, or holds files that aren't this model's. */
        INVALID_MODEL,
        /** The input can't be run, such as empty audio. */
        INVALID_INPUT,
        /** The model version the SDK asks for isn't available to download. */
        MODEL_UNAVAILABLE,
        /** The model couldn't be downloaded: no network, or the server failed. */
        UNREACHABLE,
        /** The model's runtime can't run on this device, such as a CPU the Ant Kernels' self-test fails on. */
        UNSUPPORTED,
    }

    internal companion object {
        /** The native payload: a u32 kind, then the message. An unknown kind reads as [Kind.FAILED]. */
        fun read(bytes: ByteArray): ModelFailure {
            val r = FfiReader(bytes)
            val kind = Kind.entries.getOrElse(r.int()) { Kind.FAILED }
            return ModelFailure(kind, r.string())
        }
    }
}

/** The native operations supplied by one model SDK. Tests provide a fake, while
 * production implementations bind that model's uniquely named JNI library. */
interface NativeModelApi {
    fun ensureLoaded()
    fun create(modelId: ByteArray, cacheRoot: ByteArray?, directory: ByteArray?): Long

    /** [create], on the compute units numbered [computeUnits] ([ComputeUnits.nativeValue]). A bridge without it ignores them. */
    fun createWithComputeUnits(modelId: ByteArray, cacheRoot: ByteArray?, directory: ByteArray?, computeUnits: Int): Long =
        create(modelId, cacheRoot, directory)
    fun destroy(handle: Long)
    fun isDownloaded(handle: Long): Int
    fun download(handle: Long): Int
    fun run(handle: Long, input: ByteArray, options: ByteArray?): ByteArray?

    /** Stop run [run] of [handle], counting the handle's runs from 1. A bridge without it can't cancel. */
    fun cancel(handle: Long, run: Long) {}

    /** Why the handle's last run or download failed ([ModelFailure.read]), or null. */
    fun lastFailure(handle: Long): ByteArray? = null

    /** The system is low on memory: the model releases what it can load again. A bridge without it releases nothing. */
    fun memoryWarning(handle: Long) {}
}
