package ai.desertant.llm

import ai.desertant.core.NativeLibraries

/** JNI text payloads use UTF-8. */
internal interface LLMNativeApi {
    fun ensureLoaded()

    fun newCall(): Long
    fun freeCall(call: Long)
    fun cancel(call: Long)
    fun next(call: Long): ByteArray?
    fun failure(call: Long): ByteArray?
    fun progress(call: Long): ByteArray?
    fun take(call: Long): Long

    fun startLoad(
        call: Long,
        cacheRoot: ByteArray?,
        descriptorId: ByteArray?,
        path: ByteArray?,
        tokenizerPath: ByteArray?,
        context: Int,
        threads: Int,
        backend: ByteArray?,
        checkHardware: Boolean,
    )
    fun destroy(handle: Long)
    fun info(handle: Long): ByteArray?
    fun openSession(call: Long, handle: Long, instructions: ByteArray?, context: Int): Long
    fun startStream(call: Long, handle: Long, session: Long, payload: ByteArray)
    fun sessionStats(session: Long): ByteArray?
    fun sessionInfo(session: Long): ByteArray?
    fun sessionReset(session: Long)

    fun isDownloaded(cacheRoot: ByteArray?, descriptorId: ByteArray?): Boolean
    fun compatibility(cacheRoot: ByteArray?, descriptorId: ByteArray?, backend: ByteArray?, context: Int): ByteArray?
    fun descriptorInfo(descriptorId: ByteArray?): ByteArray?
    fun splitThinking(reply: ByteArray?): ByteArray?
}

internal object LLMNative : LLMNativeApi {
    override fun ensureLoaded() = NativeLibraries.loadModel("llm", SDK_VERSION, ::nativeSdkVersion)
    private external fun nativeSdkVersion(): ByteArray?

    override external fun newCall(): Long
    override external fun freeCall(call: Long)
    override external fun cancel(call: Long)
    override external fun next(call: Long): ByteArray?
    override external fun failure(call: Long): ByteArray?
    override external fun progress(call: Long): ByteArray?
    override external fun take(call: Long): Long

    override external fun startLoad(
        call: Long,
        cacheRoot: ByteArray?,
        descriptorId: ByteArray?,
        path: ByteArray?,
        tokenizerPath: ByteArray?,
        context: Int,
        threads: Int,
        backend: ByteArray?,
        checkHardware: Boolean,
    )
    override external fun destroy(handle: Long)
    override external fun info(handle: Long): ByteArray?
    override external fun openSession(call: Long, handle: Long, instructions: ByteArray?, context: Int): Long
    override external fun startStream(call: Long, handle: Long, session: Long, payload: ByteArray)
    override external fun sessionStats(session: Long): ByteArray?
    override external fun sessionInfo(session: Long): ByteArray?
    override external fun sessionReset(session: Long)

    override external fun isDownloaded(cacheRoot: ByteArray?, descriptorId: ByteArray?): Boolean
    override external fun compatibility(cacheRoot: ByteArray?, descriptorId: ByteArray?, backend: ByteArray?, context: Int): ByteArray?
    override external fun descriptorInfo(descriptorId: ByteArray?): ByteArray?
    override external fun splitThinking(reply: ByteArray?): ByteArray?
}

internal fun String.utf8(): ByteArray = toByteArray(Charsets.UTF_8)
