package ai.desertant.llm

import ai.desertant.core.FfiReader
import ai.desertant.core.FfiWriter
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.flow.take
import kotlinx.coroutines.flow.toList
import kotlinx.coroutines.runBlocking
import kotlinx.coroutines.withTimeout
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Assert.fail
import org.junit.Test
import java.util.concurrent.LinkedBlockingQueue
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicInteger

/**
 * A native side that streams scripted pieces. Each call's pieces come from [script] for its request, and a cancelled
 * call ends at once, as the Swift task's cancellation does.
 */
internal class FakeNative(private val script: (request: ByteArray) -> List<String> = { listOf("Hel", "lo") }) : LLMNativeApi {
    private class Call {
        val pieces = LinkedBlockingQueue<Any>()
        @Volatile var failure: ByteArray? = null
        @Volatile var produced = 0L
    }

    private object End

    private val calls = HashMap<Long, Call>()
    private val ids = AtomicInteger()
    val freedCalls = AtomicInteger()
    val destroyed = mutableListOf<Long>()
    val cancelled = AtomicInteger()
    var loadFailure: ByteArray? = null
    var requests = mutableListOf<ByteArray>()
    /** When set, a stream waits for cancellation instead of finishing. */
    var hang = false

    private fun call(id: Long) = synchronized(calls) { calls.getValue(id) }

    override fun ensureLoaded() {}
    override fun newCall(): Long = synchronized(calls) { ids.incrementAndGet().toLong().also { calls[it] = Call() } }
    // As the Swift call's deinit does, freeing a call releases a model no one took.
    override fun freeCall(call: Long) {
        val c = synchronized(calls) { calls.remove(call) }
        if (c != null && c.produced != 0L) destroy(c.produced)
        freedCalls.incrementAndGet()
    }
    override fun cancel(call: Long) {
        cancelled.incrementAndGet()
        val c = call(call)
        c.failure = FfiWriter().int(1).string("cancelled").done()
        c.pieces.put(End)
    }
    override fun next(call: Long): ByteArray? {
        val piece = call(call).pieces.poll(5, TimeUnit.SECONDS) ?: error("no piece")
        if (piece === End) { call(call).pieces.put(End); return null }
        return (piece as String).utf8()
    }
    override fun failure(call: Long): ByteArray? = call(call).failure
    override fun progress(call: Long): ByteArray? = FfiWriter().double(5.0).double(10.0).done()
    override fun take(call: Long): Long = call(call).produced.also { call(call).produced = 0 }

    override fun startLoad(call: Long, cacheRoot: ByteArray?, descriptorId: ByteArray?, path: ByteArray?, tokenizerPath: ByteArray?,
                           context: Int, threads: Int, backend: ByteArray?, checkHardware: Boolean) {
        val c = call(call)
        if (loadFailure != null) c.failure = loadFailure else c.produced = 42
        c.pieces.put(End)
    }
    override fun destroy(handle: Long) { synchronized(destroyed) { destroyed.add(handle) } }
    override fun info(handle: Long): ByteArray? =
        FfiWriter().string("gemma4").int(262144).int(35).int(1536).int(131072).string("cpu").int(8192).int(0).string("").done()
    override fun openSession(call: Long, handle: Long, instructions: ByteArray?, context: Int): Long = 7
    override fun startStream(call: Long, handle: Long, session: Long, payload: ByteArray) {
        requests.add(payload)
        val c = call(call)
        for (p in script(payload)) c.pieces.put(p)
        if (!hang) c.pieces.put(End)
    }
    override fun sessionStats(session: Long): ByteArray? =
        FfiWriter().int(12).int(2).double(0.5).double(0.25).int(0).int(0).int(0).done()
    override fun sessionInfo(session: Long): ByteArray? = FfiWriter().int(14).int(8192).string("cpu").done()
    override fun sessionReset(session: Long) {}
    override fun isDownloaded(cacheRoot: ByteArray?, descriptorId: ByteArray?) = false
    override fun compatibility(cacheRoot: ByteArray?, descriptorId: ByteArray?, backend: ByteArray?, context: Int): ByteArray? = null
    override fun descriptorInfo(descriptorId: ByteArray?): ByteArray? = null
    override fun splitThinking(reply: ByteArray?): ByteArray? = null
}

internal suspend fun load(native: FakeNative) =
    LLM.load(native, null, null, "/data/local/tmp/m.antk", null, null, 0, LLMBackendPreference.AUTO, true, null)

class LLMTest {
    @Test fun streamsPiecesInOrder() = runBlocking {
        val native = FakeNative { listOf("Hel", "lo", ", wor", "ld") }
        val llm = load(native)
        assertEquals(listOf("Hel", "lo", ", wor", "ld"), llm.stream("Hi").toList())
        assertEquals("Hello, world", llm.respond("Hi"))
        assertEquals(2, native.freedCalls.get() - 1) // the load's call, then one per reply
        llm.close()
        assertEquals(listOf(42L), native.destroyed)
    }

    @Test fun writesThePromptAndOptions() = runBlocking {
        val native = FakeNative()
        val llm = load(native)
        llm.respond("Hi", instructions = "Be brief.", options = LLMOptions(maxTokens = 64, temperature = 0.7f, seed = 1L shl 33 or 5, thinking = false))
        val r = FfiReader(native.requests.single())
        assertEquals(0, r.int())
        assertEquals("Hi", r.string())
        assertEquals(1, r.int())
        assertEquals("Be brief.", r.string())
        assertEquals(64, r.int())
        assertEquals(0.7, r.double(), 1e-6)
        assertEquals(0.95, r.double(), 1e-6)
        assertEquals(40, r.int())
        assertEquals(2, r.int())
        assertEquals(5, r.int())
        assertEquals(1, r.int())
        assertEquals(1, r.int())
        assertFalse(r.hasRemaining())
    }

    @Test fun writesAConversation() = runBlocking {
        val native = FakeNative()
        val llm = load(native)
        llm.respond(listOf(LLMMessage.system("Be brief."), LLMMessage.user("Hi")))
        val r = FfiReader(native.requests.single())
        assertEquals(1, r.int())
        assertEquals(2, r.int())
        assertEquals("system", r.string())
        assertEquals("Be brief.", r.string())
        assertEquals("user", r.string())
        assertEquals("Hi", r.string())
    }

    @Test fun cancellingTheCollectorStopsTheReply() = runBlocking {
        val native = FakeNative { listOf("a", "b") }.apply { hang = true }
        val llm = load(native)
        // take(1) cancels the flow after the first piece; the waiting next() must end through cancel.
        assertEquals(listOf("a"), withTimeout(5_000) { llm.stream("Hi").take(1).toList() })
        assertTrue(native.cancelled.get() >= 1)
        assertEquals(2, native.freedCalls.get())
    }

    @Test fun aFailedLoadThrowsItsKind() = runBlocking {
        val native = FakeNative().apply {
            loadFailure = FfiWriter().int(4).string("Gemma 4 E4B needs at least 8GB memory").done()
        }
        try {
            load(native)
            fail("the load must throw")
        } catch (e: LLMIncompatibleHardwareException) {
            assertEquals("Gemma 4 E4B needs at least 8GB memory", e.message)
        }
        assertEquals(1, native.freedCalls.get())
    }

    @Test fun aThrowingProgressCallbackReleasesTheModel() = runBlocking {
        val native = FakeNative()
        try {
            LLM.load(native, null, "gemma4-e2b-silver", null, null, null, 0, LLMBackendPreference.AUTO, true) { error("stop") }
            fail("the callback's failure must reach the caller")
        } catch (expected: IllegalStateException) {}
        assertEquals(listOf(42L), native.destroyed)
    }

    @Test fun reportsInfoAndSessionFigures() = runBlocking {
        val native = FakeNative()
        val llm = load(native)
        assertEquals(8192, llm.info.defaultContext)
        assertEquals(LLMBackend.CPU, llm.info.backend)
        assertNull(llm.info.note)
        val session = llm.session("Be brief.")
        assertEquals("Hello", session.respond("Hi"))
        assertEquals(14, session.position())
        assertEquals(8192, session.contextLength())
        assertEquals(8.0, session.lastGenerationStats()!!.tokensPerSecond, 1e-9)
        session.close()
        llm.close()
        assertEquals(listOf(7L, 42L), native.destroyed)
    }

    @Test fun refusesUseAfterClose() = runBlocking {
        val llm = load(FakeNative())
        llm.close()
        llm.close()
        try {
            llm.respond("Hi")
            fail("a closed LLM must throw")
        } catch (expected: LLMException) {
        } catch (wrong: CancellationException) {
            fail("closed must not read as cancelled")
        }
    }

    @Test fun readsCompatibility() {
        val ok = LLMCompatibility.read(FfiWriter().int(1).string("cpu").done())
        assertEquals(LLMCompatibility.Supported(LLMBackend.CPU), ok)
        val refused = LLMCompatibility.read(FfiWriter().int(0).string("needs 32GB").done())
        assertEquals(LLMCompatibility.Unsupported("needs 32GB"), refused)
        assertFalse(refused.isSupported)
    }

    @Test fun readsDescriptorFacts() {
        val payload = FfiWriter()
            .string("Qwen3.5 9B Silver")
            .string("qwen35")
            .double(5_380_112_384.0)
            .double(8_589_934_592.0)
            .int(0)
            .int(1)
            .done()
        val facts = LLMDescriptor.Facts.read(payload)
        assertEquals("Qwen3.5 9B Silver", facts.displayName)
        assertEquals("qwen35", facts.family)
        assertEquals(5_380_112_384L, facts.bytes)
        assertEquals(8_589_934_592L, facts.minimumMemory)
        assertFalse(facts.diffusion)
        assertTrue(facts.supportsVision)
    }
}
