package ai.desertant.core

import java.util.concurrent.CountDownLatch
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicInteger
import java.util.concurrent.atomic.AtomicLong
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.async
import kotlinx.coroutines.runBlocking
import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertThrows
import org.junit.Assert.assertTrue
import org.junit.Test

class LoadedModelTest {
    /** The audio payload: an int count then big-endian floats, matching Swift's
     *  `FFIWriter.f32Array` and the JavaScript `FfiWriter.f32Array`. */
    @Test fun floatArraysRoundTripThroughTheFfiCodec() {
        val values = floatArrayOf(0f, 1f, -1f, 0.5f, -0.25f)
        val bytes = FfiWriter().floats(values).double(48_000.0).done()
        assertEquals(4 + values.size * 4 + 8, bytes.size)

        val r = FfiReader(bytes)
        assertArrayEquals(values, r.floats(), 0f)
        assertEquals(48_000.0, r.double(), 0.0)
        assertFalse(r.hasRemaining())
    }

    /** The same bytes Swift's `FFIWriter.f32Array` writes for [1, -2], so the two sides cannot drift. */
    @Test fun floatArraysAreBigEndianOnTheWire() {
        val bytes = FfiWriter().floats(floatArrayOf(1f, -2f)).done()
        val expected = byteArrayOf(0, 0, 0, 2, 0x3F, 0x80.toByte(), 0, 0, 0xC0.toByte(), 0, 0, 0)
        assertArrayEquals(expected, bytes)
    }

    /** A field appended after a release has to read as absent, not as garbage,
     *  for a host built against the older schema. */
    @Test fun hasRemainingGuardsAnAppendedField() {
        val r = FfiReader(FfiWriter().floats(floatArrayOf(1f)).double(1.0).done())
        r.floats()
        assertTrue(r.hasRemaining())
        r.double()
        assertFalse(r.hasRemaining())
    }

    @Test fun createsTheRightCatalogHandleWithoutLoadingTheRuntime() {
        val native = FakeNative()
        model(native, directory = "/models/emo")

        assertTrue(native.loaded)
        assertEquals("emo", native.modelId.decodeToString())
        assertEquals("/cache", native.cacheRoot.decodeToString())
        assertEquals("/models/emo", native.directory?.decodeToString())
        assertEquals(1, native.creates)
        assertEquals(0, native.downloads)
        assertEquals(0, native.runs)
    }

    @Test fun availabilityDownloadAndRunUseOneHandle() = runBlocking {
        val native = FakeNative().apply {
            available = 1
            result = FfiWriter().int(42).done()
        }
        val model = model(native)

        assertTrue(model.isDownloaded())
        model.download()
        val options = byteArrayOf(1, 2, 3)
        // The input is the model's own payload, like the options and the result,
        // so nothing here knows the model takes text.
        val input = FfiWriter().string("hello").done()
        val result = model.run(input, options) { it.int() }

        assertEquals(42, result)
        assertEquals(listOf(73L, 73L, 73L), native.usedHandles)
        assertArrayEquals(input, native.input)
        assertArrayEquals(options, native.options)
    }

    @Test fun nativeFailuresBecomeTheModelsException() {
        val unavailable = FakeNative().apply { createResult = 0 }
        val create = assertThrows(TestModelException::class.java) { model(unavailable) }
        assertEquals("failed to create Emo", create.message)

        val downloadNative = FakeNative().apply { downloadResult = 1 }
        val download = assertThrows(TestModelException::class.java) {
            runBlocking { model(downloadNative).download() }
        }
        assertEquals("model download failed", download.message)

        val runNative = FakeNative().apply { result = null }
        val run = assertThrows(TestModelException::class.java) {
            runBlocking {
                model(runNative)
                    .run(FfiWriter().string("hello").done(), failureMessage = "suggestion failed") { it.int() }
            }
        }
        assertEquals("suggestion failed", run.message)
    }

    @Test fun closeReleasesExactlyOnceAndGuardsEveryOperation() {
        val native = FakeNative()
        val model = model(native)
        model.close()
        model.close()

        assertEquals(1, native.destroys)
        assertEquals(73L, native.destroyedHandle)
        val availability = assertThrows(TestModelException::class.java) { model.isDownloaded() }
        assertEquals("this Emo is closed", availability.message)
        assertThrows(TestModelException::class.java) { runBlocking { model.download() } }
        assertThrows(TestModelException::class.java) {
            runBlocking { model.run(FfiWriter().string("hello").done()) { it.int() } }
        }
        assertFalse(native.usedHandles.isNotEmpty())
    }

    /** A cancelled caller gets CancellationException at once, and the native side is told which run to stop. */
    @Test fun cancellingTheCallerCancelsItsNativeRun() = runBlocking {
        val native = FakeNative().apply { blocking = true }
        val model = model(native)
        val call = async(Dispatchers.Default) { model.run(byteArrayOf()) { it.int() } }
        assertTrue(native.entered.await(5, TimeUnit.SECONDS))
        call.cancel()
        assertThrows(CancellationException::class.java) { runBlocking { call.await() } }
        assertEquals(listOf(1L), native.cancelled)
        native.release.countDown()
    }

    /** A memory warning reaches the native model beside a run under way, without waiting for it. */
    @Test fun aMemoryWarningReachesTheModelBesideARun() = runBlocking {
        val native = FakeNative().apply { blocking = true }
        val model = model(native)
        val call = async(Dispatchers.Default) { runCatching { model.run(byteArrayOf()) { it.int() } } }
        assertTrue(native.entered.await(5, TimeUnit.SECONDS))
        model.memoryWarning()
        assertEquals(listOf(73L), native.memoryWarnings)
        native.release.countDown()
        call.await()
        model.close()
        // A closed model ignores it, and the handle went once.
        model.memoryWarning()
        assertEquals(listOf(73L), native.memoryWarnings)
        assertEquals(1, native.destroys)
    }

    /** The trim levels that ask for memory back: running low or worse, and every level from the UI being hidden on. */
    @Suppress("DEPRECATION")
    @Test fun memoryCallbacksReleaseFromRunningLowOn() {
        val levels = mapOf(
            android.content.ComponentCallbacks2.TRIM_MEMORY_RUNNING_MODERATE to false,
            android.content.ComponentCallbacks2.TRIM_MEMORY_RUNNING_LOW to true,
            android.content.ComponentCallbacks2.TRIM_MEMORY_RUNNING_CRITICAL to true,
            android.content.ComponentCallbacks2.TRIM_MEMORY_UI_HIDDEN to true,
            android.content.ComponentCallbacks2.TRIM_MEMORY_BACKGROUND to true,
            android.content.ComponentCallbacks2.TRIM_MEMORY_COMPLETE to true,
        )
        for ((level, releases) in levels) assertEquals("level $level", releases, LoadedModel.MemoryCallbacks.releases(level))
    }

    /** close() during a run cancels it and returns without waiting; the handle goes once the native call returns. */
    @Test fun closeDuringARunReturnsAtOnce() = runBlocking {
        val native = FakeNative().apply { blocking = true }
        val model = model(native)
        val call = async(Dispatchers.Default) { runCatching { model.run(byteArrayOf()) { it.int() } } }
        assertTrue(native.entered.await(5, TimeUnit.SECONDS))
        model.close()
        assertEquals(listOf(1L), native.cancelled)
        assertEquals(0, native.destroys)
        native.release.countDown()
        assertTrue(call.await().exceptionOrNull() is CancellationException)
        assertEquals(1, native.destroys)
    }

    /**
     * close() racing a run that is starting: the run either never reaches the native side, or the native side is
     * told to cancel it. A native run that starts after close() returned with no cancellation for it would run the
     * whole recording on a closed model.
     */
    @Test fun closeRacingAStartingRunNeverLetsItRunUncancelled() {
        // The gap is a few instructions wide, so close() is aimed at it: it waits until the call has entered
        // withHandle (inFlight is 1), then spins a varying while before closing.
        val handleField = LoadedModel::class.java.getDeclaredField("handle").apply { isAccessible = true }
        val inFlightField = NativeHandle::class.java.getDeclaredField("inFlight").apply { isAccessible = true }
        val inFlight = object {
            fun getInt(model: LoadedModel) = inFlightField.getInt(handleField.get(model))
        }
        repeat(5_000) { round ->
            val native = RacingNative()
            val model = model(native)
            var outcome: Result<Int>? = null
            val caller = Thread {
                outcome = runCatching { runBlocking { model.run(byteArrayOf()) { it.int() } } }
            }.apply { start() }
            val deadline = System.nanoTime() + 5_000_000_000L
            // Plain busy waits: Thread.onSpinWait is API 33, and the reads in each pass keep the loops from folding away.
            while (inFlight.getInt(model) == 0 && caller.isAlive && System.nanoTime() < deadline) continue
            repeat(round % 50) { System.nanoTime() }
            model.close()
            native.closeReturned = true
            caller.join(5_000)
            assertFalse("round $round: the run is still going", caller.isAlive)
            assertNull("round $round: native run ${native.uncancelled} started after close() uncancelled", native.uncancelled)
            val error = outcome!!.exceptionOrNull()
            assertTrue("round $round: $error", error == null || error is CancellationException || error is TestModelException)
            assertEquals("round $round", 1, native.destroys.get())
        }
    }

    /** A failure the native side explains reaches the SDK's own mapping; one it doesn't keeps the old message. */
    @Test fun explainedFailuresBecomeTypedExceptions() {
        val native = FakeNative().apply {
            result = null
            failure = FfiWriter().int(ModelFailure.Kind.INVALID_MODEL.ordinal).string("no folder at /x").done()
        }
        val typed = LoadedModel("emo", "Emo", "/cache", null, ::TestModelException, native) { TypedException(it.kind, it.message) }
        val e = assertThrows(TypedException::class.java) { runBlocking { typed.run(byteArrayOf()) { it.int() } } }
        assertEquals(ModelFailure.Kind.INVALID_MODEL, e.kind)
        assertEquals("no folder at /x", e.message)

        native.downloadResult = -1
        native.failure = FfiWriter().int(ModelFailure.Kind.MODEL_UNAVAILABLE.ordinal).string("emo/model.bin is not in the repo").done()
        val d = assertThrows(TypedException::class.java) { runBlocking { typed.download() } }
        assertEquals(ModelFailure.Kind.MODEL_UNAVAILABLE, d.kind)

        // The native side's kind 6: a device the model's runtime can't run on.
        native.failure = FfiWriter().int(6).string("the self-test failed").done()
        val u = assertThrows(TypedException::class.java) { runBlocking { typed.run(byteArrayOf()) { it.int() } } }
        assertEquals(ModelFailure.Kind.UNSUPPORTED, u.kind)

        native.failure = FfiWriter().int(ModelFailure.Kind.CANCELLED.ordinal).string("cancelled").done()
        assertThrows(CancellationException::class.java) { runBlocking { typed.run(byteArrayOf()) { it.int() } } }

        native.failure = FfiWriter().int(ModelFailure.Kind.INVALID_INPUT.ordinal).string("no samples").done()
        val plain = model(native)
        val p = assertThrows(TestModelException::class.java) { runBlocking { plain.run(byteArrayOf()) { it.int() } } }
        assertEquals("model run failed: no samples", p.message)
    }

    private fun model(
        native: NativeModelApi,
        directory: String? = null,
        computeUnits: ComputeUnits = ComputeUnits.ALL,
    ) = LoadedModel(
        modelId = "emo",
        name = "Emo",
        cacheRoot = "/cache",
        directory = directory,
        fail = ::TestModelException,
        native = native,
        computeUnits = computeUnits,
    )

    /** The default creates through the original entry point; every other value passes its number to the bridge. */
    @Test fun computeUnitsReachTheBridgeAsTheirNumbers() {
        assertEquals(listOf(0, 1, 2, 3), ComputeUnits.entries.map { it.nativeValue })
        val all = FakeNative()
        model(all)
        assertEquals(1, all.creates)
        assertEquals(emptyList<Int>(), all.unitsCreates)
        for (units in listOf(ComputeUnits.CPU_ONLY, ComputeUnits.CPU_AND_GPU, ComputeUnits.CPU_AND_NPU)) {
            val native = FakeNative()
            model(native, directory = "/models/emo", computeUnits = units)
            assertEquals(0, native.creates)
            assertEquals(listOf(units.nativeValue), native.unitsCreates)
            assertEquals("emo", native.modelId.decodeToString())
            assertEquals("/models/emo", native.directory?.decodeToString())
        }
    }

    /** A bridge without the compute-units entry point creates as before. */
    @Test fun aBridgeWithoutComputeUnitsCreatesAsBefore() {
        val inner = FakeNative()
        val plain = object : NativeModelApi by inner {
            override fun createWithComputeUnits(modelId: ByteArray, cacheRoot: ByteArray?, directory: ByteArray?, computeUnits: Int) =
                super<NativeModelApi>.createWithComputeUnits(modelId, cacheRoot, directory, computeUnits)
        }
        model(plain, computeUnits = ComputeUnits.CPU_ONLY)
        assertEquals(1, inner.creates)
        assertEquals(emptyList<Int>(), inner.unitsCreates)
    }
}

private class TestModelException(message: String) : Exception(message)
private class TypedException(val kind: ModelFailure.Kind, message: String) : Exception(message)

private class FakeNative : NativeModelApi {
    var loaded = false
    var creates = 0
    var createResult = 73L
    var modelId = byteArrayOf()
    var cacheRoot = byteArrayOf()
    var directory: ByteArray? = null
    var available = 0
    var downloads = 0
    var downloadResult = 0
    var runs = 0
    var input = byteArrayOf()
    var options: ByteArray? = null
    var result: ByteArray? = byteArrayOf()
    val usedHandles = mutableListOf<Long>()
    var destroys = 0
    var destroyedHandle = 0L
    var failure: ByteArray? = null
    var blocking = false
    val entered = CountDownLatch(1)
    val release = CountDownLatch(1)
    val cancelled = mutableListOf<Long>()
    val memoryWarnings = mutableListOf<Long>()

    override fun memoryWarning(handle: Long) { memoryWarnings += handle }

    override fun cancel(handle: Long, run: Long) {
        cancelled += run
        // As the native side does: the run returns no payload, and its failure says it was cancelled.
        failure = FfiWriter().int(ModelFailure.Kind.CANCELLED.ordinal).string("cancelled").done()
    }
    override fun lastFailure(handle: Long): ByteArray? = failure

    override fun ensureLoaded() { loaded = true }

    val unitsCreates = mutableListOf<Int>()

    override fun createWithComputeUnits(modelId: ByteArray, cacheRoot: ByteArray?, directory: ByteArray?, computeUnits: Int): Long {
        unitsCreates += computeUnits
        this.modelId = modelId
        this.cacheRoot = checkNotNull(cacheRoot)
        this.directory = directory
        return createResult
    }

    override fun create(modelId: ByteArray, cacheRoot: ByteArray?, directory: ByteArray?): Long {
        creates += 1
        this.modelId = modelId
        this.cacheRoot = checkNotNull(cacheRoot)
        this.directory = directory
        return createResult
    }

    override fun destroy(handle: Long) {
        destroys += 1
        destroyedHandle = handle
    }

    override fun isDownloaded(handle: Long): Int {
        usedHandles += handle
        return available
    }

    override fun download(handle: Long): Int {
        usedHandles += handle
        downloads += 1
        return downloadResult
    }

    override fun run(handle: Long, input: ByteArray, options: ByteArray?): ByteArray? {
        usedHandles += handle
        runs += 1
        this.input = input
        this.options = options
        if (blocking) {
            entered.countDown()
            release.await(5, TimeUnit.SECONDS)
            return null
        }
        return result
    }
}

/** The native side's cancellation as NativeRuntime.swift keeps it: a cancel for run n stops run n, even before it starts. */
private class RacingNative : NativeModelApi {
    private val runs = AtomicLong()
    @Volatile private var cancelledRun = 0L
    @Volatile var closeReturned = false
    @Volatile var uncancelled: Long? = null
    val destroys = AtomicInteger()

    override fun cancel(handle: Long, run: Long) { cancelledRun = run }
    override fun lastFailure(handle: Long): ByteArray? =
        FfiWriter().int(ModelFailure.Kind.CANCELLED.ordinal).string("cancelled").done()
    override fun ensureLoaded() {}
    override fun create(modelId: ByteArray, cacheRoot: ByteArray?, directory: ByteArray?): Long = 73L
    override fun destroy(handle: Long) { destroys.incrementAndGet() }
    override fun isDownloaded(handle: Long): Int = 1
    override fun download(handle: Long): Int = 0

    override fun run(handle: Long, input: ByteArray, options: ByteArray?): ByteArray? {
        val run = runs.incrementAndGet()
        // Read first: a close() that returned before this run began must already have cancelled it.
        val late = closeReturned
        if (cancelledRun == run) return null
        if (late) uncancelled = run
        return FfiWriter().int(1).done()
    }
}
