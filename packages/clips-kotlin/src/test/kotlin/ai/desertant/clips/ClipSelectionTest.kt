package ai.desertant.clips

import ai.desertant.core.FfiReader
import ai.desertant.core.FfiWriter
import ai.desertant.core.ModelFailure
import kotlinx.coroutines.CompletableDeferred
import kotlinx.coroutines.async
import kotlinx.coroutines.awaitCancellation
import kotlinx.coroutines.cancelAndJoin
import kotlinx.coroutines.test.StandardTestDispatcher
import kotlinx.coroutines.test.runTest
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Assert.assertThrows
import org.junit.Test

class ClipSelectionTest {
    private val transcript = listOf("こんにちは。", "Two.", "Trois.", "Four.", "Fünf.", "Six.")

    @Test fun defaultsToTenAndDecodesRankedUnicodeClips() = runTest {
        val native = FakeNative()
        val selection = ClipSelection(StandardTestDispatcher(testScheduler), native::run)

        val clips = selection.clips(transcript)

        assertEquals(listOf(10), native.limits)
        assertEquals(listOf(0, 1), clips.map { it.rank })
        assertEquals(listOf(3, 4, 5), clips[0].sentenceIndices)
        assertEquals(listOf(0, 1, 2), clips[1].sentenceIndices)
        assertEquals(transcript.take(3).joinToString(" "), clips[1].text)
        assertEquals(4.0, clips[0].score, 0.0)
        assertEquals(1.0, clips[0].percentile, 0.0)
        assertEquals(1.2, clips[0].estimatedDurationSeconds, 0.0)
        assertThrows(UnsupportedOperationException::class.java) { (clips as MutableList).clear() }
        assertThrows(UnsupportedOperationException::class.java) { (clips[0].sentenceIndices as MutableList).clear() }
    }

    @Test fun fixedAndAutomaticLimitsReachTheSelection() = runTest {
        val native = FakeNative()
        val selection = ClipSelection(StandardTestDispatcher(testScheduler), native::run)

        val fixed = selection.clips(transcript, ClipLimit.Fixed(1))
        val automatic = selection.clips(transcript, ClipLimit.Automatic)

        assertEquals(listOf(1, 0), native.limits)
        assertEquals(1, fixed.size)
        assertEquals(2, automatic.size)
        assertThrows(IllegalArgumentException::class.java) { ClipLimit.Fixed(0) }
    }

    @Test fun shortTranscriptsReturnAnEmptyList() = runTest {
        val native = FakeNative()
        val selection = ClipSelection(StandardTestDispatcher(testScheduler), native::run)
        for (count in 0..2) {
            val result = selection.clips(transcript.take(count))
            assertTrue(result.isEmpty())
        }
    }

    @Test fun malformedNativeRepliesAreFailures() = runTest {
        val native = FakeNative()
        val selection = ClipSelection(StandardTestDispatcher(testScheduler), native::run)
        val oversizedString = FfiWriter().int(1).int(3).int(0).int(1).int(2).int(Int.MAX_VALUE).done()
        val negativeLength = FfiWriter().int(1).int(3).int(0).int(1).int(2).int(-1).done()
        val overlapping = FfiWriter().int(2).moment(0, transcript, 4.0, 1.0).moment(0, transcript, 3.0, 0.0).done()
        for (reply in listOf(byteArrayOf(), FfiWriter().int(Int.MAX_VALUE).done(), oversizedString, negativeLength, overlapping)) {
            native.reply = reply
            val result = expectClipsFailure { selection.clips(transcript) }
            assertEquals(ClipsException.Kind.FAILED, result.kind)
            assertTrue(result.message.orEmpty().contains("invalid clip response"))
        }
    }

    @Test fun nativeFailureKeepsItsKindAndMessage() = runTest {
        val native = FakeNative().apply {
            failure = ModelFailure(ModelFailure.Kind.UNSUPPORTED, "The device failed its self-test.")
        }
        val selection = ClipSelection(StandardTestDispatcher(testScheduler), native::run)

        val result = expectClipsFailure { selection.clips(transcript) }

        assertEquals(ClipsException.Kind.UNSUPPORTED_DEVICE, result.kind)
        assertEquals("The device failed its self-test.", result.message)
    }

    @Test fun cancellingSelectionCancelsItsSuspendedOperation() = runTest {
        val native = FakeNative().apply { hold = true }
        val selection = ClipSelection(StandardTestDispatcher(testScheduler), native::run)
        val pending = async { selection.clips(transcript) }
        native.started.await()

        pending.cancelAndJoin()

        assertTrue(pending.isCancelled)
        assertTrue(native.finished)
    }

    private class FakeNative {
        val limits = mutableListOf<Int>()
        val started = CompletableDeferred<Unit>()
        var hold = false
        var finished = false
        var reply: ByteArray? = null
        var failure: ModelFailure? = null

        suspend fun run(input: ByteArray, options: ByteArray, decode: (FfiReader) -> List<Clip>): List<Clip> {
            val reader = FfiReader(input)
            val sentences = List(reader.int()) { reader.string() }
            val limit = FfiReader(options).int()
            limits.add(limit)
            started.complete(Unit)
            try {
                if (hold) awaitCancellation()
                failure?.let { throw clipsOperationFailed(it) }
                val count = when {
                    sentences.size < 3 -> 0
                    limit == 1 -> 1
                    else -> 2
                }
                val output = FfiWriter().int(count)
                if (count >= 1) output.moment(3, sentences, 4.0, 1.0)
                if (count == 2) output.moment(0, sentences, 3.5, 0.0)
                return decode(FfiReader(reply ?: output.done()))
            } finally {
                finished = true
            }
        }
    }
}

internal fun FfiWriter.moment(first: Int, sentences: List<String>, score: Double, percentile: Double): FfiWriter =
    int(3).int(first).int(first + 1).int(first + 2)
        .string(sentences.subList(first, first + 3).joinToString(" "))
        .double(score).double(percentile).double(1.2)

internal suspend fun expectClipsFailure(operation: suspend () -> Unit): ClipsException {
    try {
        operation()
    } catch (error: ClipsException) {
        return error
    }
    throw AssertionError("Expected ClipsException")
}
