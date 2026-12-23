package ai.desertant.clips

import ai.desertant.androidtest.assertRecordsWhereItRan
import ai.desertant.core.NativeModelApi
import android.content.Context
import androidx.test.core.app.ApplicationProvider
import androidx.test.ext.junit.runners.AndroidJUnit4
import androidx.test.platform.app.InstrumentationRegistry
import java.io.File
import kotlinx.coroutines.runBlocking
import org.junit.Assert.assertEquals
import org.junit.Assert.assertThrows
import org.junit.Assert.assertTrue
import org.junit.Assume.assumeNotNull
import org.junit.Test
import org.junit.runner.RunWith

@RunWith(AndroidJUnit4::class)
class ClipsTest {
    @Test fun runOnLimitCountsCombiningMarksAsPartOfTheGrapheme() {
        val combined = "e\u0301"
        val sentences = TimedSentence.fromWords(
            listOf(TimedWord(combined, 0.0, 1.0), TimedWord(combined, 1.0, 2.0), TimedWord(" tail", 2.0, 3.0)),
            runOnLimit = 2,
        )
        assertEquals(listOf(combined + combined, "tail"), sentences.map { it.text })
        assertEquals(listOf(2.0, 3.0), sentences.map { it.endSeconds })
    }

    @Test fun creationAndClosedHandleFailuresExposeClipsException() {
        val context = ApplicationProvider.getApplicationContext<Context>()
        val failingNative = object : NativeModelApi by ClipsNative {
            override fun ensureLoaded() = Unit
            override fun createWithComputeUnits(
                modelId: ByteArray, cacheRoot: ByteArray?, directory: ByteArray?, computeUnits: Int,
            ): Long = 0
        }
        val creation = assertThrows(ClipsException::class.java) { Clips(context, null, failingNative) }
        assertEquals(ClipsException.Kind.FAILED, creation.kind)
        assertEquals("failed to create Clips", creation.message)

        val model = Clips(context)
        model.close()
        val closed = assertThrows(ClipsException::class.java) { model.isDownloaded() }
        assertEquals(ClipsException.Kind.FAILED, closed.kind)
        assertEquals("this Clips is closed", closed.message)
    }

    @Test fun selectsAndRecordsUsingLocalWeights() = runBlocking {
        val arguments = InstrumentationRegistry.getArguments()
        val path = arguments.getString("CLIPS_MODEL_DIR")
        assumeNotNull(path)
        val context = ApplicationProvider.getApplicationContext<Context>()
        val directory = File(requireNotNull(path)).let { if (it.isAbsolute) it else File(context.cacheDir, path) }
        assertTrue("Missing tokenizer in $directory", directory.resolve("clip_tokenizer.bin").isFile)
        assertTrue("Missing weights in $directory", directory.resolve("ant/clips.antk").isFile)
        val transcript = TimedSentence.fromWords(listOf(
            TimedWord("Our garden faced an unexpected frost last night.", 0.0, 4.0),
            TimedWord(" We covered every tomato plant with cloth.", 4.0, 8.0),
            TimedWord(" By morning the covered plants were still healthy.", 8.0, 12.0),
            TimedWord(" The uncovered plants lost their newest leaves.", 12.0, 16.0),
            TimedWord(" We now keep fabric near the garden before every cold night.", 16.0, 22.0),
            TimedWord(" A little preparation saved most of the crop.", 22.0, 26.0),
        ))
        assertEquals(6, transcript.size)

        Clips(context, directory.path).use { clips ->
            assertTrue(clips.isDownloaded())
            clips.download()
            val selected = clips.clips(transcript.map { it.text }, ClipLimit.Fixed(2))
            assertTrue(selected.isNotEmpty())
            assertTrue(selected.size <= 2)
            assertEquals(selected.map { it.score }.sortedDescending(), selected.map { it.score })
            val indices = selected.flatMap { it.sentenceIndices }
            assertEquals(indices.size, indices.distinct().size)
            assertTrue(indices.all { it in transcript.indices })
            assertTrue(selected.first().playbackDuration(transcript) > 0.0)
            assertRecordsWhereItRan("clips")
        }
    }
}
