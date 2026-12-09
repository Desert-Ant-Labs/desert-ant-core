package ai.desertant.groove

import ai.desertant.androidtest.assertRecordsWhereItRan
import androidx.test.ext.junit.runners.AndroidJUnit4
import androidx.test.platform.app.InstrumentationRegistry
import kotlinx.coroutines.test.runTest
import org.junit.After
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Before
import org.junit.Test
import org.junit.runner.RunWith
import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.exp
import kotlin.math.sin

// Runs the real JNI path (the Swift frontend and analysis, LiteRT, the payload codec) against the pinned revision, downloaded once into the app cache.
@RunWith(AndroidJUnit4::class)
class GrooveTest {
    private lateinit var groove: Groove

    @Before fun setUp() {
        groove = Groove(InstrumentationRegistry.getInstrumentation().targetContext)
    }
    @After fun tearDown() { if (::groove.isInitialized) groove.close() }

    // A click track at 120 BPM, accented every fourth beat.
    private fun clicks(seconds: Int = 20, sampleRate: Int = 22_050): FloatArray {
        val samples = FloatArray(seconds * sampleRate)
        val beat = sampleRate / 2
        var k = 0
        while (k * beat < samples.size) {
            val accent = k % 4 == 0
            for (n in 0 until 400) {
                val i = k * beat + n
                if (i >= samples.size) break
                samples[i] += ((if (accent) 0.9 else 0.5) * exp(-n / 60.0) *
                    sin(2 * PI * (if (accent) 1600 else 1000) * n / sampleRate)).toFloat()
            }
            k++
        }
        return samples
    }

    @Test fun reportsWhetherTheModelIsPresent() = runTest {
        groove.download()
        assertTrue(groove.isDownloaded())
    }

    @Test fun aClickTrackHasItsTempoBeatsAndSections() = runTest {
        val song = groove.analyze(clicks(), 22_050.0)
        assertEquals(20.0, song.duration, 0.05)
        assertEquals(120.0, song.tempo, 3.0)
        assertTrue("${song.beats.size} beats", song.beats.size >= 30)
        assertTrue(song.beats.zipWithNext().all { (a, b) -> b.time > a.time })
        assertEquals(0.0, song.sections.first().start, 1e-9)
        assertTrue(abs(song.sections.last().end - song.duration) < 0.05)
        val phase = song.position(10.25).phase
        assertTrue("$phase", phase >= 0 && phase < 1)
        assertRecordsWhereItRan("groove")
    }

    @Test fun resamplesRatherThanRefusing() = runTest {
        val song = groove.analyze(FloatArray(44_100 * 4) { 0.001f }, 44_100.0)
        assertEquals(4.0, song.duration, 0.05)
    }

    @Test fun badOptionsAndEmptyAudioAreRejected() = runTest {
        for (make in listOf({ Options(beatsPerBar = 40) }, { Options(tempo = Double.NaN) })) {
            var threw = false
            try { make() } catch (e: IllegalArgumentException) { threw = true }
            assertTrue(threw)
        }
        var threw = false
        try { groove.analyze(FloatArray(0), 22_050.0) } catch (e: IllegalArgumentException) { threw = true }
        assertTrue(threw)
    }
}
