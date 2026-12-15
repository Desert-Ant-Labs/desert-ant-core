package ai.desertant.voz

import ai.desertant.core.DesertAnt
import androidx.test.ext.junit.runners.AndroidJUnit4
import androidx.test.platform.app.InstrumentationRegistry
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.async
import kotlinx.coroutines.cancelAndJoin
import kotlinx.coroutines.delay
import kotlinx.coroutines.launch
import kotlinx.coroutines.runBlocking
import kotlinx.coroutines.test.runTest
import kotlinx.coroutines.withTimeout
import org.junit.Assert.assertEquals
import org.junit.Assert.assertThrows
import org.junit.Assert.assertTrue
import org.junit.Assume.assumeTrue
import org.junit.Test
import org.junit.runner.RunWith
import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder
import kotlin.time.Duration.Companion.hours

/**
 * Voz on the Ant Kernels, end to end in an app process: the Kotlin API, JNI, the
 * Swift pipeline and the kernels, from a model directory pushed to the device.
 * Skipped unless the instrumentation passes `vozModelDir`, a directory holding
 * the Ant set (`ant/encoder.antk` and LiteRT's sidecars), so the every-commit lane
 * still never downloads.
 *
 *   adb push <model dir> /sdcard/Android/data/ai.desertant.voz.test/files/voz
 *   adb shell am instrument -w -e class ai.desertant.voz.VozAntKernelsTest \
 *       -e vozModelDir /sdcard/Android/data/ai.desertant.voz.test/files/voz \
 *       -e vozClip <wav> [-e vozEvalList <list> -e vozEvalOut <dir>] \
 *       ai.desertant.voz.test/ai.desertant.androidtest.HubTestRunner
 *
 * `vozClip` is transcribed three times and its transcript, timings, the graphs that
 * ran with their processors, and the process's peak memory go to `<clip>.voz.txt`
 * beside it. `vozEvalList` names one 16kHz PCM16
 * wav per line; the n-th transcript goes to `<vozEvalOut>/<n>.hyp`, and files
 * already there are skipped, so a run can resume.
 */
@RunWith(AndroidJUnit4::class)
class VozAntKernelsTest {
    private val args = InstrumentationRegistry.getArguments()
    private val context = InstrumentationRegistry.getInstrumentation().targetContext

    private fun modelDir(): File {
        val dir = args.getString("vozModelDir")?.let(::File)
        assumeTrue("no vozModelDir", dir != null && File(dir, "ant/encoder.antk").isFile)
        return dir!!
    }

    @Test fun transcribesOnTheAntKernels() = runTest(timeout = 1.hours) {
        val dir = modelDir()
        val clip = File(args.getString("vozClip") ?: return@runTest)
        val samples = readWav(clip)
        Voz(context, dir.absolutePath).use { voz ->
            val times = (1..3).map {
                DesertAnt.clearRecentRuns()
                val start = System.nanoTime()
                val result = voz.transcribe(samples)
                ((System.nanoTime() - start) / 1e9) to result
            }
            val runs = DesertAnt.recentRuns(MODEL_ID).flatMap { it.graphs }
            val graphs = runs.map { it.graph }.toSet()
            assertTrue("encoder.antk ran: $graphs", "encoder.antk" in graphs)
            val texts = times.map { it.second.text }.toSet()
            assertEquals("the same transcript every run", 1, texts.size)
            assertTrue("words came back", times.last().second.words.size > 0)
            val audio = samples.size / 16000.0
            val report = buildString {
                times.forEach { (s, _) -> appendLine("run %.2fs %.1fx".format(s, audio / s)) }
                appendLine("graphs " + runs.distinct().joinToString { "${it.graph} on ${it.processors.sorted()}" })
                appendLine("peak " + File("/proc/self/status").readLines().first { it.startsWith("VmHWM") })
                append(times.last().second.text)
            }
            File(clip.path + ".voz.txt").writeText(report)
        }
    }

    @Test fun transcribesAnEvalList() = runTest(timeout = 24.hours) {
        val dir = modelDir()
        val list = File(args.getString("vozEvalList") ?: return@runTest)
        val out = File(args.getString("vozEvalOut")!!).apply { mkdirs() }
        Voz(context, dir.absolutePath).use { voz ->
            list.readLines().filter { it.isNotBlank() }.forEachIndexed { n, path ->
                val hyp = File(out, "$n.hyp")
                if (!hyp.exists()) hyp.writeText(voz.transcribe(readWav(File(path))).text)
            }
        }
    }

    /**
     * Cancelling a transcription of `vozClip`, repeated to at least 5 minutes, a
     * second in returns at once, and the native run stops within a batch: the next call on the same recognizer gets
     * the handle back long before the cancelled one would have finished. Times go
     * to `<clip>.cancel.txt`.
     */
    @Test fun cancellingStopsTheTranscription(): Unit = runBlocking {
        val dir = modelDir()
        val clip = File(args.getString("vozClip") ?: return@runBlocking)
        val samples = atLeastFiveMinutes(readWav(clip))
        val short = samples.copyOf(16_000 * 5)
        Voz(context, dir.absolutePath).use { voz ->
            voz.transcribe(short)
            val whole = timed { voz.transcribe(samples) }
            val job = launch(Dispatchers.Default) { voz.transcribe(samples) }
            delay(1_000)
            val cancel = timed { job.cancelAndJoin() }
            val next = timed { voz.transcribe(short) }
            val alone = timed { voz.transcribe(short) }
            File(clip.path + ".cancel.txt").writeText(
                "whole %.2fs cancel %.3fs next %.2fs alone %.2fs\n".format(whole, cancel, next, alone))
            assertTrue("cancel returned in ${cancel}s", cancel < 0.1)
            assertTrue("the native run stopped: the next call took ${next}s, the whole clip ${whole}s", next < whole / 2)
        }
    }

    /**
     * close() during a transcription of `vozClip`, repeated to at least 5 minutes,
     * returns at once, and the caller gets CancellationException.
     */
    @Test fun closeDuringATranscriptionReturnsAtOnce(): Unit = runBlocking {
        val dir = modelDir()
        val clip = File(args.getString("vozClip") ?: return@runBlocking)
        val samples = atLeastFiveMinutes(readWav(clip))
        val voz = Voz(context, dir.absolutePath)
        voz.transcribe(samples.copyOf(16_000 * 5))
        val call = async(Dispatchers.Default) { runCatching { voz.transcribe(samples) } }
        delay(1_000)
        val close = timed { voz.close() }
        val outcome = withTimeout(10_000) { call.await() }
        File(clip.path + ".close.txt").writeText("close %.3fs then %s\n".format(close, outcome.exceptionOrNull()))
        assertTrue("close returned in ${close}s", close < 0.1)
        assertTrue("${outcome.exceptionOrNull()}", outcome.exceptionOrNull() is CancellationException)
        assertThrows(VozException::class.java) { runBlocking { voz.transcribe(samples) } }
    }

    /** A folder with Voz's file names but not its files fails as a model folder problem, saying what failed. */
    @Test fun aWrongModelFolderIsAVozModelFolderException(): Unit = runBlocking {
        val dir = modelDir()
        val wrong = File(context.cacheDir, "voz-wrong").apply { deleteRecursively() }
        dir.walkTopDown().filter { it.isFile }.forEach { f ->
            File(wrong, f.relativeTo(dir).path).apply { parentFile!!.mkdirs() }.writeText("not Voz")
        }
        Voz(context, wrong.absolutePath).use { voz ->
            val e = assertThrows(VozModelFolderException::class.java) { runBlocking { voz.transcribe(FloatArray(16_000)) } }
            assertTrue(e.message!!, e.message!!.isNotEmpty())
        }
        wrong.deleteRecursively()
    }

    @Test fun emptyAudioIsAVozAudioException() {
        Voz(context, modelDir().absolutePath).use { voz ->
            assertThrows(VozAudioException::class.java) { runBlocking { voz.transcribe(FloatArray(0)) } }
        }
    }

    /** The clip repeated to 5 minutes or more, so a transcription is still running a second in. */
    private fun atLeastFiveMinutes(samples: FloatArray): FloatArray =
        FloatArray(maxOf(samples.size, 16_000 * 300)) { samples[it % samples.size] }

    private inline fun timed(block: () -> Unit): Double {
        val start = System.nanoTime()
        block()
        return (System.nanoTime() - start) / 1e9
    }

    private fun readWav(file: File): FloatArray {
        val b = ByteBuffer.wrap(file.readBytes()).order(ByteOrder.LITTLE_ENDIAN)
        var i = 12
        while (i + 8 <= b.limit()) {
            val id = String(ByteArray(4) { b.get(i + it) }, Charsets.US_ASCII)
            val n = b.getInt(i + 4)
            if (id == "data") {
                val count = minOf(n, b.limit() - i - 8) / 2
                return FloatArray(count) { b.getShort(i + 8 + 2 * it) / 32768f }
            }
            i += 8 + n + (n and 1)
        }
        error("no data chunk in $file")
    }

    private companion object { const val MODEL_ID = "voz" }
}
