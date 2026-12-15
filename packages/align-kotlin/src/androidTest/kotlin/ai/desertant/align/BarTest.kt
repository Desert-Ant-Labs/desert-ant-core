package ai.desertant.align

import ai.desertant.core.DesertAnt
import androidx.test.ext.junit.runners.AndroidJUnit4
import androidx.test.platform.app.InstrumentationRegistry
import kotlinx.coroutines.test.runTest
import org.json.JSONArray
import org.json.JSONObject
import org.junit.Assert.assertEquals
import org.junit.Assume.assumeTrue
import org.junit.Test
import org.junit.runner.RunWith
import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder
import kotlin.time.Duration.Companion.minutes

/**
 * The accuracy bar on a phone, opt-in with ALIGN_BAR=1: refines every clip in ALIGN_BAR_DIR (default
 * /data/local/tmp/align-bar, holding raw-fw-words.jsonl and wav/) through the public API, three times each, and writes
 * the refined words to out-ant.jsonl in the app's external files directory, for scoring on the host against the
 * human-corrected boundaries. Every run must have gone through the Ant Kernels' file. ALIGN_MODEL_DIR loads the model
 * from a directory already on the device, so a private revision needs no token there.
 */
@RunWith(AndroidJUnit4::class)
class BarTest {
    private val arguments = InstrumentationRegistry.getArguments()

    /** A mono 16-bit PCM wav's samples in -1...1. */
    private fun samples(file: File): FloatArray {
        val bytes = ByteBuffer.wrap(file.readBytes()).order(ByteOrder.LITTLE_ENDIAN)
        var offset = 12
        while (offset + 8 <= bytes.limit()) {
            val id = String(ByteArray(4) { bytes.get(offset + it) }, Charsets.US_ASCII)
            val size = bytes.getInt(offset + 4)
            if (id == "data") return FloatArray(size / 2) { bytes.getShort(offset + 8 + 2 * it) / 32768f }
            offset += 8 + size + size % 2
        }
        error("${file.name} has no data chunk")
    }

    @Test fun theGoldClipsThroughTheAntKernels() = runTest(timeout = 30.minutes) {
        assumeTrue("set ALIGN_BAR=1 to run the bar", arguments.getString("ALIGN_BAR") == "1")
        val dir = File(arguments.getString("ALIGN_BAR_DIR") ?: "/data/local/tmp/align-bar")
        val context = InstrumentationRegistry.getInstrumentation().targetContext
        val align = Align(context, arguments.getString("ALIGN_MODEL_DIR"))
        val out = StringBuilder()
        val millis = mutableListOf<Double>()
        val placements = mutableSetOf<String>()
        try {
            for (line in File(dir, "raw-fw-words.jsonl").readLines().filter { it.isNotBlank() }) {
                val row = JSONObject(line)
                val audio = samples(File(dir, "wav/" + row.getString("file")))
                val input = row.getJSONArray("words")
                val words = List(input.length()) {
                    val w = input.getJSONObject(it)
                    Word(w.getString("text"), w.getDouble("start"), w.getDouble("end"))
                }
                var refined = words
                repeat(3) {
                    val start = System.nanoTime()
                    refined = align.refine(audio, words = words, language = "en")
                    millis += (System.nanoTime() - start) / 1e6
                    val run = DesertAnt.recentRuns("align").last()
                    placements += run.graphs.map { "${it.graph} on ${it.processors.sorted().joinToString("+")}" }
                    assertEquals(setOf("align.antk"), run.graphs.map { it.graph }.toSet())
                }
                val dumped = JSONArray()
                for (w in refined) dumped.put(JSONObject().put("end", w.end).put("start", w.start).put("text", w.text))
                out.append(JSONObject().put("file", row.getString("file")).put("words", dumped)).append('\n')
            }
        } finally {
            align.close()
        }
        File(context.getExternalFilesDir(null), "out-ant.jsonl").writeText(out.toString())
        val sorted = millis.sorted()
        println("ALIGN_BAR ran on ${placements.sorted().joinToString("; ")}")
        println("ALIGN_BAR clips ${millis.size / 3}, refine median ${"%.1f".format(sorted[sorted.size / 2])}ms, first ${"%.1f".format(millis[0])}ms")
    }
}
