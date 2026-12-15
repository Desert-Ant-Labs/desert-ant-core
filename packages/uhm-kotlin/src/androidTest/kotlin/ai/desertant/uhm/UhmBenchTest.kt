package ai.desertant.uhm

import android.os.Build
import android.system.Os
import android.util.Log
import androidx.test.ext.junit.runners.AndroidJUnit4
import androidx.test.platform.app.InstrumentationRegistry
import kotlinx.coroutines.runBlocking
import org.json.JSONArray
import org.json.JSONObject
import org.junit.Assume.assumeTrue
import org.junit.Test
import org.junit.runner.RunWith
import kotlin.math.PI
import kotlin.math.sin

// Opt-in: UHM_BENCH=1 logs one UHM_BENCH JSON line (tag UhmBench). Run one process per config so
// "cold" is cold; the arguments are read as instrumentation arguments (`am instrument -e K V`):
//   UHM_BENCH_BACKEND   cpu | gpu | auto (default auto, the SDK default); DAL_LITERT_ACCELERATOR
//   UHM_BENCH_THREADS   CPU threads (default: the SDK heuristic); DAL_LITERT_THREADS
//   UHM_BENCH_CLIPS     comma-separated clip lengths in seconds (default 5,15,30,60,300)
//   UHM_BENCH_N         warm runs per clip (default 7)
// Latency does not depend on the audio's content (the graph's shape is fixed), so the clip is synthetic.
@RunWith(AndroidJUnit4::class)
class UhmBenchTest {
    private val args = InstrumentationRegistry.getArguments()
    private val tag = "UhmBench"

    private fun clip(seconds: Int) = FloatArray(seconds * 16_000) { i ->
        val t = i / 16_000.0
        ((0.5 + 0.5 * sin(2 * PI * 4 * t)) * 0.2 * sin(2 * PI * 180 * t)).toFloat()
    }

    private fun benchName(path: String): String {
        require(path.endsWith(".antk")) { "Android Uhm runs Ant Kernels (.antk) only, got: $path" }
        return "ant/uhm.antk"
    }

    // UHM_BENCH_PCM=/data/local/tmp/a.f32,/data/local/tmp/b.f32 (16 kHz mono float32 LE) logs the
    // detected spans, one `UHM_SPANS <file> <start> <end> <confidence>` line each, for scoring off device.
    @Test fun spans() = runBlocking {
        val files = args.getString("UHM_BENCH_PCM")?.split(",")
        assumeTrue("set UHM_BENCH_PCM", files != null)
        Os.setenv("DAL_LITERT_ACCELERATOR", args.getString("UHM_BENCH_BACKEND") ?: "auto", true)
        val context = InstrumentationRegistry.getInstrumentation().targetContext
        val custom = args.getString("UHM_BENCH_MODEL")
        val uhm = if (custom != null) {
            val dir = java.io.File(context.filesDir, "bench-model").apply { deleteRecursively(); java.io.File(this, "ant").mkdirs() }
            java.io.File(custom).copyTo(java.io.File(dir, benchName(custom)), overwrite = true)
            Uhm(context, dir.path)
        } else Uhm(context)
        try {
            uhm.download()
            for (path in files!!) {
                val bytes = java.io.File(path).readBytes()
                val buf = java.nio.ByteBuffer.wrap(bytes).order(java.nio.ByteOrder.LITTLE_ENDIAN).asFloatBuffer()
                val samples = FloatArray(buf.remaining()).also { buf.get(it) }
                val result = uhm.detect(samples, 16_000.0, Options(minConfidence = args.getString("UHM_BENCH_MIN_CONF")?.toDouble() ?: 0.65))
                val name = java.io.File(path).nameWithoutExtension
                if (Log.isLoggable(tag, Log.INFO)) {
                    for (f in result.fillers) {
                        Log.i(tag, "UHM_SPANS $name ${f.start} ${f.end} ${f.confidence}")
                    }
                    Log.i(tag, "UHM_SPANS_DONE $name ${result.fillers.size}")
                }
            }
        } finally { uhm.close() }
    }

    @Test fun realtimeFactor() = runBlocking {
        assumeTrue("set UHM_BENCH", args.getString("UHM_BENCH") != null)
        val n = args.getString("UHM_BENCH_N")?.toIntOrNull() ?: 7
        val clips = (args.getString("UHM_BENCH_CLIPS") ?: "5,15,30,60,300").split(",").map { it.trim().toInt() }
        val backend = args.getString("UHM_BENCH_BACKEND") ?: "auto"
        val threads = args.getString("UHM_BENCH_THREADS")
        // The native layer reads these with getenv when the model compiles.
        Os.setenv("DAL_LITERT_ACCELERATOR", backend, true)
        args.getString("UHM_BENCH_DEPTH")?.let { Os.setenv("DAL_RUN_DEPTH", it, true) }
        if (args.getString("UHM_BENCH_TIMING") != null) Os.setenv("DAL_LITERT_TIMING", "1", true)
        if (threads != null) Os.setenv("DAL_LITERT_THREADS", threads, true)

        val soc = if (Build.VERSION.SDK_INT >= 31) "${Build.SOC_MANUFACTURER} ${Build.SOC_MODEL}" else Build.HARDWARE
        val out = JSONObject()
            .put("runtime", "android ${Build.MANUFACTURER} ${Build.MODEL} api ${Build.VERSION.SDK_INT} ${Build.SUPPORTED_ABIS.first()}")
            .put("soc", soc)
            .put("backend", backend)
            .put("threads", threads ?: "default")
        val context = InstrumentationRegistry.getInstrumentation().targetContext
        // UHM_BENCH_MODEL=/data/local/tmp/x.tflite benchmarks that file instead of the published one.
        val custom = args.getString("UHM_BENCH_MODEL")
        val uhm = if (custom != null) {
            val dir = java.io.File(context.filesDir, "bench-model").apply { deleteRecursively(); java.io.File(this, "ant").mkdirs() }
            java.io.File(custom).copyTo(java.io.File(dir, benchName(custom)), overwrite = true)
            out.put("model", custom)
            Uhm(context, dir.path)
        } else {
            Uhm(context)
        }
        try {
            uhm.download()
            // The first detect loads and compiles the model, so it is the cold cost plus one run.
            val first = clip(clips.first())
            var t = System.nanoTime()
            val firstResult = uhm.detect(first)
            out.put("first_detect_ms", (System.nanoTime() - t) / 1_000_000)
            out.put("first_fillers", firstResult.fillers.size)
            val rows = JSONArray()
            for (seconds in clips) {
                val samples = clip(seconds)
                val runs = (1..n).map {
                    t = System.nanoTime()
                    uhm.detect(samples)
                    (System.nanoTime() - t) / 1e6
                }.sorted()
                val median = runs[runs.size / 2]
                rows.put(
                    JSONObject().put("audio_seconds", seconds).put("warm_ms_median", median.toLong())
                        .put("warm_ms_min", runs.first().toLong()).put("warm_ms_p90", runs[minOf(runs.size - 1, runs.size * 9 / 10)].toLong())
                        .put("realtime_factor", "%.1f".format(seconds * 1000 / median).toDouble()),
                )
            }
            out.put("clips", rows)
        } finally {
            uhm.close()
        }
        if (Log.isLoggable(tag, Log.INFO)) Log.i(tag, "UHM_BENCH $out")
        println("UHM_BENCH $out")
    }
}
