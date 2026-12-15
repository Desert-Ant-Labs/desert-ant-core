package ai.desertant.gist

import androidx.test.core.app.ApplicationProvider
import androidx.test.ext.junit.runners.AndroidJUnit4
import androidx.test.platform.app.InstrumentationRegistry
import kotlinx.coroutines.runBlocking
import org.json.JSONArray
import org.json.JSONObject
import org.junit.Assume.assumeTrue
import org.junit.Test
import org.junit.runner.RunWith
import java.io.File

/**
 * Gist's bar on one Android device, off unless the `gistBar` instrumentation argument names a directory holding the
 * release files under `release/` and the texts as `bar_texts.json`. Writes `out.txt` there: per text, the 36 scores in
 * the config's slug order as float32 bit patterns, from one Gist, the same Gist again, and a second Gist.
 */
@RunWith(AndroidJUnit4::class)
class BarTest {
    @Test fun scoresTheBarTexts() = runBlocking {
        val dir = InstrumentationRegistry.getArguments().getString("gistBar")
        assumeTrue("set -e gistBar <dir> to score the bar", dir != null)
        val root = File(dir!!)
        val context = ApplicationProvider.getApplicationContext<android.content.Context>()
        val release = root.resolve("release").path
        val slugs = JSONObject(root.resolve("release/gist_config.json").readText()).getJSONArray("slugs")
            .let { a -> List(a.length()) { a.getString(it) } }
        val texts = JSONArray(root.resolve("bar_texts.json").readText())
            .let { a -> List(a.length()) { a.getJSONObject(it).getString("text") } }
        val hex = { s: Map<String, Double> ->
            slugs.joinToString(" ") { "%08x".format(java.lang.Float.floatToRawIntBits((s[it] ?: 0.0).toFloat())) }
        }
        Gist(context, release).use { one ->
            Gist(context, release).use { two ->
                root.resolve("out.txt").printWriter().use { out ->
                    for (t in texts) out.println("${hex(one.scores(t))} | ${hex(one.scores(t))} | ${hex(two.scores(t))} | ")
                }
            }
        }
    }
}
