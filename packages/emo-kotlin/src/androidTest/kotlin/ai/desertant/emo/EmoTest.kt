package ai.desertant.emo

import ai.desertant.androidtest.assertRecordsWhereItRan
import androidx.test.core.app.ApplicationProvider
import androidx.test.ext.junit.runners.AndroidJUnit4
import androidx.test.platform.app.InstrumentationRegistry
import kotlinx.coroutines.runBlocking
import kotlinx.coroutines.test.runTest
import org.json.JSONObject
import org.junit.After
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Before
import org.junit.Test
import org.junit.runner.RunWith

/**
 * Instrumented tests for the Android binding, exercising the real on-device path
 * via JNI: platform JSON via CHostBridge, LiteRT inference, and the
 * static-stdlib runtime. No model ships with the AAR, so the model is downloaded
 * into the instrumentation app's cache on the first run and reused afterward.
 */
@RunWith(AndroidJUnit4::class)
class EmoTest {
    private lateinit var emo: Emo

    @Before fun setUp() {
        emo = Emo(ApplicationProvider.getApplicationContext())
        runBlocking { emo.download() }   // fetch once up front; cached afterward
    }
    // Null-safe: if setUp() throws, an unguarded close() replaces the real
    // failure with UninitializedPropertyAccessException and hides the cause.
    @After fun tearDown() { if (::emo.isInitialized) emo.close() }

    @Test fun suggestsForEnglishPhrase() = runTest {
        val suggestions = emo.suggestions("Pay my bills", limit = 5)
        assertTrue("expected suggestions", suggestions.isNotEmpty())
        assertTrue("got ${suggestions.map { it.emoji }}",
            suggestions.any { it.emoji in listOf("💰", "💳", "🧾", "🏦", "📄") })
        assertRecordsWhereItRan("emo")
    }

    @Test fun ranksByConfidence() = runTest {
        val suggestions = emo.suggestions("book a flight to Tokyo", limit = 3)
        assertEquals(3, suggestions.size)
        assertTrue(suggestions[0].confidence >= suggestions[1].confidence)
        assertTrue(suggestions.all { it.confidence in 0.0..1.0 })
    }

    @Test fun emptyInputReturnsEmpty() = runTest {
        assertTrue(emo.suggestions("   ").isEmpty())
    }

    @Test fun multilingualRankingMatchesTheSharedGolden() = runTest {
        val assets = InstrumentationRegistry.getInstrumentation().context.assets
        val golden = assets.open("emo_ranking_golden.json").bufferedReader().use { JSONObject(it.readText()) }
        val cases = golden.getJSONArray("cases")
        assertTrue(cases.length() > 0)
        for (index in 0 until cases.length()) {
            val row = cases.getJSONObject(index)
            val text = row.getString("text")
            val ranks = row.getJSONArray("ranks")
            val expected = List(ranks.length()) { ranks.getJSONObject(it) }
            val got = emo.suggestions(text, limit = expected.size)
            assertEquals(text, expected.map { it.getString("label") }, got.map { it.emoji })
            for ((suggestion, rank) in got.zip(expected)) {
                assertEquals(text, rank.getDouble("score"), suggestion.confidence, golden.getDouble("tolerance"))
            }
        }
    }
}
