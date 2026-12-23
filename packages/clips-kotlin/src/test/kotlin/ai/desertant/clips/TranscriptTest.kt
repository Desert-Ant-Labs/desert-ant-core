package ai.desertant.clips

import org.junit.Assert.assertEquals
import org.junit.Assert.assertThrows
import org.junit.Assert.assertTrue
import org.junit.Test

class TranscriptTest {
    @Test fun wordsKeepSpacingAndUseTheFirstAndLastTimedWord() {
        val sentences = TimedSentence.fromWords(listOf(
            TimedWord("  ", 0.0, 1.0),
            TimedWord("Placed", 5.0, 6.0),
            TimedWord(" unplaced", -1.0, -1.0),
            TimedWord(".", 6.0, 7.0),
            TimedWord(" 次", 8.0, 9.0),
            TimedWord("です！", 9.0, 10.0),
        ))

        assertEquals(listOf(0, 1), sentences.map { it.id })
        assertEquals(listOf("Placed unplaced.", "次です！"), sentences.map { it.text })
        assertEquals(listOf(5.0, 8.0), sentences.map { it.startSeconds })
        assertEquals(listOf(7.0, 10.0), sentences.map { it.endSeconds })
    }

    @Test fun runOnLimitCountsGraphemesAndKeepsTheTail() {
        val combined = "e\u0301"
        val words = listOf(
            TimedWord(combined, 0.0, 1.0),
            TimedWord(combined, 1.0, 2.0),
            TimedWord(" tail", 2.0, 3.0),
        )
        val sentences = TimedSentence.fromWords(words, runOnLimit = 2)

        assertEquals(listOf(combined + combined, "tail"), sentences.map { it.text })
        assertEquals(listOf(2.0, 3.0), sentences.map { it.endSeconds })
        assertTrue(TimedSentence.fromWords(emptyList()).isEmpty())
        assertTrue(TimedSentence.fromWords(listOf(TimedWord("untimed.", Double.NaN, Double.NaN))).isEmpty())
        assertThrows(IllegalArgumentException::class.java) { TimedSentence.fromWords(words, runOnLimit = 0) }
    }

    @Test fun playbackMergesContinuousSpeechAndCutsLongPauses() {
        val transcript = listOf(
            TimedSentence(0, "A.", 0.0, 1.0),
            TimedSentence(1, "B.", 1.0, 2.0),
            TimedSentence(2, "C.", 30.0, 31.0),
        )
        val clip = clip(0, 1, 2)

        assertEquals(listOf(0.0 to 2.15, 29.85 to 31.15), clip.playbackRanges(transcript).endpoints())
        assertEquals(3.45, clip.playbackDuration(transcript), 1e-12)
        assertEquals(listOf(0.0 to 2.0, 30.0 to 31.0), clip.playbackRanges(transcript, 0.0).endpoints())
        assertEquals(listOf(1.0 to 2.15), clip(1).playbackRanges(transcript).endpoints())
    }

    @Test fun halfTheGapCapsPaddingAndTouchingRangesMerge() {
        val transcript = listOf(TimedSentence(0, "A.", 0.0, 1.0), TimedSentence(1, "B.", 1.25, 2.0))

        assertEquals(listOf(0.0 to 1.125), clip(0).playbackRanges(transcript).endpoints())
        assertEquals(listOf(1.125 to 2.15), clip(1).playbackRanges(transcript).endpoints())
        assertEquals(listOf(0.0 to 2.15), clip(1, 0, 99).playbackRanges(transcript).endpoints())
        assertEquals(listOf(0.0 to 1.0), clip(0).playbackRanges(transcript, 0.0).endpoints())
        assertThrows(IllegalArgumentException::class.java) { clip(0).playbackRanges(transcript, -1.0) }
        assertThrows(IllegalArgumentException::class.java) { TimedSentence(0, "A.", Double.NaN, 1.0) }
    }

    private fun clip(vararg indices: Int): Clip = Clip(0, indices.toList(), "", 0.0, 1.0, 0.0)

    private fun List<TimeRange>.endpoints(): List<Pair<Double, Double>> = map { it.startSeconds to it.endSeconds }
}
