package ai.desertant.clips

import java.util.Collections
import java.util.regex.Pattern

private const val DEFAULT_RUN_ON_LIMIT = 320
private const val DEFAULT_PADDING_SECONDS = 0.15
private const val TERMINATORS = ".!?…"
private val grapheme = Pattern.compile("\\X")

/** A recognizer token with its original spacing. Negative or non-finite times represent an untimed token. */
public class TimedWord(
    public val text: String,
    public val startSeconds: Double,
    endSeconds: Double,
) {
    public val endSeconds: Double = if (endSeconds.isFinite()) maxOf(startSeconds, endSeconds) else endSeconds

    internal val isTimed: Boolean
        get() = startSeconds.isFinite() && startSeconds >= 0.0 && endSeconds.isFinite()
}

/** A transcript sentence. [id] is its zero-based position at selection time. */
public class TimedSentence(
    public val id: Int,
    public val text: String,
    public val startSeconds: Double,
    endSeconds: Double,
) {
    init {
        require(id >= 0) { "The sentence ID must be a zero-based transcript index." }
        require(startSeconds.isFinite() && startSeconds >= 0.0 && endSeconds.isFinite()) {
            "Supply finite sentence times in seconds from the start of the recording."
        }
    }

    public val endSeconds: Double = maxOf(startSeconds, endSeconds)

    public companion object {
        /** Group recognizer tokens by terminal punctuation or by the run-on limit in grapheme clusters. */
        @JvmStatic
        @JvmOverloads
        public fun fromWords(words: List<TimedWord>, runOnLimit: Int = DEFAULT_RUN_ON_LIMIT): List<TimedSentence> {
            require(runOnLimit > 0) { "The run-on limit must be positive." }
            val sentences = mutableListOf<TimedSentence>()
            val pending = StringBuilder()
            var start: Double? = null
            var end = 0.0

            fun finish(text: String) {
                val first = start
                if (first != null && text.isNotEmpty()) {
                    sentences.add(TimedSentence(sentences.size, text, first, end))
                }
                pending.clear()
                start = null
            }

            for (word in words) {
                if (start == null && word.text.all(Char::isTranscriptWhitespace)) continue
                pending.append(word.text)
                if (word.isTimed) {
                    if (start == null) start = word.startSeconds
                    end = word.endSeconds
                }
                val text = pending.trim(Char::isTranscriptWhitespace).toString()
                if (text.isEmpty()) continue
                val threshold = if (text.last() in TERMINATORS) 2 else runOnLimit
                if (text.hasGraphemes(threshold)) finish(text)
            }
            finish(pending.trim(Char::isTranscriptWhitespace).toString())
            return Collections.unmodifiableList(sentences)
        }
    }
}

/** A span of the recording, in seconds from the recording's start. */
public class TimeRange internal constructor(public val startSeconds: Double, public val endSeconds: Double) {
    public val durationSeconds: Double get() = endSeconds - startSeconds
}

/** A selected transcript moment. Rank zero is the highest-scoring result. */
public class Clip internal constructor(
    public val rank: Int,
    sentenceIndices: List<Int>,
    public val text: String,
    public val score: Double,
    public val percentile: Double,
    public val estimatedDurationSeconds: Double,
) {
    public val sentenceIndices: List<Int> = Collections.unmodifiableList(sentenceIndices.toList())

    /**
     * Map this clip to the original timed transcript. The padding on each side takes up to half the
     * adjacent silence. Ranges that touch or overlap are combined. Missing sentence IDs are skipped.
     */
    @JvmOverloads
    public fun playbackRanges(
        transcript: List<TimedSentence>,
        paddingSeconds: Double = DEFAULT_PADDING_SECONDS,
    ): List<TimeRange> {
        require(paddingSeconds.isFinite() && paddingSeconds >= 0.0) { "Playback padding must be finite and non-negative." }
        val byId = HashMap<Int, TimedSentence>(transcript.size)
        for (sentence in transcript) {
            if (sentence.id !in byId) byId[sentence.id] = sentence
        }
        val spans = sentenceIndices.mapNotNull { id ->
            val sentence = byId[id] ?: return@mapNotNull null
            val before = byId[id - 1]?.let { sentence.startSeconds - it.endSeconds } ?: sentence.startSeconds
            val after = byId[id + 1]?.let { it.startSeconds - sentence.endSeconds } ?: Double.POSITIVE_INFINITY
            TimeRange(
                maxOf(0.0, sentence.startSeconds - paddingShare(before, paddingSeconds)),
                sentence.endSeconds + paddingShare(after, paddingSeconds),
            )
        }.sortedBy { it.startSeconds }

        val merged = mutableListOf<TimeRange>()
        for (span in spans) {
            val last = merged.lastOrNull()
            if (last != null && span.startSeconds <= last.endSeconds) {
                merged[merged.lastIndex] = TimeRange(last.startSeconds, maxOf(last.endSeconds, span.endSeconds))
            } else {
                merged.add(span)
            }
        }
        return Collections.unmodifiableList(merged)
    }

    /** Sum the playable spans, excluding the gaps between them. */
    @JvmOverloads
    public fun playbackDuration(
        transcript: List<TimedSentence>,
        paddingSeconds: Double = DEFAULT_PADDING_SECONDS,
    ): Double = playbackRanges(transcript, paddingSeconds).sumOf { it.durationSeconds }
}

internal fun paddingShare(silence: Double, limit: Double): Double = minOf(limit, maxOf(0.0, silence / 2.0))

private fun Char.isTranscriptWhitespace(): Boolean =
    Character.isSpaceChar(this) || this in '\t'..'\r' || this == '\u0085'

internal fun String.hasGraphemes(count: Int): Boolean {
    if (length < count) return false
    val matches = grapheme.matcher(this)
    repeat(count) { if (!matches.find()) return false }
    return true
}
