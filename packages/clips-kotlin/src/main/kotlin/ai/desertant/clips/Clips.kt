package ai.desertant.clips

import ai.desertant.core.ComputeUnits
import ai.desertant.core.FfiReader
import ai.desertant.core.FfiWriter
import ai.desertant.core.LoadedModel
import ai.desertant.core.ModelFailure
import ai.desertant.core.NativeModelApi
import android.content.Context
import java.nio.BufferUnderflowException
import java.util.Collections
import kotlinx.coroutines.CoroutineDispatcher
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext

private const val DEFAULT_CLIP_LIMIT = 10
private const val AUTOMATIC_LIMIT = 0
private const val MIN_SENTENCES_PER_CLIP = 3

/** The maximum number of clips to search for. */
public sealed interface ClipLimit {
    /** Set the limit from the transcript's estimated spoken duration. */
    public object Automatic : ClipLimit

    public class Fixed(public val count: Int) : ClipLimit {
        init {
            require(count > 0) { "The clip limit must be positive. Use ClipLimit.Automatic for a duration-based limit." }
        }
    }
}

/** A failure to create, load, or run Clips. */
public class ClipsException internal constructor(
    public val kind: Kind,
    message: String,
    cause: Throwable? = null,
) : Exception(message, cause) {
    public enum class Kind {
        INVALID_MODEL,
        INVALID_INPUT,
        MODEL_UNAVAILABLE,
        UNREACHABLE,
        UNSUPPORTED_DEVICE,
        FAILED,
    }
}

/**
 * Finds ranked, non-overlapping clips in a transcript. Reuse the instance and close it when finished.
 *
 * @param directory Optional model home. The app cache is used by default.
 */
public class Clips internal constructor(
    context: Context,
    directory: String?,
    native: NativeModelApi,
) : AutoCloseable {
    @JvmOverloads
    public constructor(context: Context, directory: String? = null) : this(context, directory, ClipsNative)

    private val model = LoadedModel(
        "clips", "Clips", context, directory, ::clipsOperationFailed, native, ::clipsOperationFailed,
        computeUnits = ComputeUnits.CPU_ONLY,
    )
    private val selection = ClipSelection(Dispatchers.Default) { input, options, decode ->
        model.run(input, options, "Clip selection failed.", decode)
    }

    /** Whether the pinned model files are available offline. Call from a worker thread. */
    public fun isDownloaded(): Boolean = model.isDownloaded()

    /**
     * Fetch and load the model ahead of the first selection.
     *
     * @throws ClipsException if loading fails.
     */
    public suspend fun download(): Unit = model.download()

    /**
     * Pass one string per sentence in spoken order. Results are ranked best first.
     * A transcript with fewer than three sentences returns an empty list.
     *
     * @throws ClipsException if selection fails.
     */
    public suspend fun clips(
        transcript: List<String>,
        limit: ClipLimit = ClipLimit.Fixed(DEFAULT_CLIP_LIMIT),
    ): List<Clip> = selection.clips(transcript, limit)

    public override fun close(): Unit = model.close()
}

internal class ClipSelection(
    private val dispatcher: CoroutineDispatcher,
    private val run: suspend (ByteArray, ByteArray, (FfiReader) -> List<Clip>) -> List<Clip>,
) {
    suspend fun clips(
        transcript: List<String>,
        limit: ClipLimit = ClipLimit.Fixed(DEFAULT_CLIP_LIMIT),
    ): List<Clip> = withContext(dispatcher) {
        val sentences = transcript.toList()
        val count = when (limit) {
            ClipLimit.Automatic -> AUTOMATIC_LIMIT
            is ClipLimit.Fixed -> limit.count
        }
        run(FfiWriter().strings(sentences).done(), FfiWriter().int(count).done()) { reader ->
            decodeClips(reader, sentences.size, count)
        }
    }
}

internal fun decodeClips(reader: FfiReader, sentenceCount: Int, limit: Int): List<Clip> {
    try {
        val maximum = sentenceCount / MIN_SENTENCES_PER_CLIP
        val count = reader.int()
        require(count in 0..maximum && (limit == AUTOMATIC_LIMIT || count <= limit))
        if (count == 0) {
            require(!reader.hasRemaining())
            return emptyList()
        }
        val used = BooleanArray(sentenceCount)
        var previousScore = Double.POSITIVE_INFINITY
        val clips = List(count) { rank ->
            val spanSize = reader.int()
            require(spanSize in MIN_SENTENCES_PER_CLIP..sentenceCount)
            var previousIndex: Int? = null
            val indices = List(spanSize) {
                val index = reader.int()
                require(index in used.indices && !used[index])
                previousIndex?.let { require(index == it + 1) }
                previousIndex = index
                used[index] = true
                index
            }
            val text = reader.string()
            val score = reader.double()
            val percentile = reader.double()
            val duration = reader.double()
            require(score.isFinite() && score <= previousScore)
            require(percentile in 0.0..1.0 && duration.isFinite() && duration >= 0.0)
            previousScore = score
            Clip(rank, indices, text, score, percentile, duration)
        }
        require(!reader.hasRemaining())
        return Collections.unmodifiableList(clips)
    } catch (error: BufferUnderflowException) {
        throw invalidClipResponse(error)
    } catch (error: NegativeArraySizeException) {
        throw invalidClipResponse(error)
    } catch (error: IllegalArgumentException) {
        throw invalidClipResponse(error)
    }
}

private fun invalidClipResponse(cause: Exception): ClipsException = ClipsException(
    ClipsException.Kind.FAILED,
    "The model returned an invalid clip response. Check that the app uses matching SDK versions.",
    cause,
)

private fun clipsOperationFailed(message: String): ClipsException =
    ClipsException(ClipsException.Kind.FAILED, message)

internal fun clipsOperationFailed(failure: ModelFailure): ClipsException {
    val kind = when (failure.kind) {
        ModelFailure.Kind.INVALID_MODEL -> ClipsException.Kind.INVALID_MODEL
        ModelFailure.Kind.INVALID_INPUT -> ClipsException.Kind.INVALID_INPUT
        ModelFailure.Kind.MODEL_UNAVAILABLE -> ClipsException.Kind.MODEL_UNAVAILABLE
        ModelFailure.Kind.UNREACHABLE -> ClipsException.Kind.UNREACHABLE
        ModelFailure.Kind.UNSUPPORTED -> ClipsException.Kind.UNSUPPORTED_DEVICE
        ModelFailure.Kind.FAILED, ModelFailure.Kind.CANCELLED -> ClipsException.Kind.FAILED
    }
    return ClipsException(kind, failure.message.ifBlank { "Clips failed." })
}
