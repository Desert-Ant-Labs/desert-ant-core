package ai.desertant.title

import android.content.Context
import ai.desertant.core.ComputeUnits
import ai.desertant.core.FfiWriter
import ai.desertant.core.LoadedModel
import ai.desertant.core.ModelFailure
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext

// The pinned Granite byte-level vocabulary has at most 128 bytes per token.
// This cap leaves room for anything that fits the 1,280-token context, even
// when the tokenizer compresses long runs of whitespace into single tokens.
private const val MAX_PASSAGE_UTF16 = 128 * 1_280

internal fun encodePassage(text: String): ByteArray {
    var end = minOf(text.length, MAX_PASSAGE_UTF16)
    if (end < text.length && text[end - 1].isHighSurrogate() && text[end].isLowSurrogate()) {
        end--
    }
    return FfiWriter().string(text.substring(0, end)).done()
}

/** A short title and description written on device. */
data class Card(val title: String, val description: String) {
    val isEmpty: Boolean get() = title.isEmpty() && description.isEmpty()
}

/** Thrown when Title cannot be loaded or run. */
open class TitleException(message: String) : Exception(message)

/** Title can't run on this device: the Ant Kernels, its only runtime here, fail their self-test or can't load its file. */
class TitleUnsupportedException(message: String) : TitleException(message)

internal fun titleException(failure: ModelFailure): TitleException = when (failure.kind) {
    ModelFailure.Kind.UNSUPPORTED -> TitleUnsupportedException(failure.message)
    else -> TitleException(failure.message)
}

/**
 * Writes cards for passages of text. Reuse one instance to keep the model loaded.
 *
 * @param directory Optional model home containing `ant/title.antk`.
 * If the file is absent, the SDK downloads it there. The default is the app cache.
 * @param computeUnits the hardware Title may run on. Title runs on the CPU on Android, so a GPU or NPU preference
 * logs that it has no path and loads as [ComputeUnits.ALL].
 */
class Titles @JvmOverloads constructor(
    context: Context,
    directory: String? = null,
    computeUnits: ComputeUnits = ComputeUnits.ALL,
) : AutoCloseable {
    private val model = LoadedModel("title", "Title", context, directory, ::TitleException, TitleNative, ::titleException, computeUnits)

    /** Whether the model files are available offline. */
    fun isDownloaded(): Boolean = model.isDownloaded()

    /** Fetch and load the model ahead of the first call to [describe]. */
    suspend fun download() = model.download()

    /** Generate one card. Long passages are shortened to fit the model's context. */
    suspend fun describe(text: String): Card = withContext(Dispatchers.Default) {
        model.run(encodePassage(text), failureMessage = "Title generation failed") { reader ->
            Card(reader.string(), reader.string())
        }
    }

    override fun close() = model.close()
}
