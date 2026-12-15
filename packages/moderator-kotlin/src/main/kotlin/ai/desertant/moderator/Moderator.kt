package ai.desertant.moderator

import ai.desertant.core.ComputeUnits
import ai.desertant.core.FfiReader
import ai.desertant.core.FfiWriter
import ai.desertant.core.LoadedModel
import ai.desertant.core.Pixels
import android.graphics.Bitmap

/** The catalog id, which is how the shared native layer is asked for Moderator. */
private const val MODEL_ID = "moderator"
private const val MODEL_NAME = "Moderator"

/** How many crops each image is scored on; the image score is the max over crops. */
enum class Quality(internal val nativeValue: Int) {
    /** One center square crop. Cheapest; the right choice for video frames. */
    FAST(0),
    /** Four multiscale tiles: the letterboxed image plus three center zoom-ins. */
    BALANCED(1),
    /** The four tiles and their mirror images, the evaluated setting. Default. */
    ACCURATE(2),
}

/** Which region heads count toward the single NSFW score. */
enum class Policy(internal val nativeValue: Int) {
    /** Any nudity or sexual content, including a bare chest. Default. */
    STANDARD(0),
    /** A bare chest alone does not flag; everything else still does. */
    ALLOW_TOPLESS(1),
}

/** Options for one [Moderator.analyze] call. */
data class Options(
    /** Score at or above which [Moderation.isNSFW] is `true`. */
    val threshold: Double = 0.5,
    val policy: Policy = Policy.STANDARD,
    val quality: Quality = Quality.ACCURATE,
)

/** Per-region confidences in `0..1`, each the max over the scored crops. */
data class Regions(
    val nipples: Double,
    val genitals: Double,
    val buttocks: Double,
    val nude: Double,
    val sexAct: Double,
)

/** The result of analyzing one image. */
data class Moderation(
    /** The NSFW score in `0..1` under the requested policy. */
    val score: Double,
    /** Whether [score] meets the threshold. */
    val isNSFW: Boolean,
    /** Per-region detail, for custom policies and UI. */
    val regions: Regions,
)

/** Thrown when the model cannot be created, loaded, or run. */
class ModeratorException(message: String) : Exception(message)

/**
 * On-device NSFW image detection. Mirrors the Swift SDK: create one `Moderator`
 * and reuse it; the model loads lazily on the first [analyze] (or eagerly via
 * [download]).
 *
 * ```kotlin
 * Moderator(context).use { moderator ->
 *     val result = moderator.analyze(bitmap)
 *     if (result.isNSFW) blur()
 * }
 * ```
 *
 * @param directory the model's home. Files already there are adopted, otherwise
 *   the model is downloaded into it. Omit to use the app cache.
 * @param computeUnits the hardware the model may run on. The Ant Kernels run
 *   it on the CPU whatever the value.
 */
class Moderator @JvmOverloads constructor(
    context: android.content.Context,
    directory: String? = null,
    computeUnits: ComputeUnits = ComputeUnits.ALL,
) : AutoCloseable {
    private val model =
        LoadedModel(MODEL_ID, MODEL_NAME, context, directory, ::ModeratorException, ModeratorNative, null, computeUnits)

    /** Whether the model is available with no network. */
    fun isDownloaded(): Boolean = model.isDownloaded()

    /** Download the model ahead of time so the first [analyze] is instant. */
    suspend fun download() = model.download()

    /**
     * Score a [Bitmap] (any config; hardware bitmaps are copied to software first). Alpha is ignored and color read
     * straight; a bitmap of more than 2^25 pixels is reduced to fit, keeping its aspect ratio.
     */
    suspend fun analyze(bitmap: Bitmap, options: Options = Options()): Moderation =
        analyze(Pixels.payload(bitmap) ?: throw ModeratorException("the bitmap could not be read"), options)

    /**
     * Score raw pixels: `width * height` RGB or RGBA bytes, row-major from the
     * top-left. Alpha is ignored.
     */
    suspend fun analyze(pixels: ByteArray, width: Int, height: Int, options: Options = Options()): Moderation =
        analyze(Pixels.payload(pixels, width, height), options)

    // The input payload must match Sources/Moderator/Binding.swift.
    private suspend fun analyze(input: ByteArray, options: Options): Moderation {
        val opts = FfiWriter().double(options.threshold).int(options.policy.nativeValue)
            .int(options.quality.nativeValue).done()
        return model.run(input, opts, failureMessage = "analysis failed", decode = ::decodeModeration)
    }

    /** Release the native model. Calling this again is a no-op. */
    @Synchronized override fun close() = model.close()
}

private fun decodeModeration(r: FfiReader): Moderation {
    val score = r.double()
    val isNSFW = r.int() == 1
    return Moderation(score, isNSFW, Regions(r.double(), r.double(), r.double(), r.double(), r.double()))
}
