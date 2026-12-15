package ai.desertant.tongue

import ai.desertant.core.HostBridge
import android.content.Context
import org.json.JSONObject
import java.util.Locale

/**
 * On-device language identification for short text, across 84 languages.
 *
 * ```kotlin
 * val tongue = Tongue.bundled(context)
 * tongue.detect("kann ich das haben").language   // "de"
 * ```
 *
 * The model is the SDK's Swift core in this artifact's native library, the same
 * code the Swift and JavaScript SDKs run. It needs no inference runtime. A
 * detection can run on any thread.
 */
public class Tongue internal constructor(private var handle: Long) : AutoCloseable {
    public companion object {
        /**
         * Load the model bundled in this artifact's resources.
         *
         * [context] gives the license its app (the package name) and the store
         * that keeps it, as for every model ([HostBridge.attach]).
         */
        @JvmStatic
        public fun bundled(context: Context): Tongue {
            val resources = Tongue::class.java
            val metadata = resources.getResourceAsStream("/tongue_meta.json")?.use { it.readBytes() }
                ?: throw TongueException("tongue_meta.json is missing from the artifact resources")
            val weights = resources.getResourceAsStream("/tongue_int8.bin")?.use { it.readBytes() }
                ?: throw TongueException("tongue_int8.bin is missing from the artifact resources")
            return load(context, metadata, weights)
        }

        /**
         * Load from raw bytes, for an on-demand download or a custom build.
         * [context] is as in [bundled].
         */
        @JvmStatic
        public fun of(metadataJson: String, weightBytes: ByteArray, context: Context): Tongue =
            load(context, metadataJson.toByteArray(), weightBytes)
    }

    /**
     * Waits for the license requests in flight, before a short-lived process
     * exits. False when requests are left. It can block for about 20 seconds,
     * so call it off the main thread.
     */
    public fun flushLicenses(): Boolean = TongueNative.flushLicenses()

    /** Identify the language of a short string. */
    @JvmOverloads
    public fun detect(text: String, topK: Int = 3): Detection {
        require(topK >= 0) { "topK must be 0 or more, got $topK" }
        val json = TongueNative.detect(handle, text.toByteArray(), topK)
            ?: throw IllegalStateException("This Tongue was closed")
        val detection = JSONObject(json.toString(Charsets.UTF_8))
        val route = detection.getJSONObject("route")
        val candidates = detection.getJSONArray("candidates")
        return Detection(
            normalized = detection.getString("normalized"),
            candidates = List(candidates.length()) {
                val candidate = candidates.getJSONObject(it)
                Prediction(candidate.getString("language"), candidate.getDouble("probability"))
            },
            reliability = Reliability.valueOf(detection.getString("reliability").uppercase(Locale.ROOT)),
            route = Route(
                Verdict.valueOf(route.getString("verdict").uppercase(Locale.ROOT)),
                route.getJSONArray("candidates").let { all -> List(all.length()) { all.getString(it) } },
                if (route.isNull("script")) null else route.getString("script"),
            ),
            isTooCloseToCall = detection.getBoolean("isTooCloseToCall"),
        )
    }

    /** Releases the model. A later [detect] throws. */
    @Synchronized
    override fun close() {
        if (handle == 0L) return
        TongueNative.destroy(handle)
        handle = 0
    }
}

// A missing or mismatched native library fails the load, as it does for every
// model, and it is checked before anything else touches the core: until the
// versions are known to match, only the handshake is safe to call. The core
// asks for the license when the bytes are a model. Internal, not private: lint
// counts a private one as a synthetic accessor for the companion.
internal fun load(context: Context, metadata: ByteArray, weights: ByteArray): Tongue {
    TongueNative.ensureLoaded()
    HostBridge.attach(context)
    val answer = TongueNative.create(metadata, weights).toString(Charsets.UTF_8)
    if (answer.startsWith("!")) throw TongueException(answer.drop(1))
    return Tongue(answer.toLong())
}

/** How much to trust an answer. */
public enum class Reliability { CONFIDENT, LIKELY, TENTATIVE, EMPTY }

/** Which stage answered. */
public enum class Verdict { DECISIVE, NARROWING, AMBIGUOUS }

public data class Prediction(
    /** ISO 639-1 or 639-3 code. */
    val language: String,
    val probability: Double,
)

public data class Route(
    val verdict: Verdict,
    val candidates: List<String>,
    val script: String?,
)

public data class Detection(
    val normalized: String,
    val candidates: List<Prediction>,
    val reliability: Reliability,
    val route: Route,
    /**
     * True when the top two ranked candidates are too close to separate. Present
     * both rather than crowning one: `"la casa"` is equally Italian and Spanish,
     * and saying so is more useful than picking. Detection ranks the runner-up
     * whatever `topK` is, so this holds even when one candidate was returned;
     * ask for two to show them.
     */
    val isTooCloseToCall: Boolean = tooCloseToCall(candidates),
) {
    public val language: String? get() = candidates.firstOrNull()?.language
}

internal fun tooCloseToCall(ranked: List<Prediction>): Boolean =
    ranked.size > 1 && ranked[0].probability - ranked[1].probability < 0.12

public class TongueException(message: String) : RuntimeException(message)
