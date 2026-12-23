package ai.desertant.core

import android.content.Context

/**
 * Process-wide Desert Ant configuration. Call once at launch, before the first model call:
 *
 * ```kotlin
 * DesertAnt.configure(apiKey = "dal_...")
 * ```
 */
object DesertAnt {
    @Volatile
    private var configuredApiKey: String? = null

    internal val currentApiKey: String? get() = configuredApiKey

    /** Sets the API key that license requests send. */
    @JvmStatic
    fun configure(apiKey: String) {
        configuredApiKey = apiKey
    }

    /**
     * The least severe level the SDK writes, for every model in the app: the
     * SDK's own messages and the runtime's. [LogLevel.WARNING] by default. Set
     * it before the first model loads; the native core reads it then.
     */
    @JvmStatic
    @Volatile
    var logLevel: LogLevel = LogLevel.WARNING

    /**
     * Seconds a model download may go without a byte before it fails, headers
     * included. 30 by default; set it with [setDownloadLimits].
     */
    @JvmStatic
    @Volatile
    var stallSeconds: Double = 30.0
        private set

    /**
     * Seconds a model's files may take to download in all before the download
     * fails. 1800 by default; set it with [setDownloadLimits].
     */
    @JvmStatic
    @Volatile
    var fetchSeconds: Double = 1800.0
        private set

    /**
     * Set how long a model download may wait, before a model downloads: either
     * limit or both, in seconds above 0, or [Double.POSITIVE_INFINITY] for none.
     * A value that isn't seconds above 0 throws [IllegalArgumentException], and
     * neither limit changes.
     *
     * ```kotlin
     * DesertAnt.setDownloadLimits(stallSeconds = 60.0, fetchSeconds = 3600.0)
     * ```
     */
    @JvmStatic
    @JvmOverloads
    @Synchronized
    fun setDownloadLimits(stallSeconds: Double? = null, fetchSeconds: Double? = null) {
        for ((name, value) in listOf("stallSeconds" to stallSeconds, "fetchSeconds" to fetchSeconds)) {
            require(value == null || value > 0) {
                "DesertAnt.setDownloadLimits: $name takes seconds above 0 (Infinity for no limit), not ${shown(value!!)}"
            }
        }
        stallSeconds?.let { this.stallSeconds = it }
        fetchSeconds?.let { this.fetchSeconds = it }
    }

    /** 30 rather than 30.0, as the Swift and JavaScript SDKs write it. */
    private fun shown(value: Double): String = when {
        value.isNaN() -> "NaN"
        value.isInfinite() -> if (value > 0) "Infinity" else "-Infinity"
        value == Math.rint(value) && Math.abs(value) < 1e15 -> value.toLong().toString()
        else -> value.toString()
    }

    /**
     * Receives every message instead of logcat: the level, what wrote it
     * (`core`, `http`, a model id), and the message. Null (the
     * default) writes to logcat under the `DesertAnt` tag. Called on whatever
     * thread logged, which may be a runtime's worker.
     */
    @JvmStatic
    @Volatile
    var logger: ((level: LogLevel, source: String, message: String) -> Unit)? = null

    /**
     * The last 256 model calls in this process, oldest first, each with the
     * processors its graphs ran on. Pass a catalog id (`"eye"`) to keep one
     * model's.
     *
     * Optional, and meant for debugging: nothing needs it to run a model. The
     * history lives in memory only, is never sent anywhere, and starts empty
     * in every process. A graph a model runs off the call's own task may be
     * missing from its record. On an emulator every graph runs on the CPU.
     */
    @JvmStatic
    @JvmOverloads
    fun recentRuns(modelId: String? = null): List<RunRecord> = RunHistory.snapshot(modelId)

    /** Empty the [recentRuns] history, for example between two measurements. */
    @JvmStatic
    fun clearRecentRuns() = RunHistory.clear()

    /**
     * Returns any SDK setup issues found and logs them as warnings regardless of [logLevel].
     * Checks the shared native library for the app's ABI, the API key, and the INTERNET
     * permission. An unreadable APK makes the native library check inconclusive.
     * On an x86_64 emulator it also checks that the virtual CPU has AVX2, which the
     * models need.
     * Call off the main thread because this reads APKs.
     */
    @JvmStatic
    fun checkHealth(context: Context): List<String> {
        val issues = Health.issues(Health.inputs(context))
        if (issues.isEmpty()) {
            if (logLevel <= LogLevel.INFO) SdkLog.write(LogLevel.INFO, "health", "no issues found")
        } else {
            issues.forEach { SdkLog.write(LogLevel.WARNING, "health", it) }
        }
        return issues
    }
}

/** How much the SDK says, from the most talkative to silent. */
enum class LogLevel {
    DEBUG, INFO, WARNING, ERROR, OFF
}
