package ai.desertant.groove

import ai.desertant.core.ComputeUnits
import ai.desertant.core.FfiWriter
import ai.desertant.core.LoadedModel
import org.json.JSONArray
import org.json.JSONObject

/** The catalog id, which is how the shared native layer is asked for Groove. */
private const val MODEL_ID = "groove"
private const val MODEL_NAME = "Groove"

/** The rate the model works at. Audio at any other rate is resampled. */
const val SAMPLE_RATE: Double = 22_050.0

/** One beat. Times are in seconds from the start of the audio. */
data class Beat(
    val time: Double,
    /** Bar number, from 1. Bar 0 holds the pickup beats before the first downbeat. */
    val bar: Int,
    /** Position in the bar, from 1 (the downbeat), usually up to [Song.beatsPerBar]. A bar can be shorter or longer where Groove realigns the bars after a missed or extra beat. */
    val beat: Int,
    /** Beat probability from the network, `0..1`. */
    val strength: Double,
) {
    /** Whether this beat starts a bar. */
    val isDownbeat: Boolean get() = beat == 1
}

/** A drum hit. */
data class Hit(val time: Double, val kind: Kind, val strength: Double) {
    enum class Kind { KICK, SNARE, HIHAT }
}

/**
 * A stretch of the song between two changes in the music. Groove doesn't
 * label sections as verse or chorus.
 */
data class Section(
    val start: Double,
    val end: Double,
    /** Position in the song, from 0. */
    val index: Int,
    /** Sections that sound like the same part of the song share a group. Numbered by first appearance. */
    val group: Int,
    /** How much the music changes at the start of this section, `0..1`. The first section has strength 1. */
    val strength: Double,
    /** Mean overall energy over the section, `0..1`. */
    val energy: Double,
)

/** Loudness curves measured from the audio, each scaled to `0..1` over the song. */
class Energy(
    /** Values per second in every curve. */
    val fps: Double,
    val overall: FloatArray,
    val low: FloatArray,
    val mid: FloatArray,
    val high: FloatArray,
) {
    enum class Band { OVERALL, LOW, MID, HIGH }

    fun curve(band: Band): FloatArray = when (band) {
        Band.OVERALL -> overall
        Band.LOW -> low
        Band.MID -> mid
        Band.HIGH -> high
    }

    /** The value at [time] seconds, interpolated between frames, `0..1`. */
    fun value(time: Double, band: Band = Band.OVERALL): Double {
        val v = curve(band)
        if (v.isEmpty()) return 0.0
        val x = (time * fps).coerceIn(0.0, (v.size - 1).toDouble())
        val i = x.toInt()
        val j = minOf(i + 1, v.size - 1)
        val w = x - i
        return v[i] * (1 - w) + v[j] * w
    }
}

/** Where a moment falls in the music. */
data class Position(
    val bar: Int,
    /** Position in the bar, from 1. */
    val beat: Int,
    /** How far through the current beat, `0..<1`. */
    val phase: Double,
)

/** The timeline of a song: its beats, bars, drum hits, sections and energy. */
class Song internal constructor(
    val duration: Double,
    /** Beats per minute. */
    val tempo: Double,
    /** Beats in a bar. */
    val beatsPerBar: Int,
    val beats: List<Beat>,
    /** Kick, snare and hi-hat hits, in order of time. */
    val hits: List<Hit>,
    /** The song split where the music changes, covering the whole song. */
    val sections: List<Section>,
    val energy: Energy,
) {
    /**
     * The bar and beat that contain [time], and how far through that beat
     * [time] is. Before the first beat, the result is the first beat at phase
     * 0. After the last beat, the phase keeps cycling at the last beat's
     * spacing.
     */
    fun position(time: Double): Position {
        val first = beats.firstOrNull() ?: return Position(0, 0, 0.0)
        if (time < first.time) return Position(first.bar, first.beat, 0.0)
        var lo = 0
        var hi = beats.size - 1
        while (lo < hi) {
            val mid = (lo + hi + 1) / 2
            if (beats[mid].time <= time) lo = mid else hi = mid - 1
        }
        val b = beats[lo]
        val gap = when {
            lo + 1 < beats.size -> beats[lo + 1].time - b.time
            lo > 0 -> b.time - beats[lo - 1].time
            else -> 0.0
        }
        if (gap <= 0) return Position(b.bar, b.beat, 0.0)
        return Position(b.bar, b.beat, ((time - b.time) / gap) % 1.0)
    }

    internal companion object {
        fun fromJson(json: String): Song {
            val o = JSONObject(json)
            val beats = o.getJSONArray("beats").objects().map {
                Beat(it.getDouble("time"), it.getInt("bar"), it.getInt("beat"), it.getDouble("strength"))
            }
            val hits = o.getJSONArray("hits").objects().map {
                Hit(it.getDouble("time"), Hit.Kind.valueOf(it.getString("kind").uppercase()), it.getDouble("strength"))
            }
            val sections = o.getJSONArray("sections").objects().map {
                Section(it.getDouble("start"), it.getDouble("end"), it.getInt("index"), it.getInt("group"),
                    it.getDouble("strength"), it.getDouble("energy"))
            }
            val e = o.getJSONObject("energy")
            val energy = Energy(e.getDouble("fps"), e.floats("overall"), e.floats("low"), e.floats("mid"), e.floats("high"))
            return Song(o.getDouble("duration"), o.getDouble("tempo"), o.getInt("beatsPerBar"), beats, hits,
                sections, energy)
        }

        private fun JSONArray.objects(): List<JSONObject> = List(length()) { getJSONObject(it) }

        private fun JSONObject.floats(key: String): FloatArray {
            val a = getJSONArray(key)
            return FloatArray(a.length()) { a.getDouble(it).toFloat() }
        }
    }
}

/** What you already know about the song. Leave a field null and Groove estimates it. */
data class Options(
    /** The tempo in beats per minute. Groove halves or doubles the beats it finds to match the tempo. */
    val tempo: Double? = null,
    /** Beats in a bar, from 2 to 16. Groove decodes bars of this length. A bar can be shorter or longer where Groove realigns the bars after a missed or extra beat. */
    val beatsPerBar: Int? = null,
) {
    init {
        require(tempo == null || (tempo.isFinite() && tempo > 0)) { "tempo must be a positive number of beats per minute" }
        require(beatsPerBar == null || beatsPerBar in 2..16) { "beatsPerBar must be from 2 to 16" }
    }
}

class GrooveException(message: String) : Exception(message)

/**
 * Finds the beats, bars, tempo, kick, snare and hi-hat hits, sections and
 * energy of a song, on device. Create one `Groove` and reuse it. The SDK loads
 * the model on the first [analyze], or ahead of time with [download].
 *
 * ```kotlin
 * val groove = Groove(context)
 * val song = groove.analyze(samples, 44_100.0)
 * song.beats.filter { it.isDownbeat }
 * song.position(12.5).phase
 * groove.close()
 * ```
 *
 * @param directory the folder for the model files. If the folder already holds
 *   the files, Groove runs offline. Otherwise the SDK downloads them into the
 *   folder. Without a directory, the SDK uses the app cache.
 * @param computeUnits the hardware the model may run on (see [ComputeUnits]).
 */
class Groove @JvmOverloads constructor(
    context: android.content.Context,
    directory: String? = null,
    computeUnits: ComputeUnits = ComputeUnits.ALL,
) : AutoCloseable {
    private val model =
        LoadedModel(MODEL_ID, MODEL_NAME, context, directory, ::GrooveException, GrooveNative, null, computeUnits)

    companion object

    /** Whether the model is available with no network. */
    fun isDownloaded(): Boolean = model.isDownloaded()

    /** Download the model ahead of time, so the first [analyze] doesn't wait for the download. */
    suspend fun download() = model.download()

    /**
     * Analyze mono [samples] at any [sampleRate]. The SDK resamples to
     * 22,050Hz and loads the model on the first call.
     */
    suspend fun analyze(
        samples: FloatArray,
        sampleRate: Double,
        options: Options = Options(),
    ): Song {
        require(samples.isNotEmpty()) { "no samples" }
        require(sampleRate > 0) { "sampleRate must be positive" }
        // Input payload: f32Array samples, then f64 sampleRate. Options payload:
        // f64 tempo, then f64 beatsPerBar (0 for unknown). Result: the Song as
        // a JSON string. All three must match Sources/Groove/Binding.swift.
        val input = FfiWriter().floats(samples).double(sampleRate).done()
        val opts = FfiWriter().double(options.tempo ?: 0.0).double((options.beatsPerBar ?: 0).toDouble()).done()
        return model.run(input, opts, failureMessage = "music analysis failed") { r -> Song.fromJson(r.string()) }
    }

    /** Release the model. The analyzer is unusable afterwards. */
    override fun close() = model.close()
}
