package ai.desertant.consumer

import ai.desertant.groove.Groove
import ai.desertant.groove.Options
import android.content.Context

suspend fun groove(context: Context, samples: FloatArray): Double = Groove(context).use { groove ->
    if (!groove.isDownloaded()) groove.download()
    val song = groove.analyze(samples, 44_100.0, Options(beatsPerBar = 4))
    song.beats.filter { it.isDownbeat }.forEach { println("bar ${it.bar} at ${it.time}") }
    song.sections.forEach { println("section ${it.index} group ${it.group} ${it.start}-${it.end}") }
    println(song.position(12.5).phase)
    song.tempo
}
