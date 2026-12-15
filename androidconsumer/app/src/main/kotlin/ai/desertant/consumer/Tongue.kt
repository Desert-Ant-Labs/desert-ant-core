package ai.desertant.consumer

import ai.desertant.tongue.Reliability
import ai.desertant.tongue.Tongue
import android.content.Context

fun tongue(context: Context): String? {
    val tongue = Tongue.bundled(context)
    val detection = tongue.detect("la casa", topK = 2)
    detection.candidates.forEach { println("${it.language} ${it.probability}") }
    // Called so R8 keeps the native method behind it, which r8_check.py looks for.
    tongue.flushLicenses()
    return if (detection.reliability == Reliability.CONFIDENT) detection.language else null
}
