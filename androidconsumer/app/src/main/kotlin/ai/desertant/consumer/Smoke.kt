package ai.desertant.consumer

import ai.desertant.align.Align
import ai.desertant.clear.Clear
import ai.desertant.clips.Clips
import ai.desertant.ear.Ear
import ai.desertant.emo.Emo
import ai.desertant.eye.Eye
import ai.desertant.face.Face
import ai.desertant.face.FaceDetector
import ai.desertant.gist.Gist
import ai.desertant.llm.LLM
import ai.desertant.llm.LLMDescriptor
import ai.desertant.groove.Groove
import ai.desertant.moderator.Moderator
import ai.desertant.redact.Redact
import ai.desertant.shapes.Shapes
import ai.desertant.title.Titles
import ai.desertant.tongue.Tongue
import ai.desertant.toxic.Toxic
import ai.desertant.uhm.Uhm
import ai.desertant.voz.Voz
import ai.desertant.who.Who
import android.content.Context
import kotlinx.coroutines.runBlocking

/**
 * What [smoke] saw: the names it created (every SDK, by its module name, which
 * consumer.py checks against the models the build was given) and Tongue's answer.
 */
data class SmokeReport(val created: List<String>, val tongueLanguage: String?)

/**
 * What a minified app can do with the SDKs without a network or model weights:
 * create each model (which loads its native library, checks its version, and
 * calls `create` through JNI, where native code looks up DesertAntNative by
 * name), ask each whether it is downloaded (another JNI call), and run Tongue,
 * which ships its weights in its AAR and starts its license request in the
 * background. What it does not wait for are the host callbacks native code
 * makes while downloading and licensing: r8_check.py covers those by name and
 * signature in the shipped dex.
 *
 * Called by the instrumentation test in the minified build, and kept by
 * proguard-fixture.pro like the rest of this package.
 */
fun smoke(context: Context): SmokeReport {
    val created = mutableListOf<String>()
    fun <T : AutoCloseable> create(name: String, make: () -> T, ask: (T) -> Boolean) {
        make().use { model -> ask(model) }
        created += name
    }
    create("align", { Align(context) }, Align::isDownloaded)
    create("clear", { Clear(context) }, Clear::isDownloaded)
    create("clips", { Clips(context) }, Clips::isDownloaded)
    create("ear", { Ear(context) }, Ear::isDownloaded)
    create("emo", { Emo(context) }, Emo::isDownloaded)
    create("eye", { Eye(context) }, Eye::isDownloaded)
    create("face", { Face(context) }, Face::isDownloaded)
    create("gist", { Gist(context) }, Gist::isDownloaded)
    create("groove", { Groove(context) }, Groove::isDownloaded)
    // The LLMs load through LLM.load, which downloads; asking whether one is downloaded loads the library and
    // crosses JNI the same way.
    runBlocking { LLM.isDownloaded(context, LLMDescriptor.gemma4E2B) }
    created += "llm"
    create("moderator", { Moderator(context) }, Moderator::isDownloaded)
    create("redact", { Redact(context) }, Redact::isDownloaded)
    create("shapes", { Shapes(context) }, Shapes::isDownloaded)
    create("title", { Titles(context) }, Titles::isDownloaded)
    create("toxic", { Toxic(context) }, Toxic::isDownloaded)
    create("uhm", { Uhm(context) }, Uhm::isDownloaded)
    create("voz", { Voz(context) }, Voz::isDownloaded)
    create("who", { Who(context) }, Who::isDownloaded)
    FaceDetector(context).use { }
    created += "faceDetector"

    val language = Tongue.bundled(context).detect("la casa es grande y muy bonita", topK = 1).language
    created += "tongue"
    return SmokeReport(created, language)
}
