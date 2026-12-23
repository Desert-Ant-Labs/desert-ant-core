package ai.desertant.core

import java.io.File
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test

/**
 * Every model package's `computeUnits` reaches its native library: the model class takes the argument and hands it
 * to [LoadedModel], its bridge declares [NativeModelApi.createWithComputeUnits], and the Swift side exports that
 * JNI symbol. A bridge without it would load the model as [ComputeUnits.ALL] whatever the app asked for.
 */
class ComputeUnitsBridgesTest {
    private val packages = File("../packages")
    private val swiftSources = File("../Sources")

    /** Each `object <Name>Native : NativeModelApi` in the model packages, with its package name. */
    private fun bridges(): List<Pair<String, File>> =
        packages.listFiles { f -> f.isDirectory && f.name.endsWith("-kotlin") }.orEmpty()
            .flatMap { dir -> dir.resolve("src/main").walk().filter { it.isFile && it.extension == "kt" }.toList() }
            .filter { it.readText().contains(Regex("""object \w+Native : NativeModelApi""")) }
            .map { it.parentFile.name to it }

    @Test fun everyModelPackageHasABridge() {
        // The packages that bind a native model; Tongue is pure Kotlin.
        val expected = setOf("align", "clear", "clips", "ear", "emo", "eye", "face", "gist", "groove", "moderator", "redact", "shapes",
            "title", "toxic", "uhm", "voz", "who")
        assertEquals(expected, bridges().map { it.first }.toSet())
    }

    @Test fun everyBridgeDeclaresCreateWithComputeUnits() {
        for ((_, file) in bridges()) {
            assertTrue("${file.name} drops computeUnits",
                file.readText().contains("override external fun createWithComputeUnits("))
        }
    }

    @Test fun everyBridgeHasItsJniExport() {
        val swift = swiftSources.walk().filter { it.isFile && it.extension == "swift" }.joinToString("\n") { it.readText() }
        for ((pkg, file) in bridges()) {
            val symbol = "Java_ai_desertant_${pkg}_${file.nameWithoutExtension}_createWithComputeUnits"
            assertTrue("no Swift export $symbol", swift.contains("@_cdecl(\"$symbol\")"))
        }
    }

    @Test fun everyModelClassPassesComputeUnitsToLoadedModel() {
        for ((_, bridge) in bridges()) {
            val call = Regex("""LoadedModel\((?:[^()]|\([^()]*\))*\)""")
            val calls = bridge.parentFile.listFiles { f -> f.extension == "kt" }.orEmpty()
                .flatMap { file -> call.findAll(file.readText()).map { file.name to it.value }.toList() }
            assertTrue("no LoadedModel in ${bridge.parentFile.name}", calls.isNotEmpty())
            for ((name, text) in calls) {
                assertTrue("$name builds a LoadedModel without computeUnits: $text", text.contains("computeUnits"))
            }
        }
    }
}
