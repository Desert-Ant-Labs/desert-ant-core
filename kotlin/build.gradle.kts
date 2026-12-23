import java.net.URI

// Publishable Android library for `ai.desertant:core`: the reusable Android host
// side of desert-ant-core's Swift JNI harness (HostBridge.kt), its shared host
// callbacks (DesertAntNative.kt), and the model shell every SDK wraps
// (LoadedModel.kt).
//
// `mise run publish:maven` ships it.
// The group, version, and the whole POM come from the root build and the shared
// ai.desertant.publish convention, so nothing is spelled out twice.
//
// The :androidtest harness depends on this module, so the on-device checks run
// against the same HostBridge.kt and DesertAntNative.kt that ship.
plugins {
    id("ai.desertant.android-library")
    id("ai.desertant.swift-natives")
    id("ai.desertant.publish")
}

android {
    namespace = "ai.desertant.core"
    defaultConfig { consumerProguardFiles("consumer-rules.pro") }
    testOptions {
        unitTests.isIncludeAndroidResources = true
        unitTests.all {
            // Robolectric needs access to these JDK internals on Java 17+.
            it.jvmArgs(
                "--add-opens=java.base/java.lang=ALL-UNNAMED",
                "--add-opens=java.base/java.util=ALL-UNNAMED",
                "--add-opens=java.base/java.io=ALL-UNNAMED",
                "--add-opens=java.base/java.net=ALL-UNNAMED",
                "--add-opens=java.base/java.security=ALL-UNNAMED",
                "--add-opens=java.base/java.text=ALL-UNNAMED",
                "--add-opens=java.base/jdk.internal.access=ALL-UNNAMED",
                "--add-opens=java.desktop/java.awt.font=ALL-UNNAMED",
                "--add-opens=jdk.compiler/com.sun.tools.javac.api=ALL-UNNAMED",
            )
        }
    }
}

// Carry this repo's third-party notices in META-INF/ai.desertant.core/THIRD_PARTY_NOTICES.md.
abstract class PrepareNotices : DefaultTask() {
    @get:InputFile abstract val notices: RegularFileProperty

    @get:OutputDirectory abstract val outputDir: DirectoryProperty

    @TaskAction
    fun copy() {
        val dir = outputDir.get().dir("META-INF/ai.desertant.core").asFile
        dir.mkdirs()
        notices.get().asFile.copyTo(dir.resolve("THIRD_PARTY_NOTICES.md"), overwrite = true)
    }
}
// One task per variant: AGP points the task's outputDir at that variant's
// generated directory, so a task shared by two variants would serve both from
// whichever was configured last.
androidComponents.onVariants { variant ->
    val prepareNotices = tasks.register<PrepareNotices>("prepare${variant.name.replaceFirstChar { it.uppercase() }}Notices") {
        notices.set(rootProject.layout.projectDirectory.file("THIRD_PARTY_NOTICES.md"))
    }
    variant.sources.resources?.addGeneratedSourceDirectory(prepareNotices, PrepareNotices::outputDir)
}

dependencies {
    compileOnly(libs.androidx.annotation)
    // HostBridge.kt parses the Hugging Face tree JSON and emits the binary value
    // tree with kotlinx.serialization; the model SDKs already pull the same lib.
    implementation(libs.kotlinx.serialization.json)
    // LoadedModel uses Dispatchers internally for download and inference.
    implementation(libs.kotlinx.coroutines.core)
    testImplementation(libs.junit)
    testImplementation(libs.robolectric)
}

desertAntPublish {
    displayName = "Desert Ant Core"
    description =
        "Reusable Android host bridge for Desert Ant Labs on-device model SDKs: the JVM " +
            "counterpart to desert-ant-core's Swift JNI harness (host regex, JSON, NFKC, HTTP, " +
            "and license persistence)."
}
