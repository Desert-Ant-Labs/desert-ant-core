package ai.desertant.gradle

import com.android.build.api.dsl.LibraryExtension
import org.gradle.api.Plugin
import org.gradle.api.Project

private val SUPPORTED_ANDROID_ABIS = listOf("arm64-v8a", "x86_64")

class ModelSdkPlugin : Plugin<Project> {
    override fun apply(project: Project) {
        val publishing = project.extensions.create("desertAntSdk", DesertAntPublishExtension::class.java)
        val model = project.dalModel
        publishing.displayName.convention("Desert Ant ${project.dalProduct}")

        project.configureDesertAntAndroid()

        val testAbi = project.providers.gradleProperty("dalCompatibilityAbi").orNull
        require(testAbi == null || testAbi in SUPPORTED_ANDROID_ABIS)

        project.extensions.configure(LibraryExtension::class.java) { android ->
            android.namespace = "ai.desertant.$model"
            val main = android.sourceSets.getByName("main")
            // Exclude stale JNI libraries and weights from older builds. Tongue tracks its resources.
            main.jniLibs.directories.clear()
            if (model != "tongue") main.resources.directories.clear()
            android.defaultConfig.testInstrumentationRunner = "ai.desertant.androidtest.HubTestRunner"
            android.sourceSets.getByName("androidTest").kotlin.directories
                .add(project.rootProject.file("androidtest/runner").path)
            android.defaultConfig.ndk.abiFilters.addAll(testAbi?.let { listOf(it) } ?: SUPPORTED_ANDROID_ABIS)
        }

        val libs = project.libs
        val dependencies = project.dependencies
        // Expose core APIs to consumers of each model SDK.
        dependencies.add("api", dependencies.project(mapOf("path" to ":core")))
        project.exportDesertAntPlatform()
        dependencies.addProvider("androidTestImplementation", libs.library("androidx-test-ext-junit"))
        dependencies.addProvider("androidTestImplementation", libs.library("androidx-test-runner"))
        dependencies.addProvider("androidTestImplementation", libs.library("kotlinx-coroutines-test"))

        project.configureDesertAntPublishing(publishing)
    }
}
