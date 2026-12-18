package ai.desertant.gradle

import com.android.build.api.dsl.LibraryExtension
import org.gradle.api.Action
import org.gradle.api.Plugin
import org.gradle.api.Project
import org.gradle.api.Task
import org.gradle.api.tasks.Exec
import java.io.File

private const val SWIFT_JNI_LIBS = "build/generated/swiftJniLibs"

class SwiftNativesPlugin : Plugin<Project> {
    override fun apply(project: Project) {
        val repoRoot = project.rootDir
        val buildNatives = project.tasks.register("buildSwiftNatives", Exec::class.java) { task ->
            task.group = "build"
            task.description = "Cross-compiles the shared Android JNI library."
            task.workingDir = repoRoot
            task.commandLine("mise", "run", "build:android-natives")
            // Keep caller values and secrets out of the configuration cache.
            task.setEnvironment(emptyMap<String, Any>())
            task.doFirst(UseCallerEnvironment(repoRoot.absolutePath))
            task.inputs.file(repoRoot.resolve("ANDROID_NDK_VERSION"))
            task.inputs.file(repoRoot.resolve("VERSION"))
            task.inputs.file(repoRoot.resolve("Package.swift"))
            task.inputs.file(repoRoot.resolve("kernels.lock.json"))
            task.inputs.file(repoRoot.resolve("Tools/dal.sh"))
            task.inputs.file(repoRoot.resolve("mise.toml"))
            for (prefix in listOf("DAL_ANDROID_", "DAL_SWIFT_", "DAL_ANTKERNELS_SPECULATION")) {
                task.inputs.property(prefix, project.providers.environmentVariablesPrefixedBy(prefix))
            }
            task.inputs.file(repoRoot.resolve("Tools/android/native_size.py"))
            task.inputs.dir(repoRoot.resolve("Sources"))
            task.inputs.dir(repoRoot.resolve("mise-tasks"))
            task.outputs.dir(project.projectDir.resolve(SWIFT_JNI_LIBS))
            task.outputs.dir(repoRoot.resolve(".build-android/reports/core"))
        }
        project.extensions.configure(LibraryExtension::class.java) { android ->
            android.sourceSets.getByName("main").jniLibs.directories.apply {
                clear()
                add(project.projectDir.resolve(SWIFT_JNI_LIBS).path)
            }
        }
        project.tasks.named("preBuild").configure { it.dependsOn(buildNatives) }
    }
}

private fun miseExecutable(path: String?): String {
    val names = listOf("mise", "mise.exe")
    return path.orEmpty()
        .split(File.pathSeparator)
        .filter { it.isNotEmpty() && File(it).isAbsolute }
        .flatMap { dir -> names.map { File(dir, it) } }
        .firstOrNull { it.isFile && it.canExecute() }
        ?.path ?: "mise"
}

private class UseCallerEnvironment(private val repoRoot: String) : Action<Task> {
    override fun execute(task: Task) {
        val exec = task as Exec
        val caller = System.getenv()
        exec.setEnvironment(caller + ("MISE_TRUSTED_CONFIG_PATHS" to repoRoot))
        exec.executable = miseExecutable(caller["PATH"])
    }
}
