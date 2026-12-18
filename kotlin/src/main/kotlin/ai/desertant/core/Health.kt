package ai.desertant.core

import android.Manifest
import android.content.Context
import android.content.pm.PackageManager
import android.os.Build
import android.os.Process
import java.io.File
import java.io.IOException
import java.util.zip.ZipFile

internal data class HealthInputs(
    val abis: List<String>,
    val packaged: Map<String, Set<String>>,
    val apkScanComplete: Boolean,
    val extractedLibraries: Set<String>,
    val apiKey: String?,
    val internetGranted: Boolean,
)

internal object Health {
    private val apkLibrary = Regex("""lib/([^/]+)/([^/]+\.so)""")

    /**
     * The ABI the installer chose: the first this process runs that the APKs
     * carry any library for, as the package manager picks it.
     */
    fun processAbi(inputs: HealthInputs): String? =
        inputs.abis.firstOrNull { inputs.packaged[it].orEmpty().isNotEmpty() } ?: inputs.abis.firstOrNull()

    fun issues(inputs: HealthInputs): List<String> = buildList {
        val abi = processAbi(inputs) ?: "this device"
        val available = inputs.packaged[abi].orEmpty() + inputs.extractedLibraries
        val library = NativeLibraries.LIBRARY_FILE_NAME
        if (inputs.apkScanComplete && library !in available) {
            add("$library is missing for $abi. Check that ai.desertant:core is packaged for this ABI.")
        }
        if (inputs.apiKey.isNullOrBlank()) {
            add("No API key. Call DesertAnt.configure(apiKey) to send a key with license requests.")
        }
        if (!inputs.internetGranted) {
            add("The INTERNET permission is missing: models cannot download and licenses cannot be requested.")
        }
    }

    fun inputs(context: Context): HealthInputs {
        val info = context.applicationInfo
        val packaged = mutableMapOf<String, MutableSet<String>>()
        var apkScanComplete = info.sourceDir != null
        // Split APKs too: an app bundle puts the native libraries in a
        // per-ABI config split, not in the base APK.
        for (apk in listOfNotNull(info.sourceDir) + info.splitSourceDirs.orEmpty()) {
            try {
                ZipFile(apk).use { zip ->
                    for (entry in zip.entries()) {
                        val match = apkLibrary.matchEntire(entry.name) ?: continue
                        packaged.getOrPut(match.groupValues[1]) { mutableSetOf() }.add(match.groupValues[2])
                    }
                }
            } catch (_: IOException) {
                apkScanComplete = false
            } catch (_: SecurityException) {
                apkScanComplete = false
            }
        }
        val extractedLibraries = info.nativeLibraryDir?.let { File(it).list() }.orEmpty()
            .filterTo(mutableSetOf()) { it.endsWith(".so") }
        val abis = if (Process.is64Bit()) Build.SUPPORTED_64_BIT_ABIS else Build.SUPPORTED_32_BIT_ABIS
        return HealthInputs(
            abis = abis.toList(),
            packaged = packaged,
            apkScanComplete = apkScanComplete,
            extractedLibraries = extractedLibraries,
            apiKey = DesertAnt.currentApiKey,
            internetGranted = context.checkSelfPermission(Manifest.permission.INTERNET) ==
                PackageManager.PERMISSION_GRANTED,
        )
    }
}
