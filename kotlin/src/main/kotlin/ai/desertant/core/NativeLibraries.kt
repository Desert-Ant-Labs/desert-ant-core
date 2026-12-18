package ai.desertant.core

object NativeLibraries {
    private const val LIBRARY_NAME = "DesertAnt"
    internal const val LIBRARY_FILE_NAME = "lib${LIBRARY_NAME}.so"

    private val verifiedModels = mutableSetOf<String>()
    private var libraryLoaded = false

    // Inline the check so incompatible artifacts fail before calling the core loader.
    inline fun loadModel(model: String, modelVersion: String, crossinline nativeVersion: () -> ByteArray?) {
        val core = try {
            sdkVersion()
        } catch (missing: NoSuchMethodError) {
            throw IllegalStateException(
                "Desert Ant SDK version mismatch for $model: model artifact $modelVersion, " +
                    "core (version unavailable). Align all ai.desertant dependencies with ai.desertant:bom.",
                missing,
            )
        }
        if (modelVersion != core) {
            throw IllegalStateException(
                "Desert Ant SDK version mismatch for $model: model artifact $modelVersion, " +
                    "core $core. Align all ai.desertant dependencies with ai.desertant:bom.",
            )
        }
        loadVersionedModel(model, core) { nativeVersion() }
    }

    // Keep this JVM signature stable for already compiled model SDKs.
    @PublishedApi
    internal fun sdkVersion(): String = SDK_VERSION

    @PublishedApi
    @Synchronized
    internal fun loadVersionedModel(model: String, coreVersion: String, nativeVersion: () -> ByteArray?) {
        if (model in verifiedModels) return
        if (!libraryLoaded) {
            try {
                System.loadLibrary(LIBRARY_NAME)
            } catch (missing: UnsatisfiedLinkError) {
                throw IllegalStateException(
                    "Could not load $LIBRARY_FILE_NAME for $model from ai.desertant:core $coreVersion. " +
                        "Check the app's native library packaging for this device's ABI.",
                    missing,
                )
            }
            libraryLoaded = true
        }
        val version = try {
            nativeVersion()?.decodeToString()
        } catch (missing: UnsatisfiedLinkError) {
            throw IllegalStateException(sdkVersionError(model, LIBRARY_FILE_NAME, null, coreVersion), missing)
        }
        requireSdkVersion(model, LIBRARY_FILE_NAME, version, coreVersion)
        verifiedModels.add(model)
    }
}

internal fun requireSdkVersion(model: String, artifact: String, version: String?, coreVersion: String) {
    check(version == coreVersion) { sdkVersionError(model, artifact, version, coreVersion) }
}

internal fun sdkVersionError(model: String, artifact: String, version: String?, coreVersion: String): String =
    "Desert Ant SDK version mismatch for $model: $artifact ${version ?: "(version unavailable)"}, " +
        "core $coreVersion. Align all ai.desertant dependencies with ai.desertant:bom."
