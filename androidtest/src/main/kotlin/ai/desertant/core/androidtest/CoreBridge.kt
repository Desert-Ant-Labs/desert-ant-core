package ai.desertant.core.androidtest

/**
 * Loads the cross-compiled Swift JNI library (libCoreAndroidTests.so, staged
 * into jniLibs by `mise run test:android`) and exposes its entry point.
 */
object CoreBridge {
    init { System.loadLibrary("CoreAndroidTests") }

    /**
     * Installs the CHostBridge callbacks against [host] (pass
     * `DesertAntNative::class.java`) and runs the host-backed integration checks
     * (Regex, JSON decode, NFKC, NFC). Returns "" when all pass, or a ` | `-separated
     * summary of the failures.
     */
    @JvmStatic external fun unicode(host: Class<*>, operation: ByteArray, input: ByteArray): ByteArray

    @JvmStatic external fun runChecks(host: Class<*>): String

    /**
     * Installs the callbacks against [host] and POSTs a small JSON body with
     * `Authorization: Bearer pk_test` to [url] (UTF-8) through the Swift HTTP client, the path every license
     * request takes. Returns `"<status> <body>"`, or `"error: ..."` with no response.
     */
    @JvmStatic external fun post(host: Class<*>, url: ByteArray): String

    /**
     * Installs the callbacks against [host] and downloads [file] of [repo] at [revision] from [endpoint] into
     * [cacheRoot] through the Swift ModelStore, which lists and fetches through the host's httpTree and
     * httpDownload (all UTF-8). Returns "" when the file arrived and verified, else "error: ...".
     */
    @JvmStatic external fun storeDownload(
        host: Class<*>, endpoint: ByteArray, cacheRoot: ByteArray, repo: ByteArray, revision: ByteArray, file: ByteArray,
    ): String

    // Whether the Swift core accepts the license [token] under the `kid=key` lines in [keys] (both UTF-8).
    @JvmStatic external fun verifyLicense(host: Class<*>, token: ByteArray, keys: ByteArray): Boolean

    // Runs Swift's withLicenseRecordLock on a thread the JVM does not know, and returns when it held the lock.
    @JvmStatic external fun withLicenseRecordLock(host: Class<*>)
}
