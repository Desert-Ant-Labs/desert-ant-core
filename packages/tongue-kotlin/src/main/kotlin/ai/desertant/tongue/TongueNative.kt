package ai.desertant.tongue

import ai.desertant.core.NativeLibraries

// Tongue's library holds the model and the shared license client, and no LiteRT.
internal object TongueNative {
    fun ensureLoaded() = NativeLibraries.loadModel("TongueAndroid", SDK_VERSION, ::nativeSdkVersion)
    private external fun nativeSdkVersion(): ByteArray?
    /** The handle in decimal, or `!` and the reason the bytes are not a model. Both UTF-8. */
    external fun create(metadata: ByteArray, weights: ByteArray): ByteArray
    /** The detection as UTF-8 JSON, or null for a handle that holds no model. */
    external fun detect(handle: Long, text: ByteArray, topK: Int): ByteArray?
    external fun destroy(handle: Long)
    external fun flushLicenses(): Boolean
}
