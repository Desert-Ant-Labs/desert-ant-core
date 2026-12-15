package ai.desertant.moderator

import ai.desertant.core.NativeLibraries
import ai.desertant.core.NativeModelApi

internal object ModeratorNative : NativeModelApi {
    override fun ensureLoaded() = NativeLibraries.loadModel("ModeratorAndroid", SDK_VERSION, ::nativeSdkVersion)
    private external fun nativeSdkVersion(): ByteArray?
    override external fun create(modelId: ByteArray, cacheRoot: ByteArray?, directory: ByteArray?): Long
    override external fun createWithComputeUnits(modelId: ByteArray, cacheRoot: ByteArray?, directory: ByteArray?, computeUnits: Int): Long
    override external fun destroy(handle: Long)
    override external fun isDownloaded(handle: Long): Int
    override external fun download(handle: Long): Int
    override external fun run(handle: Long, input: ByteArray, options: ByteArray?): ByteArray?
    override external fun lastFailure(handle: Long): ByteArray?
}
