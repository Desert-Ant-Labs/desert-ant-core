// Clips's exported entry points. Symbol names are the one thing NativeBindings
// cannot share: `@_cdecl` takes a string literal and JNI derives the name from
// the Kotlin class. They are model-scoped so two models can link into one
// binary (`clips_create`, `Java_ai_desertant_clips_...`).

#if !os(WASI)
import DesertAnt
import NativeBindings
#if os(Android)
import Android
#endif

#if !os(Android)
@_cdecl("clips_create")
public func clips_create(_ modelId: UnsafePointer<CChar>?, _ cacheRoot: UnsafePointer<CChar>?,
                        _ directory: UnsafePointer<CChar>?) -> UnsafeMutableRawPointer? {
    nativeCreate(binding: ClipBinding.self, modelId: modelId,
                 cacheRoot: cacheRoot, directory: directory)
}
#endif

#if os(Android)
@_cdecl("Java_ai_desertant_clips_ClipsNative_nativeSdkVersion")
public func androidSdkVersionClips(_ env: UnsafeMutablePointer<JNIEnv?>, _ cls: jclass?) -> jbyteArray? {
    androidSdkVersion(env)
}

@_cdecl("Java_ai_desertant_clips_ClipsNative_create")
public func androidCreateClip(_ env: UnsafeMutablePointer<JNIEnv?>, _ cls: jclass?,
                              _ modelId: jbyteArray?, _ cacheRoot: jbyteArray?,
                              _ directory: jbyteArray?) -> jlong {
    androidCreate(ClipBinding.self, env: env, cls: cls, modelId: modelId,
                  cacheRoot: cacheRoot, directory: directory)
}

@_cdecl("Java_ai_desertant_clips_ClipsNative_createWithComputeUnits")
public func androidCreateClipsWithComputeUnits(_ env: UnsafeMutablePointer<JNIEnv?>, _ cls: jclass?,
                                               _ modelId: jbyteArray?, _ cacheRoot: jbyteArray?,
                                               _ directory: jbyteArray?, _ computeUnits: jint) -> jlong {
    androidCreate(ClipBinding.self, env: env, cls: cls, modelId: modelId,
                  cacheRoot: cacheRoot, directory: directory, computeUnits: computeUnits)
}

@_cdecl("Java_ai_desertant_clips_ClipsNative_destroy")
public func androidDestroyClip(_ env: UnsafeMutablePointer<JNIEnv?>, _ cls: jclass?,
                               _ handle: jlong) {
    nativeDestroy(androidPointer(handle))
}

@_cdecl("Java_ai_desertant_clips_ClipsNative_isDownloaded")
public func androidIsDownloadedClip(_ env: UnsafeMutablePointer<JNIEnv?>, _ cls: jclass?,
                                    _ handle: jlong) -> jint {
    androidIsDownloaded(env, cls, handle)
}

@_cdecl("Java_ai_desertant_clips_ClipsNative_download")
public func androidDownloadClip(_ env: UnsafeMutablePointer<JNIEnv?>, _ cls: jclass?,
                                _ handle: jlong) -> jint {
    androidDownload(env, cls, handle)
}

@_cdecl("Java_ai_desertant_clips_ClipsNative_cancel")
public func androidCancelClips(_ env: UnsafeMutablePointer<JNIEnv?>, _ cls: jclass?,
                              _ handle: jlong, _ run: jlong) {
    androidCancel(env, cls, handle, run)
}

@_cdecl("Java_ai_desertant_clips_ClipsNative_lastFailure")
public func androidLastFailureClips(_ env: UnsafeMutablePointer<JNIEnv?>, _ cls: jclass?,
                                   _ handle: jlong) -> jbyteArray? {
    androidLastFailure(env, cls, handle)
}

@_cdecl("Java_ai_desertant_clips_ClipsNative_run")
public func androidRunClip(_ env: UnsafeMutablePointer<JNIEnv?>, _ cls: jclass?,
                           _ handle: jlong, _ input: jbyteArray?,
                           _ options: jbyteArray?) -> jbyteArray? {
    androidRun(env, cls, handle, input, options)
}
#endif
#endif
