// Who's exported entry points. Symbol names are the one thing NativeBindings
// cannot share: `@_cdecl` takes a string literal and JNI derives the name from
// the Kotlin class. They are model-scoped so two models can link into one
// binary (`who_create`, `Java_ai_desertant_who_...`).

#if !os(WASI)
import DesertAnt
import NativeBindings
#if os(Android)
import Android
#endif

#if !os(Android)
@_cdecl("who_create")
public func who_create(_ modelId: UnsafePointer<CChar>?, _ cacheRoot: UnsafePointer<CChar>?,
                       _ directory: UnsafePointer<CChar>?) -> UnsafeMutableRawPointer? {
    nativeCreate(binding: WhoBinding.self, modelId: modelId,
                 cacheRoot: cacheRoot, directory: directory)
}
#endif

#if os(Android)
@_cdecl("Java_ai_desertant_who_WhoNative_nativeSdkVersion")
public func androidSdkVersionWho(_ env: UnsafeMutablePointer<JNIEnv?>, _ cls: jclass?) -> jbyteArray? {
    androidSdkVersion(env)
}

@_cdecl("Java_ai_desertant_who_WhoNative_create")
public func androidCreateWho(_ env: UnsafeMutablePointer<JNIEnv?>, _ cls: jclass?,
                             _ modelId: jbyteArray?, _ cacheRoot: jbyteArray?,
                             _ directory: jbyteArray?) -> jlong {
    androidCreate(WhoBinding.self, env: env, cls: cls, modelId: modelId,
                  cacheRoot: cacheRoot, directory: directory)
}

@_cdecl("Java_ai_desertant_who_WhoNative_createWithComputeUnits")
public func androidCreateWhoWithComputeUnits(_ env: UnsafeMutablePointer<JNIEnv?>, _ cls: jclass?,
        _ modelId: jbyteArray?, _ cacheRoot: jbyteArray?,
        _ directory: jbyteArray?, _ computeUnits: jint) -> jlong {
    androidCreate(WhoBinding.self, env: env, cls: cls, modelId: modelId,
                  cacheRoot: cacheRoot, directory: directory, computeUnits: computeUnits)
}

@_cdecl("Java_ai_desertant_who_WhoNative_destroy")
public func androidDestroyWho(_ env: UnsafeMutablePointer<JNIEnv?>, _ cls: jclass?,
                              _ handle: jlong) {
    nativeDestroy(androidPointer(handle))
}

@_cdecl("Java_ai_desertant_who_WhoNative_isDownloaded")
public func androidIsDownloadedWho(_ env: UnsafeMutablePointer<JNIEnv?>, _ cls: jclass?,
                                   _ handle: jlong) -> jint {
    androidIsDownloaded(env, cls, handle)
}

@_cdecl("Java_ai_desertant_who_WhoNative_download")
public func androidDownloadWho(_ env: UnsafeMutablePointer<JNIEnv?>, _ cls: jclass?,
                               _ handle: jlong) -> jint {
    androidDownload(env, cls, handle)
}

@_cdecl("Java_ai_desertant_who_WhoNative_run")
public func androidRunWho(_ env: UnsafeMutablePointer<JNIEnv?>, _ cls: jclass?,
                          _ handle: jlong, _ input: jbyteArray?,
                          _ options: jbyteArray?) -> jbyteArray? {
    androidRun(env, cls, handle, input, options)
}

#endif
#endif
