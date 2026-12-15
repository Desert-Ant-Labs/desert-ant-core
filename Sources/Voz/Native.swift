// Voz's exported entry points. Everything behind them is model-agnostic and
// lives in NativeBindings; this file only names the symbols, because symbol
// names are the one thing that cannot be shared: `@_cdecl` takes a string
// literal and JNI derives its name from the Kotlin class.
//
// The names are model-scoped (`voz_create`, `Java_ai_desertant_voz_...`) rather
// than generic, so two models can be linked into one binary - which is what lets
// a model be a single target instead of a separate native one.

#if !os(WASI) && (canImport(CoreML) || (canImport(AntKernels) && (os(Linux) || os(Android) || os(Windows)) && (arch(arm64) || arch(x86_64))))
import DesertAnt
import NativeBindings
#if os(Android)
import Android
#endif

#if !os(Android)
@_cdecl("voz_create")
public func voz_create(_ modelId: UnsafePointer<CChar>?, _ cacheRoot: UnsafePointer<CChar>?,
                       _ directory: UnsafePointer<CChar>?) -> UnsafeMutableRawPointer? {
    nativeCreate(binding: VozBinding.self, modelId: modelId,
                 cacheRoot: cacheRoot, directory: directory)
}
#endif

#if os(Android)
@_cdecl("Java_ai_desertant_voz_VozNative_nativeSdkVersion")
public func androidSdkVersionVoz(_ env: UnsafeMutablePointer<JNIEnv?>, _ cls: jclass?) -> jbyteArray? {
    androidSdkVersion(env)
}

@_cdecl("Java_ai_desertant_voz_VozNative_create")
public func androidCreateVoz(_ env: UnsafeMutablePointer<JNIEnv?>, _ cls: jclass?,
                             _ modelId: jbyteArray?, _ cacheRoot: jbyteArray?,
                             _ directory: jbyteArray?) -> jlong {
    androidCreate(VozBinding.self, env: env, cls: cls, modelId: modelId,
                  cacheRoot: cacheRoot, directory: directory)
}

@_cdecl("Java_ai_desertant_voz_VozNative_createWithComputeUnits")
public func androidCreateVozWithComputeUnits(_ env: UnsafeMutablePointer<JNIEnv?>, _ cls: jclass?,
        _ modelId: jbyteArray?, _ cacheRoot: jbyteArray?,
        _ directory: jbyteArray?, _ computeUnits: jint) -> jlong {
    androidCreate(VozBinding.self, env: env, cls: cls, modelId: modelId,
                  cacheRoot: cacheRoot, directory: directory, computeUnits: computeUnits)
}

@_cdecl("Java_ai_desertant_voz_VozNative_destroy")
public func androidDestroyVoz(_ env: UnsafeMutablePointer<JNIEnv?>, _ cls: jclass?,
                              _ handle: jlong) {
    nativeDestroy(androidPointer(handle))
}

@_cdecl("Java_ai_desertant_voz_VozNative_isDownloaded")
public func androidIsDownloadedVoz(_ env: UnsafeMutablePointer<JNIEnv?>, _ cls: jclass?,
                                   _ handle: jlong) -> jint {
    androidIsDownloaded(env, cls, handle)
}

@_cdecl("Java_ai_desertant_voz_VozNative_download")
public func androidDownloadVoz(_ env: UnsafeMutablePointer<JNIEnv?>, _ cls: jclass?,
                               _ handle: jlong) -> jint {
    androidDownload(env, cls, handle)
}

@_cdecl("Java_ai_desertant_voz_VozNative_cancel")
public func androidCancelVoz(_ env: UnsafeMutablePointer<JNIEnv?>, _ cls: jclass?,
                             _ handle: jlong, _ run: jlong) {
    androidCancel(env, cls, handle, run)
}

@_cdecl("Java_ai_desertant_voz_VozNative_memoryWarning")
public func androidMemoryWarningVoz(_ env: UnsafeMutablePointer<JNIEnv?>, _ cls: jclass?, _ handle: jlong) {
    androidMemoryWarning(env, cls, handle)
}

@_cdecl("Java_ai_desertant_voz_VozNative_lastFailure")
public func androidLastFailureVoz(_ env: UnsafeMutablePointer<JNIEnv?>, _ cls: jclass?,
                                  _ handle: jlong) -> jbyteArray? {
    androidLastFailure(env, cls, handle)
}

@_cdecl("Java_ai_desertant_voz_VozNative_run")
public func androidRunVoz(_ env: UnsafeMutablePointer<JNIEnv?>, _ cls: jclass?,
                          _ handle: jlong, _ input: jbyteArray?,
                          _ options: jbyteArray?) -> jbyteArray? {
    androidRun(env, cls, handle, input, options)
}

#endif
#endif
