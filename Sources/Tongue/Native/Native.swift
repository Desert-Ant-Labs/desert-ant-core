// Tongue's Android entry points: the model and its license, for
// packages/tongue-kotlin. Text crosses as UTF-8 bytes and a detection as JSON.

#if os(Android)
import Android
import BaseBindings
import TongueCore

@_cdecl("Java_ai_desertant_tongue_TongueNative_nativeSdkVersion")
public func androidSdkVersionTongue(_ env: UnsafeMutablePointer<JNIEnv?>, _ cls: jclass?) -> jbyteArray? {
    androidSdkVersion(env)
}

/// Loads a model and asks for its license. Answers the handle in decimal, or `!` and the reason the bytes are not a model.
@_cdecl("Java_ai_desertant_tongue_TongueNative_create")
public func androidCreateTongue(
    _ env: UnsafeMutablePointer<JNIEnv?>, _ cls: jclass?, _ metadata: jbyteArray?, _ weights: jbyteArray?
) -> jbyteArray? {
    installDesertAntHostBridge(env)
    let answer: String
    do {
        let handle = try TongueBindings.create(
            metadataJSON: String(decoding: hostCopyBytes(env, metadata) ?? [], as: UTF8.self),
            weightBytes: hostCopyBytes(env, weights) ?? [])
        answer = String(handle)
    } catch {
        answer = "!\(error)"
    }
    return hostMakeBytes(env, Array(answer.utf8))
}

/// The detection as JSON, or null for a handle that holds no model.
@_cdecl("Java_ai_desertant_tongue_TongueNative_detect")
public func androidDetectTongue(
    _ env: UnsafeMutablePointer<JNIEnv?>, _ cls: jclass?, _ handle: jlong, _ text: jbyteArray?, _ topK: jint
) -> jbyteArray? {
    installDesertAntHostBridge(env)
    let text = String(decoding: hostCopyBytes(env, text) ?? [], as: UTF8.self)
    guard let detection = TongueBindings.detect(handle: Int(handle), text: text, topK: Int(topK), deviceId: nil)
    else { return nil }
    return hostMakeBytes(env, Array(detection.utf8))
}

@_cdecl("Java_ai_desertant_tongue_TongueNative_destroy")
public func androidDestroyTongue(_ env: UnsafeMutablePointer<JNIEnv?>, _ cls: jclass?, _ handle: jlong) {
    TongueBindings.destroy(handle: Int(handle))
}

@_cdecl("Java_ai_desertant_tongue_TongueNative_flushLicenses")
public func androidFlushLicensesTongue(_ env: UnsafeMutablePointer<JNIEnv?>, _ cls: jclass?) -> jboolean {
    androidFlushLicenses(env)
}
#endif
