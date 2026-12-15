#if os(Android)
import Android
// `androidSdkVersion`, which every model's `Native.swift` calls.
@_exported import BaseBindings
import DesertAnt

public func androidHandle(_ pointer: UnsafeMutableRawPointer?) -> jlong {
    jlong(Int(bitPattern: pointer))
}

public func androidPointer(_ handle: jlong) -> UnsafeMutableRawPointer? {
    UnsafeMutableRawPointer(bitPattern: Int(handle))
}

public func androidOptionalBytes(_ env: HostEnv, _ array: jbyteArray?) -> [UInt8]? {
    hostCopyBytes(env, array).flatMap { $0.isEmpty ? nil : $0 }
}

public func androidCreate(
    _ binding: any ModelBinding.Type,
    env: UnsafeMutablePointer<JNIEnv?>,
    cls: jclass?,
    modelId: jbyteArray?,
    cacheRoot: jbyteArray?,
    directory: jbyteArray?,
    computeUnits: jint = 0
) -> jlong {
    installDesertAntHostBridge(env)
    return withHostCText(androidOptionalBytes(env, modelId)) { id in
        withHostCText(androidOptionalBytes(env, cacheRoot)) { root in
            withHostCText(androidOptionalBytes(env, directory)) { dir in
                androidHandle(
                    nativeCreate(binding: binding, modelId: id, cacheRoot: root, directory: dir,
                                 computeUnits: ComputeUnits(bindingValue: Int32(computeUnits))))
            }
        }
    }
}

public func androidIsDownloaded(
    _ env: UnsafeMutablePointer<JNIEnv?>, _ cls: jclass?, _ handle: jlong
) -> jint {
    installDesertAntHostBridge(env)
    return jint(nativeIsDownloaded(androidPointer(handle)))
}

public func androidDownload(_ env: UnsafeMutablePointer<JNIEnv?>, _ cls: jclass?, _ handle: jlong)
    -> jint
{
    installDesertAntHostBridge(env)
    return jint(nativeDownload(androidPointer(handle)))
}

/// Cancel run `run` of the handle (LoadedModel counts its runs from 1).
public func androidCancel(_ env: UnsafeMutablePointer<JNIEnv?>, _ cls: jclass?, _ handle: jlong, _ run: jlong) {
    nativeCancel(androidPointer(handle), run: Int64(run))
}

/// The app's onTrimMemory: the handle's model releases what it can load again (`nativeMemoryWarning`).
public func androidMemoryWarning(_ env: UnsafeMutablePointer<JNIEnv?>, _ cls: jclass?, _ handle: jlong) {
    nativeMemoryWarning(androidPointer(handle))
}

/// Why the handle's last run or download failed (`nativeLastFailure`), or null when it didn't.
public func androidLastFailure(_ env: UnsafeMutablePointer<JNIEnv?>, _ cls: jclass?, _ handle: jlong) -> jbyteArray? {
    nativeLastFailure(androidPointer(handle)).flatMap { hostMakeBytes(env, $0) }
}

/// Run the model over the input and options payloads Kotlin wrote. Both cross as
/// byte arrays, so this is one entry for every modality.
public func androidRun(
    _ env: UnsafeMutablePointer<JNIEnv?>,
    _ cls: jclass?,
    _ handle: jlong,
    _ input: jbyteArray?,
    _ options: jbyteArray?
) -> jbyteArray? {
    installDesertAntHostBridge(env)
    // A null input is a failure; an empty one is a payload (Face's library calls take no input).
    guard let inputBytes = hostCopyBytes(env, input) else { return nil }
    let optionsBytes = androidOptionalBytes(env, options) ?? []
    let buffer = inputBytes.withUnsafeBufferPointer { input in
        optionsBytes.withUnsafeBufferPointer { options in
            nativeRun(
                androidPointer(handle),
                input: input.baseAddress, inputLen: Int32(input.count),
                options: options.baseAddress, optionsLen: Int32(options.count),
                deviceId: nil)
        }
    }
    return hostTakeBuffer(env, buffer)
}

#endif
