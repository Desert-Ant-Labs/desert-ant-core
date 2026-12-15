// The Android entry points every model library has, whichever layer it is built
// on: the version handshake and the license flush. NativeBindings adds the ones
// that load and run a model on the runtime layer.

#if os(Android)
import Android
import DesertAntBase

public func androidSdkVersion(_ env: HostEnv) -> jbyteArray? {
    // check:version keeps the shared Swift version in step with Gradle's VERSION.
    hostMakeBytes(env, Array(defaultSDKVersion.utf8))
}

/// Wait for the license requests in flight. Blocks the calling thread.
public func androidFlushLicenses(_ env: HostEnv) -> jboolean {
    installDesertAntHostBridge(env)
    return blockingValue { await LicenseFlush.shared.flushAndWait() } ? 1 : 0
}
#endif
