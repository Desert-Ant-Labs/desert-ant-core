#if os(WASI)
import DesertAntBase
import JavaScriptKit
import TongueCore

// What Tongue exports to JavaScript: the model, and the settings under the
// names the shared surface in `WasmBindings` gives them, so @desert-ant-labs/core
// applies a key, a secret and a log level to this core as it does to every other.

/// Load a model from its two files and ask for its license. Returns its handle.
@JS public func create(metadataJSON: String, weights: JSUint8Array) throws(JSException) -> Int {
    do {
        return try TongueBindings.create(metadataJSON: metadataJSON, weightBytes: weights.withUnsafeBytes { Array($0) })
    } catch {
        throw JSException(message: String(describing: error))
    }
}

/// Identify the language of `text`. The detection is JSON. `deviceId` is the device
/// this call serves, in a process that serves many.
@JS public func detect(handle: Int, text: String, topK: Int, deviceId: String?) throws(JSException) -> String {
    guard let detection = TongueBindings.detect(handle: handle, text: text, topK: topK, deviceId: deviceId) else {
        throw JSException(message: "tongue: this model was released")
    }
    return detection
}

/// Release the model behind `handle`.
@JS public func destroy(handle: Int) {
    TongueBindings.destroy(handle: handle)
}

/// The API key from `DesertAnt.configure` in JavaScript.
@JS public func configure(apiKey: String) {
    DesertAnt.configure(apiKey: apiKey)
}

/// The device id secret from `DesertAnt.configure` in JavaScript, or `nil` for none.
@JS public func configureDeviceIdSecret(secret: String?) {
    DesertAnt.configure(deviceIdSecret: secret)
}

/// Wait for the license requests in flight, so a short-lived process does not
/// exit before they finish.
@JS public func flushLicenses() async -> Bool {
    await DesertAnt.flushLicenses()
}

/// How much the SDK says, from the most talkative to silent: the names
/// `DesertAnt.logLevel` in @desert-ant-labs/core takes, crossing as those strings.
@JS public enum LogLevel: String {
    case debug = "debug"
    case info = "info"
    case warning = "warning"
    case error = "error"
    case off = "off"
}

/// The least severe level the SDK writes, at any time.
@JS public func setLogLevel(level: LogLevel) {
    switch level {
    case .debug: Log.level = .debug
    case .info: Log.level = .info
    case .warning: Log.level = .warning
    case .error: Log.level = .error
    case .off: Log.level = .off
    }
}
#endif
