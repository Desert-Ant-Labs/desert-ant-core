// Reusable Android JNI harness for on-device model SDKs. It provides the byte
// marshalling every JNI binding repeats, and installs the CHostBridge callbacks
// so the pure-Swift core (Regex/JSON, which must not link Foundation on Android)
// can delegate to the host's java.util.regex and JSON parser.
//
// A model's own JNI entry points (@_cdecl("Java_...")) stay in the model; they
// call `installHostBridge(env, cls)` once, then use these helpers to move bytes
// across and to hand back the FFIBuffer result. Nothing here is model-specific.
//
// Text crosses as UTF-8 byte arrays (not jstring, to dodge JNI's modified-UTF-8
// pitfalls); results cross as the FFIBuffer length-prefixed typed payload.
//
// JNI calls go through `env.pointee!.pointee.<Fn>(env, ...)`, the function-table
// pointer Android's Swift overlay exposes.

#if os(Android)
import Android
import CHostBridge
import CStrings
import FFIBuffer

/// The JNI environment pointer as Android's Swift overlay exposes it.
public typealias HostEnv = UnsafeMutablePointer<JNIEnv?>

private nonisolated(unsafe) var gVM: UnsafeMutablePointer<JavaVM?>?
private nonisolated(unsafe) var gHostClass: jclass?
private nonisolated(unsafe) var gRegexMatches: jmethodID?
private nonisolated(unsafe) var gJSONParse: jmethodID?
private nonisolated(unsafe) var gNormalize: jmethodID?
private nonisolated(unsafe) var gCaseFold: jmethodID?
private nonisolated(unsafe) var gNormalizeNfc: jmethodID?
private nonisolated(unsafe) var gHttpTree: jmethodID?
private nonisolated(unsafe) var gHttpDownload: jmethodID?
private nonisolated(unsafe) var gStallSeconds: jmethodID?
private nonisolated(unsafe) var gFetchSeconds: jmethodID?
private nonisolated(unsafe) var gHttpRequest: jmethodID?
private nonisolated(unsafe) var gPrefsGet: jmethodID?
private nonisolated(unsafe) var gPrefsSet: jmethodID?
private nonisolated(unsafe) var gLicenseRecordLock: jmethodID?
private nonisolated(unsafe) var gLicenseRecordUnlock: jmethodID?
private nonisolated(unsafe) var gAppId: jmethodID?
private nonisolated(unsafe) var gApiKey: jmethodID?
private nonisolated(unsafe) var gAudioDecode: jmethodID?
private nonisolated(unsafe) var gLicenseVerify: jmethodID?
private nonisolated(unsafe) var gLogLevel: jmethodID?
private nonisolated(unsafe) var gLog: jmethodID?
private nonisolated(unsafe) var gRecordRun: jmethodID?

// MARK: byte-array marshalling

/// Copy a `jbyteArray` into a Swift `[UInt8]` (nil array -> nil, empty -> []).
public func hostCopyBytes(_ env: HostEnv, _ array: jbyteArray?) -> [UInt8]? {
    guard let array else { return nil }
    let len = env.pointee!.pointee.GetArrayLength(env, array)
    guard len > 0 else { return [] }
    var out = [UInt8](repeating: 0, count: Int(len))
    out.withUnsafeMutableBytes { raw in
        env.pointee!.pointee.GetByteArrayRegion(env, array, 0, len,
            raw.baseAddress!.assumingMemoryBound(to: jbyte.self))
    }
    return out
}

/// Build a `jbyteArray` from a Swift `[UInt8]`.
public func hostMakeBytes(_ env: HostEnv, _ bytes: [UInt8]) -> jbyteArray? {
    guard let arr = env.pointee!.pointee.NewByteArray(env, jsize(bytes.count)) else { return nil }
    bytes.withUnsafeBytes { raw in
        if let base = raw.baseAddress {
            env.pointee!.pointee.SetByteArrayRegion(env, arr, 0, jsize(bytes.count),
                base.assumingMemoryBound(to: jbyte.self))
        }
    }
    return arr
}

/// Present optional UTF-8 bytes (which never contain NUL for text) as a
/// NUL-terminated C string for the duration of `body`.
public func withHostCText<R>(_ bytes: [UInt8]?, _ body: (UnsafePointer<CChar>?) -> R) -> R {
    guard let bytes else { return body(nil) }
    var terminated = bytes
    terminated.append(0)
    return terminated.withUnsafeBytes { body($0.baseAddress!.assumingMemoryBound(to: CChar.self)) }
}

/// Take an FFIBuffer result (a big-endian uint32 length, then the payload) from
/// the core, copy the payload into a `jbyteArray`, and free the C buffer.
public func hostTakeBuffer(_ env: HostEnv, _ buf: UnsafeMutablePointer<CChar>?) -> jbyteArray? {
    guard let buf else { return nil }
    let b = UnsafeRawPointer(buf).assumingMemoryBound(to: UInt8.self)
    let len = Int(b[0]) << 24 | Int(b[1]) << 16 | Int(b[2]) << 8 | Int(b[3])
    let arr = env.pointee!.pointee.NewByteArray(env, jsize(len))
    if let arr, len > 0 {
        (b + 4).withMemoryRebound(to: jbyte.self, capacity: len) { p in
            env.pointee!.pointee.SetByteArrayRegion(env, arr, 0, jsize(len), p)
        }
    }
    ffiFree(buf)
    return arr
}

// MARK: host callbacks (Swift core -> Kotlin, via JNI)

// The core's async paths (which bridge to a Swift-concurrency worker) invoke a
// host callback on an unattached thread; a synchronous path invokes it on the
// already-attached JNI thread. Detaching the JNI thread would corrupt it, so
// attach/detach only when GetEnv shows the thread is not already attached.
//
// Nil when there is no VM or the thread cannot attach; each caller turns that
// into its own failure value.
private func withHostEnv<Result>(_ body: (HostEnv) -> Result?) -> Result? {
    guard let vm = gVM else { return nil }
    var raw: UnsafeMutableRawPointer?
    if vm.pointee!.pointee.GetEnv(vm, &raw, JNI_VERSION_1_6) == JNI_OK, let raw {
        return body(raw.assumingMemoryBound(to: JNIEnv?.self))
    }
    var env: HostEnv?
    guard vm.pointee!.pointee.AttachCurrentThread(vm, &env, nil) == 0, let env else { return nil }
    defer { _ = vm.pointee!.pointee.DetachCurrentThread(vm) }
    return body(env)
}

// Turn a returned jbyteArray into a malloc'd, NUL-terminated C buffer (regex
// reads it as a C string; JSON reads its own length prefix, ignoring the NUL).
private func resultBytes(_ env: HostEnv, _ result: jbyteArray?) -> UnsafeMutablePointer<CChar>? {
    if env.pointee!.pointee.ExceptionCheck(env) == JNI_TRUE {
        env.pointee!.pointee.ExceptionClear(env)
        if let result { env.pointee!.pointee.DeleteLocalRef(env, result) }
        return nil
    }
    guard let result else { return nil }
    let len = env.pointee!.pointee.GetArrayLength(env, result)
    let buf = malloc(Int(len) + 1)!.assumingMemoryBound(to: CChar.self)
    if len > 0 {
        buf.withMemoryRebound(to: jbyte.self, capacity: Int(len)) { p in
            env.pointee!.pointee.GetByteArrayRegion(env, result, 0, len, p)
        }
    }
    buf[Int(len)] = 0
    env.pointee!.pointee.DeleteLocalRef(env, result)
    return buf
}

private func hostRegexMatches(_ pattern: UnsafePointer<CChar>?, _ ci: Int32,
                              _ text: UnsafePointer<CChar>?, _ textLength: Int32, _ firstOnly: Int32) -> UnsafeMutablePointer<CChar>? {
    withHostEnv { env in
        guard let p = hostMakeBytes(env, cStringBytes(pattern!)),
              let t = hostMakeBytes(env, text.map { Array(UnsafeRawBufferPointer(start: $0, count: Int(textLength))) } ?? []) else { return nil }
        defer { env.pointee!.pointee.DeleteLocalRef(env, p); env.pointee!.pointee.DeleteLocalRef(env, t) }
        let args = [jvalue(l: p), jvalue(z: jboolean(ci != 0 ? 1 : 0)),
                    jvalue(l: t), jvalue(z: jboolean(firstOnly != 0 ? 1 : 0))]
        let result = args.withUnsafeBufferPointer {
            env.pointee!.pointee.CallStaticObjectMethodA(env, gHostClass, gRegexMatches, $0.baseAddress)
        }
        return resultBytes(env, result)
    }
}

private func hostJSONParse(_ json: UnsafePointer<CChar>?) -> UnsafeMutablePointer<CChar>? {
    withHostEnv { env in
        guard let j = hostMakeBytes(env, cStringBytes(json!)) else { return nil }
        defer { env.pointee!.pointee.DeleteLocalRef(env, j) }
        let args = [jvalue(l: j)]
        let result = args.withUnsafeBufferPointer {
            env.pointee!.pointee.CallStaticObjectMethodA(env, gHostClass, gJSONParse, $0.baseAddress)
        }
        return resultBytes(env, result)
    }
}

private func hostNormalize(_ text: UnsafePointer<CChar>?, _ textLength: Int32, _ resultLength: UnsafeMutablePointer<Int32>?) -> UnsafeMutablePointer<CChar>? {
    hostTransform(text, textLength, resultLength, method: gNormalize)
}

private func hostNormalizeNfc(_ text: UnsafePointer<CChar>?, _ textLength: Int32, _ resultLength: UnsafeMutablePointer<Int32>?) -> UnsafeMutablePointer<CChar>? {
    hostTransform(text, textLength, resultLength, method: gNormalizeNfc)
}

private func hostCaseFold(_ text: UnsafePointer<CChar>?, _ textLength: Int32, _ resultLength: UnsafeMutablePointer<Int32>?) -> UnsafeMutablePointer<CChar>? {
    hostTransform(text, textLength, resultLength, method: gCaseFold)
}

private func hostTransform(_ text: UnsafePointer<CChar>?, _ textLength: Int32, _ resultLength: UnsafeMutablePointer<Int32>?, method: jmethodID?) -> UnsafeMutablePointer<CChar>? {
    withHostEnv { env in
        guard let t = hostMakeBytes(env, text.map { Array(UnsafeRawBufferPointer(start: $0, count: Int(textLength))) } ?? []) else { return nil }
        defer { env.pointee!.pointee.DeleteLocalRef(env, t) }
        let args = [jvalue(l: t)]
        let result = args.withUnsafeBufferPointer {
            env.pointee!.pointee.CallStaticObjectMethodA(env, gHostClass, method, $0.baseAddress)
        }
        if let result, env.pointee!.pointee.ExceptionCheck(env) != JNI_TRUE {
            resultLength?.pointee = env.pointee!.pointee.GetArrayLength(env, result)
        }
        return resultBytes(env, result)
    }
}

// Persistence: read a stored value string (empty/absent -> "").
private func hostPrefsGet(_ key: UnsafePointer<CChar>?) -> UnsafeMutablePointer<CChar>? {
    withHostEnv { env in
        guard let k = hostMakeBytes(env, cStringBytes(key!)) else { return nil }
        defer { env.pointee!.pointee.DeleteLocalRef(env, k) }
        let args = [jvalue(l: k)]
        let result = args.withUnsafeBufferPointer {
            env.pointee!.pointee.CallStaticObjectMethodA(env, gHostClass, gPrefsGet, $0.baseAddress)
        }
        return resultBytes(env, result)
    }
}

// 1 when the host's lock is held. 0 when the host threw or its wait ran out, so nothing is held.
private func hostLicenseRecordLock() -> Int32 {
    withHostEnv { env -> Int32? in
        let held = env.pointee!.pointee.CallStaticBooleanMethodA(env, gHostClass, gLicenseRecordLock, nil)
        if env.pointee!.pointee.ExceptionCheck(env) == JNI_TRUE {
            env.pointee!.pointee.ExceptionClear(env)
            return 0
        }
        return held == JNI_TRUE ? 1 : 0
    } ?? -1
}

private func hostLicenseRecordUnlock() {
    _ = withHostEnv { env -> Void? in
        env.pointee!.pointee.CallStaticVoidMethodA(env, gHostClass, gLicenseRecordUnlock, nil)
        if env.pointee!.pointee.ExceptionCheck(env) == JNI_TRUE { env.pointee!.pointee.ExceptionClear(env) }
        return ()
    }
}

// App identity: the host's package name (context.packageName).
private func hostAppId() -> UnsafeMutablePointer<CChar>? {
    withHostEnv { env in
        let result = env.pointee!.pointee.CallStaticObjectMethodA(env, gHostClass, gAppId, nil)
        return resultBytes(env, result)
    }
}

// API key: the key the host app set in code (Kotlin's DesertAnt.configure).
private func hostApiKey() -> UnsafeMutablePointer<CChar>? {
    withHostEnv { env in
        let result = env.pointee!.pointee.CallStaticObjectMethodA(env, gHostClass, gApiKey, nil)
        return resultBytes(env, result)
    }
}

private func hostPrefsSet(_ key: UnsafePointer<CChar>?, _ value: UnsafePointer<CChar>?) {
    _ = withHostEnv { env -> Void? in
        guard let k = hostMakeBytes(env, cStringBytes(key!)),
              let v = hostMakeBytes(env, cStringBytes(value!)) else { return nil }
        defer { env.pointee!.pointee.DeleteLocalRef(env, k); env.pointee!.pointee.DeleteLocalRef(env, v) }
        let args = [jvalue(l: k), jvalue(l: v)]
        args.withUnsafeBufferPointer {
            env.pointee!.pointee.CallStaticVoidMethodA(env, gHostClass, gPrefsSet, $0.baseAddress)
        }
        if env.pointee!.pointee.ExceptionCheck(env) == JNI_TRUE { env.pointee!.pointee.ExceptionClear(env) }
        return ()
    }
}

// Audio decode: marshal the optional path (UTF-8 bytes) and optional file
// bytes to jbyteArrays and the target rate to a jdouble, call the host
// decoder, and take its length-prefixed FFI buffer (u32 rate + f32 array).
private func hostAudioDecode(_ path: UnsafePointer<CChar>?, _ bytes: UnsafePointer<UInt8>?,
                             _ byteCount: Int64, _ sampleRate: Double) -> UnsafeMutablePointer<CChar>? {
    withHostEnv { env in
        let pathArr: jbyteArray? = path.map { hostMakeBytes(env, cStringBytes($0)) ?? nil } ?? nil
        let dataArr: jbyteArray?
        if let bytes, byteCount > 0 {
            dataArr = hostMakeBytes(env, Array(UnsafeBufferPointer(start: bytes, count: Int(byteCount))))
        } else {
            dataArr = nil
        }
        defer {
            if let pathArr { env.pointee!.pointee.DeleteLocalRef(env, pathArr) }
            if let dataArr { env.pointee!.pointee.DeleteLocalRef(env, dataArr) }
        }
        let args = [jvalue(l: pathArr), jvalue(l: dataArr), jvalue(d: sampleRate)]
        let result = args.withUnsafeBufferPointer {
            env.pointee!.pointee.CallStaticObjectMethodA(env, gHostClass, gAudioDecode, $0.baseAddress)
        }
        return resultBytes(env, result)
    }
}

private func hostHttpTree(_ url: UnsafePointer<CChar>?, _ stallMs: Int64, _ remainingMs: Int64) -> UnsafeMutablePointer<CChar>? {
    withHostEnv { env in
        guard let u = hostMakeBytes(env, cStringBytes(url!)) else { return nil }
        defer { env.pointee!.pointee.DeleteLocalRef(env, u) }
        let args = [jvalue(l: u), jvalue(j: stallMs), jvalue(j: remainingMs)]
        let result = args.withUnsafeBufferPointer {
            env.pointee!.pointee.CallStaticObjectMethodA(env, gHostClass, gHttpTree, $0.baseAddress)
        }
        return resultBytes(env, result)
    }
}

// The host downloads the whole file and writes it to dest_path within the
// stall and overall limits; progress is not forwarded here (the store still
// reports one total across files). NULL when the file arrived, else why not.
private func hostHttpDownload(_ url: UnsafePointer<CChar>?, _ dest: UnsafePointer<CChar>?,
                              _ stallMs: Int64, _ remainingMs: Int64,
                              _ ctx: UnsafeMutableRawPointer?,
                              _ progress: (@convention(c) (UnsafeMutableRawPointer?, Int64) -> Void)?) -> UnsafeMutablePointer<CChar>? {
    let failed = { (why: String) in strdup(why) }
    // Wrapped, because NULL is the success here: `withHostEnv` gives nil only when no JNI environment could be had,
    // and a bare optional would read a file that arrived as that.
    let outcome = withHostEnv { env -> HostDownloadOutcome? in
        guard let u = hostMakeBytes(env, cStringBytes(url!)),
              let d = hostMakeBytes(env, cStringBytes(dest!)) else { return HostDownloadOutcome(why: failed("the download could not start")) }
        defer { env.pointee!.pointee.DeleteLocalRef(env, u); env.pointee!.pointee.DeleteLocalRef(env, d) }
        let args = [jvalue(l: u), jvalue(l: d), jvalue(j: stallMs), jvalue(j: remainingMs)]
        let result = args.withUnsafeBufferPointer {
            env.pointee!.pointee.CallStaticObjectMethodA(env, gHostClass, gHttpDownload, $0.baseAddress)
        }
        // An empty array is a file that arrived; null (the host threw) is a failure like any other.
        guard let why = resultBytes(env, result) else { return HostDownloadOutcome(why: failed("the download failed in the host")) }
        if why.pointee == 0 { free(why); return HostDownloadOutcome(why: nil) }
        return HostDownloadOutcome(why: why)
    }
    guard let outcome else { return failed("the download could not reach the host") }
    return outcome.why
}

/// What the host said about one download: `why` is nil when the file arrived.
private struct HostDownloadOutcome { let why: UnsafeMutablePointer<CChar>? }

// The host app's download limits (Kotlin's DesertAnt.stallSeconds and .fetchSeconds).
private func hostDownloadLimits(_ stall: UnsafeMutablePointer<Double>?, _ fetch: UnsafeMutablePointer<Double>?) -> Int32 {
    withHostEnv { env -> Int32? in
        let s = env.pointee!.pointee.CallStaticDoubleMethodA(env, gHostClass, gStallSeconds, nil)
        let f = env.pointee!.pointee.CallStaticDoubleMethodA(env, gHostClass, gFetchSeconds, nil)
        if env.pointee!.pointee.ExceptionCheck(env) == JNI_TRUE { env.pointee!.pointee.ExceptionClear(env); return 0 }
        stall?.pointee = s; fetch?.pointee = f
        return 1
    } ?? 0
}

// The host performs the request and returns status, length and body as one
// buffer (see CHostBridge.h); null, a transport failure, reads as NULL.
private func hostHttpRequest(_ method: UnsafePointer<CChar>?, _ url: UnsafePointer<CChar>?,
                             _ body: UnsafePointer<UInt8>?, _ bodyLength: Int32,
                             _ contentType: UnsafePointer<CChar>?,
                             _ headers: UnsafePointer<CChar>?) -> UnsafeMutablePointer<CChar>? {
    withHostEnv { env in
        guard let m = hostMakeBytes(env, cStringBytes(method!)),
              let u = hostMakeBytes(env, cStringBytes(url!)) else { return nil }
        let b = body.flatMap { hostMakeBytes(env, Array(UnsafeBufferPointer(start: $0, count: Int(bodyLength)))) }
        let c = contentType.flatMap { hostMakeBytes(env, cStringBytes($0)) }
        let h = headers.flatMap { hostMakeBytes(env, cStringBytes($0)) }
        defer {
            for ref in [m, u, b, c, h] { if let ref { env.pointee!.pointee.DeleteLocalRef(env, ref) } }
        }
        let args = [jvalue(l: m), jvalue(l: u), jvalue(l: b), jvalue(l: c), jvalue(l: h)]
        let result = args.withUnsafeBufferPointer {
            env.pointee!.pointee.CallStaticObjectMethodA(env, gHostClass, gHttpRequest, $0.baseAddress)
        }
        return resultBytes(env, result)
    }
}

private func hostLicenseVerify(_ signature: UnsafePointer<UInt8>?, _ signatureLength: Int32,
                               _ message: UnsafePointer<UInt8>?, _ messageLength: Int32,
                               _ publicKey: UnsafePointer<UInt8>?, _ publicKeyLength: Int32) -> Int32 {
    withHostEnv { env -> Int32? in
        let arrays = [(signature, signatureLength), (message, messageLength), (publicKey, publicKeyLength)].map {
            hostMakeBytes(env, Array(UnsafeBufferPointer(start: $0.0, count: Int($0.1))))
        }
        defer { for array in arrays { if let array { env.pointee!.pointee.DeleteLocalRef(env, array) } } }
        guard arrays.allSatisfy({ $0 != nil }) else { return 0 }
        let args = arrays.map { jvalue(l: $0) }
        let valid = args.withUnsafeBufferPointer {
            env.pointee!.pointee.CallStaticBooleanMethodA(env, gHostClass, gLicenseVerify, $0.baseAddress)
        }
        if env.pointee!.pointee.ExceptionCheck(env) == JNI_TRUE { env.pointee!.pointee.ExceptionClear(env); return 0 }
        return valid == JNI_TRUE ? 1 : 0
    } ?? -1
}

// The level the host app set (Kotlin's DesertAnt.logLevel), -1 for none.
private func hostLogLevel() -> Int32 {
    withHostEnv { env -> Int32? in
        let level = env.pointee!.pointee.CallStaticIntMethodA(env, gHostClass, gLogLevel, nil)
        if env.pointee!.pointee.ExceptionCheck(env) == JNI_TRUE { env.pointee!.pointee.ExceptionClear(env); return -1 }
        return level
    } ?? -1
}

// A log message for the host's logger (Kotlin's DesertAnt.logger, or logcat
// behind it). Dropped, not retried, when the host throws.
private func hostLog(_ level: Int32, _ source: UnsafePointer<CChar>?, _ message: UnsafePointer<CChar>?) {
    _ = withHostEnv { env -> Void? in
        guard let s = hostMakeBytes(env, cStringBytes(source!)),
              let m = hostMakeBytes(env, cStringBytes(message!)) else { return nil }
        defer { env.pointee!.pointee.DeleteLocalRef(env, s); env.pointee!.pointee.DeleteLocalRef(env, m) }
        let args = [jvalue(i: level), jvalue(l: s), jvalue(l: m)]
        args.withUnsafeBufferPointer {
            env.pointee!.pointee.CallStaticVoidMethodA(env, gHostClass, gLog, $0.baseAddress)
        }
        if env.pointee!.pointee.ExceptionCheck(env) == JNI_TRUE { env.pointee!.pointee.ExceptionClear(env) }
        return ()
    }
}

/// Whether the host takes per-call run records (`hostRecordRun`). An older
/// `ai.desertant:core` does not, and then nothing is recorded.
public var hostRecordsRuns: Bool { gRecordRun != nil }

/// Hand the host one call's run record (Kotlin's DesertAntNative.recordRun,
/// behind DesertAnt.recentRuns()). Dropped when the host throws.
///
/// Runs on the thread that made the model call, which goes on to hand its
/// result to Java, so nothing may be left pending: a failed allocation's
/// OutOfMemoryError is cleared along with anything the host threw.
public func hostRecordRun(modelId: String, record: [UInt8]) {
    guard gRecordRun != nil else { return }
    _ = withHostEnv { env -> Void? in
        let id = hostMakeBytes(env, Array(modelId.utf8))
        let bytes = id == nil ? nil : hostMakeBytes(env, record)
        defer {
            for ref in [id, bytes] { if let ref { env.pointee!.pointee.DeleteLocalRef(env, ref) } }
            if env.pointee!.pointee.ExceptionCheck(env) == JNI_TRUE { env.pointee!.pointee.ExceptionClear(env) }
        }
        guard let id, let bytes else { return nil }
        let args = [jvalue(l: id), jvalue(l: bytes)]
        args.withUnsafeBufferPointer {
            env.pointee!.pointee.CallStaticVoidMethodA(env, gHostClass, gRecordRun, $0.baseAddress)
        }
        return ()
    }
}

// MARK: install

/// Wire the CHostBridge regex/JSON/normalize callbacks to the host class's
/// static methods. Call this once from a model's JNI entry points (idempotent).
/// The host class must expose `static byte[] regexMatches(byte[] pattern,
/// boolean caseInsensitive, byte[] text, boolean firstOnly)`, `static byte[]
/// jsonParseTree(byte[] json)`, and `static byte[] normalizeNfkc(byte[] text)`
/// (see the shared HostBridge.kt).
public func installDesertAntHostBridge(_ env: HostEnv) {
    if gHostClass != nil { return }
    let cls = env.pointee!.pointee.FindClass(env, "ai/desertant/DesertAntNative")
    installHostBridge(env, cls)
    if let cls { env.pointee!.pointee.DeleteLocalRef(env, cls) }
}

/// A static method the host class may lack. A failed lookup leaves a
/// NoSuchMethodError pending, and a JNI call made with one pending aborts under
/// CheckJNI (on by default in a debuggable app), so it is cleared per lookup:
/// DesertAntNative has no `audioDecode`, and later lookups follow it.
private func optionalStaticMethod(_ env: HostEnv, _ cls: jclass?, _ name: String, _ signature: String) -> jmethodID? {
    let method = env.pointee!.pointee.GetStaticMethodID(env, cls, name, signature)
    if env.pointee!.pointee.ExceptionCheck(env) == JNI_TRUE { env.pointee!.pointee.ExceptionClear(env) }
    return method
}

public func installHostBridge(_ env: HostEnv, _ cls: jclass?) {
    if gHostClass != nil { return }
    _ = env.pointee!.pointee.GetJavaVM(env, &gVM)
    if let cls { gHostClass = env.pointee!.pointee.NewGlobalRef(env, cls) }
    gRegexMatches = env.pointee!.pointee.GetStaticMethodID(env, cls, "regexMatches", "([BZ[BZ)[B")
    gJSONParse = env.pointee!.pointee.GetStaticMethodID(env, cls, "jsonParseTree", "([B)[B")
    gNormalize = env.pointee!.pointee.GetStaticMethodID(env, cls, "normalizeNfkc", "([B)[B")
    // Optional: NFC, beside the NFKC above.
    gNormalizeNfc = optionalStaticMethod(env, cls, "normalizeNfc", "([B)[B")
    // Optional: only wired if the host class provides them. Case folding, which Voz compares words across windows
    // with (without it Voz folds in Swift), and the tree listing and file download ModelStore fetches models with.
    gCaseFold = optionalStaticMethod(env, cls, "caseFold", "([B)[B")
    gHttpTree = optionalStaticMethod(env, cls, "httpTree", "([BJJ)[B")
    gHttpDownload = optionalStaticMethod(env, cls, "httpDownload", "([B[BJJ)[B")
    gStallSeconds = optionalStaticMethod(env, cls, "stallSeconds", "()D")
    gFetchSeconds = optionalStaticMethod(env, cls, "fetchSeconds", "()D")
    // Optional: generic requests (the license requests).
    gHttpRequest = optionalStaticMethod(env, cls, "httpRequest", "([B[B[B[B[B)[B")
    // Optional: persistence via SharedPreferences.
    gPrefsGet = optionalStaticMethod(env, cls, "prefsGet", "([B)[B")
    gPrefsSet = optionalStaticMethod(env, cls, "prefsSet", "([B[B)V")
    // Optional: the lock every model library takes around the stored license.
    gLicenseRecordLock = optionalStaticMethod(env, cls, "licenseRecordLock", "()Z")
    gLicenseRecordUnlock = optionalStaticMethod(env, cls, "licenseRecordUnlock", "()V")
    // Optional: the app identity a license grant names.
    gAppId = optionalStaticMethod(env, cls, "appId", "()[B")
    // Optional: the API key the host app set in code.
    gApiKey = optionalStaticMethod(env, cls, "apiKey", "()[B")
    // Optional: audio decode (AudioIO on Android) via MediaExtractor/MediaCodec.
    gAudioDecode = optionalStaticMethod(env, cls, "audioDecode", "([B[BD)[B")
    // Optional: the license token's ES256 check (java.security).
    gLicenseVerify = optionalStaticMethod(env, cls, "verifyLicense", "([B[B[B)Z")
    // Optional: the log level the host app set, and its logger.
    gLogLevel = optionalStaticMethod(env, cls, "logLevel", "()I")
    gLog = optionalStaticMethod(env, cls, "log", "(I[B[B)V")
    // Optional: per-call run records, for DesertAnt.recentRuns().
    gRecordRun = optionalStaticMethod(env, cls, "recordRun", "([B[B)V")
    if env.pointee!.pointee.ExceptionCheck(env) == JNI_TRUE { env.pointee!.pointee.ExceptionClear(env) }
    if gRegexMatches != nil { host_set_regex_matches(hostRegexMatches) }
    if gJSONParse != nil { host_set_json_parse(hostJSONParse) }
    if gNormalize != nil { host_set_normalize(hostNormalize) }
    if gCaseFold != nil { host_set_case_fold(hostCaseFold) }
    if gNormalizeNfc != nil { host_set_normalize_nfc(hostNormalizeNfc) }
    if gHttpTree != nil { host_set_http_tree(hostHttpTree) }
    if gHttpDownload != nil { host_set_http_download(hostHttpDownload) }
    if gStallSeconds != nil, gFetchSeconds != nil { host_set_download_limits(hostDownloadLimits) }
    if gHttpRequest != nil { host_set_http_request(hostHttpRequest) }
    if gPrefsGet != nil { host_set_prefs_get(hostPrefsGet) }
    if gPrefsSet != nil { host_set_prefs_set(hostPrefsSet) }
    if gLicenseRecordLock != nil, gLicenseRecordUnlock != nil {
        host_set_license_record_lock(hostLicenseRecordLock, hostLicenseRecordUnlock)
    }
    if gAppId != nil { host_set_app_id(hostAppId) }
    if gApiKey != nil { host_set_api_key(hostApiKey) }
    if gAudioDecode != nil { host_set_audio_decode(hostAudioDecode) }
    if gLicenseVerify != nil { host_set_license_verify(hostLicenseVerify) }
    if gLogLevel != nil { host_set_log_level(hostLogLevel) }
    if gLog != nil { host_set_log(hostLog) }
}
#endif
