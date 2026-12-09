package ai.desertant.core

import android.content.Context
import android.content.SharedPreferences
import android.icu.lang.UCharacter
import android.media.MediaCodec
import android.media.MediaExtractor
import android.media.MediaFormat
import java.io.ByteArrayOutputStream
import java.io.DataOutputStream
import java.io.File
import java.nio.ByteOrder
import java.net.HttpURLConnection
import java.net.URL
import java.nio.ByteBuffer
import java.security.KeyFactory
import java.security.PublicKey
import java.security.Signature
import java.security.spec.X509EncodedKeySpec
import java.util.concurrent.Semaphore
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.TimeUnit
import java.util.regex.Pattern
import kotlinx.serialization.json.Json
import kotlinx.serialization.json.JsonArray
import kotlinx.serialization.json.JsonElement
import kotlinx.serialization.json.JsonNull
import kotlinx.serialization.json.JsonObject
import kotlinx.serialization.json.JsonPrimitive
import kotlinx.serialization.json.booleanOrNull
import kotlinx.serialization.json.doubleOrNull
import kotlinx.serialization.json.jsonArray
import kotlinx.serialization.json.jsonObject
import kotlinx.serialization.json.long
import java.text.Normalizer

/**
 * The Android host side of desert-ant-core's Swift JNI harness (the counterpart
 * to Sources/HostBridge/JNI.swift). A pure-Swift model core must not link
 * Foundation on Android (it would add tens of megabytes of ICU), so its Regex
 * and JSON primitives call back here through CHostBridge to use the platform's
 * own java.util.regex and JSON parser.
 *
 * A model's native class exposes thin `@JvmStatic` forwarders named exactly
 * `regexMatches` and `jsonParseTree` (the signatures the Swift
 * `installHostBridge` looks up on the class passed to JNI) that delegate here.
 *
 * Published as the `ai.desertant:core` Android artifact (kotlin/build.gradle.kts).
 */
object HostBridge {
    /**
     * NFKC-normalize [textUtf8] with the platform's own java.text.Normalizer
     * (available since API 1), so the Swift core links no ICU on Android and the
     * SDK is not pinned to the API 31 platform libicu. Returns UTF-8 bytes.
     */
    @JvmStatic
    fun caseFold(textUtf8: ByteArray): ByteArray =
        UCharacter.foldCase(textUtf8.toString(Charsets.UTF_8), true).toByteArray(Charsets.UTF_8)

    @JvmStatic
    fun normalizeNfkc(textUtf8: ByteArray): ByteArray =
        Normalizer.normalize(textUtf8.toString(Charsets.UTF_8), Normalizer.Form.NFKC)
            .toByteArray(Charsets.UTF_8)

    /** NFC-normalize [textUtf8], on the same terms as [normalizeNfkc]. */
    @JvmStatic
    fun normalizeNfc(textUtf8: ByteArray): ByteArray =
        Normalizer.normalize(textUtf8.toString(Charsets.UTF_8), Normalizer.Form.NFC)
            .toByteArray(Charsets.UTF_8)

    /**
     * Run [patternUtf8] over [textUtf8] with java.util.regex and return the
     * matches as newline-separated rows, each `g0s,g0e;g1s,g1e;...` of UTF-16
     * group offsets (`-1,-1` for an unmatched group). [firstOnly] stops after
     * the first match.
     */
    @JvmStatic
    fun regexMatches(
        patternUtf8: ByteArray,
        caseInsensitive: Boolean,
        textUtf8: ByteArray,
        firstOnly: Boolean,
    ): ByteArray {
        val flags = if (caseInsensitive) Pattern.CASE_INSENSITIVE or Pattern.UNICODE_CASE else 0
        val pattern = Pattern.compile(patternUtf8.toString(Charsets.UTF_8), flags)
        val matcher = pattern.matcher(textUtf8.toString(Charsets.UTF_8))
        val out = StringBuilder()
        while (matcher.find()) {
            if (out.isNotEmpty()) out.append('\n')
            for (i in 0..matcher.groupCount()) {
                if (i > 0) out.append(';')
                out.append(matcher.start(i)).append(',').append(matcher.end(i))
            }
            if (firstOnly) break
        }
        return out.toString().toByteArray(Charsets.UTF_8)
    }

    /// GET the Hugging Face tree API and return its files as one
    /// `path\tsize\tsha256` line each (empty sha256 for non-LFS files), so the
    /// Swift ModelStore can expand folders and verify. Empty result on failure.
    @JvmStatic
    fun httpTree(urlUtf8: ByteArray): ByteArray {
        return try {
            val conn = URL(urlUtf8.toString(Charsets.UTF_8)).openConnection() as HttpURLConnection
            conn.instanceFollowRedirects = true
            hubAuthorization(conn.url.toString())?.let { conn.setRequestProperty("Authorization", it) }
            val json = conn.inputStream.bufferedReader().use { it.readText() }
            conn.disconnect()
            val sb = StringBuilder()
            for (item in Json.parseToJsonElement(json).jsonArray) {
                val o = item.jsonObject
                if (o["type"]?.let { (it as? JsonPrimitive)?.content } != "file") continue
                val path = (o["path"] as JsonPrimitive).content
                val size = (o["size"] as JsonPrimitive).long
                val sha = (o["lfs"] as? JsonObject)?.get("oid")?.let { (it as JsonPrimitive).content } ?: ""
                sb.append(path).append('\t').append(size).append('\t').append(sha).append('\n')
            }
            sb.toString().toByteArray(Charsets.UTF_8)
        } catch (e: Exception) {
            logHttpFailure("model file list failed", urlUtf8, e)
            ByteArray(0)
        }
    }

    private fun hubAuthorization(url: String): String? =
        System.getenv("HF_TOKEN")?.takeIf { it.isNotEmpty() && url.startsWith("https://huggingface.co/") }?.let { "Bearer $it" }

    /// Download a URL to a file path (following redirects to the LFS CDN).
    /// Returns 0 on success, -1 on failure.
    @JvmStatic
    fun httpDownload(urlUtf8: ByteArray, destUtf8: ByteArray): Int {
        return try {
            val dest = File(destUtf8.toString(Charsets.UTF_8))
            dest.parentFile?.mkdirs()
            val conn = URL(urlUtf8.toString(Charsets.UTF_8)).openConnection() as HttpURLConnection
            conn.instanceFollowRedirects = true
            hubAuthorization(conn.url.toString())?.let { conn.setRequestProperty("Authorization", it) }
            conn.inputStream.use { input -> dest.outputStream().use { out -> input.copyTo(out) } }
            conn.disconnect()
            0
        } catch (e: Exception) {
            logHttpFailure("model download failed", urlUtf8, e)
            -1
        }
    }

    // The Swift side only sees an empty result, so this line is the one place
    // the reason survives (a 401, no network, a TLS failure).
    private fun logHttpFailure(what: String, urlUtf8: ByteArray, e: Exception) {
        if (DesertAnt.logLevel > LogLevel.WARNING) return
        SdkLog.write(LogLevel.WARNING, "http", "$what: ${urlUtf8.toString(Charsets.UTF_8)}: $e")
    }

    /**
     * Perform [methodUtf8] on [urlUtf8] with an optional [body], content type
     * and headers (`Name: value` lines), for desert-ant-core's HTTP client (the
     * license requests, whose key rides `Authorization`). Returns the
     * 4-byte big-endian status, the 4-byte big-endian body length, the body,
     * then the `Retry-After` value (empty when absent; the bridge appends the
     * terminating NUL); an error status comes back the same way. Null on a
     * transport failure. Bounded by [HTTP_TIMEOUT_MS] per connect and read, as
     * the Swift side's timeout does not cross the bridge.
     */
    @JvmStatic
    fun httpRequest(
        methodUtf8: ByteArray,
        urlUtf8: ByteArray,
        body: ByteArray?,
        contentTypeUtf8: ByteArray?,
        headersUtf8: ByteArray? = null,
    ): ByteArray? {
        var conn: HttpURLConnection? = null
        return try {
            conn = URL(urlUtf8.toString(Charsets.UTF_8)).openConnection() as HttpURLConnection
            conn.requestMethod = methodUtf8.toString(Charsets.UTF_8)
            conn.connectTimeout = HTTP_TIMEOUT_MS
            conn.readTimeout = HTTP_TIMEOUT_MS
            contentTypeUtf8?.let { conn.setRequestProperty("Content-Type", it.toString(Charsets.UTF_8)) }
            headersUtf8?.toString(Charsets.UTF_8)?.lineSequence()?.forEach { line ->
                val colon = line.indexOf(':')
                if (colon > 0) conn.setRequestProperty(line.substring(0, colon).trim(), line.substring(colon + 1).trim())
            }
            if (body != null) {
                conn.doOutput = true
                conn.setFixedLengthStreamingMode(body.size)
                conn.outputStream.use { it.write(body) }
            }
            val status = conn.responseCode
            val stream = if (status >= 400) conn.errorStream else conn.inputStream
            val response = stream?.use { it.readBytes() } ?: ByteArray(0)
            val retryAfter = conn.getHeaderField("Retry-After")?.toByteArray() ?: ByteArray(0)
            ByteBuffer.allocate(8 + response.size + retryAfter.size)
                .putInt(status).putInt(response.size).put(response).put(retryAfter).array()
        } catch (e: Throwable) {
            // Throwable, not Exception: an Error would only reach JNI, which
            // clears it and reads null all the same.
            lastHttpRequestError = e
            null
        } finally {
            conn?.disconnect()
        }
    }

    /** Why the last [httpRequest] returned null; the native side sees only null. */
    @Volatile
    internal var lastHttpRequestError: Throwable? = null

    private const val HTTP_TIMEOUT_MS = 5_000

    /**
     * Fill in the app identity and the license store from [context], so a
     * license names the real package and the install id survives the process.
     * Every [LoadedModel] built from a Context calls this before creating its
     * native handle, so a host app does not have to.
     *
     * Only unset values are filled: a host that assigned [applicationId] or
     * [preferences] itself keeps them. The store is the "desert-ant"
     * SharedPreferences file, the same one ai.desertant:tongue uses, so an app
     * embedding both and giving them the same kind of Context keeps one install
     * id.
     *
     * The store comes from [context] as passed, not its application context, so
     * a direct-boot-aware app that passes a device-protected Context keeps its
     * licenses before the first unlock. With a credential-protected Context
     * before unlock, SharedPreferences throw; the store is then left unset
     * (nothing persists yet) rather than failing the model's constructor, and
     * the next model built after unlock fills it.
     */
    @JvmStatic
    fun attach(context: Context) {
        attach(context.packageName) {
            context.getSharedPreferences(PREFERENCES_FILE, Context.MODE_PRIVATE)
        }
    }

    /**
     * [attach] without a Context, so its rules are testable on the JVM. [store]
     * is only opened when no store is set yet, and a RuntimeException from it
     * (the pre-unlock IllegalStateException) leaves the store unset.
     */
    @Synchronized
    internal fun attach(packageName: String, store: () -> SharedPreferences) {
        if (applicationId == null) applicationId = packageName
        if (preferences == null) {
            preferences = try { store() } catch (_: RuntimeException) { null }
        }
    }

    private const val PREFERENCES_FILE = "desert-ant"

    /**
     * Small key/value persistence for desert-ant-core's install id and stored
     * licenses, backed by SharedPreferences. [attach] sets it to the "desert-ant"
     * file when a model is created; a host that wants a different store assigns
     * it before that. While it is null get returns empty and set is a no-op
     * (nothing persists, so every process looks like a new install).
     */
    @JvmStatic
    @Volatile
    var preferences: SharedPreferences? = null

    @JvmStatic
    fun prefsGet(keyUtf8: ByteArray): ByteArray {
        val value = preferences?.getString(keyUtf8.toString(Charsets.UTF_8), null)
        return value?.toByteArray(Charsets.UTF_8) ?: ByteArray(0)
    }

    @JvmStatic
    fun prefsSet(keyUtf8: ByteArray, valueUtf8: ByteArray) {
        preferences?.edit()
            ?.putString(keyUtf8.toString(Charsets.UTF_8), valueUtf8.toString(Charsets.UTF_8))
            ?.apply()
    }

    // One lock for the stored license, which every model library in the app writes.
    // A Semaphore: a native thread attaches a new Java thread for each JNI call,
    // so the release can come from another Thread than the acquire.
    private val licenseRecord = Semaphore(1)

    // A Semaphore takes any number of releases, so an unlock with nothing held must not add one.
    private val licenseRecordHeld = AtomicBoolean(false)

    /** False when the wait ran out or the thread was interrupted. Then nothing is held. */
    internal fun licenseRecordLock(): Boolean =
        try {
            licenseRecord.tryAcquire(licenseRecordWaitMs, TimeUnit.MILLISECONDS).also { if (it) licenseRecordHeld.set(true) }
        } catch (e: InterruptedException) {
            Thread.currentThread().interrupt()
            false
        }

    internal fun licenseRecordUnlock() {
        if (licenseRecordHeld.compareAndSet(true, false)) licenseRecord.release()
    }

    // Bounded, so a release that never comes can't stall every later model load.
    @Volatile
    internal var licenseRecordWaitMs = 5_000L

    /**
     * The application identity a license grant names. [attach] sets it to the
     * package name when a model is created; a host that wants a different
     * identity assigns it before that. While it is null the native side reports
     * "unknown".
     */
    @JvmStatic
    @Volatile
    var applicationId: String? = null

    @JvmStatic
    fun appId(): ByteArray = (applicationId ?: "").toByteArray(Charsets.UTF_8)

    @Deprecated("Has no effect. The SDK sends no device context.")
    @JvmStatic
    @Volatile
    var sendsDeviceContext: Boolean = true

    @JvmStatic
    fun verifyLicense(signature: ByteArray, message: ByteArray, publicKey: ByteArray): Boolean = try {
        Signature.getInstance("SHA256withECDSA").run {
            initVerify(p256PublicKey(publicKey))
            update(message)
            verify(derSignature(signature))
        }
    } catch (_: Exception) {
        false
    }

    // SubjectPublicKeyInfo up to the point: id-ecPublicKey, prime256v1, then a 66-byte BIT STRING.
    private val p256KeyPrefix = byteArrayOf(
        0x30, 0x59, 0x30, 0x13, 0x06, 0x07, 0x2a, 0x86.toByte(), 0x48, 0xce.toByte(), 0x3d, 0x02, 0x01,
        0x06, 0x08, 0x2a, 0x86.toByte(), 0x48, 0xce.toByte(), 0x3d, 0x03, 0x01, 0x07, 0x03, 0x42, 0x00,
    )

    internal fun p256PublicKey(x963: ByteArray): PublicKey {
        require(x963.size == 65 && x963[0] == 0x04.toByte()) { "not an uncompressed P-256 point" }
        return KeyFactory.getInstance("EC").generatePublic(X509EncodedKeySpec(p256KeyPrefix + x963))
    }

    internal fun derSignature(raw: ByteArray): ByteArray {
        require(raw.size == 64) { "an ES256 signature is 64 bytes" }
        val r = derInteger(raw.copyOfRange(0, 32))
        val s = derInteger(raw.copyOfRange(32, 64))
        return byteArrayOf(0x30, (r.size + s.size).toByte()) + r + s
    }

    private fun derInteger(unsigned: ByteArray): ByteArray {
        val trimmed = unsigned.dropWhile { it == 0.toByte() }.toByteArray()
        val body = if (trimmed.isEmpty() || trimmed[0] < 0) byteArrayOf(0) + trimmed else trimmed
        return byteArrayOf(0x02, body.size.toByte()) + body
    }

    @Deprecated("Has no effect. The SDK sends nothing when the app goes to the background.")
    @JvmStatic
    fun flushUsage() {}

    /**
     * Decode an audio file (any container/codec MediaCodec supports) to mono
     * `Float` PCM at [sampleRate], the counterpart of Swift AudioIO's decode on
     * Android. Pass the file path as [pathUtf8], or the file bytes as [data]
     * (staged to a temp file, since MediaExtractor reads a path/fd). Returns the
     * length-prefixed FFI buffer AudioIO expects: big-endian u32 body length,
     * then u32 sample rate, then a float32 array (u32 count, then big-endian
     * floats). Empty result on failure ("leave it to the caller").
     */
    @JvmStatic
    fun audioDecode(pathUtf8: ByteArray?, data: ByteArray?, sampleRate: Double): ByteArray {
        var temp: File? = null
        return try {
            val path = when {
                pathUtf8 != null -> pathUtf8.toString(Charsets.UTF_8)
                data != null -> {
                    val f = File.createTempFile("dal-audio", ".bin")
                    f.writeBytes(data)
                    temp = f
                    f.absolutePath
                }
                else -> return ByteArray(0)
            }
            val (pcm, srcRate, channels) = decodePcmMono16(path)
            val mono = if (channels > 1) mixdownMono(pcm, channels) else pcm
            val resampled = resampleLinear(mono, srcRate.toDouble(), sampleRate)
            encodeAudioBuffer(sampleRate.toInt(), resampled)
        } catch (e: Exception) {
            ByteArray(0)
        } finally {
            temp?.delete()
        }
    }

    // Decode via MediaExtractor + MediaCodec to interleaved 16-bit PCM ->
    // Float in [-1, 1]. Synchronous (dequeue) loop; the model SDKs decode whole
    // files, not streams.
    private fun decodePcmMono16(path: String): Triple<FloatArray, Int, Int> {
        val extractor = MediaExtractor()
        extractor.setDataSource(path)
        var track = -1
        var format: MediaFormat? = null
        for (i in 0 until extractor.trackCount) {
            val f = extractor.getTrackFormat(i)
            if (f.getString(MediaFormat.KEY_MIME)?.startsWith("audio/") == true) {
                track = i; format = f; break
            }
        }
        if (track < 0 || format == null) { extractor.release(); throw IllegalStateException("no audio track") }
        extractor.selectTrack(track)
        val srcRate = format.getInteger(MediaFormat.KEY_SAMPLE_RATE)
        val channels = format.getInteger(MediaFormat.KEY_CHANNEL_COUNT)
        val mime = format.getString(MediaFormat.KEY_MIME)!!

        val codec = MediaCodec.createDecoderByType(mime)
        codec.configure(format, null, null, 0)
        codec.start()
        val info = MediaCodec.BufferInfo()
        val out = ArrayList<Float>()
        var sawInputEnd = false
        var sawOutputEnd = false
        while (!sawOutputEnd) {
            if (!sawInputEnd) {
                val inIndex = codec.dequeueInputBuffer(10_000)
                if (inIndex >= 0) {
                    val buf = codec.getInputBuffer(inIndex)!!
                    val size = extractor.readSampleData(buf, 0)
                    if (size < 0) {
                        codec.queueInputBuffer(inIndex, 0, 0, 0, MediaCodec.BUFFER_FLAG_END_OF_STREAM)
                        sawInputEnd = true
                    } else {
                        codec.queueInputBuffer(inIndex, 0, size, extractor.sampleTime, 0)
                        extractor.advance()
                    }
                }
            }
            val outIndex = codec.dequeueOutputBuffer(info, 10_000)
            if (outIndex >= 0) {
                if (info.size > 0) {
                    val buf = codec.getOutputBuffer(outIndex)!!
                    buf.position(info.offset)
                    buf.limit(info.offset + info.size)
                    val shorts = buf.order(ByteOrder.LITTLE_ENDIAN).asShortBuffer()
                    while (shorts.hasRemaining()) out.add(shorts.get() / 32768f)
                }
                codec.releaseOutputBuffer(outIndex, false)
                if (info.flags and MediaCodec.BUFFER_FLAG_END_OF_STREAM != 0) sawOutputEnd = true
            }
        }
        codec.stop(); codec.release(); extractor.release()
        return Triple(out.toFloatArray(), srcRate, channels)
    }

    private fun mixdownMono(interleaved: FloatArray, channels: Int): FloatArray {
        val frames = interleaved.size / channels
        val out = FloatArray(frames)
        val inv = 1f / channels
        for (f in 0 until frames) {
            var acc = 0f
            val base = f * channels
            for (c in 0 until channels) acc += interleaved[base + c]
            out[f] = acc * inv
        }
        return out
    }

    private fun resampleLinear(x: FloatArray, from: Double, to: Double): FloatArray {
        if (from <= 0 || to <= 0 || from == to || x.size < 2) return x
        val outCount = Math.round(x.size * (to / from)).toInt()
        if (outCount <= 0) return FloatArray(0)
        val out = FloatArray(outCount)
        val step = from / to
        for (i in 0 until outCount) {
            val src = i * step
            val i0 = src.toInt()
            if (i0 >= x.size - 1) { out[i] = x[x.size - 1]; continue }
            val frac = (src - i0).toFloat()
            out[i] = x[i0] * (1 - frac) + x[i0 + 1] * frac
        }
        return out
    }

    // FFI buffer: big-endian u32 body length, then u32 sample rate, then an
    // f32 array (u32 count + big-endian floats), matching Swift's FFIReader.
    private fun encodeAudioBuffer(sampleRate: Int, samples: FloatArray): ByteArray {
        val body = ByteArrayOutputStream()
        DataOutputStream(body).use { d ->
            d.writeInt(sampleRate)
            d.writeInt(samples.size)
            for (v in samples) d.writeFloat(v)
        }
        val tree = body.toByteArray()
        val out = ByteArrayOutputStream()
        DataOutputStream(out).use { it.writeInt(tree.size); it.write(tree) }
        return out.toByteArray()
    }

    /**
     * Parse [jsonUtf8] with the platform parser (kotlinx.serialization) and emit
     * the compact binary value tree desert-ant-core's JSON module decodes, so
     * the Swift core hand-rolls no JSON on Android. Format: big-endian u32
     * payload length, then nodes tagged 0 null, 1 false, 2 true, 3 f64,
     * 4 string(u32+utf8), 5 array(u32 count+nodes),
     * 6 object(u32 count+[u32 keyLen+key, node]).
     */
    @JvmStatic
    fun jsonParseTree(jsonUtf8: ByteArray): ByteArray {
        val root = Json.parseToJsonElement(jsonUtf8.toString(Charsets.UTF_8))
        val body = ByteArrayOutputStream()
        DataOutputStream(body).use { encodeJson(root, it) }
        val tree = body.toByteArray()
        val out = ByteArrayOutputStream()
        DataOutputStream(out).use { it.writeInt(tree.size); it.write(tree) }
        return out.toByteArray()
    }

    private fun encodeJson(e: JsonElement, out: DataOutputStream) {
        when (e) {
            is JsonNull -> out.writeByte(0)
            is JsonObject -> {
                out.writeByte(6); out.writeInt(e.size)
                for ((key, value) in e) { writeUtf8(out, key); encodeJson(value, out) }
            }
            is JsonArray -> {
                out.writeByte(5); out.writeInt(e.size)
                for (item in e) encodeJson(item, out)
            }
            is JsonPrimitive -> when {
                e.isString -> { out.writeByte(4); writeUtf8(out, e.content) }
                e.booleanOrNull != null -> out.writeByte(if (e.booleanOrNull == true) 2 else 1)
                e.doubleOrNull != null -> { out.writeByte(3); out.writeDouble(e.doubleOrNull!!) }
                else -> { out.writeByte(4); writeUtf8(out, e.content) }
            }
        }
    }

    private fun writeUtf8(out: DataOutputStream, s: String) {
        val bytes = s.toByteArray(Charsets.UTF_8)
        out.writeInt(bytes.size)
        out.write(bytes)
    }
}

/**
 * Reads an FFIWriter result buffer: big-endian ints/longs, IEEE-754 doubles,
 * and uint32-length-prefixed UTF-8 strings, matching Sources/FFIBuffer. Wraps
 * java.nio.ByteBuffer (big-endian by default), so the model decodes native
 * results with the JVM standard library and no hand-rolled parsing.
 */
class FfiReader(bytes: ByteArray) {
    private val buf: ByteBuffer = ByteBuffer.wrap(bytes)

    fun int(): Int = buf.int
    fun double(): Double = buf.double

    /** Whether any bytes are left, for fields appended after a first release. */
    fun hasRemaining(): Boolean = buf.hasRemaining()

    /** Read an int count, then that many big-endian floats: the audio payload. */
    fun floats(): FloatArray {
        val out = FloatArray(buf.int)
        for (i in out.indices) out[i] = buf.float
        return out
    }

    fun string(): String {
        val b = ByteArray(buf.int)
        buf.get(b)
        return String(b, Charsets.UTF_8)
    }
}

/**
 * Writes the payloads the native side reads with Swift's `FFIReader`: the
 * per-model options a run takes. Same encoding as [FfiReader] reads.
 *
 * This keeps every model JNI bridge on the same small method shape: options are
 * a payload the model decodes rather than a model-specific argument list.
 */
class FfiWriter {
    private val out = ByteArrayOutputStream()
    private val data = DataOutputStream(out)

    /** Append a big-endian int. */
    fun int(v: Int): FfiWriter = apply { data.writeInt(v) }

    /** Append a big-endian IEEE-754 double. */
    fun double(v: Double): FfiWriter = apply { data.writeDouble(v) }

    /** Append an int element count, then that many big-endian floats: the
     *  portable audio payload, matching Swift's `FFIWriter.f32Array`. */
    fun floats(values: FloatArray): FfiWriter = apply {
        data.writeInt(values.size)
        val buffer = java.nio.ByteBuffer.allocate(values.size * 4)
        buffer.asFloatBuffer().put(values)
        data.write(buffer.array())
    }

    /** Append a uint32 UTF-8 byte count, then the UTF-8 bytes. */
    fun string(s: String): FfiWriter = apply {
        val bytes = s.toByteArray(Charsets.UTF_8)
        data.writeInt(bytes.size)
        data.write(bytes)
    }

    /** Append an int count, then that many length-prefixed strings. */
    fun strings(values: Collection<String>): FfiWriter = apply {
        data.writeInt(values.size)
        for (s in values) string(s)
    }

    /** Append an int byte count, then the raw bytes. */
    fun blob(bytes: ByteArray): FfiWriter = apply {
        data.writeInt(bytes.size)
        data.write(bytes)
    }

    /** The finished payload (no outer length prefix). */
    fun done(): ByteArray {
        data.flush()
        return out.toByteArray()
    }
}
