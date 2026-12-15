package ai.desertant.tongue

import ai.desertant.core.HostBridge
import android.content.Context
import android.system.Os
import androidx.test.core.app.ApplicationProvider
import androidx.test.ext.junit.runners.AndroidJUnit4
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertThrows
import org.junit.Assert.assertTrue
import org.junit.Test
import org.junit.runner.RunWith
import java.net.InetAddress
import java.net.ServerSocket
import kotlin.concurrent.thread

// Loading Tongue with a Context attaches the package name and the "desert-ant" store, as every
// model does, and asks for its license through the shipping native library.
@RunWith(AndroidJUnit4::class)
class InstallIdentityTest {
    @Test fun aLoadKeepsOneInstallIdAndAsksForOneLicense() {
        val context = ApplicationProvider.getApplicationContext<Context>()
        val store = context.getSharedPreferences("desert-ant", Context.MODE_PRIVATE)
        // An id or a license from an earlier run would leave nothing to write or to ask.
        val cleared = store.edit().remove(INSTALL_ID_KEY)
        store.all.keys.filter { it.startsWith("ai.desertant.license.") }.forEach { cleared.remove(it) }
        assertTrue(cleared.commit())

        val endpointBefore = Os.getenv("DAL_LICENSE_ENDPOINT")
        // 127.0.0.1 explicitly: Android's getLoopbackAddress() is ::1, and the request goes to http://127.0.0.1.
        ServerSocket(0, 2, InetAddress.getByName("127.0.0.1")).use { server ->
            try {
                Os.setenv("DAL_LICENSE_ENDPOINT", "http://127.0.0.1:${server.localPort}/api/v1", true)
                server.soTimeout = 20_000
                val (serving, request) = refuseOnce(server)
                val tongue = Tongue.bundled(context)
                serving.join(25_000)
                // The answer is stored after the request is served, and the flush waits for that.
                tongue.flushLicenses()

                val installId = store.getString(INSTALL_ID_KEY, null)
                assertFalse("request seen: $request", installId.isNullOrEmpty())
                assertEquals("request seen: $request", "POST /api/v1/license HTTP/1.1", request.firstOrNull())
                assertTrue("request seen: $request", "\"installId\":\"$installId\"" in request.last())
                assertTrue("request seen: $request", "\"model\":\"tongue\"" in request.last())
                assertTrue("request seen: $request", "\"id\":\"${context.packageName}\"" in request.last())
                assertEquals(context.packageName, HostBridge.applicationId)

                // The refusal is kept, so a second load asks nothing and keeps the id.
                server.soTimeout = 3_000
                val (idle, second) = refuseOnce(server)
                val again = Tongue.bundled(context)
                again.flushLicenses()
                idle.join(5_000)
                assertEquals("a second load asked again", emptyList<String>(), second.toList())
                assertEquals(installId, store.getString(INSTALL_ID_KEY, null))

                // A refused license never stops a detection.
                assertEquals("de", again.detect("kann ich das haben").language)

                // Raw bytes load through the same call. Here, not in a test of their own: the
                // license client is one per process, so a load elsewhere would ask first.
                val resources = Tongue::class.java
                val metadata = resources.getResourceAsStream("/tongue_meta.json")!!.use { it.readBytes().decodeToString() }
                val weights = resources.getResourceAsStream("/tongue_int8.bin")!!.use { it.readBytes() }
                val fromBytes = Tongue.of(metadata, weights, context)
                assertEquals("fr", fromBytes.detect("je voudrais un café au lait").language)
                assertNull(fromBytes.detect("   ").language)

                // A negative topK is the caller's mistake, and the model detects afterwards.
                assertThrows(IllegalArgumentException::class.java) { fromBytes.detect("bonjour", topK = -1) }
                assertEquals(emptyList<Prediction>(), fromBytes.detect("je voudrais un café", topK = 0).candidates)
                assertEquals("fr", fromBytes.detect("je voudrais un café au lait").language)
            } finally {
                if (endpointBefore == null) Os.unsetenv("DAL_LICENSE_ENDPOINT") else Os.setenv("DAL_LICENSE_ENDPOINT", endpointBefore, true)
            }
        }
    }

    /**
     * Answer one request on [server] with a refusal and collect its request line, headers
     * and body. Failures are swallowed: an uncaught exception on this thread would crash
     * the test process and hide the assertion message.
     */
    private fun refuseOnce(server: ServerSocket): Pair<Thread, List<String>> {
        val request = java.util.Collections.synchronizedList(mutableListOf<String>())
        val refusal = """{"error":"test_refusal"}"""
        val serving = thread {
            try {
                server.accept().use { socket ->
                    socket.soTimeout = 10_000
                    val input = socket.getInputStream().bufferedReader()
                    val head = generateSequence { input.readLine()?.also { request += it } }.takeWhile { it.isNotEmpty() }.toList()
                    val length = head.first { it.startsWith("Content-Length:", ignoreCase = true) }
                        .substringAfter(':').trim().toInt()
                    val body = CharArray(length)
                    var read = 0
                    while (read < length) {
                        val count = input.read(body, read, length - read)
                        if (count < 0) break
                        read += count
                    }
                    request += String(body, 0, read)
                    socket.getOutputStream().write(
                        ("HTTP/1.1 422 Unprocessable Entity\r\nContent-Type: application/json\r\n" +
                            "Content-Length: ${refusal.length}\r\nConnection: close\r\n\r\n$refusal").toByteArray(),
                    )
                }
            } catch (_: Exception) {
            }
        }
        return serving to request
    }

    private companion object {
        const val INSTALL_ID_KEY = "ai.desertant.usage.deviceId"
    }
}
