package ai.desertant.core.androidtest

import ai.desertant.DesertAntNative
import ai.desertant.core.DesertAnt
import androidx.test.ext.junit.runners.AndroidJUnit4
import androidx.test.platform.app.InstrumentationRegistry
import org.junit.After
import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Assume.assumeTrue
import org.junit.Test
import org.junit.runner.RunWith
import java.io.File
import java.net.InetAddress
import java.net.ServerSocket
import java.net.Socket
import java.security.MessageDigest
import kotlin.concurrent.thread

/**
 * A model download through the Swift ModelStore on the device: the store lists the files and fetches each one through
 * the host's httpTree and httpDownload, across the JNI bridge. A unit test on either side of the bridge can't see what
 * the bridge makes of the host's answers.
 */
@RunWith(AndroidJUnit4::class)
class ModelDownloadTest {
    // 127.0.0.1 explicitly: Android's getLoopbackAddress() is ::1.
    private val server = ServerSocket(0, 8, InetAddress.getByName("127.0.0.1"))
    private val held = java.util.Collections.synchronizedList(mutableListOf<Socket>())
    private val cacheRoot = File(InstrumentationRegistry.getInstrumentation().targetContext.cacheDir, "dal-store-${System.nanoTime()}")
    private val endpoint = "http://127.0.0.1:${server.localPort}"
    private val body = ByteArray(300 * 1024) { (it * 31).toByte() }
    private val stall = DesertAnt.stallSeconds
    private val fetch = DesertAnt.fetchSeconds

    @After fun stop() {
        DesertAnt.setDownloadLimits(stallSeconds = stall, fetchSeconds = fetch)
        held.forEach { it.close() }
        server.close()
        cacheRoot.deleteRecursively()
    }

    private fun download(endpoint: String, repo: String, revision: String, file: String) = CoreBridge.storeDownload(
        DesertAntNative::class.java, endpoint.toByteArray(), cacheRoot.path.toByteArray(),
        repo.toByteArray(), revision.toByteArray(), file.toByteArray(),
    )

    /** Answer every request until the server closes: the Hub's file list for any `/tree/` path, the body otherwise. */
    private fun serveTheModel() = thread(isDaemon = true) {
        val sha = MessageDigest.getInstance("SHA-256").digest(body).joinToString("") { "%02x".format(it) }
        val listing = """[{"type":"file","path":"weights.bin","size":${body.size},"lfs":{"oid":"$sha"}}]""".toByteArray()
        while (!server.isClosed) {
            val socket = try { server.accept() } catch (_: java.io.IOException) { break }
            held.add(socket)
            thread(isDaemon = true) {
                try {
                    val input = socket.getInputStream().bufferedReader()
                    val target = input.readLine()?.split(' ')?.getOrNull(1) ?: ""
                    generateSequence { input.readLine() }.takeWhile { it.isNotEmpty() }.toList()
                    val payload = if (target.contains("/tree/")) listing else body
                    val out = socket.getOutputStream()
                    out.write("HTTP/1.1 200 OK\r\nContent-Length: ${payload.size}\r\nConnection: close\r\n\r\n".toByteArray())
                    out.write(payload)
                    out.flush()
                    socket.close()
                } catch (_: java.io.IOException) {
                }
            }
        }
    }

    /** A file the host fetched arrives, verifies and stays: the store reads the host's empty answer as success. */
    @Test
    fun aModelDownloadsThroughTheHost() {
        serveTheModel()
        assertEquals("", download(endpoint, "desert-ant-labs/test", "v1", "weights.bin"))
        val stored = cacheRoot.walkTopDown().filter { it.isFile && it.name == "weights.bin" }.toList()
        assertEquals(stored.toString(), 1, stored.size)
        assertArrayEquals(body, stored.single().readBytes())
    }

    /** The file listing counts against the model's deadline: a server that never answers it fails the load at the
     *  deadline rather than after the much longer stall window. */
    @Test
    fun aListingThatNeverAnswersFailsAtTheDeadline() {
        thread(isDaemon = true) {
            while (!server.isClosed) held.add(try { server.accept() } catch (_: java.io.IOException) { break })
        }
        DesertAnt.setDownloadLimits(stallSeconds = 30.0, fetchSeconds = 1.0)
        val started = System.nanoTime()
        val result = download(endpoint, "desert-ant-labs/test", "v1", "weights.bin")
        val took = (System.nanoTime() - started) / 1_000_000
        assertTrue(result, result.startsWith("error: ") && result.contains("/tree/v1?recursive=true took over the 1s"))
        assertTrue("failed after ${took}ms", took in 900..10_000)
    }

    /**
     * One real file from the Hugging Face Hub, when the runner passes `-e dalHubFile <repo>@<revision>:<file>`: the
     * same path an app's first load takes. Skipped otherwise, so CI never depends on the Hub.
     */
    @Test
    fun aFileFromTheHubDownloads() {
        val spec = InstrumentationRegistry.getArguments().getString("dalHubFile")
        assumeTrue("no dalHubFile argument", spec != null)
        val repo = spec!!.substringBefore('@')
        val revision = spec.substringAfter('@').substringBefore(':')
        val file = spec.substringAfter(':')
        assertEquals("", download("https://huggingface.co", repo, revision, file))
        assertTrue(cacheRoot.walkTopDown().any { it.isFile && it.name == file.substringAfterLast('/') && it.length() > 0 })
    }
}
