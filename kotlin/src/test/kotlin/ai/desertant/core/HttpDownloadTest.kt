package ai.desertant.core

import org.junit.After
import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test
import java.io.File
import java.net.InetAddress
import java.net.ServerSocket
import java.net.Socket
import kotlin.concurrent.thread

/** HostBridge.httpDownload against a socket server that stops sending mid-body, one that is slow but steady, and
 *  one that trickles past the deadline: the limits hold, the messages name the URL and the bytes, and a failed
 *  download leaves no file. */
class HttpDownloadTest {
    private val size = 64 * 1024
    private val body = ByteArray(size) { (it * 7).toByte() }
    private val server = ServerSocket(0, 4, InetAddress.getLoopbackAddress())
    private val held = mutableListOf<Socket>()
    private val dest = File.createTempFile("dal-download", ".part").also { it.delete() }

    @After fun stop() {
        held.forEach { it.close() }
        server.close()
        dest.delete()
        DesertAnt.logger = null
    }

    private fun url(path: String) = "http://127.0.0.1:${server.localPort}/$path"

    /** Answer one request: headers for the whole body, then `send(out)`. */
    private fun serve(send: (java.io.OutputStream) -> Unit) = thread(isDaemon = true) {
        val socket = server.accept()
        synchronized(held) { held.add(socket) }
        val input = socket.getInputStream().bufferedReader()
        generateSequence { input.readLine() }.takeWhile { it.isNotEmpty() }.toList()
        val out = socket.getOutputStream()
        out.write("HTTP/1.1 200 OK\r\nContent-Length: $size\r\nConnection: close\r\n\r\n".toByteArray())
        out.flush()
        try { send(out) } catch (_: java.io.IOException) {}
    }

    private fun download(path: String, stallMs: Long, remainingMs: Long) =
        HostBridge.httpDownload(url(path).toByteArray(), dest.path.toByteArray(), stallMs, remainingMs).decodeToString()

    @Test fun aBodyThatGoesQuietFailsWithWhereItStalledAndLeavesNoFile() {
        DesertAnt.logger = { _, _, _ -> }
        serve { it.write(body, 0, 8192); it.flush(); Thread.sleep(10_000) }
        val started = System.nanoTime()
        val why = download("stall", 1000, -1)
        val took = (System.nanoTime() - started) / 1_000_000
        assertEquals("fetching ${url("stall")} stalled at 8192 of $size bytes for 1s", why)
        assertTrue("failed after ${took}ms", took in 900..5000)
        assertFalse("no partial file", dest.exists())
    }

    @Test fun aSlowButSteadyBodyArrives() {
        serve { out -> for (at in 0 until size step 4096) { out.write(body, at, 4096); out.flush(); Thread.sleep(150) } }
        val started = System.nanoTime()
        assertEquals("", download("steady", 1000, -1))
        assertTrue("slower in all than the stall window", (System.nanoTime() - started) / 1_000_000 > 1500)
        assertArrayEquals(body, dest.readBytes())
    }

    @Test fun aTrickleFailsAtTheDeadlineAndLeavesNoFile() {
        DesertAnt.logger = { _, _, _ -> }
        serve { out -> for (at in 0 until size step 1024) { out.write(body, at, 1024); out.flush(); Thread.sleep(100) } }
        val why = download("trickle", 30_000, 500)
        assertTrue(why, why.matches(Regex("""fetching \Q${url("trickle")}\E took over the 0\.5s left for the model's files \(\d+ of $size bytes\)""")))
        assertFalse(dest.exists())
    }

    @Test fun aServerThatNeverAnswersFailsAtZeroBytes() {
        DesertAnt.logger = { _, _, _ -> }
        thread(isDaemon = true) { val s = server.accept(); synchronized(held) { held.add(s) } }
        assertEquals("fetching ${url("silent")} stalled at 0 of ? bytes for 0.5s", download("silent", 500, -1))
    }

    /** The file listing counts against the model's deadline: a server that never answers it fails at the deadline,
     *  not after the much longer stall window, and the log names the limit that ended it. */
    @Test fun aListingThatNeverAnswersFailsAtTheDeadline() {
        val logged = mutableListOf<String>()
        DesertAnt.logger = { _, _, message -> synchronized(logged) { logged.add(message) } }
        thread(isDaemon = true) { val s = server.accept(); synchronized(held) { held.add(s) } }
        val started = System.nanoTime()
        val listing = HostBridge.httpTree(url("silent-tree").toByteArray(), 30_000, 600)
        val took = (System.nanoTime() - started) / 1_000_000
        assertEquals(null, listing)
        assertTrue("failed after ${took}ms", took in 500..5000)
        val line = synchronized(logged) { logged.joinToString(" | ") }
        assertTrue(line, line.contains("fetching ${url("silent-tree")} took over the 0.6s left for the model's files (0 of ? bytes)"))
    }

    /** Within its limits a listing that trickles in still arrives. */
    @Test fun aSlowButSteadyListingArrives() {
        val json = """[{"type":"file","path":"a.bin","size":3,"lfs":{"oid":"abc"}}]""".toByteArray()
        thread(isDaemon = true) {
            val socket = server.accept()
            synchronized(held) { held.add(socket) }
            val input = socket.getInputStream().bufferedReader()
            generateSequence { input.readLine() }.takeWhile { it.isNotEmpty() }.toList()
            val out = socket.getOutputStream()
            out.write("HTTP/1.1 200 OK\r\nContent-Length: ${json.size}\r\nConnection: close\r\n\r\n".toByteArray())
            for (b in json) { out.write(b.toInt()); out.flush(); Thread.sleep(25) }
        }
        val listing = HostBridge.httpTree(url("tree").toByteArray(), 1000, 30_000)
        assertEquals("a.bin\t3\tabc\n", listing?.decodeToString())
    }

    @Test fun theLimitsRefuseWhatIsntSecondsAboveZeroAndChangeNeither() {
        val stall = DesertAnt.stallSeconds
        val fetch = DesertAnt.fetchSeconds
        for ((bad, shown) in listOf(0.0 to "0", -1.0 to "-1", Double.NaN to "NaN", Double.NEGATIVE_INFINITY to "-Infinity", -0.75 to "-0.75")) {
            try {
                DesertAnt.setDownloadLimits(stallSeconds = 60.0, fetchSeconds = bad)
                throw AssertionError("took $bad")
            } catch (e: IllegalArgumentException) {
                assertEquals("DesertAnt.setDownloadLimits: fetchSeconds takes seconds above 0 (Infinity for no limit), not $shown", e.message)
            }
        }
        assertEquals(stall, DesertAnt.stallSeconds, 0.0)
        assertEquals(fetch, DesertAnt.fetchSeconds, 0.0)
    }
}
