package ai.desertant.core.androidtest

import ai.desertant.core.HostBridge
import androidx.test.platform.app.InstrumentationRegistry
import java.io.File
import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertTrue
import org.junit.Test

class AudioDecodeTest {
    @Test
    fun bytesMatchPath() {
        val context = InstrumentationRegistry.getInstrumentation().context
        for (name in listOf("tone.wav", "tone.mp3", "tone.m4a")) {
            val data = context.assets.open("audio/$name").use { it.readBytes() }
            val file = File(context.cacheDir, name)
            try {
                file.writeBytes(data)
                val path = HostBridge.audioDecode(file.absolutePath.toByteArray(), null, 16000.0)
                assertTrue("$name produced no samples", path.size > 12)
                assertArrayEquals(name, path, HostBridge.audioDecode(null, data, 16000.0))
            } finally {
                file.delete()
            }
        }
    }
}
