package ai.desertant.core.androidtest

import ai.desertant.androidtest.readSpeechFixture
import ai.desertant.core.HostBridge
import androidx.test.platform.app.InstrumentationRegistry
import java.nio.ByteBuffer
import org.junit.Assert.assertEquals
import org.junit.Test

class AudioDecodeTest {
    @Test fun decodesSpeechWav() {
        val assets = InstrumentationRegistry.getInstrumentation().context.assets
        val expected = assets.readSpeechFixture("speech.wav")
        val wav = assets.open("speech.wav").use { it.readBytes() }
        val result = ByteBuffer.wrap(HostBridge.audioDecode(null, wav, 16_000.0))
        assertEquals(8 + 4 * expected.size, result.int)
        assertEquals(16_000, result.int)
        assertEquals(expected.size, result.int)
        for (sample in expected) assertEquals(sample.toRawBits(), result.int)
        assertEquals(0, result.remaining())
    }
}
