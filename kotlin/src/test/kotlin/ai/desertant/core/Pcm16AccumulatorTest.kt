package ai.desertant.core

import java.nio.ByteBuffer
import java.nio.ByteOrder
import org.junit.Assert.assertArrayEquals
import org.junit.Test

class Pcm16AccumulatorTest {
    @Test fun empty() = compare(2)
    @Test fun mono() = compare(1, 1, 0, 3, 5)
    @Test fun stereo() = compare(2, 4, 6)
    @Test fun oneFrame() = compare(6, 6)
    @Test fun splitFrames() = compare(6, 1, 2, 0, 5, 10)
    @Test fun trailingPartialFrame() = compare(2, 3, 2)

    private fun compare(channels: Int, vararg sizes: Int) {
        val samples = shortArrayOf(-32768, 32767, 0, 1, -257, 12345, -1)
        val boxed = ArrayList<Float>()
        val actual = Pcm16Accumulator(channels, 1)
        var index = 0
        for (size in sizes) {
            val buffer = ByteBuffer.allocate(2 * size + 4).order(ByteOrder.LITTLE_ENDIAN)
            buffer.position(2)
            repeat(size) { buffer.putShort(samples[index++ % samples.size]) }
            buffer.limit(buffer.position())
            buffer.position(2)
            val shorts = buffer.asShortBuffer()
            while (shorts.hasRemaining()) boxed.add(shorts.get() / 32768f)
            actual.append(buffer.order(ByteOrder.BIG_ENDIAN))
        }
        val pcm = boxed.toFloatArray()
        val expected = if (channels > 1) mixdownMono(pcm, channels) else pcm
        assertArrayEquals(expected.bits(), actual.toFloatArray().bits())
    }

    private fun FloatArray.bits() = IntArray(size) { this[it].toRawBits() }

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
}
