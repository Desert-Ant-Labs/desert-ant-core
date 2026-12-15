package ai.desertant.core

import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test
import java.nio.ByteBuffer

class PixelsTest {
    @Test fun countsChannelsOfMatchingBuffers() {
        assertEquals(3, Pixels.channels(3, 1, 1))
        assertEquals(4, Pixels.channels(2 * 3 * 4, 2, 3))
        assertEquals(3, Pixels.channels(1_000_000 * 3, 1, 1_000_000))
    }

    @Test fun refusesBuffersThatDoNotMatch() {
        for ((size, w, h) in listOf(Triple(5, 2, 2), Triple(0, 0, 2), Triple(3, -1, -1), Triple(6, 1, 1), Triple(7, 1, 2))) {
            assertRefused(size, w, h)
        }
    }

    /** Sizes whose pixel count overflows Int: 65536 x 65536 is 0 in Int, which divided by zero; others wrap to a match. */
    @Test fun refusesSizesThatOverflow() {
        for ((size, w, h) in listOf(Triple(12, 65536, 65536), Triple(196608, 65537, 65536), Triple(6, Int.MAX_VALUE, 2),
                                    Triple(Int.MAX_VALUE, Int.MAX_VALUE, Int.MAX_VALUE))) {
            assertRefused(size, w, h)
        }
    }

    private fun assertRefused(size: Int, w: Int, h: Int) {
        val error = runCatching { Pixels.channels(size, w, h) }.exceptionOrNull()
        assertTrue("${w}x$h, $size bytes: $error", error is IllegalArgumentException)
        val payload = runCatching { Pixels.payload(ByteArray(minOf(size, 1 shl 20)), w, h) }.exceptionOrNull()
        assertTrue("${w}x$h payload: $payload", payload is IllegalArgumentException)
    }

    /** The layout each image model's Binding.swift reads: u32 width, height, channels, then the length-prefixed bytes. */
    @Test fun payloadIsTheBindingsImageLayout() {
        val pixels = ByteArray(2 * 3 * 4) { it.toByte() }
        val buffer = ByteBuffer.wrap(Pixels.payload(pixels, 2, 3))
        assertEquals(listOf(2, 3, 4, pixels.size), List(4) { buffer.int })
        assertArrayEquals(pixels, ByteArray(buffer.remaining()).also { buffer.get(it) })
    }

    @Test fun sizesWithinTheLimitStayAsTheyAre() {
        for ((w, h) in listOf(1 to 1, 4032 to 3024, 5712 to 4284, 8192 to 4096, 1 to Pixels.MAX_PIXELS)) {
            assertEquals(w to h, Pixels.boundedSize(w, h))
        }
    }

    /** Larger sizes shrink to the most pixels that fit, aspect kept to a pixel, never below 1 x 1. */
    @Test fun largerSizesShrinkToTheLimit() {
        for ((w, h) in listOf(40000 to 40000, 8064 to 6048, 8193 to 4096, 1 to 100_000_000, 100_000_000 to 3,
                              Int.MAX_VALUE to Int.MAX_VALUE, 65536 to 65536)) {
            val (bw, bh) = Pixels.boundedSize(w, h)
            val pixels = bw.toLong() * bh
            assertTrue("${w}x$h -> ${bw}x$bh", pixels <= Pixels.MAX_PIXELS && bw >= 1 && bh >= 1)
            // Nearly all of the budget is used, unless a side hit 1.
            assertTrue("${w}x$h -> ${bw}x$bh uses $pixels", bw == 1 || bh == 1 || pixels > Pixels.MAX_PIXELS * 0.999)
            if (bw > 1 && bh > 1) assertEquals(w.toDouble() / h, bw.toDouble() / bh, 2.0 * w / h / minOf(bw, bh))
        }
        assertEquals(5792 to 5792, Pixels.boundedSize(40000, 40000))
    }
}
