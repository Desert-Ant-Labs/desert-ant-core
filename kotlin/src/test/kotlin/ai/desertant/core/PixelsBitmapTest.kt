package ai.desertant.core

import android.graphics.Bitmap
import java.nio.ByteBuffer
import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Test
import org.junit.runner.RunWith
import org.robolectric.RobolectricTestRunner
import org.robolectric.annotation.Config
import org.robolectric.annotation.GraphicsMode

/** Bitmaps through the real Android graphics stack, which is what refuses to draw a non-premultiplied bitmap. */
@RunWith(RobolectricTestRunner::class)
@GraphicsMode(GraphicsMode.Mode.NATIVE)
@Config(sdk = [26, 37])
class PixelsBitmapTest {
    private val width = 120
    private val height = 80
    private val limit = 2_400

    /** Straight color under every alpha, transparent pixels included, as a PNG decoded with inPremultiplied = false. */
    private val straight = IntArray(width * height) { i ->
        val x = i % width
        val y = i / width
        val alpha = (x * 7 + y * 13) % 256
        (alpha shl 24) or ((x * 2) shl 16) or ((y * 3) shl 8) or ((x + y) and 0xFF)
    }

    /**
     * A straight-alpha image above the limit reads as the same image with its alpha dropped, then scaled: the RGB a
     * small image gives, at the reduced size. Scaling first threw, since drawing refuses a non-premultiplied bitmap.
     */
    @Test fun straightAlphaAboveTheLimitReadsAsItsOpaqueColor() {
        val bitmap = Bitmap.createBitmap(width, height, Bitmap.Config.ARGB_8888).apply {
            isPremultiplied = false
            setPixels(straight, 0, width, 0, 0, width, height)
        }
        val payload = checkNotNull(Pixels.payload(bitmap, limit))

        val opaque = Bitmap.createBitmap(width, height, Bitmap.Config.ARGB_8888).apply {
            setPixels(IntArray(straight.size) { straight[it] or (0xFF shl 24) }, 0, width, 0, 0, width, height)
            setHasAlpha(false)
        }
        val (w, h) = Pixels.boundedSize(width, height, limit)
        val scaled = Bitmap.createScaledBitmap(opaque, w, h, true)
        val reference = IntArray(w * h).also { scaled.getPixels(it, 0, w, 0, 0, w, h) }
        val expected = ByteBuffer.allocate(16 + w * h * 3).putInt(w).putInt(h).putInt(3).putInt(w * h * 3)
        for (c in reference) expected.put((c shr 16).toByte()).put((c shr 8).toByte()).put(c.toByte())

        assertEquals(60 to 40, w to h)
        assertArrayEquals(expected.array(), payload)
        // The bitmap is the caller's: still straight, still with its alpha.
        assertEquals(straight[width + 1], bitmap.getPixel(1, 1))
    }

    /** Within the limit nothing is drawn: each pixel's stored RGB, alpha ignored. */
    @Test fun straightAlphaWithinTheLimitReadsItsStoredColor() {
        val bitmap = Bitmap.createBitmap(width, height, Bitmap.Config.ARGB_8888).apply {
            isPremultiplied = false
            setPixels(straight, 0, width, 0, 0, width, height)
        }
        val payload = checkNotNull(Pixels.payload(bitmap))
        val expected = ByteBuffer.allocate(16 + width * height * 3).putInt(width).putInt(height).putInt(3).putInt(width * height * 3)
        for (c in straight) expected.put((c shr 16).toByte()).put((c shr 8).toByte()).put(c.toByte())
        assertArrayEquals(expected.array(), payload)
    }
}
