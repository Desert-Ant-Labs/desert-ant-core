package ai.desertant.core.androidtest

import ai.desertant.core.Pixels
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.os.Debug
import androidx.test.ext.junit.runners.AndroidJUnit4
import androidx.test.platform.app.InstrumentationRegistry
import kotlinx.serialization.json.int
import kotlinx.serialization.json.jsonArray
import kotlinx.serialization.json.jsonObject
import kotlinx.serialization.json.jsonPrimitive
import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test
import org.junit.runner.RunWith
import java.nio.ByteBuffer
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicLong
import kotlin.math.abs
import kotlin.random.Random

/**
 * How the image SDKs read a [Bitmap] ([Pixels.payload]), on a real Android: the same bytes as Pillow and the Apple
 * decoder from PNGs with alpha (Tests/Fixtures/alpha-pixels.json, which the Swift suites read too), and a bitmap over
 * the limit reduced before it is read.
 */
@RunWith(AndroidJUnit4::class)
class PixelsTest {
    private val assets = InstrumentationRegistry.getInstrumentation().context.assets

    private fun rgb(payload: ByteArray): Triple<Int, Int, ByteArray> {
        val b = ByteBuffer.wrap(payload)
        val (w, h, channels, n) = List(4) { b.int }
        assertEquals(3, channels)
        assertEquals(w * h * 3, n)
        return Triple(w, h, payload.copyOfRange(16, 16 + n))
    }

    /** Decoded straight (`inPremultiplied = false`), each PNG reads as Pillow's `convert("RGB")` does, byte for byte. */
    @Test fun filesWithAlphaReadAsPillowReadsThem() {
        val fixture = fixture("alpha-pixels.json").jsonObject
        val (width, height) = fixture.getValue("width").jsonPrimitive.int to fixture.getValue("height").jsonPrimitive.int
        for ((name, want) in fixture.getValue("images").jsonObject) {
            val options = BitmapFactory.Options().apply { inPremultiplied = false }
            val bitmap = assets.open(name).use { BitmapFactory.decodeStream(it, null, options) }!!
            val (w, h, got) = rgb(Pixels.payload(bitmap)!!)
            assertEquals(width to height, w to h)
            assertArrayEquals(name, want.jsonArray.map { it.jsonPrimitive.int.toByte() }.toByteArray(), got)
        }
    }

    /** Decoded the default way (premultiplied), color comes back where alpha left it: exact when opaque, within a step
     *  of the stored color otherwise, black where alpha is 0. */
    @Test fun premultipliedBitmapsReadTheirColorStraight() {
        val fixture = fixture("alpha-pixels.json").jsonObject
        val want = fixture.getValue("images").jsonObject.getValue("alpha-rgba.png").jsonArray.map { it.jsonPrimitive.int }
        val bitmap = assets.open("alpha-rgba.png").use { BitmapFactory.decodeStream(it) }!!
        val (w, _, got) = rgb(Pixels.payload(bitmap)!!)
        val alphas = intArrayOf(255, 254, 200, 128, 64, 16, 1, 0)  // per column, as alpha-pixels.json was made
        for (i in got.indices) {
            val a = alphas[(i / 3) % w]
            val g = got[i].toInt() and 255
            when (a) {
                255 -> assertEquals("byte $i", want[i], g)
                0 -> assertEquals("byte $i", 0, g)
                else -> assertTrue("byte $i alpha $a: $g, want ${want[i]}", abs(g - want[i]) <= 255 / a + 1)
            }
        }
    }

    /**
     * A 12000 x 9000 bitmap (108 million pixels) was read whole into an IntArray and then a ByteArray, 756MB of Java
     * heap on top of the bitmap. It is reduced to the limit first and read a band at a time, so the heap and native
     * memory rise by the reduced copy and its payload, about 3.2 and 4 bytes a pixel of 2^25.
     */
    @Test fun aBitmapOverTheLimitIsReducedBeforeItIsRead() {
        val bitmap = Bitmap.createBitmap(12000, 9000, Bitmap.Config.ARGB_8888).apply { eraseColor(0xFF336699.toInt()) }
        val (payload, rise) = peakRise { Pixels.payload(bitmap)!! }
        bitmap.recycle()
        val (w, h, rgb) = rgb(payload)
        assertTrue("${w}x$h", w.toLong() * h <= Pixels.MAX_PIXELS && w.toLong() * h > Pixels.MAX_PIXELS * 0.99)
        assertEquals(4.0 / 3, w.toDouble() / h, 0.001)
        assertEquals(listOf(0x33, 0x66, 0x99), rgb.take(3).map { it.toInt() and 255 })
        assertTrue("memory rose ${rise shr 20}MB", rise < 320L shl 20)
    }

    /**
     * A bitmap with alpha over the limit is reduced in tiles, each from an opaque copy of just the source it reads.
     * Within the limit it reads byte for byte as before. Reduced, it reads as the whole-image copy then
     * `createScaledBitmap` made it to within the filter's rounding: Skia samples each tile from its own origin, so
     * a few bytes near tile edges move by up to 16 (one step of a 4-bit filter weight on noise). Noise in every
     * channel is the worst case; the models' outputs on photos stay within their gate tolerances.
     */
    @Test fun aBitmapWithAlphaReadsAsTheWholeImageCopyDid() {
        val cases = listOf(
            Triple(300, 200, Pixels.MAX_PIXELS),  // within the limit
            Triple(3001, 2003, 1 shl 20),         // several tiles each way
            Triple(4000, 3000, 1 shl 22),
            Triple(2500, 1700, 1_000_003),        // an awkward scale
            Triple(9000, 40, 1 shl 16),           // wide: one row of tiles
            Triple(37, 7000, 1 shl 14),           // tall: one column
        )
        val random = Random(246)
        for ((width, height, limit) in cases) {
            for (premultiplied in listOf(true, false)) {
                val bitmap = Bitmap.createBitmap(width, height, Bitmap.Config.ARGB_8888)
                bitmap.isPremultiplied = premultiplied
                val row = IntArray(width)
                for (y in 0 until height) {
                    for (x in 0 until width) {
                        val a = if (random.nextInt(4) == 0) 255 else random.nextInt(256)
                        row[x] = (a shl 24) or random.nextInt(1 shl 24)
                    }
                    bitmap.setPixels(row, 0, width, 0, y, width, 1)
                }
                val want = wholeImageCopyPayload(bitmap, limit)
                val got = Pixels.payload(bitmap, limit)!!
                bitmap.recycle()
                val label = "${width}x$height limit $limit premultiplied $premultiplied"
                assertEquals(label, want.size, got.size)
                val differences = want.indices.map { abs((want[it].toInt() and 255) - (got[it].toInt() and 255)) }
                val mean = differences.sum().toDouble() / differences.size
                if (limit == Pixels.MAX_PIXELS) {
                    assertTrue("$label: within the limit, bytes moved", differences.all { it == 0 })
                } else {
                    assertTrue("$label: a byte moved ${differences.max()}", differences.max() <= 16)
                    assertTrue("$label: mean difference $mean", mean < 0.25)
                }
            }
        }
    }

    /**
     * A 12000 x 9000 bitmap with alpha used to be copied whole (432MB) to drop its alpha before it was reduced. The
     * tiles cost a few MB, so memory rises by the payload, 3 bytes a pixel of 2^25, and little more.
     */
    @Test fun aBitmapWithAlphaOverTheLimitIsNotCopiedWhole() {
        val bitmap = Bitmap.createBitmap(12000, 9000, Bitmap.Config.ARGB_8888).apply { eraseColor(0x80336699.toInt()) }
        val (payload, rise) = peakRise { Pixels.payload(bitmap)!! }
        bitmap.recycle()
        val (w, h, _) = rgb(payload)
        assertTrue("${w}x$h", w.toLong() * h <= Pixels.MAX_PIXELS && w.toLong() * h > Pixels.MAX_PIXELS * 0.99)
        assertTrue("memory rose ${rise shr 20}MB", rise < 160L shl 20)
    }

    /** What [Pixels.payload] made of a reduced bitmap with alpha before the tiles: an opaque copy of the whole image,
     *  scaled by `createScaledBitmap`, read as RGB. The reference the tiles must match. */
    private fun wholeImageCopyPayload(bitmap: Bitmap, limit: Int): ByteArray {
        val (width, height) = Pixels.boundedSize(bitmap.width, bitmap.height, limit)
        var source = bitmap
        val owned = ArrayList<Bitmap>()
        if (width != bitmap.width || height != bitmap.height) {
            val opaque = Bitmap.createBitmap(bitmap.width, bitmap.height, Bitmap.Config.ARGB_8888).also(owned::add)
            val row = IntArray(bitmap.width)
            for (y in 0 until bitmap.height) {
                bitmap.getPixels(row, 0, bitmap.width, 0, y, bitmap.width, 1)
                for (i in row.indices) row[i] = row[i] or (0xFF shl 24)
                opaque.setPixels(row, 0, bitmap.width, 0, y, bitmap.width, 1)
            }
            opaque.setHasAlpha(false)
            source = Bitmap.createScaledBitmap(opaque, width, height, true).also(owned::add)
        }
        val out = ByteBuffer.allocate(16 + width * height * 3).putInt(width).putInt(height).putInt(3).putInt(width * height * 3)
        val row = IntArray(width)
        for (y in 0 until height) {
            source.getPixels(row, 0, width, 0, y, width, 1)
            for (c in row) out.put((c shr 16).toByte()).put((c shr 8).toByte()).put(c.toByte())
        }
        for (b in owned) b.recycle()
        return out.array()
    }

    /** [body]'s result and how far the Java heap plus native allocations rose while it ran, sampled every millisecond. */
    private fun <T> peakRise(body: () -> T): Pair<T, Long> {
        val runtime = Runtime.getRuntime()
        fun used() = runtime.totalMemory() - runtime.freeMemory() + Debug.getNativeHeapAllocatedSize()
        runtime.gc()
        val start = used()
        val running = AtomicBoolean(true)
        val peak = AtomicLong(start)
        val sampler = Thread { while (running.get()) { peak.accumulateAndGet(used(), ::maxOf); Thread.sleep(1) } }.apply { start() }
        val value = body()
        running.set(false)
        sampler.join()
        return value to maxOf(peak.get(), used()) - start
    }
}
