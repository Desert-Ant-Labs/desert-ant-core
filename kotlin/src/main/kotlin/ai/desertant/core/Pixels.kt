package ai.desertant.core

import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Matrix
import android.graphics.Paint
import android.graphics.Rect
import android.graphics.RectF
import android.os.Build
import java.nio.ByteBuffer
import kotlin.math.floor

/**
 * How the image SDKs (Moderator, Eye, Face) turn a [Bitmap] or raw bytes into the image payload their Swift core
 * reads (`u32 width`, `u32 height`, `u32 channels`, then a length-prefixed blob), by the rules the Apple decoder
 * follows (`ImageDecoding` in Sources/PlatformSupport), so a photo reaches each model as the same bytes everywhere:
 *
 * - Alpha is ignored: color is read straight, as stored, which is what the models were trained on (Pillow's
 *   `convert("RGB")`). [Bitmap.getPixels] gives straight color; a premultiplied bitmap's fully transparent pixels
 *   have none left and read black. Decode with `inPremultiplied = false` to keep it.
 * - A bitmap of more than [MAX_PIXELS] pixels is reduced to fit, keeping its aspect ratio, before it is read.
 *
 * For the model SDKs; apps pass a [Bitmap] or bytes to the model's own API.
 */
object Pixels {
    /** The most pixels an image is read at: 2^25, as on Apple platforms. */
    const val MAX_PIXELS: Int = 1 shl 25

    /** Rows read from a bitmap at a time, so reading never holds a second copy of the whole image. */
    private const val BAND_PIXELS = 1 shl 16

    /** The side of the source tile a reduced bitmap with alpha is drawn from (see [putScaledOpaque]). */
    private const val TILE_SIDE = 1024

    /** Source pixels a tile reads beyond what its filter needs, either side, so float slop never reaches an edge. */
    private const val TILE_MARGIN = 2

    /**
     * Bytes per pixel of a raw buffer: 3 (RGB) or 4 (RGBA).
     *
     * @throws IllegalArgumentException unless [size] is exactly [width] x [height] x 3 or x 4. Counted in Long:
     *   65536 x 65536 is 0 in Int, which divided by zero before any check could see it.
     */
    @JvmStatic
    fun channels(size: Int, width: Int, height: Int): Int {
        val area = if (width > 0 && height > 0) width.toLong() * height else 0L
        val channels = if (area > 0) size / area else 0L
        require((channels == 3L || channels == 4L) && size.toLong() == area * channels) {
            "pixels must hold ${width}x$height RGB or RGBA bytes, got $size"
        }
        return channels.toInt()
    }

    /**
     * The size an image of [width] x [height] is read at: itself when it fits in [limit] pixels, otherwise the
     * largest size of the same aspect that does, at least 1 x 1. Sides are floored, so the product never exceeds
     * [limit]. Same arithmetic as `ImageDecoding.boundedSize` in Swift.
     */
    @JvmStatic @JvmOverloads
    fun boundedSize(width: Int, height: Int, limit: Int = MAX_PIXELS): Pair<Int, Int> {
        if (width <= 0 || height <= 0 || width.toLong() * height <= limit) return width to height
        val scale = Math.sqrt(limit.toDouble() / (width.toDouble() * height.toDouble()))
        // A side the scale takes below 1 stays 1, and the other side gets what that leaves.
        var w = maxOf(1, (width * scale).toInt())
        val h = maxOf(1, minOf((height * scale).toInt(), limit / w))
        w = minOf(w, limit / h)
        return w to h
    }

    /** The payload for raw RGB or RGBA bytes, after checking their size ([channels]). */
    @JvmStatic
    fun payload(pixels: ByteArray, width: Int, height: Int): ByteArray {
        val channels = channels(pixels.size, width, height)
        return header(width, height, channels, pixels.size).put(pixels).array()
    }

    /**
     * The payload for a [Bitmap] of any config (hardware ones are copied to software first): RGB, straight, reduced
     * to [limit] pixels when larger. The RGB bytes are written straight into the payload a band of rows (or, for a
     * reduced bitmap with alpha, a tile) at a time, so beyond the bitmap itself reading costs the payload and one
     * band. Null when the bitmap cannot be read.
     */
    @JvmStatic @JvmOverloads
    fun payload(bitmap: Bitmap, limit: Int = MAX_PIXELS): ByteArray? {
        val (width, height) = boundedSize(bitmap.width, bitmap.height, limit)
        if (width <= 0 || height <= 0) return null
        val owned = ArrayList<Bitmap>(2)
        try {
            var source = bitmap
            if (width != bitmap.width || height != bitmap.height) {
                if (isHardware(source)) source = (source.copy(Bitmap.Config.ARGB_8888, false) ?: return null).also(owned::add)
                // Drop alpha before scaling, as the Apple decoder does: scaling draws, drawing refuses a
                // non-premultiplied bitmap with alpha, and a premultiplied one would blend toward black.
                if (source.hasAlpha()) {
                    val buffer = header(width, height, 3, width * height * 3)
                    putScaledOpaque(source, width, height, buffer)
                    return buffer.array()
                }
                source = Bitmap.createScaledBitmap(source, width, height, true).also { if (it !== source) owned.add(it) }
            }
            if (source.config != Bitmap.Config.ARGB_8888) {
                source = (source.copy(Bitmap.Config.ARGB_8888, false) ?: return null).also(owned::add)
            }
            val buffer = header(width, height, 3, width * height * 3)
            val rows = maxOf(1, BAND_PIXELS / width)
            val band = IntArray(minOf(rows, height) * width)
            var y = 0
            while (y < height) {
                val n = minOf(rows, height - y)
                source.getPixels(band, 0, width, 0, y, width, n)
                for (i in 0 until n * width) {
                    val c = band[i]
                    buffer.put((c shr 16).toByte()).put((c shr 8).toByte()).put(c.toByte())
                }
                y += n
            }
            return buffer.array()
        } finally {
            for (b in owned) if (b !== bitmap) b.recycle()
        }
    }

    /**
     * [source] reduced to [width] x [height], written as RGB into [buffer]: the pixels
     * `Bitmap.createScaledBitmap(opaque, width, height, true)` draws, where `opaque` is [source]'s straight color with
     * every alpha byte 255. The output is drawn a tile at a time, each tile from an opaque copy of just the source
     * pixels its filter reads, by the same matrix and paint as that call, so no copy of the whole source is made.
     */
    private fun putScaledOpaque(source: Bitmap, width: Int, height: Int, buffer: ByteBuffer) {
        val sourceWidth = source.width
        val sourceHeight = source.height
        // createScaledBitmap's matrix and paint, as Bitmap.createBitmap(source, 0, 0, w, h, m, true) draws with them.
        val sx = width / sourceWidth.toFloat()
        val sy = height / sourceHeight.toFloat()
        val matrix = Matrix().apply { setScale(sx, sy) }
        val paint = Paint().apply { isFilterBitmap = true }
        // Output tiles whose source, margins included, fits a TILE_SIDE square (downscaling only, so sx, sy <= 1).
        val tileWidth = maxOf(1, ((TILE_SIDE - 2 * TILE_MARGIN - 2) * sx).toInt())
        val tileHeight = maxOf(1, ((TILE_SIDE - 2 * TILE_MARGIN - 2) * sy).toInt())
        val pixels = IntArray(TILE_SIDE * TILE_SIDE)
        val canvas = Canvas()
        var top = 0
        while (top < height) {
            val rows = minOf(tileHeight, height - top)
            val (y0, y1) = sourceSpan(top, rows, sy, sourceHeight)
            var left = 0
            while (left < width) {
                val columns = minOf(tileWidth, width - left)
                val (x0, x1) = sourceSpan(left, columns, sx, sourceWidth)
                val sw = x1 - x0
                val sh = y1 - y0
                source.getPixels(pixels, 0, sw, x0, y0, sw, sh)
                for (i in 0 until sw * sh) pixels[i] = pixels[i] or (0xFF shl 24)
                val opaque = Bitmap.createBitmap(sw, sh, Bitmap.Config.ARGB_8888)
                val tile = Bitmap.createBitmap(columns, rows, Bitmap.Config.ARGB_8888)
                try {
                    opaque.setPixels(pixels, 0, sw, 0, 0, sw, sh)
                    opaque.setHasAlpha(false)
                    tile.setHasAlpha(false)
                    canvas.setBitmap(tile)
                    canvas.save()
                    canvas.translate(-left.toFloat(), -top.toFloat())
                    canvas.concat(matrix)
                    canvas.drawBitmap(opaque, Rect(0, 0, sw, sh),
                        RectF(x0.toFloat(), y0.toFloat(), x1.toFloat(), y1.toFloat()), paint)
                    canvas.restore()
                    canvas.setBitmap(null)
                    tile.getPixels(pixels, 0, columns, 0, 0, columns, rows)
                } finally {
                    opaque.recycle()
                    tile.recycle()
                }
                for (row in 0 until rows) {
                    buffer.position(16 + ((top + row) * width + left) * 3)
                    for (i in row * columns until (row + 1) * columns) {
                        val c = pixels[i]
                        buffer.put((c shr 16).toByte()).put((c shr 8).toByte()).put(c.toByte())
                    }
                }
                left += columns
            }
            top += rows
        }
        buffer.position(buffer.capacity())
    }

    /**
     * The source pixels a filtered draw at [scale] reads for [count] output pixels from [start] on one axis: each
     * output pixel samples about (i + 0.5) / scale - 0.5 and the pixel after it, plus [TILE_MARGIN] either side,
     * within 0 until [size].
     */
    private fun sourceSpan(start: Int, count: Int, scale: Float, size: Int): Pair<Int, Int> {
        val first = floor((start + 0.5) / scale - 0.5).toInt() - TILE_MARGIN
        val last = floor((start + count - 0.5) / scale - 0.5).toInt() + 1 + TILE_MARGIN
        return maxOf(0, first) to minOf(size, last + 1)
    }

    private fun header(width: Int, height: Int, channels: Int, bytes: Int): ByteBuffer =
        ByteBuffer.allocate(16 + bytes).putInt(width).putInt(height).putInt(channels).putInt(bytes)

    private fun isHardware(bitmap: Bitmap): Boolean =
        Build.VERSION.SDK_INT >= Build.VERSION_CODES.O && bitmap.config == Bitmap.Config.HARDWARE
}
