package ai.desertant.core

import androidx.annotation.VisibleForTesting
import java.nio.ByteBuffer
import java.nio.ByteOrder

@VisibleForTesting(otherwise = VisibleForTesting.PACKAGE_PRIVATE)
internal class Pcm16Accumulator(private val channels: Int, initialFrames: Int) {
    private var samples = FloatArray(initialFrames)
    private var size = 0
    private var scratch = ShortArray(0)
    private val inv = 1f / channels
    private var sum = 0f
    private var pending = 0

    fun append(buffer: ByteBuffer) {
        val shorts = buffer.order(ByteOrder.LITTLE_ENDIAN).asShortBuffer()
        val count = shorts.remaining()
        if (scratch.size < count) scratch = ShortArray(count)
        shorts.get(scratch, 0, count)

        val required = size + (pending + count) / channels
        if (required > samples.size) {
            samples = samples.copyOf(maxOf(required, samples.size + samples.size / 2))
        }
        if (channels == 1) {
            for (i in 0 until count) samples[size++] = scratch[i] / 32768f
            return
        }
        for (i in 0 until count) {
            sum += scratch[i] / 32768f
            if (++pending == channels) {
                samples[size++] = sum * inv
                sum = 0f
                pending = 0
            }
        }
    }

    fun toFloatArray(): FloatArray = if (size == samples.size) samples else samples.copyOf(size)
}
