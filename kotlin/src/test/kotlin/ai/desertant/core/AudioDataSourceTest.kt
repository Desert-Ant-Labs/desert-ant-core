package ai.desertant.core

import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Test

class AudioDataSourceTest {
    private val source = AudioDataSource(byteArrayOf(1, 2, 3))
    private val buffer = ByteArray(4)

    @Test
    fun readsFromStartIntoBufferOffset() {
        assertEquals(3L, source.size)
        assertEquals(2, source.readAt(0, buffer, 1, 2))
        assertArrayEquals(byteArrayOf(0, 1, 2, 0), buffer)
    }

    @Test
    fun readsOnlyRemainingBytes() {
        assertEquals(1, source.readAt(2, buffer, 0, 4))
        assertArrayEquals(byteArrayOf(3, 0, 0, 0), buffer)
    }

    @Test
    fun returnsEndOfDataAtOrBeyondSize() {
        assertEquals(-1, source.readAt(3, buffer, 0, 1))
        assertEquals(-1, source.readAt(Long.MAX_VALUE, buffer, 0, 1))
    }

    @Test
    fun zeroLengthReadLeavesBufferUnchanged() {
        assertEquals(0, source.readAt(1, buffer, 0, 0))
        assertArrayEquals(ByteArray(4), buffer)
    }
}
