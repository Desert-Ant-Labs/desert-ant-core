package ai.desertant.core

import java.nio.BufferUnderflowException
import org.junit.Assert.assertEquals
import org.junit.Assert.assertThrows
import org.junit.Assert.assertTrue
import org.junit.Test

class FfiReaderTest {
    @Test fun readsEmptyAndUnicodeStringsBeforeFollowingFields() {
        val reader = FfiReader(FfiWriter().string("").string("São Paulo 🐜").int(42).done())

        assertEquals("", reader.string())
        assertEquals("São Paulo 🐜", reader.string())
        assertEquals(42, reader.int())
    }

    @Test fun reportsTheAvailableBytesWhenTheLengthPrefixIsTruncated() {
        val error = assertThrows(BufferUnderflowException::class.java) {
            FfiReader(byteArrayOf(0, 0)).string()
        }

        assertTrue(error.message.orEmpty().contains("needs 4 bytes, but only 2 remain"))
    }

    @Test fun rejectsAnOversizedLengthBeforeAllocation() {
        val buffer = FfiWriter().int(Int.MAX_VALUE).done() + byteArrayOf(0, 0)
        val error = assertThrows(BufferUnderflowException::class.java) { FfiReader(buffer).string() }

        assertTrue(error.message.orEmpty().contains("declares ${Int.MAX_VALUE} bytes, but only 2 remain"))
    }

    @Test fun reportsNegativeLengthsAsNegativeArraySizes() {
        val error = assertThrows(NegativeArraySizeException::class.java) {
            FfiReader(FfiWriter().int(-1).done()).string()
        }

        assertTrue(error.message.orEmpty().contains("byte length is negative: -1"))
    }
}
