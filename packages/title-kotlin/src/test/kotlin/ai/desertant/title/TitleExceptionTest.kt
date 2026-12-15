package ai.desertant.title

import ai.desertant.core.ModelFailure
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test

class TitleExceptionTest {
    /** A device Title can't run on is its own exception, still a TitleException; any other failure stays plain. */
    @Test fun unsupportedIsTyped() {
        val unsupported = titleException(ModelFailure(ModelFailure.Kind.UNSUPPORTED, "Title can't run on this device: no AVX2"))
        assertTrue(unsupported is TitleUnsupportedException)
        assertEquals("Title can't run on this device: no AVX2", unsupported.message)
        val failed = titleException(ModelFailure(ModelFailure.Kind.FAILED, "x"))
        assertEquals(TitleException::class.java, failed::class.java)
    }
}
