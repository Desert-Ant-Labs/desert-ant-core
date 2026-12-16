package ai.desertant.gist

import org.junit.Assert.assertEquals
import org.junit.Test

class GistVariantTest {
    /** The ids `GistBinding` in Sources/Gist/Binding.swift answers to. */
    @Test fun variantsAskForTheirOwnModel() {
        assertEquals(listOf("gist", "gist/english"), GistVariant.entries.map { it.modelId })
    }
}
