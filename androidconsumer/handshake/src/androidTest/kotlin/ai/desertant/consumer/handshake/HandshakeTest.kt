package ai.desertant.consumer.handshake

import ai.desertant.emo.Emo
import androidx.test.ext.junit.runners.AndroidJUnit4
import androidx.test.platform.app.InstrumentationRegistry
import org.junit.Assert.assertEquals
import org.junit.Assert.assertThrows
import org.junit.Test
import org.junit.runner.RunWith

@RunWith(AndroidJUnit4::class)
class HandshakeTest {
    @Test fun constructsEmo() {
        val context = InstrumentationRegistry.getInstrumentation().targetContext
        val arguments = InstrumentationRegistry.getArguments()
        val model = arguments.getString("legacyModelVersion")
        if (model == null) {
            Emo(context).use { }
        } else {
            val core = requireNotNull(arguments.getString("coreVersion"))
            val error = assertThrows(IllegalStateException::class.java) { Emo(context).use { } }
            assertEquals(
                "Desert Ant SDK version mismatch for EmoAndroid: model artifact $model, " +
                    "core $core. Align all ai.desertant dependencies with ai.desertant:bom.",
                error.message,
            )
        }
    }
}
