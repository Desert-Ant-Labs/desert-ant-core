package ai.desertant.consumer.handshake

import ai.desertant.emo.Emo
import androidx.test.ext.junit.runners.AndroidJUnit4
import androidx.test.platform.app.InstrumentationRegistry
import org.junit.Test
import org.junit.runner.RunWith

@RunWith(AndroidJUnit4::class)
class HandshakeTest {
    @Test fun constructsEmo() {
        Emo(InstrumentationRegistry.getInstrumentation().targetContext).use { }
    }
}
