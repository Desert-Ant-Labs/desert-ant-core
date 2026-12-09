package ai.desertant.core

import org.junit.After
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test
import java.util.concurrent.CountDownLatch
import java.util.concurrent.TimeUnit
import kotlin.concurrent.thread

class LicenseRecordLockTest {
    @After fun restoreWait() {
        HostBridge.licenseRecordWaitMs = 5_000L
    }

    /** Two model libraries that load at once must not both hold the record. */
    @Test fun aSecondCallerWaitsForTheFirstToRelease() {
        assertTrue(HostBridge.licenseRecordLock())
        val took = CountDownLatch(1)
        val waiter = thread { if (HostBridge.licenseRecordLock()) took.countDown() }
        try {
            assertFalse("the second caller took a held lock", took.await(200, TimeUnit.MILLISECONDS))
        } finally {
            HostBridge.licenseRecordUnlock()
        }
        val tookAfterRelease = took.await(5, TimeUnit.SECONDS)
        waiter.join()
        if (tookAfterRelease) HostBridge.licenseRecordUnlock()
        assertTrue("the second caller never took the released lock", tookAfterRelease)
    }

    /** A native thread attaches a new Java thread for each JNI call, so the
     *  release comes from another Thread than the acquire. */
    @Test fun anotherThreadCanRelease() {
        var took = false
        thread { took = HostBridge.licenseRecordLock() }.join()
        assertTrue(took)
        thread { HostBridge.licenseRecordUnlock() }.join()

        assertTrue(HostBridge.licenseRecordLock())
        HostBridge.licenseRecordUnlock()
    }

    @Test fun aWaitThatRunsOutHoldsNothing() {
        HostBridge.licenseRecordWaitMs = 50L
        assertTrue(HostBridge.licenseRecordLock())
        var timedOut = false
        try {
            thread { timedOut = !HostBridge.licenseRecordLock() }.join()
        } finally {
            HostBridge.licenseRecordUnlock()
            if (!timedOut) HostBridge.licenseRecordUnlock()
        }
        assertTrue(timedOut)

        assertTrue("a timed-out caller left the lock taken", HostBridge.licenseRecordLock())
        HostBridge.licenseRecordUnlock()
    }

    @Test fun anInterruptedCallerHoldsNothingAndKeepsTheInterrupt() {
        assertTrue(HostBridge.licenseRecordLock())
        var took = true
        var stillInterrupted = false
        try {
            thread {
                Thread.currentThread().interrupt()
                took = HostBridge.licenseRecordLock()
                stillInterrupted = Thread.currentThread().isInterrupted
            }.join()
        } finally {
            HostBridge.licenseRecordUnlock()
            if (took) HostBridge.licenseRecordUnlock()
        }
        assertFalse(took)
        assertTrue(stillInterrupted)

        assertTrue(HostBridge.licenseRecordLock())
        HostBridge.licenseRecordUnlock()
    }

    /** A stray unlock, from an app or a second call, must not let two libraries hold the record. */
    @Test fun anUnlockWithNothingHeldAddsNothing() {
        HostBridge.licenseRecordWaitMs = 50L
        HostBridge.licenseRecordUnlock()
        assertTrue(HostBridge.licenseRecordLock())
        var second = false
        try {
            thread { second = HostBridge.licenseRecordLock() }.join()
        } finally {
            HostBridge.licenseRecordUnlock()
            if (second) HostBridge.licenseRecordUnlock()
        }
        assertFalse("a stray unlock let a second caller in", second)
    }
}
