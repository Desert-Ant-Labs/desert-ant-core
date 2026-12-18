package ai.desertant.core

import org.junit.Assert.assertEquals
import org.junit.Test

class HealthTest {
    private fun inputs(
        abis: List<String> = listOf("arm64-v8a"),
        packaged: Map<String, Set<String>> = mapOf("arm64-v8a" to setOf("libDesertAnt.so")),
        apkScanComplete: Boolean = true,
        extractedLibraries: Set<String> = emptySet(),
        apiKey: String? = "dal_key",
        internetGranted: Boolean = true,
    ) = HealthInputs(abis, packaged, apkScanComplete, extractedLibraries, apiKey, internetGranted)

    @Test fun aWellConfiguredAppHasNoIssues() {
        assertEquals(emptyList<String>(), Health.issues(inputs()))
    }

    /** An x86_64 emulator that translates arm64 installs an arm64-only APK as arm64. */
    @Test fun theAbiIsTheFirstTheApkCarries() {
        val issues = Health.issues(inputs(abis = listOf("x86_64", "arm64-v8a")))
        assertEquals(emptyList<String>(), issues)
    }

    @Test fun anApkBuiltForAnotherAbiCannotLoad() {
        val issues = Health.issues(inputs(abis = listOf("x86_64")))
        assertEquals(
            listOf(
                "libDesertAnt.so is missing for x86_64. Check that ai.desertant:core is packaged for this ABI.",
            ),
            issues,
        )
    }

    @Test fun unrelatedLibrariesDoNotSatisfyTheRuntimeCheck() {
        val issues = Health.issues(inputs(packaged = mapOf("arm64-v8a" to setOf("libOther.so"))))
        assertEquals(
            listOf("libDesertAnt.so is missing for arm64-v8a. Check that ai.desertant:core is packaged for this ABI."),
            issues,
        )
    }

    @Test fun extractedLibrariesCount() {
        val issues = Health.issues(inputs(packaged = emptyMap(), extractedLibraries = setOf("libDesertAnt.so")))
        assertEquals(emptyList<String>(), issues)
    }

    @Test fun anUnreadableApkDoesNotProveTheLibraryIsMissing() {
        val issues = Health.issues(
            inputs(packaged = emptyMap(), apkScanComplete = false, apiKey = null),
        )
        assertEquals(listOf("No API key. Call DesertAnt.configure(apiKey) to send a key with license requests."), issues)
    }

    @Test fun reportsAMissingKeyAndPermission() {
        assertEquals(
            listOf(
                "No API key. Call DesertAnt.configure(apiKey) to send a key with license requests.",
                "The INTERNET permission is missing: models cannot download and licenses cannot be requested.",
            ),
            Health.issues(inputs(apiKey = " ", internetGranted = false)),
        )
    }
}
