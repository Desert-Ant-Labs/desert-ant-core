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
        hardware: String = "qcom",
        cpuFlags: Set<String>? = null,
    ) = HealthInputs(abis, packaged, apkScanComplete, extractedLibraries, apiKey, internetGranted, hardware, cpuFlags)

    private fun x86(
        abis: List<String> = listOf("x86_64"),
        hardware: String = "ranchu",
        cpuFlags: Set<String>? = withoutAvx2,
    ) = inputs(
        abis = abis,
        packaged = abis.associateWith { setOf("libDesertAnt.so") },
        hardware = hardware,
        cpuFlags = cpuFlags,
    )

    // What a QEMU default CPU lists (it stops at AVX), and what `-cpu host` adds.
    private val withoutAvx2 = setOf("sse4_2", "avx")
    private val withAvx2 = withoutAvx2 + "avx2"

    @Test fun theAndroidEmulatorWithoutAvx2GetsItsCommand() {
        for (hardware in listOf("ranchu", "goldfish")) {
            assertEquals(hardware, listOf(Health.ANDROID_EMULATOR_CPU_ISSUE), Health.issues(x86(hardware = hardware)))
        }
    }

    @Test fun genymotionWithoutAvx2GetsGenericAdvice() {
        assertEquals(listOf(Health.GENYMOTION_CPU_ISSUE), Health.issues(x86(hardware = "vbox86")))
    }

    @Test fun onlyAnEmulatorIsChecked() {
        assertEquals(emptyList<String>(), Health.issues(x86(hardware = "intel")))
    }

    @Test fun anEmulatorWithAvx2IsFine() {
        assertEquals(emptyList<String>(), Health.issues(x86(cpuFlags = withAvx2)))
        assertEquals(emptyList<String>(), Health.issues(x86(hardware = "vbox86", cpuFlags = withAvx2)))
    }

    @Test fun anArm64ProcessIsNotChecked() {
        assertEquals(emptyList<String>(), Health.issues(x86(abis = listOf("arm64-v8a"))))
        val translated = inputs(abis = listOf("x86_64", "arm64-v8a"), hardware = "ranchu", cpuFlags = setOf("avx"))
        assertEquals(emptyList<String>(), Health.issues(translated))
    }

    /** Genymotion on Apple Silicon: an arm64 guest that still reports vbox86 and lists `Features`, not `flags`. */
    @Test fun anArm64GenymotionGuestIsFine() {
        assertEquals(emptyList<String>(), Health.issues(x86(abis = listOf("arm64-v8a"), hardware = "vbox86", cpuFlags = null)))
    }

    @Test fun unknownCpuFlagsAreNotAnIssue() {
        assertEquals(emptyList<String>(), Health.issues(x86(cpuFlags = null)))
    }

    @Test fun readsTheFlagsOfAnX86CpuInfo() {
        val cpuInfo = "processor\t: 0\nmodel name\t: Android virtual processor\nflags\t\t: fpu sse4_2 avx\nbogomips\t: 4800.00\n"
        assertEquals(setOf("fpu", "sse4_2", "avx"), Health.parseCpuFlags(cpuInfo.lineSequence()))
    }

    @Test fun anArmCpuInfoHasNoFlags() {
        val cpuInfo = "processor\t: 0\nBogoMIPS\t: 48.00\nFeatures\t: fp asimd evtstrm aes\nCPU implementer\t: 0x61\n"
        assertEquals(null, Health.parseCpuFlags(cpuInfo.lineSequence()))
        assertEquals(null, Health.parseCpuFlags(emptySequence()))
    }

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
