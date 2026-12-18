"""`am instrument` exits 0 even when the app crashed, so the smoke verdict is read from its output."""
from pathlib import Path
import tempfile
import unittest
from zipfile import ZipFile

from consumer import artifact, sdk_native_payloads, smoke_passed
from native_size import LIBRARY

PASSED = "INSTRUMENTATION_RESULT: stream=\nSMOKE OK: created emo, title, tongue, faceDetector\n\nINSTRUMENTATION_CODE: -1\n"


class SmokeVerdictTests(unittest.TestCase):
    def test_a_passing_run(self):
        self.assertTrue(smoke_passed(PASSED, ["emo", "title", "tongue"]))

    def test_a_model_nobody_created_fails_even_though_the_app_reports_success(self):
        self.assertFalse(smoke_passed(PASSED, ["emo", "title", "tongue", "voz"]))

    def test_a_name_is_matched_whole(self):
        self.assertFalse(smoke_passed(PASSED, ["emo", "ti"]))

    def test_a_reported_failure(self):
        self.assertFalse(smoke_passed("INSTRUMENTATION_RESULT: stream=\nSMOKE FAILED: java.lang.Error\n\nINSTRUMENTATION_CODE: 0\n", ["emo"]))

    def test_a_process_crash(self):
        self.assertFalse(smoke_passed("INSTRUMENTATION_RESULT: shortMsg=Process crashed.\nINSTRUMENTATION_CODE: 0\n", ["emo"]))

    def test_the_marker_without_a_success_code(self):
        self.assertFalse(smoke_passed("SMOKE OK: created emo\nINSTRUMENTATION_CODE: 0\n", ["emo"]))


class NativePayloadTests(unittest.TestCase):
    def test_rejects_an_apk_with_a_different_shared_library(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            version = "fixture"
            abi = "arm64-v8a"
            core = artifact(directory, "core", version, "aar")
            core.parent.mkdir(parents=True)
            with ZipFile(core, "w") as aar:
                aar.writestr(f"jni/{abi}/{LIBRARY}", b"published")
            for selection in ("one", "three", "all"):
                with ZipFile(directory / f"{selection}.apk", "w") as apk:
                    payload = b"different" if selection == "all" else b"published"
                    apk.writestr(f"lib/{abi}/{LIBRARY}", payload)

            with self.assertRaisesRegex(ValueError, r"all\.apk/.+ differs from the published core AAR"):
                sdk_native_payloads(directory, directory, version, [abi])
            self.assertFalse((directory / "sizes.json").exists())


if __name__ == '__main__':
    unittest.main()
