"""`am instrument` exits 0 even when the app crashed, so the smoke verdict is read from its output."""
import unittest

from consumer import smoke_passed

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


if __name__ == '__main__':
    unittest.main()
