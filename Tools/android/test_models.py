import shlex
import tempfile
import unittest
from pathlib import Path

from models import instrument_command, models_with_tests, results


def output(*codes, end='INSTRUMENTATION_CODE: -1'):
    lines = [f'INSTRUMENTATION_STATUS_CODE: {code}' for code in codes]
    return '\n'.join([*lines, end]) + '\n'


class ResultsTest(unittest.TestCase):
    def test_counts_passes_and_skips(self):
        self.assertEqual(results(output(1, 0, 1, -3, 1, -4, 1, 0)), (2, 2))

    def test_rejects_a_run_that_did_not_pass(self):
        for text in (output(1, -2), output(1, -1), output(1, 0, 1), output(), output(1, -4),
                     output(1, 0, end=''), output(1, 0) + 'INSTRUMENTATION_RESULT: shortMsg=Process crashed.\n'):
            with self.subTest(text=text), self.assertRaises(RuntimeError):
                results(text)


class CommandTest(unittest.TestCase):
    def test_arguments_survive_the_device_shell(self):
        words = shlex.split(instrument_command('a.test', {'ALIGN_BAR_DIR': '/tmp/a b;c'}))
        self.assertEqual(words[4:7], ['-e', 'ALIGN_BAR_DIR', '/tmp/a b;c'])


class DiscoveryTest(unittest.TestCase):
    def test_finds_the_models_with_device_tests(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for name, manifest, tests in [('emo', True, True), ('jvm', False, True), ('untested', True, False)]:
                module = root / 'packages' / f'{name}-kotlin'
                (module / 'src/main').mkdir(parents=True)
                if manifest:
                    (module / 'src/main/AndroidManifest.xml').write_text('<manifest/>')
                if tests:
                    (module / 'src/androidTest').mkdir()
            self.assertEqual(models_with_tests(root), ['emo'])
        self.assertIn('tongue', models_with_tests())


if __name__ == '__main__':
    unittest.main()
