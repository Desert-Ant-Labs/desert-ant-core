#!/usr/bin/env python3
"""Build the device test APKs once, then run them on an emulator with adb alone, without Gradle."""
import argparse
import json
import os
from pathlib import Path
import re
import shlex
import shutil
import subprocess
import time
from sdk import sdk_root
import clips_fixture

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / '.build/android-compat'
STAGED = BASE / 'models'
RUNNER = 'ai.desertant.androidtest.HubTestRunner'
CORE_PACKAGE = 'ai.desertant.core.androidtest.test'
# The compatibility runner covers the other classes in the core harness.
CORE_CLASSES = 'ai.desertant.core.androidtest.CoreBridgeTest,ai.desertant.core.androidtest.ModelDownloadTest'
# Forwarded to the tests when set, as `mise run test:android` does.
ARGUMENTS = ('HF_TOKEN', 'DAL_HF_REPO_SUFFIX', 'DAL_LICENSE_ENDPOINT', 'ALIGN_BAR', 'ALIGN_BAR_DIR', 'ALIGN_MODEL_DIR',
             'EYE_BENCH', 'EYE_BENCH_N', 'FACE_BENCH', 'FACE_BENCH_N', 'UHM_BENCH', 'UHM_BENCH_N', 'DAL_WHO_PARITY')
# Seconds. A suite downloads its model before its first test.
INSTALL_TIMEOUT = 300
SUITE_TIMEOUT = 600


def models_with_tests(root=ROOT):
    return sorted(p.name.removesuffix('-kotlin') for p in (root / 'packages').glob('*-kotlin')
                  if (p / 'src/main/AndroidManifest.xml').is_file() and (p / 'src/androidTest').is_dir())


def prepare(abi):
    models = models_with_tests()
    if not models:
        raise RuntimeError('No model has device tests')
    command = ['./gradlew', *(f':{model}:assembleDebugAndroidTest' for model in models)]
    if abi != 'all':
        command.append('-PdalCompatibilityAbi=' + abi)
    subprocess.run(command, cwd=ROOT, check=True)
    shutil.rmtree(STAGED, ignore_errors=True)
    STAGED.mkdir(parents=True)
    for model in models:
        directory = ROOT / f'packages/{model}-kotlin/build/outputs/apk/androidTest/debug'
        candidates = list(directory.glob('*.apk'))
        if len(candidates) != 1:
            raise RuntimeError(f'Expected one test APK for {model}, found {candidates}')
        shutil.copy2(candidates[0], STAGED / f'{model}.apk')
    (STAGED / 'models.json').write_text(json.dumps(models) + '\n')
    print(f'Prepared {len(models)} test APKs in {STAGED}')


def results(output):
    """Passed and skipped test counts. `am instrument` exits 0 whatever happened, so anything
    short of a finished run with a passing test and no failure raises."""
    codes = [int(code) for code in re.findall(r'^INSTRUMENTATION_STATUS_CODE: (-?\d+)\r?$', output, re.MULTILINE)]
    # -1 is an error and -2 a failure; -3 (ignored) and -4 (assumption not met) are skips.
    broken = any(marker in output for marker in ('INSTRUMENTATION_FAILED', 'INSTRUMENTATION_ABORTED', 'Process crashed', 'shortMsg='))
    finished = re.search(r'^INSTRUMENTATION_CODE: -1\r?$', output, re.MULTILINE)
    passed, skipped = codes.count(0), codes.count(-3) + codes.count(-4)
    if broken or not finished or -1 in codes or -2 in codes or codes.count(1) != passed + skipped or not passed:
        raise RuntimeError('tests failed or did not finish')
    return passed, skipped


def instrument_command(package, arguments):
    words = ['am', 'instrument', '-w', '-r']
    for name, value in arguments.items():
        words += ['-e', name, value]
    # adb joins its arguments and hands them to the device shell.
    return ' '.join(shlex.quote(word) for word in [*words, f'{package}/{RUNNER}'])


def run_suite(adb, name, apk, package, arguments, report_dir):
    started = time.monotonic()
    subprocess.run(adb + ['install', '-r', '-t', str(apk)], check=True, timeout=INSTALL_TIMEOUT)
    try:
        if name == 'clips':
            directory = clips_fixture.prepare(ROOT, BASE)
            arguments = dict(arguments, CLIPS_MODEL_DIR=clips_fixture.stage(adb, package, directory))
        # Never print the command: instrumentation arguments can contain a Hub token.
        try:
            result = subprocess.run(adb + ['shell', instrument_command(package, arguments)],
                                    capture_output=True, text=True, errors='replace', timeout=SUITE_TIMEOUT)
        except subprocess.TimeoutExpired:
            raise RuntimeError(f'timed out after {SUITE_TIMEOUT} seconds') from None
        output = result.stdout + result.stderr
        (report_dir / f'{name}.txt').write_text(output)
        try:
            if result.returncode != 0:
                raise RuntimeError(f'adb exited with code {result.returncode}')
            passed, skipped = results(output)
        except RuntimeError:
            print(output[-6000:], flush=True)
            raise
        print(f'{name}: {passed} passed, {skipped} skipped in {time.monotonic() - started:.0f}s', flush=True)
    finally:
        # One model at a time on the device's storage, as Gradle's connected tests leave it.
        subprocess.run(adb + ['uninstall', package], capture_output=True, timeout=60)


def run(serial, report_dir):
    adb = [str(sdk_root(ROOT) / 'platform-tools/adb'), '-s', serial]
    report_dir.mkdir(parents=True, exist_ok=True)
    extra = {name: os.environ[name] for name in ARGUMENTS if os.environ.get(name)}
    core = {'class': CORE_CLASSES, **{k: v for k, v in extra.items() if k in ('HF_TOKEN', 'DAL_HF_REPO_SUFFIX', 'DAL_LICENSE_ENDPOINT')}}
    suites = [('core', BASE / 'prepared/test.apk', CORE_PACKAGE, core)]
    suites += [(model, STAGED / f'{model}.apk', f'ai.desertant.{model}.test', extra)
               for model in json.loads((STAGED / 'models.json').read_text())]
    failed = []
    # Every suite runs, so one failing model does not hide the next.
    for name, apk, package, arguments in suites:
        try:
            run_suite(adb, name, apk, package, arguments, report_dir)
        except (RuntimeError, subprocess.SubprocessError) as error:
            # A CalledProcessError or TimeoutExpired here is from install or uninstall, which carry no token.
            print(f'{name}: {error}', flush=True)
            failed.append(name)
    if failed:
        raise SystemExit('Device tests failed: ' + ', '.join(failed))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['prepare', 'run'])
    parser.add_argument('--abi', choices=['arm64-v8a', 'x86_64', 'all'], default='x86_64')
    parser.add_argument('--serial', default=os.environ.get('ANDROID_SERIAL', 'emulator-5554'))
    parser.add_argument('--results', type=Path, default=BASE / 'results/models')
    args = parser.parse_args()
    if args.action == 'prepare': prepare(args.abi)
    else: run(args.serial, args.results)


if __name__ == '__main__':
    main()
