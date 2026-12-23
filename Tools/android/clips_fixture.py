"""Stage the pinned Clips files in the test APK's cache before instrumentation."""
import json
import os
from pathlib import Path
import subprocess
import tempfile

from compatibility import MODEL_TRANSFER_TIMEOUT, producer

FILES = ('clip_tokenizer.bin', 'ant/clips.antk')
DEVICE_DIRECTORY = 'clips-fixture'


def prepare(root, base):
    manifest = json.loads((root / 'manifest.json').read_text())
    weights = next(model['weights'] for model in manifest['models'] if model['id'] == 'clips')
    repo = weights['repo'] + os.environ.get('DAL_HF_REPO_SUFFIX', '')
    revision = weights['revision']
    directory = base / 'fixtures' / repo / revision
    token = os.environ.get('HF_TOKEN')
    for name in FILES:
        target = directory / name
        if target.is_file() and target.stat().st_size > 0:
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=target.parent) as staging:
            partial = Path(staging) / target.name
            args = ['curl', '--fail', '--silent', '--show-error', '--location', '--retry', '3', '--max-time', '180',
                    '--output', str(partial), f'https://huggingface.co/{repo}/resolve/{revision}/{name}']
            config = None
            if token:
                args[1:1] = ['--config', '-']
                config = 'header = ' + json.dumps(f'Authorization: Bearer {token}') + '\n'
            subprocess.run(args, input=config, text=True, check=True, timeout=360)
            partial.replace(target)
    return directory


def stage(adb, package, directory):
    path = f'cache/{DEVICE_DIRECTORY}'
    with producer(['tar', '-C', str(directory), '-cf', '-', *FILES]) as pack:
        subprocess.run(adb + ['shell', f"run-as {package} sh -c 'mkdir -p {path} && tar -x -C {path}'"],
                       stdin=pack.stdout, check=True, timeout=MODEL_TRANSFER_TIMEOUT, capture_output=True)
        pack.stdout.close()
        if pack.wait(timeout=10) != 0:
            raise RuntimeError('Could not read the Clips fixture archive')
    return DEVICE_DIRECTORY
