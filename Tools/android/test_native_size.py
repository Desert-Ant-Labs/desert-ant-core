"""The size gate must reject unpacked libraries and stale provenance."""
from io import BytesIO
import json
import os
from pathlib import Path
import struct
import tempfile
import unittest
from unittest.mock import patch
import zipfile

from native_size import attribution, duplicate_c_symbols, link_map, relocations, sha256
from artifacts import ci_identity, publish_ci_summary


def elf(packed=True, magic=b'APS2payload', tagged=True, relr=False, unpacked=False):
    names = b'\0.shstrtab\0.android.rela.dyn\0.rela.plt\0.dynamic\0.relr.dyn\0'
    payloads = [b'', names, magic, b'\0' * 24, b'', b'\0' * 8]
    tags = [(0x60000011, 0x1000), (0x60000012, len(magic))] if packed and tagged else []
    if not packed or unpacked:
        tags += [(8, len(magic))]
    payloads[4] = b''.join(struct.pack('<qQ', *tag) for tag in tags + [(0, 0)])
    types = [0, 3, 0x60000002 if packed else 4, 4, 6, 19 if relr else 1]
    offsets, data = [], bytearray(64)
    for payload in payloads:
        offsets.append(len(data))
        data.extend(payload)
    table_offset = len(data)
    for index, name in enumerate(('', '.shstrtab', '.android.rela.dyn', '.rela.plt', '.dynamic', '.relr.dyn')):
        data.extend(struct.pack('<IIQQQQIIQQ', names.index(name.encode()) if name else 0,
                                types[index], 2, 0x1000 if index == 2 else 0,
                                offsets[index], len(payloads[index]), 0, 0, 8, 0))
    data[:6] = b'\x7fELF\x02\x01'
    struct.pack_into('<Q', data, 40, table_offset)
    struct.pack_into('<HHH', data, 58, 64, len(payloads), 1)
    return bytes(data)


MAP = '''             VMA              LMA     Size Align Out     In      Symbol
1000 1000 100 16 .text
1000 1000 20 4         /sdk with spaces/libswiftCore.a(Swift.o):(.text)
1020 1020 10 4         /tmp/random/libc++.a(vector.cpp.o):(.text)
1030 1030 8 4          /sdk/libclang_rt.builtins-aarch64-android.a(a.o):(.text)
1038 1038 10 4         /build/Objects-normal/aarch64/Emo.o:(.text)
1048 1048 10 4         <internal>:(.text)
1058 1058 8 4                  swift::Thing<ctypes::Name>::method():(argument)
2000 2000 100 16 .bss
2000 2000 100 4         /sdk/libswiftCore.a(Swift.o):(.bss)
0 0 100 1 .debug_info
0 0 100 1          /sdk/libswiftCore.a(Swift.o):(.debug_info)
'''


class DuplicateSymbolTests(unittest.TestCase):
    def test_matches_both_project_object_layouts_and_entire_vendor_archives(self):
        with tempfile.TemporaryDirectory() as temporary:
            vendor = Path(temporary)
            archive = vendor / 'libantkernels.a'
            archive.touch()
            aggregate = Path('/build with spaces/Products/Release-android-aarch64/CHostBridge.o')
            legacy = Path('/build/CSHA256-t.build/sha256.cpp.o')
            link_map_text = MAP + (
                f'0000 0000 01 1 {aggregate}:(.text)\n'
                f'0000 0000 01 1 {legacy}:(.text)\n'
                '0000 0000 01 1 /build/Clear.o:(.text)\n'
            )
            entries = {
                aggregate: f'{aggregate}: 00000000 T duplicate\n',
                legacy: f'{legacy}: 00000000 T sha256\n',
                archive: f'{archive}:unused.o: 00000000 T duplicate\n{archive}:used.o: 00000000 W sha256\n',
            }
            with patch('native_size.subprocess.check_output', side_effect=lambda args, **_: entries[args[-1]]) as nm:
                duplicates = duplicate_c_symbols(link_map_text, 'llvm-nm', vendor)
            self.assertEqual({aggregate, legacy, archive}, {call.args[0][-1] for call in nm.call_args_list})
            self.assertEqual({'duplicate': sorted([str(aggregate), f'{archive}:unused.o'])}, duplicates)


class RelocationTests(unittest.TestCase):
    def test_packed_payload_tags_and_plt(self):
        result = relocations(elf())
        self.assertEqual([], result['problems'])
        self.assertEqual(11, result['packedBytes'])
        self.assertIn('.rela.plt', result['sections'])

    def test_missing_corrupt_and_newer_formats_fail(self):
        for data in (elf(False), elf(magic=b'bad!payload'), elf(tagged=False), elf(relr=True), elf(unpacked=True)):
            with self.subTest(data=data):
                self.assertTrue(relocations(data)['problems'])
        for data in (b'', b'not an elf', elf()[:80]):
            with self.assertRaises(ValueError):
                relocations(data)


class MapTests(unittest.TestCase):
    def test_contributions_exclude_debug_bss_and_symbol_lines(self):
        result = link_map(MAP)
        self.assertEqual({'libswiftCore.a': 32, 'libc++.a': 16, 'libclang_rt.builtins-android.a': 8}, result['archives'])
        self.assertEqual({'Emo': 16}, result['modules'])
        self.assertEqual(16, result['linkerGeneratedBytes'])
        self.assertEqual(result, link_map(MAP.replace('aarch64', 'x86_64')))
        self.assertEqual(result, link_map(MAP.replace('/build/Objects-normal/aarch64/Emo.o', '/build/release/Emo.build/Words.swift.o')))
        for text in ('', 'VMA LMA Size Align Out In Symbol\n'):
            with self.assertRaises(ValueError):
                link_map(text)

    def test_missing_stale_and_unreviewed_reports_fail(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            with self.assertRaises(FileNotFoundError):
                attribution(directory, b'library', [])
            (directory / 'link.map').write_text(MAP)
            metadata = {'librarySha256': sha256(b'library'), 'mapSha256': sha256(MAP.encode()), 'duplicateCSymbols': {}}
            (directory / 'build.json').write_text(json.dumps(metadata))
            self.assertIn('unreviewed runtime archive: libswiftCore.a', attribution(directory, b'library', [])['problems'])
            self.assertEqual([], attribution(directory, b'library', link_map(MAP)['archives'])['problems'])
            with self.assertRaisesRegex(ValueError, 'does not match'):
                attribution(directory, b'other library', [])
            (directory / 'link.map').write_text(MAP + '\n')
            with self.assertRaisesRegex(ValueError, 'does not match'):
                attribution(directory, b'library', [])


class ArtifactIntegrationTests(unittest.TestCase):
    def test_gate_checks_the_aar_payload_and_provenance(self):
        import artifacts
        for violation in (None, 'relocations', 'provenance', 'model JNI', 'SONAME', 'Tongue resources'):
            with self.subTest(violation=violation), tempfile.TemporaryDirectory() as temporary:
                root = Path(temporary)
                (root / 'manifest.json').write_text('{}')
                source = root / 'packages/tongue-kotlin'
                source.mkdir(parents=True)
                (source / 'build.gradle.kts').touch()
                config = root / 'Tools/android'
                config.mkdir(parents=True)
                (config / 'runtime-archives.json').write_text(json.dumps({'core': list(link_map(MAP)['archives'])}))
                data = elf(violation != 'relocations')
                core_path = 'jni/arm64-v8a/libDesertAnt.so'
                core_dir = root / 'kotlin/build/outputs/aar'
                core_dir.mkdir(parents=True)
                with zipfile.ZipFile(core_dir / 'core-release.aar', 'w') as archive:
                    archive.writestr(core_path, data)
                model_dir = source / 'build/outputs/aar'
                model_dir.mkdir(parents=True)
                classes = BytesIO()
                with zipfile.ZipFile(classes, 'w') as jar:
                    jar.writestr('tongue_meta.json', '{}')
                    if violation != 'Tongue resources':
                        jar.writestr('tongue_int8.bin', b'weights')
                with zipfile.ZipFile(model_dir / 'tongue-kotlin-release.aar', 'w') as archive:
                    archive.writestr('classes.jar', classes.getvalue())
                    if violation == 'model JNI':
                        archive.writestr('jni/arm64-v8a/libTongueAndroid.so', elf())
                report_dir = root / '.build-android/reports/core/arm64-v8a'
                report_dir.mkdir(parents=True)
                (report_dir / 'link.map').write_text(MAP)
                (report_dir / 'build.json').write_text(json.dumps({'librarySha256': sha256(b'stale' if violation == 'provenance' else data),
                                                                 'mapSha256': sha256(MAP.encode()), 'duplicateCSymbols': {}}))
                output = root / 'artifacts.json'
                argv = ['artifacts.py', '--abis', 'arm64-v8a', '--output', str(output)]
                soname = 'libWrong.so' if violation == 'SONAME' else artifacts.LIBRARY
                with patch.object(artifacts, 'ROOT', root), patch('sys.argv', argv), \
                     patch('artifacts.readelf_tool', return_value='readelf'), \
                     patch('artifacts.subprocess.check_output', return_value='commit'), \
                     patch('artifacts.inspect', return_value={'bytes': len(data), 'soname': soname, 'problems': []}):
                    if violation is None:
                        artifacts.main()
                    else:
                        with self.assertRaises(SystemExit):
                            artifacts.main()
                report = json.loads(output.read_text())
                self.assertEqual(violation is None, not report['errors'])
                if violation == 'SONAME':
                    self.assertIn(f'core/{core_path}: SONAME must be libDesertAnt.so', report['errors'])
                if violation == 'Tongue resources':
                    self.assertIn("tongue: missing bundled resources ['tongue_int8.bin']", report['errors'])
                self.assertEqual(sha256(data), report['artifacts'][0]['libraries'][core_path]['sha256'])
                self.assertEqual({}, report['artifacts'][1]['libraries'])


class CiReportTests(unittest.TestCase):
    def test_only_this_job_attempt_can_publish_even_after_a_build_failure(self):
        identity = dict(zip(('GITHUB_RUN_ID', 'GITHUB_RUN_ATTEMPT', 'GITHUB_JOB', 'GITHUB_SHA'),
                            ('123', '2', 'prepare', 'current-commit')))
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            path = directory / 'artifacts.json'
            summary = directory / 'summary.md'
            path.with_suffix('.md').write_text('current size report\n')
            env = identity | {'GITHUB_STEP_SUMMARY': str(summary)}
            with patch.dict(os.environ, env, clear=True):
                self.assertEqual(identity, ci_identity())
                self.assertFalse(publish_ci_summary(path))
                for key in identity:
                    stale = identity | {key: 'previous'}
                    path.write_text(json.dumps({'ci': stale}))
                    self.assertFalse(publish_ci_summary(path))
                path.write_text(json.dumps({'commit': 'current-commit'}))
                self.assertFalse(publish_ci_summary(path))
                self.assertFalse(summary.exists())
                path.write_text(json.dumps({'ci': identity, 'errors': ['build violation']}))
                self.assertTrue(publish_ci_summary(path))
                self.assertEqual('current size report\n', summary.read_text())
            with patch.dict(os.environ, {}, clear=True):
                self.assertIsNone(ci_identity())
                self.assertFalse(publish_ci_summary(path))

    def test_summary_command_marks_missing_reports_unavailable_without_sdk_setup(self):
        import artifacts
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            output = directory / 'step-output'
            argv = ['artifacts.py', '--ci-summary', '--output', str(directory / 'missing.json')]
            with patch.dict(os.environ, {'GITHUB_OUTPUT': str(output)}, clear=True), \
                 patch('sys.argv', argv), patch('artifacts.readelf_tool', side_effect=AssertionError('SDK should not be needed')):
                artifacts.main()
            self.assertEqual('available=false\n', output.read_text())


if __name__ == '__main__':
    unittest.main()
