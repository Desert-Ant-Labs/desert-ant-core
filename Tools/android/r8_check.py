#!/usr/bin/env python3
"""Check a minified APK still has what the Swift JNI libraries look up by name.

Native code binds to Kotlin by name and never through a reference R8 can see:
`Java_ai_desertant_<class>_<method>` exports resolve against the class and
native method of that name, and the host bridge finds `ai.desertant.DesertAntNative`
and its static methods by name and signature. If R8 renames or removes one,
the build still passes and the app fails at runtime (an UnsatisfiedLinkError,
or, for the optional host callbacks, silently: JNI.swift clears the missing
method and carries on). This reads the shipped dex and the shipped natives, so
it covers whatever the consumer rules and the app's own rules actually did.
"""
import argparse
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import zipfile

from artifacts import readelf_tool
from native_size import LIBRARY
from sdk import sdk_root

ROOT = Path(__file__).resolve().parents[2]
HOST_CLASS = 'ai.desertant.DesertAntNative'
# Host callbacks JNI.swift probes for that the Android host does not implement.
# Every other name it looks up has to be in the dex, so this list is the only
# place a callback can be missing on purpose.
HOST_NOT_IMPLEMENTED = {'audioDecode'}
JAVA_TYPES = {'B': 'byte', 'Z': 'boolean', 'I': 'int', 'J': 'long', 'V': 'void', 'F': 'float', 'D': 'double',
              'C': 'char', 'S': 'short'}


def unmangle(symbol):
    """`Java_ai_desertant_redact_RedactNative_create` -> ('ai.desertant.redact.RedactNative', 'create').

    JNI writes `.` as `_`, and a literal underscore as `_1`, so those are
    protected first. Overloads (`__<signature>`) are not used by these SDKs.
    """
    if not symbol.startswith('Java_'):
        return None
    protected = symbol[len('Java_'):].replace('_1', '\0')
    *path, method = protected.split('_')
    if not path or not method:
        return None
    return '.'.join(path).replace('\0', '_'), method.replace('\0', '_')


def java_signature(descriptor):
    """`([BZ)[B` -> ('byte[],boolean', 'byte[]'), as apkanalyzer prints types."""
    def types(text):
        found, index = [], 0
        while index < len(text):
            dimensions = 0
            while text[index] == '[':
                dimensions += 1
                index += 1
            if text[index] == 'L':
                end = text.index(';', index)
                name = text[index + 1:end].replace('/', '.')
                index = end + 1
            else:
                name = JAVA_TYPES[text[index]]
                index += 1
            found.append(name + '[]' * dimensions)
        return found
    match = re.fullmatch(r'\((.*)\)(.+)', descriptor)
    if not match:
        raise ValueError(f'not a method descriptor: {descriptor}')
    return ','.join(types(match[1])), types(match[2])[0]


def swift_lookups(source):
    """The (name, parameters, return type) every host callback lookup in JNI.swift asks for."""
    pattern = r'(?:GetStaticMethodID|optionalStaticMethod)\(env, cls, "(\w+)", "([^"]+)"\)'
    return {name: java_signature(descriptor) for name, descriptor in re.findall(pattern, source)}


def declared_host_methods(source):
    """The @JvmStatic functions DesertAntNative.kt declares: what must survive by name."""
    return set(re.findall(r'@JvmStatic\s+fun\s+(\w+)\s*\(', source))


def parse_dex_methods(listing):
    """apkanalyzer `dex packages --defined-only` -> {class: {method name: {(params, return)}}}."""
    methods = {}
    for line in listing.splitlines():
        fields = line.split('\t')
        if not line.startswith('M ') or len(fields) < 4:
            continue
        owner, _, rest = fields[-1].partition(' ')
        parts = rest.split(' ')
        name, _, tail = parts[-1].partition('(')
        returns = parts[0] if len(parts) == 2 else 'void'
        methods.setdefault(owner, {}).setdefault(name, set()).add((tail.rstrip(')'), returns))
    return methods


def problems(exports, dex, declared, lookups, *, expected=frozenset()):
    found = []
    if not exports:
        found.append('no Java_ai_desertant_* exports found in the APK: nothing to check the dex against')
    for abi, symbols in sorted(exports.items()):
        for owner, method in sorted(expected - symbols):
            found.append(f'{abi}: {owner}.{method} is missing from {LIBRARY}')
        for owner, method in sorted(symbols):
            if owner not in dex:
                found.append(f'{abi}: native code exports {method} of {owner}, but the class is not in the dex under that name')
            elif method not in dex[owner]:
                found.append(f'{abi}: native code exports {method} of {owner}, but the class has no method of that name')
    host = dex.get(HOST_CLASS)
    if host is None:
        found.append(f'{HOST_CLASS} is not in the dex under that name')
        return found
    # What must survive comes from JNI.swift, not only the Kotlin source: losing
    # a callback there (or its @JvmStatic) must not also drop the requirement.
    # JNI.swift clears a missing optional method and carries on, so nothing else
    # would notice.
    for name in sorted(declared | (set(lookups) - HOST_NOT_IMPLEMENTED)):
        if name not in host:
            where = 'JNI.swift looks it up' if name in lookups else 'DesertAntNative.kt declares it'
            found.append(f'{HOST_CLASS}.{name} is not in the dex under that name ({where})')
    for name, signature in sorted(lookups.items()):
        if name in host and signature not in host[name]:
            found.append(f'{HOST_CLASS}.{name}: JNI.swift looks up {signature}, the dex has {sorted(host[name])}')
    return found


READELF_SYMBOL_SECTION_COLUMN = 6
READELF_SYMBOL_NAME_COLUMN = 7


def native_exports(apk, tool):
    exports = {}
    with zipfile.ZipFile(apk) as archive, tempfile.TemporaryDirectory() as temporary:
        for name in archive.namelist():
            match = re.fullmatch(r'lib/([^/]+)/' + re.escape(LIBRARY), name)
            if not match:
                continue
            symbols = exports.setdefault(match[1], set())
            path = Path(temporary) / 'lib.so'
            path.write_bytes(archive.read(name))
            output = subprocess.check_output([tool, '--dyn-syms', '--wide', str(path)], text=True)
            for line in output.splitlines():
                fields = line.split()
                if len(fields) <= READELF_SYMBOL_NAME_COLUMN or fields[READELF_SYMBOL_SECTION_COLUMN] == 'UND':
                    continue
                symbol = fields[READELF_SYMBOL_NAME_COLUMN].partition('@')[0]
                if symbol.startswith('Java_ai_desertant_'):
                    pair = unmangle(symbol)
                    if pair:
                        symbols.add(pair)
    return exports


def apkanalyzer_tool():
    candidates = sorted((sdk_root(ROOT) / 'cmdline-tools').glob('*/bin/apkanalyzer'))
    if not candidates:
        raise RuntimeError("apkanalyzer is missing from the Android SDK's cmdline-tools; run 'mise run android-sdk'")
    return str(candidates[-1])


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('apk', type=Path)
    args = parser.parse_args()
    listing = subprocess.check_output([apkanalyzer_tool(), 'dex', 'packages', '--defined-only', str(args.apk)], text=True)
    exports = native_exports(args.apk, readelf_tool())
    dex = parse_dex_methods(listing)
    expected = set()
    for path in ROOT.glob('packages/*-kotlin/src/main/kotlin/**/*Native.kt'):
        source = path.read_text()
        package = re.search(r'^package ([\w.]+)$', source, re.MULTILINE)[1]
        expected.update((f'{package}.{path.stem}', method)
                        for method in re.findall(r'\bexternal fun (\w+)\(', source))
    found = problems(
        exports,
        dex,
        declared_host_methods((ROOT / 'kotlin/src/main/kotlin/ai/desertant/DesertAntNative.kt').read_text()),
        swift_lookups((ROOT / 'Sources/HostBridge/JNI.swift').read_text()),
        expected=expected,
    )
    if found:
        print(f'JNI verification failed for {args.apk}:', file=sys.stderr)
        for message in found:
            print(f'  {message}', file=sys.stderr)
        sys.exit(1)
    count = sum(len(symbols) for symbols in exports.values())
    print(f'ok: all {count} JNI exports and the {HOST_CLASS} callbacks survive R8 in {args.apk.name}')


if __name__ == '__main__':
    main()
