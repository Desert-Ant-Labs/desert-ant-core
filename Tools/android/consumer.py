#!/usr/bin/env python3
"""Verify Maven publication metadata and run the published-artifact smoke apps."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import shutil
import subprocess
import xml.etree.ElementTree as ET
from zipfile import ZIP_DEFLATED, ZipFile

from native_size import LIBRARY, sha256


GROUP = "ai.desertant"
NAMESPACE = {"m": "http://maven.apache.org/POM/4.0.0"}
APP = "ai.desertant.consumer.handshake"
HANDSHAKE_RUNNER = APP + ".test/androidx.test.runner.AndroidJUnitRunner"
SMOKE_APP = "ai.desertant.consumer"
HANDSHAKE_TIMEOUT_SECONDS = 120
MINIFIED_SMOKE_TIMEOUT_SECONDS = 300
SINGLE_TEST_SUCCESS = "OK (1 test)"


def artifact(repo, module, version, extension):
    return repo / "ai/desertant" / module / version / f"{module}-{version}.{extension}"


def verify(repo, version, models):
    expected = {"core", *models}
    namespace = NAMESPACE
    pom = ET.parse(artifact(repo, "bom", version, "pom"))
    assert pom.findtext("m:packaging", namespaces=namespace) == "pom"
    constraints = {
        dependency.findtext("m:artifactId", namespaces=namespace): (
            dependency.findtext("m:groupId", namespaces=namespace),
            dependency.findtext("m:version", namespaces=namespace),
            dependency.findtext("m:type", "jar", namespaces=namespace),
        )
        for dependency in pom.findall("m:dependencyManagement/m:dependencies/m:dependency", namespace)
    }
    assert constraints == {
        name: (GROUP, version, "aar") for name in expected
    }, constraints

    metadata = json.loads(artifact(repo, "bom", version, "module").read_text())
    for variant in metadata["variants"]:
        constraints = {(entry["group"], entry["module"], entry["version"]["requires"])
                       for entry in variant["dependencyConstraints"]}
        assert constraints == {(GROUP, name, version) for name in expected}, variant["name"]

    for name in expected:
        pom = ET.parse(artifact(repo, name, version, "pom"))
        imports = pom.findall("m:dependencyManagement/m:dependencies/m:dependency", namespace)
        assert any(tuple(entry.findtext(f"m:{key}", namespaces=namespace)
                         for key in ("groupId", "artifactId", "version", "type", "scope"))
                   == (GROUP, "bom", version, "pom", "import") for entry in imports), name
        core = [entry for entry in pom.findall("m:dependencies/m:dependency", namespace)
                if entry.findtext("m:artifactId", namespaces=namespace) == "core"]
        if name == "core":
            assert not core, name
        else:
            assert len(core) == 1 and core[0].findtext("m:type", namespaces=namespace) == "aar", name
        metadata = json.loads(artifact(repo, name, version, "module").read_text())
        for variant in metadata["variants"]:
            if not variant["name"].endswith(("ApiElements", "RuntimeElements", "apiElements", "runtimeElements")):
                continue
            assert any(dep["group"] == GROUP and dep["module"] == "bom"
                       and dep["version"]["requires"] == version
                       and dep["attributes"]["org.gradle.category"] == "platform"
                       for dep in variant["dependencies"]), (name, variant["name"])
    print(f"Verified BOM constraints and imports for {len(expected)} published modules at {version}")


def older_platform(repo, version, older):
    # The first BOM release has no released predecessor with a platform. Clone
    # the published coordinates for the resolution test. These bytes are never run.
    for name in ("bom", "core", "emo"):
        target = artifact(repo, name, older, "pom").parent
        target.mkdir(parents=True)
        for extension in ("pom", "module"):
            source = artifact(repo, name, version, extension)
            artifact(repo, name, older, extension).write_text(source.read_text().replace(version, older))
        if name != "bom":
            source = artifact(repo, name, version, "aar")
            artifact(repo, name, older, "aar").hardlink_to(source)


def sdk_native_payloads(directory, repo, version, abis):
    with ZipFile(artifact(repo, "core", version, "aar")) as core:
        expected = {f"lib/{abi}/{LIBRARY}": sha256(core.read(f"jni/{abi}/{LIBRARY}")) for abi in abis}
    report = {}
    for selection in ("one", "three", "all"):
        path = directory / f"{selection}.apk"
        with ZipFile(path) as apk:
            entries = [entry for entry in apk.infolist()
                       if entry.filename.startswith("lib/") and entry.filename.endswith(".so")]
            if sorted(entry.filename for entry in entries) != sorted(expected):
                raise ValueError(f"{path}: expected exactly {sorted(expected)}, found {[entry.filename for entry in entries]}")
            totals = {}
            for entry in entries:
                if sha256(apk.read(entry)) != expected[entry.filename]:
                    raise ValueError(f"{path}/{entry.filename} differs from the published core AAR")
                abi = entry.filename.split("/")[1]
                totals[abi] = {"nativeBytes": entry.file_size, "zipCompressedNativeBytes": entry.compress_size}
        report[selection] = {"apkBytes": path.stat().st_size, "abis": totals}
    (directory / "sizes.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


def smoke_passed(output, models):
    """`am instrument` exits 0 whatever happened, so read what SmokeInstrumentation reported.

    Raw mode (-r) is what prints the result code, on every API level. The app
    reports which models it created, and every model the build was given has to
    be among them: a model nobody creates would otherwise pass unnoticed.
    """
    match = re.search(r"SMOKE OK: created ([^\r\n]*)", output)
    if not match or "INSTRUMENTATION_CODE: -1" not in output:
        return False
    return set(models) <= {name.strip() for name in match[1].split(",")}


def run(prepared, serial, results):
    version = (prepared / "version").read_text().strip()
    models = (prepared / "models").read_text().split()
    results.mkdir(parents=True, exist_ok=True)
    adb = [shutil.which("adb") or "adb", "-s", serial]
    directory = prepared / "matching"
    subprocess.run(adb + ["install", "-r", "-t", str(directory / "app.apk")], check=True, timeout=HANDSHAKE_TIMEOUT_SECONDS)
    subprocess.run(adb + ["install", "-r", "-t", str(directory / "test.apk")], check=True, timeout=HANDSHAKE_TIMEOUT_SECONDS)
    result = subprocess.run(adb + ["shell", "am", "instrument", "-w", HANDSHAKE_RUNNER],
                            capture_output=True, text=True, timeout=HANDSHAKE_TIMEOUT_SECONDS)
    output = result.stdout + result.stderr
    (results / "consumer-matching.txt").write_text(output)
    if result.returncode != 0 or SINGLE_TEST_SUCCESS not in output:
        raise RuntimeError(f"Consumer handshake failed:\n{output}")
    print("Consumer handshake passed")

    forced = prepared / "forced"
    legacy = (forced / "model-version").read_text().strip()
    for path in (forced / "app.apk", forced / "test.apk"):
        subprocess.run(adb + ["install", "-r", "-t", str(path)], check=True, timeout=HANDSHAKE_TIMEOUT_SECONDS)
    result = subprocess.run(adb + ["shell", "am", "instrument", "-w", "-e", "legacyModelVersion", legacy,
                                  "-e", "coreVersion", version, HANDSHAKE_RUNNER],
                            capture_output=True, text=True, timeout=HANDSHAKE_TIMEOUT_SECONDS)
    output = result.stdout + result.stderr
    (results / "consumer-forced-mismatch.txt").write_text(output)
    if result.returncode != 0 or SINGLE_TEST_SUCCESS not in output:
        raise RuntimeError(f"Forced version mismatch check failed:\n{output}")
    print("Consumer rejected the forced model/core mismatch")

    subprocess.run(adb + ["install", "-r", "-t", str(prepared / "minified" / "app.apk")], check=True, timeout=MINIFIED_SMOKE_TIMEOUT_SECONDS)
    result = subprocess.run(adb + ["shell", "am", "instrument", "-w", "-r", SMOKE_APP + "/.SmokeInstrumentation"],
                            capture_output=True, text=True, timeout=MINIFIED_SMOKE_TIMEOUT_SECONDS)
    output = result.stdout + result.stderr
    (results / "consumer-minified.txt").write_text(output)
    if result.returncode != 0 or not smoke_passed(output, models):
        raise RuntimeError(f"Minified consumer smoke failed:\n{output}")
    print("Minified consumer smoke passed")


def main():
    parser = argparse.ArgumentParser()
    actions = parser.add_subparsers(dest="action", required=True)
    check = actions.add_parser("verify")
    check.add_argument("repo", type=Path)
    check.add_argument("version")
    check.add_argument("models")
    older = actions.add_parser("older-platform")
    older.add_argument("repo", type=Path)
    older.add_argument("version")
    older.add_argument("older")
    payloads = actions.add_parser("native-payloads")
    payloads.add_argument("directory", type=Path)
    payloads.add_argument("repo", type=Path)
    payloads.add_argument("version")
    payloads.add_argument("abis", nargs="+")
    device = actions.add_parser("run")
    device.add_argument("prepared", type=Path)
    device.add_argument("serial")
    device.add_argument("results", type=Path)
    args = parser.parse_args()
    if args.action == "verify":
        verify(args.repo, args.version, args.models.split(","))
    elif args.action == "older-platform":
        older_platform(args.repo, args.version, args.older)
    elif args.action == "native-payloads":
        sdk_native_payloads(args.directory, args.repo, args.version, args.abis)
    else:
        run(args.prepared, args.serial, args.results)


if __name__ == "__main__":
    main()
