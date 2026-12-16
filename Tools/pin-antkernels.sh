#!/usr/bin/env bash
# Pin every Ant Kernels binary in kernels.lock.json, and the xcframework in Package.swift, to one kernels release.
#
#   Tools/pin-antkernels.sh <version> [--from <dir>] [--placeholder]
#
# Each artifact's sha256 and size come from the release asset of the same name
# (https://github.com/Desert-Ant-Labs/kernels/releases/download/<version>/<name>), or from <dir> when a file of that
# name is there, for a local build. --placeholder writes zeros for an asset neither has, so a branch can pin a release
# before it is tagged; check-release fails on those until a run without --placeholder fills them in.
set -euo pipefail

[ "$#" -ge 1 ] || { echo "usage: $0 <version> [--from <dir>] [--placeholder]" >&2; exit 2; }
VERSION="$1"; shift
FROM=""; PLACEHOLDER=0
while [ "$#" -gt 0 ]; do
    case "$1" in
        --from) FROM="$(cd "${2:?missing dir}" && pwd)"; shift 2 ;;
        --placeholder) PLACEHOLDER=1; shift ;;
        *) echo "error: unknown argument $1" >&2; exit 2 ;;
    esac
done
case "$VERSION" in v*) ;; *) VERSION="v$VERSION" ;; esac
ROOT="$(cd "$(dirname "$0")/.." && pwd)"

python3 - "$ROOT" "$VERSION" "$FROM" "$PLACEHOLDER" <<'PY'
import hashlib, json, os, re, sys, tempfile, urllib.request
root, version, src, placeholder = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4] == "1"
base = f"https://github.com/Desert-Ant-Labs/kernels/releases/download/{version}"
lock_path = os.path.join(root, "kernels.lock.json")
lock = json.load(open(lock_path))

def digest(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest(), os.path.getsize(path)

artifacts, missing = {}, []
for name in lock["artifacts"]:
    # Some asset names carry the release, as antkernels-metallib-macosx-v0.1.0.tar.gz does.
    new = re.sub(r"-v\d+\.\d+\.\d+(?=\.)", f"-{version}", name)
    local = os.path.join(src, new) if src else ""
    if local and os.path.isfile(local):
        sha, size = digest(local)
    else:
        try:
            with tempfile.NamedTemporaryFile() as tmp:
                with urllib.request.urlopen(f"{base}/{new}") as r:
                    for chunk in iter(lambda: r.read(1 << 20), b""):
                        tmp.write(chunk)
                tmp.flush()
                sha, size = digest(tmp.name)
        except Exception:
            if not placeholder:
                sys.exit(f"error: {new} is not in {base}" + (f" or {src}" if src else ""))
            sha, size = "0" * 64, 0
            missing.append(new)
    artifacts[new] = {"bytes": size, "sha256": sha, "url": f"{base}/{new}"}

lock["artifacts"] = dict(sorted(artifacts.items()))
lock["base_url"] = base
lock["version"] = version.lstrip("v")
open(lock_path, "w").write(json.dumps(lock, indent=2) + "\n")

pkg_path = os.path.join(root, "Package.swift")
pkg = open(pkg_path).read()
xc = artifacts["AntKernels.xcframework.zip"]["sha256"]
pkg, n1 = re.subn(r'^let antKernelsVersion = "v[^"]*"', f'let antKernelsVersion = "{version}"', pkg, flags=re.M)
pkg, n2 = re.subn(r'^let antKernelsXCFrameworkChecksum = "[0-9a-f]*"', f'let antKernelsXCFrameworkChecksum = "{xc}"', pkg,
                  flags=re.M)
if n1 != 1 or n2 != 1:
    sys.exit("error: Package.swift no longer has one antKernelsVersion and one antKernelsXCFrameworkChecksum line")
open(pkg_path, "w").write(pkg)
print(f"Pinned {len(artifacts)} artifacts to {version}" + (f"; placeholders for {', '.join(missing)}" if missing else ""))
PY
