#!/usr/bin/env bash
# Copy the Ant Kernels LLM runners that build off Apple, and the C headers they and the static libraries share, from a
# kernels checkout into core, then apply core's own patches on top. Apple platforms use the AntKernels xcframework and
# never compile these files.
#
#   Tools/sync-antkernels-llm.sh <kernels checkout> [--check]
#   Tools/sync-antkernels-llm.sh --verify
#
# What it copies, from the checkout's HEAD (commit it first; the commit lands in kernels.lock.json under "sources"):
#   Sources/AntKernels/LLM/*.swift      -> Sources/AntKernelsLLM/  every file but the Metal runners (below)
#   Sources/CAntKernels/include/*.h     -> Sources/CAntKernels/include/
#   Sources/CAntGPU/include/*.h         -> Sources/CAntGPU/include/
#
# Each Swift file is rewritten the same way: `internal import CAntKernels` becomes a plain import, since the runners
# live in their own module here, `import AntKernels` goes beside the first import, and every `#if canImport(Metal)`
# block is dropped (its `#else` branch stays). A header comment that names a shader file by path names a kernels
# shader instead, since those paths stay in kernels. Then each Tools/antkernels-llm/*.patch applies in name order: fixes core carries that
# kernels does not have yet. A patch that no longer applies stops the sync; drop it once kernels has the fix.
#
# --check copies into a scratch tree and fails if the result differs from what is committed, so you can tell whether
# the copy still matches the commit kernels.lock.json names.
#
# --verify needs no kernels checkout, so CI runs it: the sync records a digest of every file it writes under "sources"
# in kernels.lock.json, and --verify fails when the committed files no longer give that digest. A fix made by hand in
# a copied file fails it; carry the fix as a patch in Tools/antkernels-llm/ and sync again.
set -euo pipefail

usage() { echo "usage: $0 <kernels checkout> [--check] | --verify" >&2; exit 2; }
[ "$#" -ge 1 ] || usage
ROOT="$(cd "$(dirname "$0")/.." && pwd)"

# One sha256 over each copied file's path and sha256, in path order.
digest() {
    python3 - "$1" <<'PY'
import glob, hashlib, os, sys
root = sys.argv[1]
files = sorted(glob.glob(f"{root}/Sources/AntKernelsLLM/*.swift") + glob.glob(f"{root}/Sources/CAntKernels/include/*.h")
               + glob.glob(f"{root}/Sources/CAntGPU/include/*.h"))
lines = [f"{os.path.relpath(f, root)} {hashlib.sha256(open(f, 'rb').read()).hexdigest()}\n" for f in files]
print(hashlib.sha256("".join(lines).encode()).hexdigest())
PY
}

if [ "$1" = "--verify" ]; then
    want="$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["sources"].get("digest", ""))' "$ROOT/kernels.lock.json")"
    have="$(digest "$ROOT")"
    commit="$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["sources"]["commit"])' "$ROOT/kernels.lock.json")"
    if [ "$want" != "$have" ]; then
        echo "error: Sources/AntKernelsLLM or the C headers differ from what Tools/sync-antkernels-llm.sh copied from" \
            "kernels $commit; put a fix in Tools/antkernels-llm/*.patch and sync again" >&2
        exit 1
    fi
    echo "Sources/AntKernelsLLM and the C headers are as copied from kernels $commit"
    exit 0
fi

KERNELS="$(cd "$1" && pwd)"; shift
CHECK=0
[ "${1:-}" = "--check" ] && CHECK=1

[ -d "$KERNELS/Sources/AntKernels/LLM" ] || { echo "error: $KERNELS has no Sources/AntKernels/LLM" >&2; exit 1; }
if [ -n "$(git -C "$KERNELS" status --porcelain -- Sources/AntKernels/LLM Sources/CAntKernels/include Sources/CAntGPU/include)" ]; then
    echo "error: $KERNELS has uncommitted changes in the files this copies; commit them so the copy names a commit" >&2
    exit 1
fi
COMMIT="$(git -C "$KERNELS" rev-parse HEAD)"

# Files that are Metal through and through, besides the *Metal*.swift runners: Apple only, and some hold shader
# source, which never ships in core. Files that mix (SpeculativeSampling.swift) keep their portable part.
METAL_ONLY=(Eagle3VerifyKernels.swift HybridPagedKVStore.swift HybridSessionCache.swift)

DEST="$ROOT"
if [ "$CHECK" = 1 ]; then
    DEST="$(mktemp -d)"
    trap 'rm -rf "$DEST"' EXIT
    mkdir -p "$DEST/Sources/CAntKernels" "$DEST/Sources/CAntGPU"
    cp -R "$ROOT/Sources/AntKernelsLLM" "$DEST/Sources/AntKernelsLLM"
    cp -R "$ROOT/Sources/CAntKernels/include" "$DEST/Sources/CAntKernels/include"
    cp -R "$ROOT/Sources/CAntGPU/include" "$DEST/Sources/CAntGPU/include"
    cp -R "$ROOT/Tools" "$DEST/Tools"
fi

LLM="$DEST/Sources/AntKernelsLLM"
rm -f "$LLM"/*.swift
for src in "$KERNELS"/Sources/AntKernels/LLM/*.swift; do
    name="$(basename "$src")"
    case "$name" in *Metal*) continue ;; esac
    skip=0
    for m in "${METAL_ONLY[@]}"; do [ "$name" = "$m" ] && skip=1; done
    [ "$skip" = 1 ] && continue
    python3 - "$src" "$LLM/$name" <<'PY'
import re, sys
src, out = sys.argv[1], sys.argv[2]
lines = open(src).read().split("\n")
res, stack = [], []  # stack of (is_metal_block, in_else)
def dropping():
    return any(metal and not in_else for metal, in_else in stack)
for line in lines:
    s = line.strip()
    if s.startswith("#if"):
        metal = dropping() or s == "#if canImport(Metal)"
        stack.append((metal, False))
        if not metal and not dropping():
            res.append(line)
        continue
    if s.startswith("#elseif") or s == "#else":
        metal, _ = stack[-1]
        if metal and s == "#else":
            stack[-1] = (True, True)
            continue
        if metal:
            sys.exit(f"{src}: #elseif after #if canImport(Metal) is not handled")
        if not dropping():
            res.append(line)
        continue
    if s.startswith("#endif"):
        metal, _ = stack.pop()
        if not metal and not dropping():
            res.append(line)
        continue
    if not dropping():
        res.append(line)
text = "\n".join(res).rstrip() + "\n"
text = re.sub(r"^internal import CAntKernels$", "import CAntKernels", text, flags=re.M)
if not re.search(r"^import AntKernels$", text, flags=re.M):
    # Beside the file's first import, inside whatever platform guard holds it, as core's own runners do.
    m = re.search(r"^import ", text, flags=re.M)
    at = m.start() if m else 0
    text = text[:at] + "import AntKernels\n" + text[at:]
open(out, "w").write(text)
PY
done

# Shader source never ships in core: stop if a runner ever embeds some.
# Each pattern is spelled so this file doesn't match private/denylist itself.
if grep -lE 'kernel[ ]void|[#]include <metal_[s]tdlib>|^#version [0-9]|layout *\( *local_size|__glob[a]l__' "$LLM"/*.swift; then
    echo "error: the files above hold shader source; add them to METAL_ONLY" >&2
    exit 1
fi

for dir in CAntKernels CAntGPU; do
    rm -f "$DEST/Sources/$dir/include"/*.h
    cp "$KERNELS/Sources/$dir/include"/*.h "$DEST/Sources/$dir/include/"
done
# The headers' comments name shader files by path, and those paths never ship in core: name a kernels shader instead.
python3 - "$DEST"/Sources/CAntKernels/include/*.h "$DEST"/Sources/CAntGPU/include/*.h <<'PY'
import re, sys
for path in sys.argv[1:]:
    text = open(path).read()
    out = re.sub(r"shaders/[A-Za-z0-9_/]+\.[a-z]+('s)?", lambda m: "a kernels shader" + (m.group(1) or ""), text)
    if out != text:
        open(path, "w").write(out)
PY

for patch in "$ROOT"/Tools/antkernels-llm/*.patch; do
    [ -e "$patch" ] || continue
    (cd "$DEST" && git apply "$patch") \
        || { echo "error: $(basename "$patch") no longer applies; drop it if kernels has the fix, or redo it" >&2; exit 1; }
done

if [ "$CHECK" = 1 ]; then
    status=0
    diff -r "$ROOT/Sources/AntKernelsLLM" "$DEST/Sources/AntKernelsLLM" || status=1
    diff -r "$ROOT/Sources/CAntKernels/include" "$DEST/Sources/CAntKernels/include" || status=1
    diff -r "$ROOT/Sources/CAntGPU/include" "$DEST/Sources/CAntGPU/include" || status=1
    [ "$status" = 0 ] && echo "Sources/AntKernelsLLM and the C headers match kernels $COMMIT"
    exit "$status"
fi

python3 - "$ROOT/kernels.lock.json" "$COMMIT" "$(digest "$ROOT")" <<'PY'
import json, sys
path, commit, digest = sys.argv[1], sys.argv[2], sys.argv[3]
lock = json.load(open(path))
lock["sources"] = {
    "commit": commit,
    "copied": ["Sources/AntKernels/LLM", "Sources/CAntKernels/include", "Sources/CAntGPU/include"],
    "by": "Tools/sync-antkernels-llm.sh",
    "digest": digest,
}
open(path, "w").write(json.dumps(lock, indent=2) + "\n")
PY
echo "Copied the LLM runners and C headers from kernels $COMMIT"
