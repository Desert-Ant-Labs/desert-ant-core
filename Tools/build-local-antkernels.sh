#!/usr/bin/env bash
# Build a macOS arm64 AntKernels.xcframework from a kernels checkout, the way the kernels repo's
# Tools/build-release-artifacts.sh builds the release one (precompiled, embedded metallibs), to build core against
# kernels that have not shipped. See docs/notes/local-ant-kernels.md.
#
#   Tools/build-local-antkernels.sh <kernels checkout> <out dir>
set -euo pipefail
ROOT="$(cd "$1" && pwd)"; OUT="$2"; mkdir -p "$OUT"
WORK="${ROOT}/.build/local-xcframework"; rm -rf "$WORK"; mkdir -p "$WORK"
MLIB="${WORK}/metallib"
"${ROOT}/Tools/build-metallib.sh" --sdk macosx --out "$MLIB" >"$WORK/metallib.log" 2>&1 || { tail -20 "$WORK/metallib.log"; exit 1; }
EMBED_C="${ROOT}/Sources/CAntKernels/embedded_metallibs.c"
cp "$EMBED_C" "$WORK/embedded_metallibs.c.bak"
trap 'cp "$WORK/embedded_metallibs.c.bak" "$EMBED_C"' EXIT
python3 - "$MLIB/macosx" "$EMBED_C" <<'PY'
import pathlib, sys
sdk_dir = pathlib.Path(sys.argv[1]); out_c = pathlib.Path(sys.argv[2])
libs = sorted(sdk_dir.glob("*.metallib"))
lines = ['#include "antkernels.h"', '#include <string.h>', '']
entries = []
for p in libs:
    name = p.stem; sym = "ant_mlib_" + name; data = p.read_bytes()
    lines.append(f"static const unsigned char {sym}[{len(data)}] = {{")
    for i in range(0, len(data), 24):
        lines.append("  " + ",".join(str(b) for b in data[i:i+24]) + ",")
    lines.append("};"); entries.append((name, sym, len(data)))
lines += ["", "const void *ant_embedded_metallib(const char *name, size_t *out_size) {",
          "    if (!name) { if (out_size) *out_size = 0; return NULL; }"]
for name, sym, sz in entries:
    lines.append(f'    if (strcmp(name, "{name}") == 0) {{ if (out_size) *out_size = {sz}u; return {sym}; }}')
lines += ["    if (out_size) *out_size = 0;", "    return NULL;", "}"]
out_c.write_text("\n".join(lines) + "\n", encoding="utf-8")
print(f"embedded {len(entries)} metallibs")
PY
DD="${WORK}/dd"
( cd "$ROOT" && ANT_PRECOMPILED_METALLIB=1 xcodebuild build -scheme AntKernels -destination "generic/platform=macOS" \
    -configuration Release -derivedDataPath "$DD" ARCHS=arm64 ONLY_ACTIVE_ARCH=NO BUILD_LIBRARY_FOR_DISTRIBUTION=YES \
    SKIP_INSTALL=NO CODE_SIGNING_ALLOWED=NO \
    SWIFT_ACTIVE_COMPILATION_CONDITIONS="ANT_PRECOMPILED_METALLIB ANT_EMBEDDED_METALLIB" >"$WORK/xcodebuild.log" 2>&1 ) \
  || { grep -E "error:|BUILD FAILED" "$WORK/xcodebuild.log" | tail -40; exit 1; }
P="$DD/Build/Products/Release"
FW="$WORK/macos-arm64/AntKernels.framework"
mkdir -p "$FW/Modules/AntKernels.swiftmodule" "$FW/Headers"
cp "$ROOT/Sources/CAntKernels/include"/*.h "$FW/Headers/"
cp -R "$P/AntKernels.swiftmodule/." "$FW/Modules/AntKernels.swiftmodule/"
rm -f "$FW/Modules/AntKernels.swiftmodule"/*.private.swiftinterface "$FW/Modules/AntKernels.swiftmodule"/*.package.swiftinterface
if [ -f "$P/CAntKernels.o" ]; then libtool -static -o "$FW/AntKernels" "$P/AntKernels.o" "$P/CAntKernels.o"; else libtool -static -o "$FW/AntKernels" "$P/AntKernels.o"; fi
cat > "$FW/Info.plist" <<PLIST
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0"><dict>
<key>CFBundleExecutable</key><string>AntKernels</string>
<key>CFBundleIdentifier</key><string>com.desertant.AntKernels</string>
<key>CFBundleName</key><string>AntKernels</string>
<key>CFBundlePackageType</key><string>FMWK</string>
<key>CFBundleShortVersionString</key><string>0.0.0</string>
<key>CFBundleVersion</key><string>0.0.0</string>
</dict></plist>
PLIST
rm -rf "$OUT/AntKernels.xcframework"
xcodebuild -create-xcframework -framework "$FW" -output "$OUT/AntKernels.xcframework" >/dev/null
echo "built $OUT/AntKernels.xcframework from $(git -C "$ROOT" rev-parse --short HEAD)$(git -C "$ROOT" diff --quiet HEAD || echo +local)"
