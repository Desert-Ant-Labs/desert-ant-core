#!/bin/bash
# WEB PROTOTYPE: ant-web's builds (packages/ant-web/builds) from HEAD, the same bytes from any checkout.
#
# The Swift cores build from a copy of HEAD at one fixed path, $DAL_WASM_BUILD_DIR/src (default /tmp/dal-wasm-build),
# not from the checkout. Swift 6.4.1 puts a source path's length into the code it emits for withoutActuallyEscaping
# even under -file-prefix-map, and the module hashes follow, so the path a core builds at is part of its bytes. Two
# builds of one commit give byte-identical wasm only at the same build path. The copy builds with the dependency
# versions in Tools/web-gpu/Package.resolved, not whatever is newest, and without debug info.
#
# Tools/web-gpu/build-web.sh [<build>:<product> ...]   default: VozWeb, ClipsWeb, TitleWeb and ModeratorWeb, each
#                                                       in both builds (relaxed and simd128), which is what ships
# Needs WASI_SYSROOT (kernels.lock.json) and node. Checks the cores (test/cores.test.mjs) and prints each sha256.
# The default list fails unless every model has a core in both builds: a browser without relaxed SIMD runs every model.
set -euo pipefail
repo=$(cd "$(dirname "$0")/../.." && pwd)
dir=${DAL_WASM_BUILD_DIR:-/tmp/dal-wasm-build}
src=$dir/src out=$dir/out
SWIFT=${SWIFT:-$HOME/Library/Developer/Toolchains/swift-6.4.1-RELEASE.xctoolchain/usr/bin/swift}
SDK=${DAL_WASM_SDK:-swift-6.4.1-RELEASE_wasm}
specs=("$@") all=()
if [ ${#specs[@]} -eq 0 ]; then
  all=(--all)
  for build in relaxed simd128; do
    for product in VozWeb ClipsWeb TitleWeb ModeratorWeb AlignWeb ClearWeb EarWeb EmoWeb EyeWeb FaceWeb GistWeb GrooveWeb RedactWeb ShapesWeb ToxicWeb UhmWeb WhoWeb; do
      specs+=("$build:$product")
    done
  done
fi

# HEAD is what gets built: uncommitted changes would ship under a commit that doesn't have them.
if ! git -C "$repo" diff --quiet HEAD --; then
  echo "build-web.sh builds HEAD, and the checkout has uncommitted changes: commit or stash them first" >&2
  exit 1
fi
rev=$(git -C "$repo" rev-parse HEAD)

# The copy keeps its .build between runs, so a rebuild at the same path is incremental.
mkdir -p "$src"
find "$src" -mindepth 1 -maxdepth 1 ! -name .build -exec rm -rf {} +
git -C "$repo" archive "$rev" | tar -x -C "$src"
cp "$repo/Tools/web-gpu/Package.resolved" "$src/Package.resolved"
rm -rf "$out"; mkdir -p "$out/cores" "$out/antpar"

(cd "$src" && source Tools/dal.sh && dal_vendor_antkernels wasm32 && cp Vendor/antkernels/wasm32/wasm/antpar-*.wasm "$out/antpar/")
for spec in "${specs[@]}"; do
  build=${spec%%:*} product=${spec#*:}
  echo "== $product ($build) =="
  (cd "$src" && DAL_WASM_BUILD=1 DAL_WASM_SIMD=$build "$SWIFT" package --force-resolved-versions -debug-info-format none \
    -Xswiftc -Osize --swift-sdk "$SDK" --allow-writing-to-package-directory --allow-writing-to-directory "$out" \
    js --product "$product" -c release --no-optimize --output "$out/cores/$product-$build")
done

(cd "$repo/packages/ant-web" && node scripts/builds.mjs "$out/cores" "$out/antpar" ${all[@]+"${all[@]}"})
# Fails the build when a core links ICU or voz.wasm grows past its brotli budget.
(cd "$repo/packages/ant-web" && node --test test/cores.test.mjs > /dev/null) || {
  echo "build-web.sh: packages/ant-web/test/cores.test.mjs failed on these builds" >&2; exit 1; }
echo "built $rev at $src"
(cd "$repo/packages/ant-web/builds" && shasum -a 256 */*)
