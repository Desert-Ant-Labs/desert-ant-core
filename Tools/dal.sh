# Shared helpers for the mise tasks in mise-tasks/. Source it, don't run it:
#
#     source "$MISE_PROJECT_ROOT/Tools/dal.sh"
#
# Everything the build/test/publish tasks need to know about "which models does
# this repo have and what does each one ship" is derived here, from the
# filesystem, so adding a model is adding directories - never editing a list.
#
#   Sources/<Product>/Catalog.swift   the model exists
#   packages/<model>-node/            it ships an npm package
#   packages/<model>-kotlin/          it ships a Maven AAR
#
# shellcheck shell=bash

set -euo pipefail

DAL_ROOT="${MISE_PROJECT_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
cd "$DAL_ROOT"

# ---------------------------------------------------------------- host

# The host OS as these tasks talk about it: darwin, linux, or windows. Git Bash
# and MSYS answer `uname -s` with MINGW64_NT-10.0-26200, so no task matches on
# `uname` by hand; anything unrecognized answers linux.
dal_host_os() {
    case "$(uname -s)" in
        Darwin) echo darwin ;;
        MINGW* | MSYS* | CYGWIN*) echo windows ;;
        *) echo linux ;;
    esac
}

# Windows hands out symbolic links only to a process holding
# SeCreateSymbolicLinkPrivilege, which is what Settings > System > For
# developers > Developer Mode grants. SwiftPM needs them in two places - the
# .build/release alias, and checking out a dependency whose tree contains
# symlinks (JavaScriptKit does) - so the tasks that depend on one ask here
# first and say what is missing, rather than failing twenty lines deep in a
# libgit2 error. Always true on Linux and macOS.
dal_can_symlink() {
    local tmp ok=1
    [ "$(dal_host_os)" = windows ] || return 0
    tmp=$(mktemp -d)
    : > "$tmp/target"
    # MSYS silently copies when it cannot link, so the -L test is the real
    # answer, not ln's exit status.
    ln -s "$tmp/target" "$tmp/link" 2> /dev/null && [ -L "$tmp/link" ] && ok=0
    rm -rf "$tmp"
    return $ok
}

# ---------------------------------------------------------------- host packages

# On Linux the swift.org toolchain is a tarball: mise unpacks it, and nothing
# installs the system libraries it loads, so a fresh host dies with
# "swift-build: error while loading shared libraries: libxml2.so.2". This
# installs the packages swift.org's Linux instructions list, with apt, when one
# is missing: what the toolchain's binaries load (xml2, curl, edit, sqlite3,
# ncurses, z3, python3), what linking needs (libc6-dev, the crt objects and
# libstdc++ headers that come with g++, binutils), the dev names of what static
# Foundation autolinks (-lcurl -lxml2 -lz), tzdata for Foundation's time zones,
# and unzip for the NDK. g++ stands in for libgcc-N-dev and libstdc++-N-dev,
# whose N differs per Ubuntu release, and is the cc build:node-native compiles
# its shims with.
#
# The common path reads dpkg and never touches the network. Installing needs
# root or passwordless sudo, which a CI runner has; otherwise this prints the
# command and fails, which beats the loader's message twenty lines in. Hosts
# without apt (Amazon Linux in build:node-native-linux's image, Fedora) are
# left alone: their images ship the toolchain with its libraries.
#
# `sudo timeout`, not `timeout sudo`: apt can wedge on a bad mirror, and the
# killer must run as root to signal the root apt-get it is stopping. -k
# follows up with SIGKILL for an apt wedged past SIGTERM. Bounded attempts
# with a retry, so a bad mirror costs seconds, not the run.
dal_require_swift_packages() {
    local pkgs missing="" gold="" p attempt as_root=()
    [ "$(dal_host_os)" = linux ] || return 0
    command -v dpkg > /dev/null 2>&1 && command -v apt-get > /dev/null 2>&1 || return 0
    pkgs="binutils g++ libc6-dev libcurl4-openssl-dev libedit2 libncurses-dev libpython3-dev libsqlite3-0 libxml2-dev libz3-dev pkg-config tzdata unzip zip zlib1g-dev"
    for p in $pkgs; do
        dpkg-query -W -f='${Status}' "$p" 2> /dev/null | grep -q 'install ok installed' || missing="$missing $p"
    done
    # swiftc links with gold. Ubuntu 26.04 moved it out of binutils into
    # binutils-gold, a package the older releases do not have, so ask for the
    # linker here and for the package only once apt can say whether it exists.
    command -v ld.gold > /dev/null 2>&1 || gold=binutils-gold
    [ -n "$missing$gold" ] || return 0
    if [ "$(id -u)" != 0 ]; then
        if ! sudo -n apt-get --version > /dev/null 2>&1; then
            echo "error: the Swift toolchain needs system packages this host does not have:$missing ${gold:+(and $gold if this release packages it)}" >&2
            echo "       Install them once, as root:" >&2
            echo "         apt-get update && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends$missing $gold" >&2
            echo "       With passwordless sudo, mise run does this itself." >&2
            return 1
        fi
        as_root=(sudo)
    fi
    # tzdata asks for a time zone unless told not to; `env`, not a bare
    # assignment, because sudo strips those unless configured to keep them.
    for attempt in 1 2 3; do
        if ${as_root[@]+"${as_root[@]}"} env DEBIAN_FRONTEND=noninteractive timeout -k 10 120 apt-get update -qq; then
            # Not grep -q: it stops at the match, apt-cache dies of SIGPIPE on the
            # version table that follows, and pipefail then reads that as "no candidate".
            if [ -n "$gold" ] && apt-cache policy binutils-gold 2> /dev/null | grep 'Candidate: [0-9]' > /dev/null; then
                missing="$missing binutils-gold"
            fi
            # Only gold was wanted and this release ships it in binutils, which is installed.
            [ -n "$missing" ] || return 0
            echo "Installing the Swift toolchain's system packages (one-time):$missing" >&2
            # shellcheck disable=SC2086
            if ${as_root[@]+"${as_root[@]}"} env DEBIAN_FRONTEND=noninteractive timeout -k 10 300 apt-get install -y -qq --no-install-recommends $missing; then
                return 0
            fi
        fi
        echo "apt attempt $attempt timed out or failed; retrying" >&2
        sleep $((attempt * 10))
    done
    echo "error: apt failed after 3 attempts" >&2
    return 1
}

# ---------------------------------------------------------------- models

# Every model in the repo, lowercase, e.g. "clear emo redact".
dal_models() {
    local dir
    for dir in Sources/*/Catalog.swift; do
        [ -f "$dir" ] || continue
        basename "$(dirname "$dir")" | tr '[:upper:]' '[:lower:]'
    done | sort
}

# Whether a model ships the given platform package: dal_ships <model> node|kotlin.
# Tests the package's manifest, not the directory: CI runners keep their work
# directory between jobs, so another branch's package can leave an untracked
# directory (node_modules, build outputs) without one. settings.gradle.kts uses
# the same rule.
dal_ships() {
    case "$2" in
        node) [ -f "packages/$1-node/package.json" ] ;;
        kotlin) [ -f "packages/$1-kotlin/build.gradle.kts" ] ;;
        *) echo "error: unknown platform $2" >&2; return 2 ;;
    esac
}

# Models that ship the given platform package: dal_models_with node|kotlin.
dal_models_with() {
    local model
    for model in $(dal_models); do
        if dal_ships "$model" "$1"; then echo "$model"; fi
    done
    return 0
}

# A pure model ships hand-written ports and no native/wasm cores: its npm
# package declares `"desertant": {"pure": true}` (tongue is the first). Tasks
# that stage or test native artifacts skip these; their suites still run
# (test:node runs the package's own tests, Gradle runs the Kotlin ones).
#
# grep, not node: the release's native-build containers carry no JS toolchain,
# and a guard that quietly returns false there sends a pure model into a native
# build that cannot exist.
dal_node_pure() { # <model>
    grep -q '"pure"[[:space:]]*:[[:space:]]*true' "packages/$1-node/package.json" 2> /dev/null
}

# A model with no native core: its npm package declares
# `"desertant": {"wasmOnly": true}` (voz is the first). Voz has no `dal_*` C ABI
# to build one from - it drives Core ML directly on Apple and ONNX Runtime Web
# in a browser - so Node runs the same wasm core the browser does, with the
# caller's runtime under it. Native tasks skip these; their suites still run.
#
# grep for the same reason `dal_node_pure` greps: the native-build containers
# carry no JS toolchain.
dal_node_wasm_only() { # <model>
    grep -q '"wasmOnly"[[:space:]]*:[[:space:]]*true' "packages/$1-node/package.json" 2> /dev/null
}

# "emo" -> "Emo". The Swift product/target name, and the native library prefix.
dal_product() { echo "$(printf '%s' "${1:0:1}" | tr '[:lower:]' '[:upper:]')${1:1}"; }

# Resolve a task's model argument: a name, or "all" for every model that ships
# the given platform. Fails loudly on a typo rather than silently doing nothing.
#
#     models=$(dal_select "${usage_model:-all}" node)
dal_select() {
    local want="${1:-all}" platform="${2:-}" all
    if [ -n "$platform" ]; then all=$(dal_models_with "$platform"); else all=$(dal_models); fi
    if [ "$want" = all ]; then
        [ -n "$all" ] || { echo "error: no model ships a $platform package" >&2; return 1; }
        echo "$all"
        return 0
    fi
    grep -qx "$want" <<<"$all" || {
        echo "error: unknown model '$want'${platform:+ (models shipping $platform: $(echo $all))}" >&2
        return 1
    }
    echo "$want"
}

# ---------------------------------------------------------------- version

# THE version: every artifact in this repo ships this number. Gradle reads the
# same file (see build.gradle.kts), so it is never duplicated in a build script.
dal_version() {
    local v
    v=$(tr -d '[:space:]' < VERSION)
    [ -n "$v" ] || { echo "error: VERSION is empty" >&2; return 1; }
    echo "$v"
}

# ---------------------------------------------------------------- swift SDKs

# The toolchain's own version, which every cross-compilation SDK must match.
dal_swift_version() {
    local v
    v=$(swift --version 2>/dev/null | awk '{for (i = 1; i <= NF; i++) if ($i ~ /^[0-9]/) { print $i; exit }}')
    [ -n "$v" ] || { echo "error: could not determine the Swift version" >&2; return 1; }
    echo "$v"
}

# SwiftPM's SDK directory varies by host: ~/.swiftpm (macOS), ~/.config/swiftpm
# (Linux), %LOCALAPPDATA%/org.swift.swiftpm (Windows), plus the sandboxed macOS
# location.
dal_swift_sdk_dirs() {
    printf '%s\n' "$HOME/.swiftpm/swift-sdks" "$HOME/.config/swiftpm/swift-sdks" \
        "$HOME/Library/org.swift.swiftpm/swift-sdks" \
        "${LOCALAPPDATA:-$HOME/AppData/Local}/org.swift.swiftpm/swift-sdks"
}

# The Android ABIs to cross-compile, space-separated. The default is arm64-v8a
# alone because every machine, emulator and phone the team develops on is
# arm64. `all` means both. CI sets x86_64 for its emulator, and publish:maven
# pins both itself, since an AAR on Maven Central must carry both whatever the
# caller's environment says.
dal_android_abis() { # [override], e.g. a task's --abi flag
    local abis="${1:-${DAL_ANDROID_ABIS:-arm64-v8a}}" abi
    [ "$abis" = all ] && abis="arm64-v8a x86_64"
    for abi in $abis; do
        case "$abi" in
            arm64-v8a | x86_64) ;;
            *) echo "error: unknown Android ABI '$abi' (use arm64-v8a, x86_64, or all)" >&2; return 1 ;;
        esac
    done
    echo "$abis"
}

# The one Android NDK this repo builds with, an sdkmanager version such as
# 30.0.16248370. Every consumer reads ANDROID_NDK_VERSION: these tasks, the
# Gradle builds (the root build.gradle.kts sets every Android module's
# ndkVersion from it), and the CI NDK caches, so moving NDKs is editing that
# one file.
dal_android_ndk_version() {
    local v
    v=$(tr -d '[:space:]' < ANDROID_NDK_VERSION)
    [ -n "$v" ] || { echo "error: ANDROID_NDK_VERSION is empty" >&2; return 1; }
    echo "$v"
}

# Echo the pinned NDK's path: side by side in the Android SDK that the
# android-sdk task provisions and writes to local.properties, which installs it
# there. That is also where AGP looks for ndkVersion, so the scripts and Gradle
# share one copy. ANDROID_NDK_HOME is deliberately not consulted: on a dev
# machine it points at whatever NDK was installed last, which is how builds
# drifted onto an unpinned one. Callers export ANDROID_NDK_HOME from this,
# since Swift 6.4's SwiftPM finds its NDK there.
dal_android_ndk() {
    local version sdk ndk
    version=$(dal_android_ndk_version)
    sdk=$(sed -n 's/^sdk\.dir=//p' local.properties 2> /dev/null)
    ndk="$sdk/ndk/$version"
    if [ -z "$sdk" ] || [ "$(sed -n 's/^Pkg\.Revision *= *//p' "$ndk/source.properties" 2> /dev/null)" != "$version" ]; then
        echo "error: the Android NDK $version is not installed in ${sdk:-the Android SDK}; run 'mise run android-sdk'" >&2
        return 1
    fi
    echo "$ndk"
}

dal_has_swift_sdk() {
    local dir
    while IFS= read -r dir; do
        [ -d "$dir/$1.artifactbundle" ] && return 0
    done < <(dal_swift_sdk_dirs)
    return 1
}

# Install the WebAssembly SDK matching the toolchain if it is missing, and echo
# its name. Downloading first and installing from the local file means no
# per-version checksum has to be pinned here.
dal_wasm_sdk() {
    local version sdk tmp
    version=$(dal_swift_version)
    sdk="${WASM_SDK:-swift-$version-RELEASE_wasm}"
    if ! dal_has_swift_sdk "$sdk"; then
        echo "Installing the Swift WebAssembly SDK $version (one-time)..." >&2
        tmp=$(mktemp -d)
        # A 404 here is almost always "this Swift release has no wasm SDK yet",
        # which is a toolchain-selection problem and reads like a network error
        # if curl is left to report it.
        curl -fSL -o "$tmp/sdk.tar.gz" \
            "https://download.swift.org/swift-$version-release/wasm-sdk/swift-$version-RELEASE/$sdk.artifactbundle.tar.gz" \
            || { echo "error: no WebAssembly SDK published for Swift $version; build with a toolchain that has one" >&2; return 1; }
        swift sdk install "$tmp/sdk.tar.gz" >&2
        rm -rf "$tmp"
    fi
    echo "$sdk"
}

# ---------------------------------------------------------------- litert

# The Android LiteRT libs, used only while linking each ABI (ai.desertant:core
# owns the copies that are packaged into an app). Android is pinned on its own:
# Maven has releases PyPI (the desktop source) does not. A stamp refetches the
# libs when the version changes. Anything that links against
# Vendor/litert/lib/android-<arch> calls this first, so a fresh checkout works.
dal_vendor_litert_android() {
    local litert_version="${DAL_LITERT_ANDROID_VERSION:-2.3.2}" tmp pair
    if [ ! -f Vendor/litert/lib/android-aarch64/libLiteRt.so ] \
        || [ ! -f Vendor/litert/lib/android-x86_64/libLiteRt.so ] \
        || [ "$(cat Vendor/litert/lib/android-version 2> /dev/null)" != "$litert_version" ]; then
        echo "Fetching the LiteRT $litert_version android libs (one-time)..."
        tmp=$(mktemp -d)
        curl -fSL -o "$tmp/litert.aar" \
            "https://dl.google.com/dl/android/maven2/com/google/ai/edge/litert/litert/$litert_version/litert-$litert_version.aar"
        ( cd "$tmp" && unzip -qo litert.aar )
        for pair in arm64-v8a:aarch64 x86_64:x86_64; do
            mkdir -p "Vendor/litert/lib/android-${pair#*:}"
            cp "$tmp/jni/${pair%:*}/libLiteRt.so" "Vendor/litert/lib/android-${pair#*:}/libLiteRt.so"
        done
        echo "$litert_version" > Vendor/litert/lib/android-version
        rm -rf "$tmp"
    fi
}

# Vendor the host's LiteRT runtime into Vendor/litert/lib/<host-arch>. Apple
# hosts need nothing: the Swift SDK and the Node native both run Core ML there.
# Linux and Windows both take it from the ai-edge-litert PyPI wheel, which is
# where Google ships the prebuilt runtime; only the file names differ.
dal_vendor_litert() {
    local version="${DAL_LITERT_VERSION:-2.3.0}" arch wheel lib gpu dest tmp
    case "$(dal_host_os)" in
        darwin) return 0 ;;
        windows)
            arch=windows-x64 wheel=x86_64-pc-windows-msvc
            lib=libLiteRt.dll gpu=libLiteRtWebGpuAccelerator.dll
            ;;
        *)
            case "$(uname -m)" in
                x86_64 | amd64) arch=linux-x64 wheel=x86_64-manylinux_2_28 ;;
                aarch64 | arm64) arch=linux-arm64 wheel=aarch64-manylinux_2_28 ;;
                *) echo "error: unsupported arch $(uname -m)" >&2; return 1 ;;
            esac
            lib=libLiteRt.so gpu=libLiteRtWebGpuAccelerator.so
            ;;
    esac
    dest="Vendor/litert/lib/$arch"
    # Windows is vendored only once both halves are there: a DLL with no import
    # library links nothing. A version stamp refetches when the version changes.
    if [ -f "$dest/$lib" ] && [ "$(cat "$dest/version" 2> /dev/null)" = "$version" ]; then
        [ "$arch" != windows-x64 ] && return 0
        [ -f "$dest/LiteRt.lib" ] && return 0
    fi
    mkdir -p "$dest"
    tmp=$(mktemp -d)
    echo "Fetching ai-edge-litert $version ($arch $lib, one-time)..." >&2
    # uv resolves the wheel for the target platform without a host Python and
    # unpacks it into a throwaway dir; the runtime ships at ai_edge_litert/.
    uv pip install --python-platform "$wheel" --python-version 3.12 \
        --target "$tmp/site" --only-binary=:all: "ai-edge-litert==$version" >/dev/null
    [ -f "$tmp/site/ai_edge_litert/$lib" ] \
        || { echo "error: $lib is not in the ai-edge-litert wheel" >&2; return 1; }
    rm -f "$dest/$gpu" "$dest/LiteRt.lib"   # no sibling or import library from another version
    cp "$tmp/site/ai_edge_litert/$lib" "$dest/"
    # GPU models also want the WebGPU accelerator sibling, which core's
    # LiteRTSession picks up automatically when it is next to the runtime.
    if [ -n "${DAL_GPU:-}" ] && [ -f "$tmp/site/ai_edge_litert/$gpu" ]; then
        cp "$tmp/site/ai_edge_litert/$gpu" "$dest/"
    fi
    rm -rf "$tmp"
    [ "$arch" = windows-x64 ] && dal_windows_import_lib "$dest/$lib" "$dest/LiteRt.lib"
    echo "$version" > "$dest/version"
    return 0
}

# LiteRT-LM is the C API runtime Title uses on Android, Linux, and Windows.
# Android's build:android-natives extracts it into each AAR; Linux and Windows
# stage it beside the binary, where CTitleRuntime loads it. All three use this
# archive and pin.
DAL_LITERT_LM_VERSION=0.19.1
DAL_LITERT_LM_SHA=1d430d80eaf536f696a4922270ba55eb3d112189ac198c3066d487a45e3b4d4c

# Vendor the Linux and Windows LiteRT-LM runtime. Apple needs nothing: Title
# runs on MLX there.
dal_vendor_litert_lm() {
    local version="$DAL_LITERT_LM_VERSION" arch dest bindest tmp archive host
    host=$(dal_host_os)
    [ "$host" = linux ] || [ "$host" = windows ] || return 0
    if [ "$host" = windows ]; then
        arch=windows_x86_64
        dest=Vendor/litert-lm/lib/windows-x64
        bindest=Vendor/litert-lm/bin/windows-x64
        if [ -f "$dest/litert-lm.lib" ] && [ -f "$bindest/litert-lm.dll" ] \
            && [ "$(cat "$dest/version" 2> /dev/null)" = "$version" ]; then
            return 0
        fi
    else
        case "$(uname -m)" in
            x86_64 | amd64) arch=linux_x86_64; dest=Vendor/litert-lm/lib/linux-x64 ;;
            aarch64 | arm64) arch=linux_arm64; dest=Vendor/litert-lm/lib/linux-arm64 ;;
            *) echo "error: unsupported arch $(uname -m)" >&2; return 1 ;;
        esac
        if [ -f "$dest/liblitert-lm.so" ] && [ "$(cat "$dest/version" 2> /dev/null)" = "$version" ]; then
            return 0
        fi
    fi
    mkdir -p "$dest" "Vendor/litert-lm/$version"
    [ -n "$bindest" ] && mkdir -p "$bindest"
    archive="Vendor/litert-lm/$version/litert_lm_c_api-1.0.0.zip"
    if [ ! -f "$archive" ]; then
        tmp=$(mktemp "$archive.download.XXXXXXXX")
        echo "Fetching LiteRT-LM $version ($arch runtime, one-time)..." >&2
        if ! curl -fSL --retry 3 -o "$tmp" \
            "https://github.com/google-ai-edge/LiteRT-LM/releases/download/v$version/litert_lm_c_api-1.0.0.zip" \
            || ! printf '%s  %s\n' "$DAL_LITERT_LM_SHA" "$tmp" | sha256sum -c > /dev/null; then
            rm -f "$tmp"
            return 1
        fi
        mv "$tmp" "$archive"
    fi
    printf '%s  %s\n' "$DAL_LITERT_LM_SHA" "$archive" | sha256sum -c > /dev/null
    if [ "$host" = windows ]; then
        if command -v unzip > /dev/null 2>&1; then
            unzip -qo "$archive" "lib/$arch/bin/litert-lm.dll" "lib/$arch/lib/litert-lm.lib" 'include/*' \
                -d "Vendor/litert-lm/$version"
        elif command -v 7z > /dev/null 2>&1; then
            7z x -y "-oVendor/litert-lm/$version" "$archive" \
                "lib/$arch/bin/litert-lm.dll" "lib/$arch/lib/litert-lm.lib" 'include/*' > /dev/null
        else
            echo "error: unzip or 7z is required to unpack LiteRT-LM" >&2
            return 1
        fi
        cp "Vendor/litert-lm/$version/lib/$arch/bin/litert-lm.dll" "$bindest/litert-lm.dll"
        cp "Vendor/litert-lm/$version/lib/$arch/lib/litert-lm.lib" "$dest/litert-lm.lib"
    else
        unzip -qo "$archive" "lib/$arch/liblitert-lm.so" 'include/*' -d "Vendor/litert-lm/$version"
        cp "Vendor/litert-lm/$version/lib/$arch/liblitert-lm.so" "$dest/liblitert-lm.so"
    fi
    echo "$version" > "$dest/version"
}

# The vendored LiteRT-LM runtime directory for this host (empty on Apple).
dal_litert_lm_dir() {
    case "$(dal_host_os)" in
        windows) echo "Vendor/litert-lm/bin/windows-x64" ;;
        linux)
            case "$(uname -m)" in
                x86_64 | amd64) echo "Vendor/litert-lm/lib/linux-x64" ;;
                aarch64 | arm64) echo "Vendor/litert-lm/lib/linux-arm64" ;;
                *) return 1 ;;
            esac
            ;;
        *) return 0 ;;
    esac
}

# Windows only: link.exe cannot link against a bare DLL, so synthesize the
# import library from the DLL's own export table. llvm-readobj and llvm-lib both
# ship in the Swift toolchain, which keeps this off an MSVC developer prompt.
# The LIBRARY line
# pins the loader to the vendored DLL's name.
dal_windows_import_lib() { # <dll> <out.lib>
    local dll="$1" out="$2" tmp names
    command -v llvm-readobj > /dev/null 2>&1 && command -v llvm-lib > /dev/null 2>&1 \
        || { echo "error: llvm-readobj and llvm-lib (Swift toolchain) are not on PATH" >&2; return 1; }
    names=$(llvm-readobj --coff-exports "$dll" | sed -n 's/^  Name: //p')
    [ -n "$names" ] || { echo "error: no exports found in $(basename "$dll")" >&2; return 1; }
    tmp=$(mktemp -d)
    local def="$tmp/$(basename "${out%.lib}").def"
    { echo "LIBRARY $(basename "$dll")"; echo EXPORTS; echo "$names"; } > "$def"
    # llvm-lib is a native tool: it cannot read Git Bash's /c/... paths.
    llvm-lib "/def:$(cygpath -w "$def")" /machine:x64 \
        "/out:$(cygpath -w "$out")" /nologo > /dev/null
    rm -rf "$tmp"
    echo "Generated $(basename "$out") ($(echo "$names" | wc -l | tr -d ' ') exports)" >&2
}

# The vendored LiteRT directory for this host (empty on Apple).
dal_litert_dir() {
    case "$(dal_host_os)" in
        darwin) return 0 ;;
        windows) echo "Vendor/litert/lib/windows-x64" ;;
        *)
            case "$(uname -m)" in
                x86_64 | amd64) echo "Vendor/litert/lib/linux-x64" ;;
                *) echo "Vendor/litert/lib/linux-arm64" ;;
            esac
            ;;
    esac
}

# The flags that put the vendored LiteRT on the link line, as a bash array:
#
#     eval "$(dal_litert_link_flags)"   # sets litert_flags
#
# The search-path spelling is the one thing every host disagrees on: -L for ld,
# /LIBPATH: for link.exe, and nothing at all on Apple.
dal_litert_link_flags() {
    local dir
    dir=$(dal_litert_dir)
    if [ -z "$dir" ]; then
        echo "litert_flags=()"
    elif [ "$(dal_host_os)" = windows ]; then
        echo "litert_flags=(-Xlinker \"/LIBPATH:$dir\")"
    else
        echo "litert_flags=(-Xlinker \"-L$dir\")"
    fi
}

# ----------------------------------------------------------- onnxruntime

# The ONNX Runtime version vendored below. The headers in the COnnxRuntime
# package (see Package.swift) came out of this same release, so moving one
# without the other is how the shim starts compiling against an API table the
# DLL does not have.
DAL_ORT_VERSION=1.23.0

# Windows only. Linux and Android have LiteRT and need no second runtime; Apple
# has Core ML. This exists because the NPU execution providers are Windows-only.
dal_onnxruntime_dir() {
    [ "$(dal_host_os)" = windows ] || return 0
    echo "Vendor/onnxruntime/lib/windows-x64"
}

# Vendor ONNX Runtime into Vendor/onnxruntime/lib/windows-x64.
#
# The DirectML build, not the stock one, and that is the whole point: the plain
# GitHub release carries no GPU execution provider, and on this hardware the GPU
# is what makes the models fast. Measured on a Radeon 8060S, Voz end to end runs
# at 366x real time on DirectML against 38.7x on the CPU provider, on the same
# float16 weights and with a character-identical transcript.
#
# It comes from the PyPI wheel because that is the only place the DirectML build
# is published; the wheel ships no import library, so one is synthesized from the
# DLL's export table exactly as the LiteRT path does.
dal_vendor_onnxruntime() {
    local dest tmp url
    dest=$(dal_onnxruntime_dir)
    [ -n "$dest" ] || return 0
    [ -f "$dest/onnxruntime.dll" ] && [ -f "$dest/onnxruntime.lib" ] \
        && [ -f "$dest/DirectML.dll" ] && [ -f "$dest/ThirdPartyNotices.txt" ] && return 0

    mkdir -p "$dest"
    echo "Fetching ONNX Runtime $DAL_ORT_VERSION (DirectML, windows-x64, one-time)..." >&2
    tmp=$(mktemp -d)
    python -m pip download --quiet --no-deps --only-binary=:all: -d "$tmp" \
        "onnxruntime-directml==$DAL_ORT_VERSION" > /dev/null 2>&1 \
        || { # The wheel exists for a few Python versions only; a newer Python finds nothing.
             echo "error: no onnxruntime-directml==$DAL_ORT_VERSION wheel for $(python --version 2>&1); use a Python the wheel is built for (3.12 works)" >&2
             rm -rf "$tmp"; return 1; }
    local whl
    whl=$(find "$tmp" -name '*.whl' | head -1)
    [ -n "$whl" ] || { echo "error: no wheel downloaded" >&2; rm -rf "$tmp"; return 1; }
    # A wheel is a zip; Git Bash's tar is GNU tar and does not read zips, and
    # PowerShell wants the extension to say so.
    cp "$whl" "$tmp/ort.zip"
    powershell -NoProfile -Command \
        "Expand-Archive -Path '$(cygpath -w "$tmp/ort.zip")' -DestinationPath '$(cygpath -w "$tmp/x")' -Force" \
        > /dev/null || { echo "error: could not unpack the wheel" >&2; rm -rf "$tmp"; return 1; }

    local capi="$tmp/x/onnxruntime/capi"
    [ -f "$capi/onnxruntime.dll" ] && [ -f "$capi/DirectML.dll" ] \
        || { echo "error: onnxruntime.dll / DirectML.dll are not in the wheel" >&2
             rm -rf "$tmp"; return 1; }
    cp "$capi/onnxruntime.dll" "$capi/DirectML.dll" "$dest/"
    [ -f "$capi/onnxruntime_providers_shared.dll" ] \
        && cp "$capi/onnxruntime_providers_shared.dll" "$dest/"
    # The notices for the code onnxruntime.dll contains, for anything that ships the DLL.
    cp "$tmp/x/onnxruntime/ThirdPartyNotices.txt" "$dest/"
    dal_windows_import_lib "$dest/onnxruntime.dll" "$dest/onnxruntime.lib"
    rm -rf "$tmp"
}

# Copy onnxruntime.dll next to the binaries in <products-dir>.
#
# PATH is not enough for this one, unlike libLiteRt.dll. Windows searches the
# application directory and then System32 BEFORE PATH, and Windows ML ships its
# own C:\Windows\System32\onnxruntime.dll - 1.17 on a 26200 host. A PATH entry
# therefore loses to it silently, and the shim fails at
# `OrtGetApiBase()->GetApi(ORT_API_VERSION)` with "The requested API version
# [23] is not available", which reads like a build error and is not one. The
# application directory outranks System32, so staging the DLL there is what
# makes the vendored copy win.
dal_stage_onnxruntime() { # <products-dir>
    local dir src f
    src=$(dal_onnxruntime_dir)
    [ -n "$src" ] || return 0
    dir="$1"
    [ -d "$dir" ] || return 0
    # DirectML.dll travels with it: onnxruntime.dll loads it by name when the
    # GPU provider is asked for, and without it a .gpu session silently becomes
    # a CPU one.
    for f in onnxruntime.dll DirectML.dll onnxruntime_providers_shared.dll; do
        [ -f "$src/$f" ] && cp -f "$src/$f" "$dir/" 2> /dev/null
    done
    return 0
}

# Link flags for the vendored ONNX Runtime, in the same shape as
# dal_litert_link_flags:
#
#     eval "$(dal_onnxruntime_link_flags)"   # sets onnx_flags
dal_onnxruntime_link_flags() {
    local dir
    dir=$(dal_onnxruntime_dir)
    if [ -z "$dir" ]; then
        echo "onnx_flags=()"
    else
        echo "onnx_flags=(-Xlinker \"/LIBPATH:$dir\")"
    fi
}

# ---------------------------------------------------------------- bundles

# SwiftPM on Windows stages every resource bundle twice: correctly into
# <scratch>/out/Products/<config>/<Name>.bundle, and again as loose members in
# the working directory, which for these tasks is the repo root. One
# `swift build` leaves fifteen files there (Info.plist, golden.json,
# tongue_int8.bin ...), so sweep the second copy away.
#
# Deliberately narrow: a file goes only if git does not track it AND it is
# byte-identical to a member of a bundle this build produced. That makes the
# sweep idempotent (it also clears what an earlier run left) and keeps it from
# ever touching a real source file that happens to share a name.
dal_sweep_bundle_leaks() { # <scratch-path>
    local member name swept=0
    [ "$(dal_host_os)" = windows ] || return 0
    [ -d "$1" ] || return 0
    while IFS= read -r member; do
        name=$(basename "$member")
        [ -f "$name" ] || continue
        git ls-files --error-unmatch "$name" > /dev/null 2>&1 && continue
        cmp -s "$member" "$name" || continue
        rm -f "$name"
        swept=$((swept + 1))
    done < <(find "$1" -type d -name '*.bundle' -exec find {} -maxdepth 1 -type f ';' 2> /dev/null)
    [ "$swept" -gt 0 ] && echo "swept $swept stray resource-bundle file(s) from the repo root" >&2
    return 0
}

# ---------------------------------------------------------------- scratch

# Route SwiftPM's default .build to a per-task directory, via a symlink.
#
# The js plugin only works under the default scratch path (it mislocates its
# products under --scratch-path), which forces build:wasm and test:wasi onto
# the same .build. But SwiftPM keys its build database on the exact command
# line, and the two tasks invoke the plugin differently, so each run replans
# and rebuilds the other's whole graph: on a warm CI runner, build:wasm after
# test:wasi was 10+ minutes instead of 3. With .build as a symlink each task
# keeps its own real directory, and the plugin still sees the path it needs.
#
# A real .build from before this helper is adopted by the first caller rather
# than deleted, so a warm local cache survives. Callers must not run
# concurrently in one tree (they would race the symlink); build:wasm and
# test:wasi already cannot, no mise umbrella runs both, and a CI runner
# serializes its jobs. Both callers sit behind dal_can_symlink.
dal_default_scratch() { # <dir>, e.g. dal_default_scratch .build-wasm-pkg
    local real="$1"
    if [ -e .build ] && [ ! -L .build ]; then
        if [ -e "$real" ]; then rm -rf .build; else mv .build "$real"; fi
    fi
    mkdir -p "$real"
    ln -sfn "$real" .build
}

# Swift Build archives a static library with `ar rcs`, which adds and replaces
# members but never removes one: an object from a file the tree no longer has
# stays in the archive and fails the link, once another branch has built in the
# same scratch dir (the self-hosted runners check out with clean: false). When
# the set of source files differs from the last build here, drop the archives;
# the build recreates them from the cached objects in about ten seconds.
#
# A test runner from a test target this tree does not have is stale the same
# way: the js plugin runs every *-test-runner.wasm under out/Products, and one
# built on another branch fails to instantiate against this tree's host bridge.
# That check runs on every call, not behind the stamp: the failing run has
# already stamped this tree, so a re-run of the same commit would keep it.
dal_drop_stale_archives() { # <scratch>, e.g. dal_drop_stale_archives .build-wasi
    local scratch="$1" stamp="$1/.sources-stamp" key runner
    while IFS= read -r runner; do
        [ -d "Tests/$(basename "$runner" -test-runner.wasm)" ] || rm -f "$runner"
    done < <(find "$scratch/out/Products" -type f -name '*-test-runner.wasm' 2> /dev/null)
    # Package.resolved is written by the first build, so a fresh checkout has none; without
    # the `|| true`, pipefail would end the task here, silently, before that build.
    key=$({ git ls-files -co --exclude-standard -- Sources Tests; cat Package.swift; cat Package.resolved 2> /dev/null || true; } | git hash-object --stdin)
    [ "$(cat "$stamp" 2> /dev/null)" = "$key" ] && return 0
    find "$scratch/out/Products" -name '*.a' -delete 2> /dev/null || true
    mkdir -p "$scratch" && echo "$key" > "$stamp"
}

# ---------------------------------------------------------------- misc

# node/npm-style arch key for the host: x64 or arm64.
dal_arch() {
    case "$(uname -m)" in
        x86_64 | amd64) echo x64 ;;
        arm64 | aarch64) echo arm64 ;;
        *) uname -m ;;
    esac
}

# Build and start Tools/EchoServer.swift for HTTPTests, wait until it accepts,
# and register a trap that stops it however the task exits.
dal_start_echo_server() {
    local port="${1:-8199}" bin
    bin="$(mktemp -d)/echo-server"
    # Windows will not execute a PE without the extension, and swiftc writes
    # exactly the name it is given.
    [ "$(dal_host_os)" = windows ] && bin="$bin.exe"
    # Host-SDK toolchain: xcrun (Xcode) on macOS, plain swiftc on Linux. A
    # swift.org toolchain pinned for a cross build has no macOS SDK.
    if command -v xcrun > /dev/null 2>&1; then
        xcrun swiftc -O Tools/EchoServer.swift -o "$bin"
    else
        swiftc -O Tools/EchoServer.swift -o "$bin"
    fi
    # Any answer here is another process: the tests would talk to it instead,
    # and fail far from the cause.
    if curl -s -o /dev/null --max-time 2 "http://127.0.0.1:$port/"; then
        echo "error: port $port is already in use; DAL_SWIFT_ECHO_PORT or DAL_WASI_ECHO_PORT moves the task off it" >&2
        return 1
    fi
    "$bin" "$port" &
    DAL_ECHO_PID=$!
    # shellcheck disable=SC2064
    trap "kill $DAL_ECHO_PID 2>/dev/null; wait $DAL_ECHO_PID 2>/dev/null || true" EXIT
    # Ready only when the reply is our own probe echoed back, so a listener
    # that took the port in the meantime is not mistaken for this server.
    local _ probe="dal-echo-$$"
    for _ in $(seq 1 50); do
        [ "$(curl -sf --max-time 2 -X POST --data "$probe" "http://127.0.0.1:$port/echo" 2> /dev/null)" = "$probe" ] \
            && return 0
        kill -0 "$DAL_ECHO_PID" 2> /dev/null || break
        sleep 0.2
    done
    echo "error: the echo server did not start on port $port (is it already in use?)" >&2
    return 1
}
