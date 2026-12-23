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

# Whether this Windows build is for arm64: on an arm64 Windows machine (Git Bash
# reports the native architecture in PROCESSOR_ARCHITECTURE, or in
# PROCESSOR_ARCHITEW6432 when it runs emulated), or for a cross-build that sets
# DAL_WINDOWS_ARM64=1, as Package.swift reads it.
dal_windows_arm64() {
    [ "$(dal_host_os)" = windows ] || return 1
    [ -n "${DAL_WINDOWS_ARM64:-}" ] && return 0
    [ "${PROCESSOR_ARCHITEW6432:-${PROCESSOR_ARCHITECTURE:-}}" = ARM64 ]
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
    if [ "$(dal_host_os)" = darwin ]; then
        dal_prune_stale_swiftpm_binary_cache
    elif [ "$(dal_host_os)" = linux ]; then
        case "$(dal_arch)" in
            arm64) dal_vendor_antkernels linux-arm64 ;;
            *)     dal_vendor_antkernels linux-x86_64 ;;
        esac
    fi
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
# The open-weight LLMs ship as one package, llm, which has no Catalog.swift:
# its models are Sources/LLM/LLMCatalog.swift's.
dal_models_with() {
    local model
    for model in $(dal_models); do
        if dal_ships "$model" "$1"; then echo "$model"; fi
    done
    if [ "$1" = kotlin ] && dal_ships llm kotlin; then echo llm; fi
    return 0
}

dal_kotlin_unit_test_tasks() {
    local model package
    for model in "$@"; do
        package="packages/$model-kotlin"
        [ -d "$package/src/test" ] || continue
        if [ -f "$package/src/main/AndroidManifest.xml" ]; then
            echo ":$model:testDebugUnitTest"
        else
            echo ":$model:test"
        fi
    done
}

# A pure model needs no inference runtime: its npm package declares
# `"desertant": {"pure": true}` (tongue is the first), builds itself with its
# own script, and has no native core. Its wasm core holds the model on the base
# core alone, staged beside the package's own build by dal_wasm_dist. Tasks
# that stage or test native artifacts skip these; their suites still run
# (test:node runs the package's own tests).
#
# grep, not node: the release's native-build containers carry no JS toolchain,
# and a guard that quietly returns false there sends a pure model into a native
# build that cannot exist.
dal_node_pure() { # <model>
    grep -q '"pure"[[:space:]]*:[[:space:]]*true' "packages/$1-node/package.json" 2> /dev/null
}

# Where build:wasm stages a model's wasm core. A pure model's dist/ is its own
# build's output, so its core goes in a folder of its own inside it.
dal_wasm_dist() { # <model>
    if dal_node_pure "$1"; then echo "packages/$1-node/dist/core"; else echo "packages/$1-node/dist"; fi
}

# A model with no native core: its npm package declares
# `"desertant": {"wasmOnly": true}` (voz is the first). Voz has no `dal_*` C ABI
# to build one from: its package runs in the browser only, on the Ant Kernels'
# wasm build in @desert-ant-labs/ant-web. Native tasks skip these; their suites
# still run.
#
# grep for the same reason `dal_node_pure` greps: the native-build containers
# carry no JS toolchain.
dal_node_wasm_only() { # <model>
    grep -q '"wasmOnly"[[:space:]]*:[[:space:]]*true' "packages/$1-node/package.json" 2> /dev/null
}

# "emo" -> "Emo". The Swift product/target name, and the native library prefix.
dal_product() {
    case "$1" in
        llm) echo LLM ;;
        *) echo "$(printf '%s' "${1:0:1}" | tr '[:lower:]' '[:upper:]')${1:1}" ;;
    esac
}

# A model whose browser core runs on the Ant Kernels: its wasm entry has a body
# only under DAL_WASM_ANT (Package.swift), so build:wasm builds it with the
# kernels, once per instruction set in dal_wasm_ant_builds.
dal_web_ant() { grep -qs 'DAL_WASM_ANT' "Sources/$1/Web/main.swift"; }

# The Ant Kernels' wasm builds, as DAL_WASM_SIMD names them: relaxed SIMD for the
# browsers that have it, SIMD128 for the rest. The page picks one at load.
dal_wasm_ant_builds() { echo "relaxed simd128"; }

# Stages the precompiled web kernel threads' modules (antpar-relaxed.wasm and
# antpar-simd128.wasm) from the pinned wasm32 AntKernels release archive into
# .build-antpar/out.
dal_antpar() {
    local dir=.build-antpar
    dal_vendor_antkernels wasm32 || exit 1
    mkdir -p "$dir/out" || exit 1
    cp Vendor/antkernels/wasm32/wasm/antpar-relaxed.wasm \
       Vendor/antkernels/wasm32/wasm/antpar-simd128.wasm \
       "$dir/out/" || exit 1
}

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
# SwiftPM's job count for the Android cross-compiles: DAL_SWIFT_JOBS when set (CI
# caps it so the builds fit the runner's memory beside Gradle), else SwiftPM's
# default of one job per CPU. Prints the count, or nothing for the default.
dal_swift_jobs() {
    [ -n "${DAL_SWIFT_JOBS:-}" ] || return 0
    case "$DAL_SWIFT_JOBS" in
        *[!0-9]* | 0*) echo "error: DAL_SWIFT_JOBS takes a job count above 0, not '$DAL_SWIFT_JOBS'" >&2; return 1 ;;
    esac
    echo "$DAL_SWIFT_JOBS"
}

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

# The working tree as git sees it, tracked changes and untracked files alike
# (ignored files, such as the scratch paths, are left out).
dal_tree_state() {
    git status --porcelain=v1 --untracked-files=all 2> /dev/null || true
}

# Fail if a build or test run changed the tree since `dal_tree_state` gave
# <before>. A run must never rewrite a source file: on Windows, SwiftPM once
# copied a test resource named README.md over the repo's own README. An
# untracked file the run removed, such as an older run's stray copy that the
# sweep took away, is no change worth failing on.
dal_require_tree_unchanged() { # <before>
    local added
    added=$(comm -13 <(printf '%s\n' "$1" | sort) <(dal_tree_state | sort))
    [ -z "$added" ] && return 0
    echo "error: this run changed the working tree:" >&2
    printf '%s\n' "$added" | sed 's/^/  /' >&2
    return 1
}

# The selection cache an app on this machine keeps under the user's caches directory: RuntimeSelect.directory of
# Foundation's cachesDirectory, as Core ML selection and Voz use by default.
dal_home_selection_dir() {
    case "$(dal_host_os)" in
        darwin) echo "$HOME/Library/Caches/desertant/selection" ;;
        windows)
            local local_app=${LOCALAPPDATA:-$HOME/AppData/Local}
            command -v cygpath > /dev/null && local_app=$(cygpath -u "$local_app")
            echo "$local_app/desertant/selection" ;;
        *) echo "${XDG_CACHE_HOME:-$HOME/.cache}/desertant/selection" ;;
    esac
}

# Fail if a test run wrote to the home selection cache since <marker> (a file made before the run): tests select
# through their own directories (DAL_SELECTION_DIR for the run, and .isolatedSelection per test), so a self-test result
# a test kept never reaches the app on this machine, and none the app kept reaches a test.
dal_require_home_selection_untouched() { # <marker>
    local dir changed
    dir=$(dal_home_selection_dir)
    [ -d "$dir" ] || return 0
    changed=$(find "$dir" -newer "$1" 2> /dev/null | grep -vx "$dir" || true)
    [ -z "$changed" ] && return 0
    echo "error: this run wrote to the selection cache under the home directory ($dir):" >&2
    printf '%s\n' "$changed" | sed 's/^/  /' >&2
    return 1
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
#
# Module files go too. A branch whose wasm build has the Ant Kernels (DAL_WASM_SIMD) leaves AntKernels.swiftmodule
# in out/Products, and a branch without them then finds it: `#if canImport(AntKernels)` holds, and the test that
# imports CAntKernels fails with "missing required module". The build re-emits the modules this tree builds.
dal_drop_stale_archives() { # <scratch>, e.g. dal_drop_stale_archives .build-wasi
    local scratch="$1" stamp="$1/.sources-stamp" key runner
    while IFS= read -r runner; do
        [ -d "Tests/$(basename "$runner" -test-runner.wasm)" ] || rm -f "$runner"
    done < <(find "$scratch/out/Products" -type f -name '*-test-runner.wasm' 2> /dev/null)
    # Package.resolved is written by the first build, so a fresh checkout has none; without
    # the `|| true`, pipefail would end the task here, silently, before that build.
    key=$({ git ls-files -co --exclude-standard -- Sources Tests; cat Package.swift; cat Package.resolved 2> /dev/null || true
            echo "DAL_WASM_SIMD=${DAL_WASM_SIMD:-}"; } | git hash-object --stdin)
    [ "$(cat "$stamp" 2> /dev/null)" = "$key" ] && return 0
    find "$scratch/out/Products" -name '*.a' -delete 2> /dev/null || true
    find "$scratch/out/Products" -name '*.swiftmodule' -prune -exec rm -rf {} + 2> /dev/null || true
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
# export its port as DAL_ECHO_PORT, and register a trap that stops it however
# the task exits. Port 0 (the default) lets the OS pick a free one, so test runs
# on one host, CI's and anyone's beside it, never collide; a fixed port stays
# for whoever needs one.
dal_start_echo_server() {
    local port="${1:-0}" dir bin port_file
    dir="$(mktemp -d)"
    bin="$dir/echo-server"
    port_file="$dir/port"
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
    # Any answer on a fixed port is another process: the tests would talk to it
    # instead, and fail far from the cause.
    if [ "$port" != 0 ] && curl -s -o /dev/null --max-time 2 "http://127.0.0.1:$port/"; then
        echo "error: port $port is already in use; leave DAL_SWIFT_ECHO_PORT or DAL_WASI_ECHO_PORT unset for a free one" >&2
        return 1
    fi
    "$bin" "$port" "$port_file" &
    DAL_ECHO_PID=$!
    # shellcheck disable=SC2064
    trap "kill $DAL_ECHO_PID 2>/dev/null; wait $DAL_ECHO_PID 2>/dev/null || true" EXIT
    # Ready only when the reply is our own probe echoed back, so a listener
    # that took the port in the meantime is not mistaken for this server.
    local _ probe="dal-echo-$$"
    for _ in $(seq 1 50); do
        if [ -s "$port_file" ]; then
            port=$(tr -d '\r\n' < "$port_file")
            if [ "$(curl -sf --max-time 2 -X POST --data "$probe" "http://127.0.0.1:$port/echo" 2> /dev/null)" = "$probe" ]; then
                export DAL_ECHO_PORT="$port"
                return 0
            fi
        fi
        kill -0 "$DAL_ECHO_PID" 2> /dev/null || break
        sleep 0.2
    done
    echo "error: the echo server did not start (port ${port})" >&2
    return 1
}

# ------------------------------------------------------- precompiled kernels

# Downloads and SHA-256-verifies a precompiled AntKernels static library archive
# from the public binary release host pinned in kernels.lock.json into
# Vendor/antkernels/<target>/. Idempotent: skips when the stamp matches.
dal_vendor_antkernels() { # <linux-x86_64|linux-arm64|android-arm64-v8a|android-x86_64|wasm32|windows-x64|windows-arm64>
    local target="$1"
    local root="${MISE_PROJECT_ROOT:-$PWD}"
    local lock="$root/kernels.lock.json"
    [ -f "$lock" ] || { echo "error: missing $lock" >&2; return 1; }

    if [ "$(dal_host_os)" = windows ]; then
        case "$target" in
            windows-*)
                local ps=powershell
                command -v pwsh > /dev/null 2>&1 && ps=pwsh
                "$ps" -NoProfile -ExecutionPolicy Bypass -File "$root/Tools/vendor-antkernels.ps1" -Target "$target"
                return $?
                ;;
        esac
    fi

    local ext="tar.gz"
    case "$target" in
        windows-*) ext="zip" ;;
    esac
    local name="antkernels-${target}.${ext}"
    local meta url sha
    if command -v python3 > /dev/null 2>&1; then
        meta=$(python3 -c 'import json,sys; a=json.load(open(sys.argv[1]))["artifacts"][sys.argv[2]]; print(a["url"]); print(a["sha256"])' "$lock" "$name")
    elif command -v python > /dev/null 2>&1; then
        meta=$(python -c 'import json,sys; a=json.load(open(sys.argv[1]))["artifacts"][sys.argv[2]]; print(a["url"]); print(a["sha256"])' "$lock" "$name")
    else
        meta=$(node -e 'const fs=require("fs"); const a=JSON.parse(fs.readFileSync(process.argv[1],"utf8")).artifacts[process.argv[2]]; console.log(a.url); console.log(a.sha256);' "$lock" "$name")
    fi
    url=$(printf '%s\n' "$meta" | sed -n '1p')
    sha=$(printf '%s\n' "$meta" | sed -n '2p')
    [ -n "$url" ] && [ -n "$sha" ] || { echo "error: $name not found in $lock" >&2; return 1; }

    local dest="$root/Vendor/antkernels/$target"
    local stamp="$dest/.sha256"
    if [ -f "$stamp" ] && [ "$(cat "$stamp")" = "$sha" ] && [ -d "$dest/lib" ]; then
        return 0
    fi

    echo "Vendoring $name from $url..." >&2
    local tmp
    tmp=$(mktemp -d)
    local archive="$tmp/$name"
    if ! curl -fsSL --retry 3 --retry-delay 2 "$url" -o "$archive"; then
        rm -rf "$tmp"
        echo "error: failed to download $url" >&2
        return 1
    fi
    local actual
    if command -v sha256sum > /dev/null 2>&1; then
        actual=$(sha256sum "$archive" | awk '{print $1}')
    else
        actual=$(shasum -a 256 "$archive" | awk '{print $1}')
    fi
    if [ "$actual" != "$sha" ]; then
        rm -rf "$tmp"
        echo "error: SHA-256 mismatch for $name (got $actual, expected $sha)" >&2
        return 1
    fi

    rm -rf "$dest"
    mkdir -p "$dest"
    if [ "$ext" = "zip" ]; then
        unzip -q "$archive" -d "$dest"
    else
        tar -xzf "$archive" -C "$dest"
    fi
    printf '%s\n' "$sha" > "$stamp"
    rm -rf "$tmp"
}

# Drops a stale cached AntKernels.xcframework.zip from SwiftPM's global artifact
# cache and local scratch dirs when its SHA-256 differs from Package.swift (e.g.
# on a persistent macOS runner after a re-published tag).
dal_prune_stale_swiftpm_binary_cache() {
    local root="${MISE_PROJECT_ROOT:-$PWD}"
    local pkg="$root/Package.swift"
    [ -f "$pkg" ] || return 0
    local expected
    expected=$(sed -nE 's/^[[:space:]]*let[[:space:]]+antKernelsXCFrameworkChecksum[[:space:]]*=[[:space:]]*"([0-9a-f]{64})".*/\1/p' "$pkg" | head -n 1)
    [ -n "$expected" ] || return 0

    local cache_dir="$HOME/Library/Caches/org.swift.swiftpm/artifacts"
    if [ -d "$cache_dir" ]; then
        local f actual
        while IFS= read -r f; do
            actual=$(shasum -a 256 "$f" | awk '{print $1}')
            if [ "$actual" != "$expected" ]; then
                rm -f "$f"
            fi
        done < <(find "$cache_dir" -maxdepth 1 -type f -name '*AntKernels_xcframework_zip' 2> /dev/null)
    fi

    local state dir
    while IFS= read -r state; do
        if grep -q '"AntKernels"' "$state" 2> /dev/null && ! grep -q "\"$expected\"" "$state" 2> /dev/null; then
            dir=$(dirname "$state")
            rm -rf "$state" "$dir/artifacts" "$dir/out"
        fi
    done < <(find "$root" -maxdepth 3 -path "$root/.build*/*workspace-state.json" -type f 2> /dev/null)
}
