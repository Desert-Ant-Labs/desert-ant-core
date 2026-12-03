# Android SDK verification

This is the maintainer runbook for building the Android SDKs, inspecting their native payloads, running the compatibility gates, and comparing size changes. It records what those checks establish and where device validation is still required. For choosing between plain JVM, Robolectric and instrumented tests, see [Android testing](android-testing.md).

## Unicode contract

Android text preprocessing uses the device's normalization and regex implementations. Swift casing, scalar properties and feature extraction remain in Swift. The SDK supports API 24 and does not bundle Foundation's ICU data or depend on Android's private ICU libraries. Voz's word comparison uses Android's default Unicode case folding, which preserves distinctions between accented words while matching forms such as STRASSE and straße.

## Run locally

Build both shipping architectures and inspect the release AAR payload:

```sh
mise run build:android --abi all
```

The build writes `.build/android-compat/artifacts.json`. It checks each requested ABI in every selected model's release AAR, including ICU data embedded in stripped binaries. A missing AAR or ABI fails. Every ELF LOAD segment must have at least 16 KB alignment and page-congruent file and virtual offsets. For a deliberately recorded pre-change baseline, run `python3 Tools/android/artifacts.py --baseline --output .build/android-compat/baseline.json` after building the baseline source. Baseline mode records violations; it is never used as a CI acceptance gate.

Stage the non-shipping harness for the connected device's ABI, then execute the focused suite:

```sh
mise run test:android --stage-only --abi arm64-v8a
mise run test:android --unicode --no-stage --serial DEVICE_SERIAL
```

The first command targets API 24 regardless of the connected device's version. The second builds the test APK and selects exactly one device. It retains each library's isolated instrumentation result, model test results, runtime ICU/Unicode versions, pinned model revisions and logcat under `.build/android-compat/results/`.

To run the identical APK on another device without rebuilding:

```sh
python3 Tools/android/compatibility.py run --serial DEVICE_SERIAL
```

The compatibility APK explicitly targets API 37. Preparation reads its target from the built APK with aapt2 and fails if it differs. It also checks the packaged test harnesses' versioned Bionic imports against the pinned NDK's minimum-API stubs. An old harness requiring newer libc symbols fails before runtime testing. The prepared bundle contains the APK, its SHA-256, target SDK, harness checks, build metadata and the artifact-size report. CI prepares it once, then installs it unchanged on APIs 24 and 37. Set `HF_TOKEN`, `DAL_HF_REPO_SUFFIX` and `DAL_LICENSE_ENDPOINT` as required for the pinned weights and test environment. Missing downloads or credentials fail the run. No model-backed test is silently skipped.

## Native size and runtime guard

Shipping Swift libraries use `--pack-dyn-relocs=android` (APS2), supported from API 23. Do not substitute RELR: it requires a newer Android API than our floor. The release AAR check requires packed payloads and matching dynamic tags in every model library, permits separate PLT relocations, and rejects ordinary dynamic relocations or RELR. Core's prebuilt LiteRT libraries are inspected for size and alignment without enforcing APS2. Title's prebuilt `liblitert-lm.so` also passes the relocation gate. Its upstream build has no local linker map, so only Title's locally linked JNI library gets archive and module attribution.

`build:android-natives` writes an LLD map and build metadata per model and ABI under `.build-android/reports/`. Gradle declares these reports as native-build outputs. The report records Swift, NDK, Android API and LiteRT pins and hashes both the map and the stripped library. Artifact inspection rejects missing reports or hashes that do not match the library inside the AAR.

`.build/android-compat/artifacts.json` includes per-library relocation bytes, AAR compressed bytes, archive contributions and module contributions. Its sibling `artifacts.md` is the size summary shown in CI. Contributions count retained input sections, excluding debug tables and zero-filled BSS; alignment, ELF headers and linker-generated sections mean they are not an exact partition of the stripped file. The reviewed per-model archive lists in `Tools/android/runtime-archives.json` reject new static runtime archives, including full Foundation. A deliberate dependency or toolchain change needs a reviewed list update. Never regenerate the lists automatically in CI.

CI adds the native size report to the job summary only when the recorded workflow run, attempt, job and commit match the current job. This keeps a previous run's report off the summary if setup fails on a persistent runner.

Capture a before-and-after measurement with the same pins and manifest:

1. Before changing the linker, build both ABIs with map generation enabled and run `python3 Tools/android/artifacts.py --baseline --output .build/android-runtime-size/before/artifacts.json`. Save the release AARs and `.build-android/reports/` alongside that report before another build replaces them. Baseline mode records violations and is never an acceptance gate.
2. Enable packing, rebuild both ABIs and run `python3 Tools/android/artifacts.py --output .build/android-runtime-size/after/artifacts.json`.
3. Run `python3 Tools/android/compare_sizes.py .build/android-runtime-size/before/artifacts.json .build/android-runtime-size/after/artifacts.json --output .build/android-runtime-size/comparison.json`. It requires identical library sets, manifest, tool pins and retained archive/module contributions, byte-identical prebuilt runtimes, a passing candidate report, and a smaller file for every locally linked model library. It also writes a Markdown comparison.

AAR compressed bytes are a packaging measurement, not a prediction of Play download size. Compare otherwise identical consumer APKs separately for app-level size changes. Runtime compatibility uses the existing shipping-library load tests and inference suites, with no additional emulator matrix. The Python tooling fixtures run once during `test:android-prepare`; run them alone with `python3 -m unittest discover -s Tools/android -p 'test_*.py'`.

## Acceptance

- Primitive fixtures check ordinary normalization, Swift casing/categories, regex, whitespace, supplementary characters, combining marks, invisible characters, emoji and locale independence. Worker-thread tests include long text, embedded NUL and malformed UTF-16 at the Kotlin boundary. NUL must not truncate input; malformed UTF-16 follows Kotlin's UTF-8 encoding repair consistently.
- Tongue replays the same normalization, hashing, routing and detection vectors on the desktop JVM and on Android's runtime.
- Gist and Toxic token IDs use the existing training-reference oracles. Gist's lexical features use its existing feature oracle. Emo's fixed feature snapshot captures the unchanged Swift reference with fixed hash parameters; it is a regression baseline, not a training-accuracy measurement. Explicit recapture is available through `Tools/android/capture_emo.py` and is never part of a test run.
- Redact replays the full deterministic reference corpus with the same enabled recognizers as the Swift suite. Model-backed tests additionally require expected sensitive text, correct UTF-16 positions, no leakage of the checked email and exact restoration.
- Public model tests require the established emoji/topic/toxicity expectations, finite bounded scores, empty-input behavior and consistent handling of repaired inputs. Floating-point inference outputs need not be bit-identical across Android versions.
- New-character differences require a specific fixture naming the operation, input, Unicode-version boundary and exact outputs. The current exception is NFKC for U+1E030, assigned in Unicode 15. There is no blanket exception for non-ASCII text.

## R8 and the minified consumer

The SDKs are libraries and are not minified when built (`isMinifyEnabled = false`). What reaches an app's R8 is `kotlin/consumer-rules.pro`, packaged as `proguard.txt` in `ai.desertant:core`. The Swift natives bind to Kotlin by name, through lookups R8 cannot see, so a rule that is missing or too narrow passes every build and fails on a device. The two things looked up by name are the `Java_ai_desertant_<model>_<Model>Native_*` exports, resolved against each model's bridge class and its native methods, and `ai.desertant.DesertAntNative`, which `Sources/HostBridge/JNI.swift` finds with `FindClass` and `GetStaticMethodID`. Its optional lookups clear a missing method and carry on, so a removed callback stops downloads, licensing or logging without a crash.

`check:android-consumer` therefore builds `androidconsumer/app` as a minified release (`:app:assembleRelease`, R8 full mode, resource shrinking) on the SDK compiler. The only rules besides the SDKs' own are `proguard-fixture.pro`, which keeps the fixture's callers so that what survives of the SDKs is what their rules and reachability keep. The default `proguard-android-optimize.txt` is left out on purpose: it has its own `native <methods>` rule that would hide a gap in ours. Two checks then read the result:

- `Tools/android/r8_check.py APK` reads the shipped dex and native libraries. Every `Java_ai_desertant_*` export must have its class and method in the dex under the same name, and every callback `JNI.swift` looks up on `DesertAntNative` must survive with the signature it asks for. The one exception is `audioDecode`, listed in `HOST_NOT_IMPLEMENTED` because the Android host does not implement it, so a new lookup that nothing provides fails the check, as does a callback that loses its `@JvmStatic`. It reports what is missing, and fails on an APK with no exports so an empty check cannot pass. Its unit tests run with the other `Tools/android` tests.
- `--stage-handshake --handshake-abi <abi>` builds that APK for the lane's ABI alone and stages it, so the static check and the emulator run read the same file. `consumer.py run` installs it, on APIs 24 and 37 in full runs, and runs `am instrument -w -r ai.desertant.consumer/.SmokeInstrumentation`. That creates every model (loading its library, checking its version, calling `create`), asks each whether it is downloaded and runs Tongue offline. `consumer.py` compares the names the app reports with the models the build was given (`models`, staged next to the APK), so a model missing from `Smoke.kt` fails the run. It cannot reach the host callbacks native code makes while downloading, which is why the static check exists. The app instruments itself because a separate test APK needs classes R8 removed from the app.

To see the checks fail, empty `kotlin/consumer-rules.pro` or drop one rule, run `mise run check:android-consumer`, and read `r8_check.py`'s output. Without the `DesertAntNative` rule the app crashes in native code at the first model. Without the natives rule the class names change, and a model reports a version mismatch with "native library (version unavailable)" because the SDK maps the link error to that message.

Run the same build by hand with `./gradlew -p androidconsumer :app:assembleRelease` (with the properties `check:android-consumer` passes), then `./gradlew -p androidconsumer :app:analyzeReleaseR8Config` for AGP's keep rule report, `app/build/reports/r8/r8-config-analyzer-release.html`. The mapping, `seeds.txt` and `usage.txt` are in `app/build/outputs/mapping/release`. In `seeds.txt`, the only SDK classes a rule holds are the 14 native bridge classes with their six methods each, and `DesertAntNative` with its 15 static methods.

## CI and limits

The [Android testing guide](android-testing.md) explains the split between plain
JVM, Robolectric and instrumented tests. Robolectric tests of framework
boundaries complement this suite; they do not replace its Android runtime
checks for Unicode behavior or shipping native libraries.

Regular CI runs `mise run test:android-prepare --sdk-abi x86_64 --host-only`. The task builds and inspects the SDKs, runs lint and host-side tests, and checks the published packages with the consumer fixture. It skips staging device test APKs and runs without an emulator.

Full runs build and inspect both shipping ABIs, then stage the compatibility and consumer APKs for x86_64. On API 37, CI runs the core bridge and per-model tests with `mise run test:android`, including Who's speech parity test. CI runs the focused compatibility and consumer smoke tests on APIs 24 and 37 using the same prepared APKs. Releases set `full: true`, and Maven publication waits for both API checks to pass. Manual Android verification runs default to full.

SDK provisioning uses a pinned, checksum-verified Command-line Tools 22.0 archive. Older tools can create an API 37 emulator with `target=android-0`. CI checks the AVD target and system image before launch and uploads logs and test reports on failure. The focused suite loads each native library in its own process. Zero tests, skipped tests, crashes, and timeouts fail that suite.

To include Who's speech parity test in the regular suite on a connected Android device, run `DAL_WHO_PARITY=1 mise run test:android who` with the ABI for that target.

CI emulators use x86_64. Release artifacts are inspected for both x86_64 and arm64-v8a; connected arm64 runs provide additional runtime coverage. Device results outside API 24-37 are supplemental. These tests establish compatibility and fixed-corpus behavior on the tested runtimes, not accuracy across arbitrary text or every manufacturer's device.

## Local verification when raising the Android target

Use the existing harness and sample app for migration checks; benchmarks and memory stress are local checks, not additional CI jobs. Run `mise run test`, `mise run build:android --abi all`, `mise run check:android-consumer --abi all`, and the regular `mise run test:android --serial DEVICE_SERIAL` suite as well as the focused suite above. Run the focused suite on API 37 and locally on APIs 24, 35 and 36. Verify an API 37 emulator image boots before moving the latest CI endpoint.

On a physical API 37 device, compare otherwise identical release builds targeting 35 and 37, compiled against 37 with the same locally published SDKs, model revisions, compilation mode and baseline profiles. Keep temporary overrides and probes outside the shipping configuration. Record the device build, RAM, page size and actual accelerator. The sample currently excludes the GPU accelerator, so validate GPU initialization and inference separately through the SDK harness. Emulator timings do not establish physical-device performance.

Measure cold native loading, cached model initialization, first inference, warm median/p95 latency, throughput and sustained inference. Reuse the Eye, Face and Uhm benchmarks, and measure text preprocessing and audio decoding separately. Record Java/native and peak memory, anonymous memory/swap, and retained memory across 20 create/run/close cycles. Include 12 MP images, long audio, concurrent callers and multiple loaded models. Alternate three baseline/upgraded batches with thermal recovery, and measure a five-minute sustained workload. Investigate reproducible regressions above 10%, unexpected accelerator fallback, retained growth or normal-workload memory-limit exits.

Verify downloads and redirect destinations, development licensing and restart persistence, and cached/offline inference. Check LAN access with a disposable local harness under denied/granted permission; public model and license endpoints need no LAN permission. Test SDK file decoding separately from host recording/playback, background transitions and audio focus. Use the sample for back navigation, insets and model lifetime across recreation, and a large-screen emulator for resizing. Verify native loading and inference on a 16 KB configuration and inspect final APK ZIP alignment in addition to AAR ELF alignment.

Exercise Android 17 memory-limiter controls only on a disposable harness and restore any manual settings afterward. Record when the device does not enable enforcement. Keep logs and results under `.build/`, redact credentials, and distinguish passed checks from unavailable or pending checks. Do not declare migration verification complete while required device checks or material regressions remain unresolved.
