# Android testing

Choose the least expensive test environment that can establish the contract.
Plain JVM tests are the default. Robolectric adds Android framework behavior on
the host JVM, with extra startup, dependencies and SDK downloads. Instrumented
tests run on Android itself. The selection policy is in [AGENTS.md](../../AGENTS.md).

## Plain JVM tests

Use plain JUnit in `src/test` for code that does not need Android framework
implementations. FFI encoding, model handle ownership, exception mapping and
pure Kotlin calculations belong here. A fake `NativeModelApi` lets these tests
exercise the model shell without loading a native library.

[LoadedModelTest](../../kotlin/src/test/kotlin/ai/desertant/core/LoadedModelTest.kt)
and [HostBridgeTest](../../kotlin/src/test/kotlin/ai/desertant/core/HostBridgeTest.kt)
cover logic this way. Keep them plain JVM tests as new cases are added.

## Robolectric tests

Use Robolectric in `src/test` when an assertion needs an Android framework
implementation. Keep it in a separate class with `RobolectricTestRunner`, so
unrelated logic does not pay for an Android sandbox.

The setup is local to `:core`, with a test-only dependency in
`kotlin/build.gradle.kts` and a version in `gradle/libs.versions.toml`. It is not
enabled by the shared Android convention plugin. The current tests run on
APIs 24 and 37:

- [AndroidStorageTest](../../kotlin/src/test/kotlin/ai/desertant/core/AndroidStorageTest.kt)
  checks package identity, the named preference store, constructor ordering,
  host overrides and device-protected Context selection with a fake native API.
- [FaceprintSerializationTest](../../kotlin/src/test/kotlin/ai/desertant/core/FaceprintSerializationTest.kt)
  checks Android Base64/JSON round trips, a fixed float32 byte fixture and
  malformed input without loading a model.

Add another API only when it tests a specific version boundary. More cases
about arithmetic or handle ownership should remain plain JUnit tests. A
preference round trip or bridge reset does not establish persistence across
process death, and device-protected storage selection does not establish
access before the first unlock.

Run both local test types without a connected device:

```sh
./gradlew :core:testDebugUnitTest
```

To run just the Robolectric storage cases while developing:

```sh
./gradlew :core:testDebugUnitTest --tests 'ai.desertant.core.AndroidStorageTest'
```

## Instrumented tests

Use `src/androidTest` for shipping native libraries, JNI callbacks, the Ant Kernels,
model inference and platform behavior that host simulation cannot establish.
This includes real codecs, hardware bitmaps, pre-unlock access and persistence
across process death. JVM HTTP or signature tests can check the bridge's logic,
but Android networking and cryptographic provider compatibility require an
Android runtime. The same applies to Unicode and regex differences.

Run the regular suite with a connected emulator or device:

```sh
mise run test:android
```

For a direct Clips run, set `CLIPS_MODEL_DIR` to a device folder readable by the test app that contains the pinned `clip_tokenizer.bin` and `ant/clips.antk`.

That task also runs the core's plain JVM and Robolectric tests. The focused
runtime checks run in the Android compatibility workflow
(`.github/workflows/android-compatibility.yml`). Full CI runs use those runtime
checks as the compatibility gate. For device tests they do not use that task:
they build every model's test APK on the host, then `Tools/android/models.py`
installs and runs them on a separate emulator runner with `adb` alone.

The Ant Kernels need AVX2 on x86_64. An emulator's default CPU doesn't have it,
so Moderator and Uhm run the slow scalar fallback and Title doesn't load. CI
starts its API 37 emulator with `-qemu -cpu host`; do the same when you run the
model tests on an x86_64 emulator. The API 24 image doesn't boot with it.

## Published artifacts and version alignment

`mise run check:android-consumer` publishes the BOM, core, and every SDK into
the fixture's own Maven Local repository. It checks the POM and Gradle module
metadata, builds against versionless dependencies with the pinned Kotlin
compiler, and checks that an older model request aligns without an explicit
BOM import.

The Android compatibility workflow stages the consumer APKs with `mise run test:android-prepare`. Full runs test APIs 24 and 37. The handshake fixture checks that matching artifacts construct Emo and that the runtime rejects an older model forced onto current core. The minified app creates every model, and `Tools/android/r8_check.py` verifies that the app preserves the JNI methods and host callbacks.

The consumer check verifies the native contents of APKs with one, three, and all Android SDKs. Each tested ABI carries the same `libDesertAnt.so` from the core AAR. The APK size report is at `.build/android-compat/size-apks/sizes.json`.

These smoke tests need no model downloads. CI stages the emulator ABI for the device run. Run the smoke tests on a connected Android target with:

```sh
python3 Tools/android/consumer.py run .build/android-compat/consumer "$ANDROID_SERIAL" .build/android-compat/results/consumer
```

For the full sample app, publish with `mise run publish:maven --local`. Use
`DAL_ANDROID_ABIS=all` when testing on an x86_64 emulator. Build
`desert-ant-android-examples` in its default local mode so all model
dependencies resolve through the just-published BOM.
