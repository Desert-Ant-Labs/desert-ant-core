# Building core against unreleased Ant Kernels

How to build and test core against a kernels branch that has no release yet, on a Mac and off Apple.

## On a Mac

Core takes the Ant Kernels on Apple platforms as a binary `AntKernels.xcframework`, pinned by URL and checksum in
`Package.swift`. Three environment variables swap that for a local build:

- `DAL_KERNELS_PATH` names a local Ant Kernels checkout and links `AntKernels` (and its C targets) directly from
  source, skipping `.xcframework` packaging for fast incremental rebuilds.
- `DAL_ANTKERNELS_XCFRAMEWORK` names a local `AntKernels.xcframework`. `Package.swift` turns the path into one
  relative to the package, since SwiftPM refuses an absolute path for a binary target.
- `DAL_ANTKERNELS_SPECULATION` names the speculation APIs the local kernels have, comma separated, or `all`. Each
  one turns on its own compile condition, so core builds against kernels that ship some and not others, and a model
  or backend whose API is missing decodes plainly and reports no speculation:
  - `control`: Metal models switch speculation per call and report `lastSpeculationStats`
    (`ANTKERNELS_HAS_SPECULATION_CONTROL`)
  - `method`: `SpeculationStats.method` names the draft that ran (`ANTKERNELS_HAS_SPECULATION_METHOD`)
  - `vulkan`: Vulkan Gemma 4, dense and Inkling models take `speculative` and report `lastSpeculationStats`
    (`ANTKERNELS_HAS_VULKAN_SPECULATION`)
  - `cpu-mtp`: CPU Qwen3.5 MTP samples and streams (`ANTKERNELS_HAS_CPU_MTP_STREAMING`)
  - `draft-kind`: Metal Gemma 4 and dense models say which draft their last call ran (`ANTKERNELS_HAS_DRAFT_KIND`)

  Unset, a build gets `control,vulkan`, the set the pinned kernels v0.1.2 has. Name `none` for kernels v0.1.1 and
  earlier, which have none. When the pin moves to a release that has more, `Package.swift` turns those on for good.

1. Check out the kernels branch, or merge the branches you need into a local branch. Uncommitted work builds too.
2. Build a macOS arm64 framework from it:

   ```sh
   Tools/build-local-antkernels.sh <kernels checkout> /tmp/local-antkernels
   ```

   The script compiles the metallibs, embeds them the way the release does, builds with `xcodebuild`, and wraps the
   result in an xcframework. It restores `Sources/CAntKernels/embedded_metallibs.c` in the kernels checkout when it
   exits.

3. Build and test core with its own scratch path, so the pinned build in `.build` stays as it is:

   ```sh
   export DAL_ANTKERNELS_XCFRAMEWORK=/tmp/local-antkernels/AntKernels.xcframework
   export DAL_ANTKERNELS_SPECULATION=all
   swift build --build-tests --scratch-path .build-local-kernels
   swift test --skip-build --scratch-path .build-local-kernels --filter LLMTests
   ```

   SwiftPM copies the framework into the scratch path. After you rebuild the framework, delete
   `.build-local-kernels/artifacts` so the next build picks up the new one.

The framework is macOS arm64 only, so this covers macOS builds and tests, not iOS or the simulator.

## Off Apple

Linux, Windows and Android build the language model code from `Sources/AntKernelsLLM`, a copy of the kernels
`Sources/AntKernels/LLM` folder, and link the static libraries kernels.lock.json pins. A local build there needs both
from the same kernels commit:

```sh
Tools/sync-antkernels-llm.sh <kernels checkout>
```

The script copies every runner but the Metal ones, and the C headers, from the checkout's HEAD. It then applies the
patches in `Tools/antkernels-llm/`, fixes core carries that kernels doesn't have yet, and records the commit in
kernels.lock.json under `sources`. `--check` reports whether the committed copy still matches that commit.

For the libraries, build the tarball in the kernels checkout, unpack it into `Vendor/antkernels/<target>`, and write
the sha256 kernels.lock.json pins for it to `Vendor/antkernels/<target>/.sha256` so the vendoring step keeps it:

```sh
Tools/build-c-static-libs.sh --target linux-x86_64 --out dist
```

`Tools/pin-antkernels.sh <version>` points kernels.lock.json and the xcframework in Package.swift at a release once it
is tagged; `--from <dir>` takes the sha256 of local builds, and `--placeholder` writes zeros for assets not built yet.

The CUDA library loads at run time, so a local `libantcuda_llm.so` or `antcuda_llm.dll` needs no core rebuild: point
`ANT_CUDA_LLM_LIB` at it, or put it beside the test binary.

## Checking speculation on real models

`LLMSpeculationModelTests` runs each model in `DAL_LLM_SPECULATION_MODELS` (`.antk` paths, colon separated) greedy and
sampled, with speculation on and off, over a fresh turn, a follow-up turn and a streamed turn, and checks what
`lastGenerationStats` reports. `DAL_LLM_SPECULATION_BACKEND` picks `metal`, `vulkan`, `cuda`, `cpu` or `gpu`, and
leaving it out lets core choose. An EAGLE-3 or assistant draft that is not baked into the model sits beside it as `<stem>-eagle3.antk` or
`<stem>-assistant-mtp.antk`.

```sh
DAL_LLM_SPECULATION_MODELS=<path>/qwen3.5-9b-silver.antk:<path>/ministral-3-3b-silver.antk \
DAL_LLM_SPECULATION_BACKEND=metal \
swift test --skip-build --scratch-path .build-local-kernels --filter LLMSpeculationModelTests
```
