<!-- model:start -->
# Muse Glimmer 1.5

30B NVFP4 model with 1M context and DFlash-2 drafting.

Converted .antk weights for Meta's Muse Glimmer 1.5 30B, packaged for the Desert Ant SDK.

| | |
| --- | --- |
| **Platforms** | macOS, Linux, Windows |
| **Inputs** | Text |
| **Upstream** | [meta-models/Muse-Glimmer-1.5-30B-NVFP4](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-NVFP4) (Apache-2.0) |
| **Weights** | [v0.1.0](https://huggingface.co/desert-ant-labs/muse-glimmer-1.5/tree/v0.1.0) |
| **Status** | Beta |
<!-- model:end -->

Run Muse Glimmer 1.5 (30B) locally with the Desert Ant SDK: on Apple silicon Macs with Metal, on NVIDIA GPUs with CUDA, on other GPUs with Vulkan, and on the CPU. Muse Glimmer 1.5 is an open-weight model from Meta, not trained by Desert Ant Labs. This repository holds the native NVFP4 weights repacked losslessly to `.antk` for the SDK.

With the Desert Ant SDK and baked-in DFlash-2 block-diffusion speculative decoding, Muse Glimmer 1.5 generates 39.3 tokens/s on a 32GB Mac mini M6, 56.2 tokens/s on a 24GB Apple M5 Pro, 77.8 tokens/s on a Mac Studio M3 Ultra (four-prompt canonical mean), and 598 tokens/s on an NVIDIA RTX 5090 (`code_long`, B=1 greedy).

Muse Glimmer 1.5 is a 52-layer 30B model with a 3:1 sliding-window RoPE and global NoPE attention layout, a 1M-token native context window backed by lazy-paged Q8 global KV cache, and native NVFP4 weights. Use Muse Glimmer 1.5 for long-context coding, math, and deep single-turn reasoning on desktops and workstations with 24GB or more of memory (32GB recommended for long contexts).

<!-- model-install:start -->
## Install

**CLI** ([Desert Ant CLI](https://github.com/Desert-Ant-Labs/desert-ant-cli))

On macOS or Linux:

```bash
curl -fsSL https://desertant.com/install.sh | sh
```

On Windows, from PowerShell:

```shell
irm https://desertant.com/install.ps1 | iex
```

**Swift** ([requirements](../../README.md#swift))

```swift
.package(url: "https://github.com/Desert-Ant-Labs/desert-ant-core.git", from: "7.1.1")
```

Then add the `LLM` product to your target.
<!-- model-install:end -->

## Quickstart

### CLI

Run interactive generation or benchmark Muse Glimmer 1.5 from the terminal with the Desert Ant CLI:

```bash
da run muse-glimmer-15
da bench muse-glimmer-15 --share
```

### Swift

```swift
import LLM

let llm = try await LLM.load(.museGlimmer15)
for try await chunk in llm.stream("Write a Swift function that finds the longest increasing subsequence in O(n log n) time.") {
    print(chunk, terminator: "")
}
```

## Files and editions

This repository provides two `.antk` editions plus the upstream tokenizer. `LLM.load(.museGlimmer15)` loads Desert Ant Silver (with the baked-in DFlash-2 draft head); `.museGlimmer15Standard` loads the base NVFP4 weights without the draft head.

- **Desert Ant Silver (NVFP4 + DFlash-2):** Native NVFP4 base weights with the baked-in NVFP4 DFlash-2 draft head (17.44GB).
- **Standard (NVFP4):** Native NVFP4 base weights without a draft head (15.68GB).

| File | Edition | Size | SHA-256 |
| --- | --- | ---: | --- |
| `ant/muse-glimmer-1.5-silver.antk` | Desert Ant Silver (NVFP4 + DFlash-2) | 17.44GB | `9f7b6ddbeb465266e3f09a5a8c4c1f969d75d8e5f8f34b811988713fdbfa7676` |
| `ant/muse-glimmer-1.5-nv4.antk` | Standard (NVFP4) | 15.68GB | `835a7535310559d5e789657640e73a36bfd19e3943a0216ec0aae7511a5d1c88` |
| `tokenizer.json` | Upstream tokenizer | 28.1MB | `c9dbee66967b58f31a7c27f723c3760da3526ccd0427578e8905b0abb0031c4d` |

## Speed

![Muse Glimmer 1.5 decode speed in tokens/s on each device, with Desert Ant and Meta muse-inference](https://raw.githubusercontent.com/Desert-Ant-Labs/desert-ant-core/main/docs/models/assets/muse-glimmer-1.5/speed-sdk-7.1.0.png)

Head-to-head coding prompts (`code_long` and `quicksort`, default reasoning, first 128 tokens, B=1 greedy):

| Device | Task | Desert Ant DFlash-2 | Meta `muse-inference` DFlash-2 | Desert Ant Plain |
| --- | --- | ---: | ---: | ---: |
| NVIDIA RTX 5090 (32GB, CUDA) | `code_long` | 598.0 | 580.9 | 94.4 |
| NVIDIA RTX 5090 (32GB, CUDA) | `quicksort` | 266.8 | 250.4 | 95.3 |
| Mac Studio M3 Ultra (96GB) | `code_long` | 126.7 | 97.7 | 39.7 |
| Mac Studio M3 Ultra (96GB) | `quicksort` | 61.9 | 57.7 | 40.1 |
| MacBook Pro M4 Max (36GB) | `code_long` | 86.1 | 77.5 | 22.5 |
| MacBook Pro M4 Max (36GB) | `quicksort` | 45.7 | 46.4 | 23.1 |
| Mac mini M6 (32GB) | `code_long` | 65.0 | 41.7 | 9.7 |
| Mac mini M6 (32GB) | `quicksort` | 25.9 | 21.3 | 9.9 |

Four canonical prompts (code, math, JSON and prose, 256 tokens, B=1 greedy):

| Device | Desert Ant DFlash-2 | Meta `muse-inference` DFlash-2 | `llama.cpp` `UD-Q4_K_XL` | Desert Ant Plain |
| --- | ---: | ---: | ---: | ---: |
| Mac Studio M3 Ultra (96GB) | 77.8 |  |  | 40.3 |
| NVIDIA RTX 5090 (32GB, Vulkan) | 56.6 |  |  | 35.2 |
| Apple M5 Pro (24GB) | 56.2 |  |  | 17.8 |
| MacBook Pro M4 Max (36GB) | 41.2 |  |  | 16.8 |
| Mac mini M6 (32GB) | 39.3 | 26.0 | 8.8 | 9.8 |

Decode speed in tokens/s, Desert Ant SDK 7.1.0 (`B=1` greedy, `ant/muse-glimmer-1.5-silver.antk`).

### How we measured

In the head-to-head coding table and chart, each engine generated 128 tokens greedy (`B=1`, default reasoning effort) on `code_long` and `quicksort` using the same upstream NVFP4 base weights and DFlash-2 draft head (`muse-inference 0.1.0rc6` against Desert Ant SDK 7.1.0; weights and decode kernels carried over unchanged from SDK 7.0.3, where these rows were originally measured). On the MacBook Pro M4 Max `quicksort` row, Desert Ant measured slower than `muse-inference` (45.7 against 46.4 tokens/s).

In the four-prompt canonical table (code, math, JSON and prose, context 4096, 256 new tokens, 5 alternating runs per prompt), Desert Ant ran `ant/muse-glimmer-1.5-silver.antk` (17.44GB, native NVFP4 weights with baked-in DFlash-2 draft head) both with DFlash-2 enabled and with drafting turned off (`Desert Ant Plain`). On Mac mini M6 (32GB), Meta `muse-inference 0.1.0rc6` ran its official `metal-int4-text/model.pte` (16.24GB) with DFlash-2 enabled (9.2 tokens/s plain, 26.0 tokens/s DFlash-2), and `llama.cpp b13531` ran `UD-Q4_K_XL` (15.69GB) in plain decode only (8.8 tokens/s, no DFlash-2 drafter in `llama.cpp`). On the 24GB Apple M5 Pro, the 17.44GB Silver file ran with zero swaps. On the 36GB MacBook Pro M4 Max, sustained GPU load over the 38-minute run raised thermal pressure from 0 to 2 (the cold `code` prompt decoded at 59.2 tokens/s). On Metal in SDK 7.0.3, DFlash-2 runs on greedy decoding; sampled decoding falls back to plain decode. On RTX 5090 CUDA, `llama.cpp b13528` `UD-Q4_K_XL` decoded at 87.7 tokens/s plain and 348.9 tokens/s with DFlash-2 across the four canonical prompts (260.6 tokens/s across `quicksort` and `code_long`, 17,610MiB peak VRAM). On NVIDIA RTX 5090 with Vulkan, Desert Ant Silver decoded at 56.6 tokens/s across the four canonical prompts (35.2 tokens/s plain, 17,231MiB peak VRAM) and 37.5 tokens/s across `quicksort` and `code_long` (29.3 tokens/s plain, 42.9 tokens/s on `code_long`).

To measure Desert Ant on your own machine, run `da bench muse-glimmer-15 --gen-tokens 256 --runs 5`.

## Memory

| Engine | Active memory | Total memory, weights counted |
| --- | ---: | ---: |
| Desert Ant (Silver, 17.44GB) | 401MB | 11.63GiB |
| `llama.cpp` (`UD-Q4_K_XL`, 15.69GB) | 325MB | 14.93GiB |
| Meta `muse-inference` (`metal-int4-text`, 16.24GB) | 1,885MB | 17.50GiB |

Peak memory while decoding on a Mac mini M6 (32GB), Desert Ant SDK 7.0.3. On the 24GB Apple M5 Pro, Desert Ant Silver peaked at 413MB active memory (9.39GiB total). On MacBook Pro M4 Max (36GB), active memory peaked at 506MB (8.88GiB total); on Mac Studio M3 Ultra (96GB), 627MB (16.86GiB total). Active memory is peak physical footprint (`phys_footprint`), excluding mapped weight pages; total memory adds resident mapped weight pages.

## Quality

Evaluated on NVIDIA RTX 5090 CUDA (`ant/muse-glimmer-1.5-silver.antk`, `B=1` greedy, DFlash-2 enabled), Desert Ant SDK 7.0.3:

- **GSM8K (100 problems, `reasoning_effort=low`):** 97/100 (97.0%) at 407.3 tokens/s.
- **HumanEval (full 164 problems, `reasoning_effort=low`):** 163/164 (99.4% pass@1) at 444.0 tokens/s.
- **Matched 200-item unbiased subsets (8K output cap, `reasoning_effort=xhigh`):** Desert Ant Silver (17.44GB, NVFP4) scored 86.0% MMLU-Pro and 93.0% GSM8K, against Meta `muse-inference` (`0.1.0rc7`, 17.64GB, NVFP4) at 87.0% MMLU-Pro and 94.5% strict (94.0% flexible) GSM8K, and `llama.cpp b13528` `UD-Q4_K_XL` (15.69GB) at 84.5% MMLU-Pro and 92.5% GSM8K.

## Benchmark on your machine

With the Desert Ant CLI from [Install](#install), benchmark Muse Glimmer 1.5:

```bash
da bench muse-glimmer-15 --gen-tokens 256 --runs 5
```

Speeds and memory on more devices: <https://desertant.com/kernels>

## Limitations

- Muse Glimmer 1.5 is a 30B model that requires desktop-class memory (24GB minimum, 32GB recommended for long contexts) and does not target phones.
- Both `.antk` editions repack Meta's native NVFP4 weights without re-quantization; capability boundaries, factual accuracy, and safety behavior follow the upstream `meta-models/Muse-Glimmer-1.5-30B-NVFP4` model.
- Meta distributes a companion Muse Glimmer Usage Policy alongside the Apache-2.0 license.
- On CUDA, autoregressive decoding samples with a top-k of at most 1024; a larger top-k runs on Vulkan or CPU.
- Only text generation is supported in the Desert Ant SDK; upstream image and video perception encoders are not packaged.

## Built on

- [meta-models/Muse-Glimmer-1.5-30B-NVFP4](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-NVFP4) (commit `10be8b0abc62ea899ac715f7d9ad29517b203604`), Meta, Apache-2.0 (with Meta's Muse Glimmer Usage Policy).
- [meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant) (commit `29586efd3008f8df8f0c6fd573ec283e3cd85e43`), Meta, Apache-2.0 (with Meta's Muse Glimmer Usage Policy).

<!-- model-footer:start -->
## License

Converted weights keep their upstream [Apache License 2.0](https://www.apache.org/licenses/LICENSE-2.0). The Desert Ant SDK and runtime ship under the [Desert Ant Labs Source-Available License](https://license.desertant.com/). Full terms are at the link. Licensing: <licensing@desertant.com>.

Third-party notices for the weights: [`THIRD_PARTY_NOTICES.md`](https://huggingface.co/desert-ant-labs/muse-glimmer-1.5/blob/main/THIRD_PARTY_NOTICES.md).

---

© 2026 Desert Ant Labs · <https://desertant.com>
<!-- model-footer:end -->
