<!-- model:start -->
# Inkling-2-Mini

Mixture-of-experts model built for local code and math.

Converted .antk weights for Thinking Machines Lab's Inkling-2-Mini, packaged for the Desert Ant SDK.

| | |
| --- | --- |
| **Platforms** | macOS, Linux, Windows |
| **Inputs** | Text, image |
| **Upstream** | [thinkingmachines/Inkling-2-Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini) (Apache-2.0) |
| **Weights** | [v0.2.4](https://huggingface.co/desert-ant-labs/inkling-2-mini/tree/v0.2.4) |
| **Status** | Beta |
<!-- model:end -->

Run Inkling-2-Mini locally with the Desert Ant SDK: on Apple silicon Macs with Metal, on NVIDIA GPUs with CUDA, on other GPUs with Vulkan, and on the CPU. Inkling-2-Mini is an open-weight model from Thinking Machines Lab, not trained by Desert Ant Labs. This repository holds the weights converted to `.antk` for the SDK.

With the Desert Ant SDK, Inkling-2-Mini generates 54.7 tokens/s on a Mac mini M6 and 300 tokens/s on an NVIDIA RTX 5090.

Use Inkling-2-Mini for coding, math, technical reasoning, and questions about images on desktops and laptops with 24GB or more of memory (or 16GB+ on CPU for the Silver edition).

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

Run interactive chat or benchmark Inkling-2-Mini from the terminal with the Desert Ant CLI:

```bash
da run inkling-2-mini
da bench inkling-2-mini --share
```

### Swift

```swift
import LLM

let llm = try await LLM.load(.inkling2Mini)
for try await chunk in llm.stream("Summarize what a KV cache stores in two sentences.") {
    print(chunk, terminator: "")
}
```

Pass images alongside text on Apple silicon, CUDA, Vulkan, or CPU:

```swift
import Foundation
import LLM

let llm = try await LLM.load(.inkling2Mini)
let image = try LLMImage(encodedData: Data(contentsOf: imageURL))
let session = try llm.session()
let answer = try await session.respond(to: "What is shown in this image?", images: [image])
```

For multi-turn sessions, thinking mode, and explicit backend selection, see the [LLM guide](../llm.md).

## Files and editions

This repository provides two quantized editions plus the upstream tokenizer. `LLM.load(.inkling2Mini)` loads Desert Ant Silver; `.inkling2MiniStandard` loads Standard.

- **Desert Ant Silver (sub-4-bit):** 3-bit routed MoE experts across all 24 layers and 8-bit embeddings, with the native DSpark multi-token prediction head and Q8 vision encoder embedded inside the single weight file (12.72GB).
- **Standard 4-bit (NVFP4 and NL4):** 4-bit conversion preserving the upstream NVFP4 and nonlinear 4-bit structure, with the same DSpark multi-token prediction head and Q8 vision encoder embedded in the weight file (18.12GB).

The embedded Q8 vision encoder adds 344MB to each weight file (loaded lazily on first image on Metal and Vulkan).

| File | Edition | Size | SHA-256 |
| --- | --- | ---: | --- |
| `ant/inkling-2-mini-silver.antk` | Desert Ant Silver (sub-4-bit: 3-bit routed MoE experts across all 24 layers, embedded DSpark MTP and Q8 vision encoder) | 12.72GB | `ee7b89473642cdaa2341e70913def8140df2053a84304654d2c2c7f46106c657` |
| `ant/inkling2-mini-nv4-nl4.antk` | Standard 4-bit (NVFP4 and NL4, embedded DSpark MTP and Q8 vision encoder) | 18.12GB | `6f868a50343d9dd132cb064dd3fe4d0e933551898e5a737bd81512344a5c8ed9` |
| `tokenizer.json` | Upstream tokenizer | 26.2MB | `7f332727f9a3f093dd452a39cc978e6757627e5dad1b0673aa4e75174f236dd6` |

Both editions pin v0.2.4.

## Speed

![Inkling-2-Mini decode speed in tokens/s on each device, with Desert Ant, llama.cpp and MLX](https://raw.githubusercontent.com/Desert-Ant-Labs/desert-ant-core/main/docs/models/assets/inkling-2-mini/speed-sdk-7.1.0.png)

| Device | Desert Ant | llama.cpp | MLX |
| --- | ---: | ---: | ---: |
| NVIDIA RTX 5090 (32GB, CUDA) | 300 | 238 |  |
| Mac Studio M3 Ultra (96GB) | 97.0 |  |  |
| MacBook Pro M4 Max (36GB) | 80.5 |  |  |
| Mac mini M5 Pro (24GB) | 77.6 |  |  |
| Mac mini M6 (32GB) | 54.7 | 24.6 | 33.6 |
| MacBook Pro M1 Max (32GB) | 46.9 |  |  |
| AMD Radeon 780M (30GB, Vulkan) | 25.1 |  |  |

Decode speed in tokens/s, Desert Ant SDK 7.1.0.

### How we measured

Each engine generated 256 tokens after each of four prompts (code, math, JSON and prose, 60-66 tokens each), greedy, with no stop token. Each figure is the mean of the four prompts' medians over 5 alternating runs (3 runs for MLX on the Mac mini M6; 9 for llama.cpp on RTX 5090).

Desert Ant ran Silver (`v0.2.4`, 12.72GB, 3-bit NL3 routed experts with 4-bit dense layers and embedded Q8 vision encoder) with the SDK's default MTP drafting. Without drafting, Desert Ant decoded at 269 tokens/s on RTX 5090 (against llama.cpp UD-Q4_K_M plain 169 and UD-Q3_K_XL plain 175), 47.0 tokens/s on Mac mini M6 (against llama.cpp UD-Q3_K_XL plain 20.1 and MLX plain 33.6), and 22.2 tokens/s on AMD Radeon 780M. On a 1MP (1024x1024) image, warm 5-run median time to first token is 1.56s on RTX 5090 (0.76s text follow-up), 4.14s on Mac Studio M3 Ultra (1.64s follow-up), 8.28s on MacBook Pro M4 Max, 10.5s on Mac mini M6, 12.9s on AMD Radeon 780M, and 15.9s on MacBook Pro M1 Max (on 24GB Mac mini M5 Pro, cold 1MP image latency is 20.2s and repeated image runs hit 67.9s under 24GB unified memory pressure). On Radeon 780M (30GB unified memory), mainline llama.cpp b13531 failed on the 15.1GiB GTT cap under both `-ngl 99` and `--cpu-moe`; Desert Ant ran on Vulkan via RADV host-spill. On RTX 5090, llama.cpp v1.2.0 ran UD-Q4_K_M with its DSpark draft model (and b13528 ran UD-Q3_K_XL at 240 tokens/s drafted in 15,112MiB VRAM). On Mac mini M6, llama.cpp b13531 ran UD-Q3_K_XL (13.63GB) with its DSpark draft model. MLX ran the mlx-community 4-bit file without a draft model on mlx-lm 0.32.3.dev30 (commit [de9a97b30](https://github.com/ml-explore/mlx-lm/commit/de9a97b3080b56a8f8de5846c0562c7a84ffba85) from the open mlx-lm [pull request that adds Inkling-2-Mini](https://github.com/ml-explore/mlx-lm/pull/2086)) with mlx 0.32.5, since the released mlx-lm 0.32.2 could not load Inkling-2-Mini.

To measure Desert Ant on your own machine, run `da bench inkling-2-mini --gen-tokens 256 --runs 5`. `da bench` generates 256 tokens greedy with the SDK's default drafting after one short prompt and reports the mean of the runs, so expect figures close to the table rather than equal to it.

## Memory

| Engine | Active memory (text) | With 1MP image | Total memory, weights counted |
| --- | ---: | ---: | ---: |
| Desert Ant (Silver, 12.72GB) | 831MB | 934MB | 12,959MB |
| llama.cpp (UD-Q3_K_XL, 13.63GB) | 939MB |  | 14,571MB |
| MLX (4-bit, 18.0GB) | 19,462MB |  | 19,462MB |

Peak memory while decoding on a Mac mini M6 (32GB), Desert Ant SDK 7.1.0. On AMD Radeon 780M (Vulkan), Desert Ant Silver peaked at 11,253MiB GTT on text and 11,651MiB GTT with a 1MP image. On NVIDIA RTX 5090 (CUDA), Desert Ant Silver peaked at 13,512MiB VRAM on text and 13,980MiB VRAM with a 1MP image, against llama.cpp v1.2.0 UD-Q4_K_M at 16,628MiB VRAM (text-only).

Active memory is the process's peak physical footprint (`phys_footprint`) with the Swift SDK and tokenizer loaded, the memory macOS counts against the app. Desert Ant maps the weight file, so the weights don't count in active memory. MLX copies its weights into its own memory, so its active memory is its total. The total column adds the pages of the weight file held in memory.

## Quality

| Edition / Engine | GSM8K (1,319) | MMLU-Pro (2,000) | BFCL v3 (3,641) | IFBench (300) | LiveCodeBench v6 (131) | ChartQA-250 (vision) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Upstream BF16 reference | 91.1% | 74.7% | 78.5% | 53.3% | 49.6% |  |
| Desert Ant Silver (v0.2.4, 12.72GB) | 91.3% | 69.0% | 77.2% | 45.7% | 42.0% | 89.6% |
| llama.cpp UD-Q4_K_M (16.20GB) | 93.6% (220 items) | 72.5% (200 items) |  | 46.7% | 45.8% |  |

Greedy evaluation (`temperature=0`), Desert Ant SDK 7.1.0. All non-vision text weights in `v0.2.4` are bit-identical to `v0.2.3` (32K max tokens on text benchmarks). ChartQA-250 ran on a balanced 250-item test subset (125 human, 125 augmented, seed 42, thinking enabled, 16K context, 8K cap, 5 caps, 0 errors), scoring 89.6% human and 89.6% augmented under standard ChartQA relaxed accuracy. llama.cpp UD-Q4_K_M ran on 220-item GSM8K and 200-item MMLU-Pro subsets. On matched 200-item unbiased text subsets (`max_tokens=8192`), Desert Ant Silver scored 73.0% MMLU-Pro and 91.5% GSM8K against llama.cpp b13528 UD-Q3_K_XL (13.63GB) at 76.5% MMLU-Pro and 91.5% GSM8K.

## Benchmark on your machine

With the Desert Ant CLI from [Install](#install), benchmark Inkling-2-Mini:

```bash
da bench inkling-2-mini --gen-tokens 256 --runs 5
```

Speeds and memory on more devices: <https://desertant.com/kernels>

## Limitations

- Quantized 4-bit and sub-4-bit Silver weights (which use 3-bit routed MoE experts across all 24 layers) are lossy relative to the upstream checkpoint.
- Capability boundaries, factual accuracy, and safety behavior follow the upstream `thinkingmachines/Inkling-2-Mini` model.
- Inkling-2-Mini requires desktop-class memory (24GB minimum for Standard 4-bit; 16GB+ for Silver on CPU, or 24GB+ on Apple silicon for Metal) and does not target phones.
- On CUDA, autoregressive decoding samples with a top-k of at most 1024; a larger top-k runs on Vulkan or CPU.
- The speed tables set Silver files, below 4 bits, against the 4-bit files llama.cpp and MLX ran, so they don't compare matched precision.

## Built on

- [thinkingmachines/Inkling-2-Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini) (commit `5703cc202c340ac1bfcaa761345d5fd4cfc1d21c`), Thinking Machines Lab, Apache-2.0.

<!-- model-footer:start -->
## License

Converted weights keep their upstream [Apache License 2.0](https://www.apache.org/licenses/LICENSE-2.0). The Desert Ant SDK and runtime ship under the [Desert Ant Labs Source-Available License](https://license.desertant.com/). Full terms are at the link. Licensing: <licensing@desertant.com>.

Third-party notices for the weights: [`THIRD_PARTY_NOTICES.md`](https://huggingface.co/desert-ant-labs/inkling-2-mini/blob/main/THIRD_PARTY_NOTICES.md).

---

© 2026 Desert Ant Labs · <https://desertant.com>
<!-- model-footer:end -->
