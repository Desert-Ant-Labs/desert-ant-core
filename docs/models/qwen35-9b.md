<!-- model:start -->
# Qwen3.5-9B

All-purpose 9B model for local writing and code.

Converted .antk weights for Qwen3.5-9B, packaged for the Desert Ant SDK.

| | |
| --- | --- |
| **Platforms** | iOS, macOS, tvOS, visionOS, Android, Linux, Windows |
| **Inputs** | Text, image |
| **Upstream** | [Qwen/Qwen3.5-9B](https://huggingface.co/Qwen/Qwen3.5-9B) (Apache-2.0) |
| **Weights** | [v0.2.3](https://huggingface.co/desert-ant-labs/qwen35-9b/tree/v0.2.3) |
| **Status** | Beta |
<!-- model:end -->

Run Qwen3.5-9B locally with the Desert Ant SDK: on Apple silicon Macs with Metal, on NVIDIA GPUs with CUDA, on other GPUs with Vulkan, on Android devices, and on the CPU. Qwen3.5-9B is an open-weight model from the Qwen team at Alibaba Cloud, not trained by Desert Ant Labs. This repository holds the weights converted to `.antk` for the SDK.

With the Desert Ant SDK, Qwen3.5-9B generates 73.3 tokens/s on a Mac mini M6 and 581 tokens/s on an NVIDIA RTX 5090.

Use Qwen3.5-9B for writing, coding, structured reasoning, and questions about images on laptops and desktops with 8GB or more of memory, and on Android devices with 12GB.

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

**Kotlin** ([requirements](../../README.md#android))

```kotlin
implementation(platform("ai.desertant:bom:7.1.1"))
implementation("ai.desertant:llm")
```
<!-- model-install:end -->

## Quickstart

### CLI

Run interactive chat or benchmark Qwen3.5-9B from the terminal with the Desert Ant CLI:

```bash
da run qwen3.5-9b
da bench qwen3.5-9b --share
```

### Swift

```swift
import LLM

let llm = try await LLM.load(.qwen35_9B)
for try await chunk in llm.stream("Summarize what a KV cache stores in two sentences.") {
    print(chunk, terminator: "")
}
```

Pass images alongside text on Apple silicon, CUDA, Vulkan, or CPU:

```swift
import Foundation
import LLM

let llm = try await LLM.load(.qwen35_9B)
let image = try LLMImage(encodedData: Data(contentsOf: imageURL))
let session = try llm.session()
let answer = try await session.respond(to: "What is shown in this image?", images: [image])
```

### Kotlin

```kotlin
import ai.desertant.llm.LLM
import ai.desertant.llm.LLMDescriptor

val llm = LLM.load(context, LLMDescriptor.qwen35_9B)
llm.stream("Summarize what a KV cache stores in two sentences.").collect { print(it) }
```

For multi-turn sessions, thinking mode, and explicit backend selection, see the [LLM guide](../llm.md).

## Files and editions

This repository provides two quantized editions plus the upstream tokenizer. `LLM.load(.qwen35_9B)` loads Desert Ant Silver; `.qwen35_9BStandard` loads Standard. Both editions carry Qwen3.5's native multi-token prediction (MTP) head and Q8 vision encoder inside the file.

- **Desert Ant Silver (sub-4-bit):** Mixed 3-bit and 4-bit quantization (4-bit edge layers 0-3 and 28-31, 4-bit down projections across all 32 layers, 3-bit interior gate/up projections on layers 4-27, and 4-bit DeltaNet and full attention).
- **Standard 4-bit (NL4):** 4-bit nonlinear quantization across all layers.

The embedded Q8 vision encoder adds 494MB to each weight file (loaded lazily on first image on Metal and Vulkan).

| File | Edition | Size | SHA-256 |
| --- | --- | ---: | --- |
| `ant/qwen35-9b-silver.antk` | Desert Ant Silver (sub-4-bit: 4-bit edge layers and down projections, 3-bit interior gate/up, 4-bit attention, embedded native MTP and Q8 vision encoder) | 5.38GB | `685e071cf449facb70b206a4db4f1776ee20c2d3244a1f377f81d726cd7e8c06` |
| `ant/qwen35-9b-nl4.antk` | Standard 4-bit (NL4, embedded native MTP and Q8 vision encoder) | 5.68GB | `9aba819043cd6fbba20174c973a5913acaef4116427bfc3a2acd7f74100ed683` |
| `tokenizer.json` | Upstream tokenizer | 12.8MB | `5f9e4d4901a92b997e463c1f46055088b6cca5ca61a6522d1b9f64c4bb81cb42` |

Both editions pin v0.2.3.

## Speed

![Qwen3.5-9B decode speed in tokens/s on each device, with Desert Ant, llama.cpp and MLX](https://raw.githubusercontent.com/Desert-Ant-Labs/desert-ant-core/main/docs/models/assets/qwen35-9b/speed-sdk-7.1.0.png)

| Device | Desert Ant | llama.cpp | MLX |
| --- | ---: | ---: | ---: |
| NVIDIA RTX 5090 (32GB, CUDA) | 581 | 441 |  |
| Mac Studio M3 Ultra (96GB) | 176 |  |  |
| MacBook Pro M4 Max (36GB) | 117 |  |  |
| Mac mini M5 Pro (24GB) | 100 |  |  |
| MacBook Pro M1 Max (32GB) | 86.1 |  |  |
| Mac mini M6 (32GB) | 73.3 | 45.4 | 31.3 |
| AMD Radeon 780M (30GB, Vulkan) | 36.9 | 28.8 |  |
| Mac mini M1 (16GB) | 24.9 |  |  |

Decode speed in tokens/s, Desert Ant SDK 7.1.0.

### How we measured

Each engine generated 256 tokens after each of four prompts (code, math, JSON and prose, 48-58 tokens each), greedy, with no stop token. Each figure is the mean of the four prompts' medians over 5 alternating runs (3 runs for MLX on the Mac mini M6 and for llama.cpp on Vulkan; 9 for llama.cpp on RTX 5090).

Desert Ant ran Silver (`v0.2.3`, 5.38GB, sub-4-bit mixed NL3/NL4 with 4-bit edge layers and `down_proj`, embedded Q8 vision encoder) with the SDK's default MTP drafting. Without drafting, Desert Ant decoded at 308 tokens/s on RTX 5090 (against llama.cpp Q4_K_M plain 243 and UD-Q3_K_XL plain 260), 32.6 tokens/s on Mac mini M6 (against llama.cpp UD-Q3_K_XL plain 29.1 and MLX plain 31.3), and 16.3 tokens/s on AMD Radeon 780M (against llama.cpp plain 15.1). On a 1MP (1024x1024) image, warm 5-run median time to first token is 4.16s on RTX 5090 (0.13s text follow-up), 8.59s on Mac Studio M3 Ultra (1.05s follow-up), 17.2s on AMD Radeon 780M, 19.0s on Mac mini M5 Pro, 21.6s on MacBook Pro M4 Max, 25.2s on Mac mini M6, 30.7s on MacBook Pro M1 Max, and 112s on Mac mini M1. llama.cpp ran unsloth's Q4_K_M GGUF files with MTP drafting on CUDA (v1.2.0) and Vulkan (b13531), and UD-Q3_K_XL (5.24GB) with MTP drafting on Mac mini M6 (b13531; on RTX 5090 CUDA, UD-Q3_K_XL reached 444 tokens/s drafted in 5,414MiB VRAM). MLX ran mlx-lm 0.32.2 with the mlx-community 4-bit file, without a draft model.

To measure Desert Ant on your own machine, run `da bench qwen3.5-9b --gen-tokens 256 --runs 5`. `da bench` generates 256 tokens greedy with the SDK's default drafting after one short prompt and reports the mean of the runs, so expect figures close to the table rather than equal to it.

## Memory

| Engine | Active memory (text) | With 1MP image | Total memory, weights counted |
| --- | ---: | ---: | ---: |
| Desert Ant (Silver, 5.38GB) | 555MB | 866MB | 5,686MB |
| llama.cpp (UD-Q3_K_XL, 5.24GB) | 888MB |  | 6,129MB |
| MLX (4-bit, 5.95GB) | 6,364MB |  | 6,364MB |

Peak memory while decoding on a Mac mini M6 (32GB), Desert Ant SDK 7.1.0. On AMD Radeon 780M (Vulkan), Desert Ant Silver peaked at 3,876MiB GTT on text and 4,431MiB GTT with a 1MP image. On NVIDIA RTX 5090 (CUDA), Desert Ant Silver peaked at 6,180MiB VRAM on text and 6,956MiB VRAM with a 1MP image, against llama.cpp v1.2.0 Q4_K_M at 5,862MiB VRAM (text-only).

Active memory is the process's peak physical footprint (`phys_footprint`) with the Swift SDK and tokenizer loaded, the memory macOS counts against the app. Desert Ant maps the weight file, so the weights don't count in active memory. MLX copies its weights into its own memory, so its active memory is its total. The total column adds the pages of the weight file held in memory.

## Quality

| Edition / Engine | GSM8K (1,319) | MMLU-Pro (2,000) | BFCL v3 (3,641) | IFBench (300) | LiveCodeBench v6 (131) | ChartQA-250 (vision) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Upstream BF16 reference (8K/16K cap) | 88.3% | 71.5% | 81.6% | 23.3% | 26.0% |  |
| Desert Ant Standard 4-bit (v0.2.1, 5.19GB) | 90.0% (220 items) | 74.0% (200 items) | 82.5% (365 items) | 31.3% |  |  |
| Desert Ant Silver (v0.2.3, 5.38GB) | 89.5% | 70.8% | 82.0% | 20.7% | 21.4% | 88.0% |

Greedy evaluation (`temperature=0`), Desert Ant SDK 7.1.0. All non-vision text weights in `v0.2.3` are bit-identical to `v0.2.2`. ChartQA-250 ran on a balanced 250-item test subset (125 human, 125 augmented, seed 42, thinking enabled, 16K context, 8K cap, 14 caps, 0 errors), scoring 87.2% human and 88.8% augmented under standard ChartQA relaxed accuracy. With a 32K extended cap, the upstream BF16 reference scores 91.9% GSM8K, 80.7% MMLU-Pro, 36.0% IFBench, and 36.6% LiveCodeBench v6. On matched 200-item unbiased text subsets (`max_tokens=8192`), Desert Ant Silver scored 72.5% MMLU-Pro and 91.5% GSM8K against llama.cpp Q4_K_M (5.68GB) at 73.5% MMLU-Pro and 87.5% GSM8K, llama.cpp b13528 UD-Q3_K_XL (5.24GB) at 74.0% MMLU-Pro and 87.0% GSM8K, and MLX 4-bit (5.95GB) at 61.0% MMLU-Pro and 85.0% GSM8K.

## Benchmark on your machine

With the Desert Ant CLI from [Install](#install), benchmark Qwen3.5-9B:

```bash
da bench qwen3.5-9b --gen-tokens 256 --runs 5
```

Speeds and memory on more devices: <https://desertant.com/kernels>

## Limitations

- Quantized sub-4-bit Silver weights are lossy relative to the upstream BF16 checkpoint.
- Capability boundaries, factual accuracy, and safety behavior follow the upstream `Qwen/Qwen3.5-9B` model.
- The 5.38GB Silver weight file needs 8GB or more of memory on laptops, desktops and GPUs, and 12GB on Android devices (Standard is 5.68GB and needs 12GB).
- On CUDA, autoregressive decoding samples with a top-k of at most 1024; a larger top-k runs on Vulkan or CPU.
- Image input is supported in the Swift SDK across Metal, CUDA, Vulkan, and CPU, and is not yet supported in the Kotlin Android SDK.
- The speed tables set Silver files, below 4 bits, against the 4-bit files llama.cpp and MLX ran, so they don't compare matched precision.

## Built on

- [Qwen/Qwen3.5-9B](https://huggingface.co/Qwen/Qwen3.5-9B) (commit `c202236235762e1c871ad0ccb60c8ee5ba337b9a`), Qwen Team, Alibaba Cloud, Apache-2.0.

<!-- model-footer:start -->
## License

Converted weights keep their upstream [Apache License 2.0](https://www.apache.org/licenses/LICENSE-2.0). The Desert Ant SDK and runtime ship under the [Desert Ant Labs Source-Available License](https://license.desertant.com/). Full terms are at the link. Licensing: <licensing@desertant.com>.

Third-party notices for the weights: [`THIRD_PARTY_NOTICES.md`](https://huggingface.co/desert-ant-labs/qwen35-9b/blob/main/THIRD_PARTY_NOTICES.md).

---

© 2026 Desert Ant Labs · <https://desertant.com>
<!-- model-footer:end -->
