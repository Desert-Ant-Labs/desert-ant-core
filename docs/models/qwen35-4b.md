<!-- model:start -->
# Qwen3.5-4B

Compact 4B hybrid model for fast local answers and code.

Converted .antk weights for Qwen3.5-4B, packaged for the Desert Ant SDK.

| | |
| --- | --- |
| **Platforms** | iOS, macOS, tvOS, visionOS, Android, Linux, Windows |
| **Inputs** | Text, image |
| **Upstream** | [Qwen/Qwen3.5-4B](https://huggingface.co/Qwen/Qwen3.5-4B) (Apache-2.0) |
| **Weights** | [v0.2.3](https://huggingface.co/desert-ant-labs/qwen35-4b/tree/v0.2.3) |
| **Status** | Beta |
<!-- model:end -->

Run Qwen3.5-4B locally with the Desert Ant SDK: on Macs, iPhones and iPads with Metal, on NVIDIA GPUs with CUDA, on other GPUs with Vulkan, on Android devices, and on the CPU. Qwen3.5-4B is an open-weight model from the Qwen team at Alibaba Cloud, not trained by Desert Ant Labs. This repository holds the weights converted to `.antk` for the SDK.

With the Desert Ant SDK, Qwen3.5-4B generates 129 tokens/s on a Mac mini M6 and 871 tokens/s on an NVIDIA RTX 5090.

Use Qwen3.5-4B for general chat, coding help, reasoning, and questions about images on laptops, desktops, and phones with 6GB or more of memory.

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
.package(url: "https://github.com/Desert-Ant-Labs/desert-ant-core.git", from: "7.1.0")
```

Then add the `LLM` product to your target.

**Kotlin** ([requirements](../../README.md#android))

```kotlin
implementation(platform("ai.desertant:bom:7.1.0"))
implementation("ai.desertant:llm")
```
<!-- model-install:end -->

## Quickstart

### CLI

Run interactive chat or benchmark Qwen3.5-4B from the terminal with the Desert Ant CLI:

```bash
da run qwen3.5-4b
da bench qwen3.5-4b --share
```

### Swift

```swift
import LLM

let llm = try await LLM.load(.qwen35_4B)
for try await chunk in llm.stream("Summarize what a KV cache stores in two sentences.") {
    print(chunk, terminator: "")
}
```

Pass images alongside text on Apple silicon, CUDA, Vulkan, or CPU:

```swift
import Foundation
import LLM

let llm = try await LLM.load(.qwen35_4B)
let image = try LLMImage(encodedData: Data(contentsOf: imageURL))
let session = try llm.session()
let answer = try await session.respond(to: "What is shown in this image?", images: [image])
```

### Kotlin

```kotlin
import ai.desertant.llm.LLM
import ai.desertant.llm.LLMDescriptor

val llm = LLM.load(context, LLMDescriptor.qwen35_4B)
llm.stream("Summarize what a KV cache stores in two sentences.").collect { print(it) }
```

For multi-turn sessions, thinking mode, and explicit backend selection, see the [LLM guide](../llm.md).

## Files and editions

This repository provides two quantized editions plus the upstream tokenizer. `LLM.load(.qwen35_4B)` loads Desert Ant Silver; `.qwen35_4BStandard` loads Standard.

- **Desert Ant Silver (sub-4-bit):** Mixed 3-bit and 4-bit quantization (4-bit edge layers 0-3 and 28-31, 4-bit down projections across all 32 layers, 3-bit interior gate/up projections on layers 4-27, and 4-bit DeltaNet and full attention) with Qwen3.5's native multi-token prediction (MTP) head and Q8 vision encoder embedded inside the single weight file.
- **Standard 4-bit (NL4):** 4-bit nonlinear quantization across all layers with the Q8 vision encoder embedded inside the weight file.

The embedded Q8 vision encoder adds 361MB to each weight file (loaded lazily on first image on Metal and Vulkan).

| File | Edition | Size | SHA-256 |
| --- | --- | ---: | --- |
| `ant/qwen35-4b-silver.antk` | Desert Ant Silver (sub-4-bit: 4-bit edge layers and down projections, 3-bit interior gate/up, 4-bit attention, embedded native MTP and Q8 vision encoder) | 2.66GB | `51f17be44e4caa90bac726d44f345cababb68e18c78d0253b954b2852c2aa571` |
| `ant/qwen35-4b-nl4.antk` | Standard 4-bit (NL4, embedded Q8 vision encoder) | 2.81GB | `3616efe13f325b7ae02ef931900c723606826b0f6ced7ba16f460bdea49e8df9` |
| `tokenizer.json` | Upstream tokenizer | 12.8MB | `5f9e4d4901a92b997e463c1f46055088b6cca5ca61a6522d1b9f64c4bb81cb42` |

Both editions pin v0.2.3.

## Speed

![Qwen3.5-4B decode speed in tokens/s on each device, with Desert Ant, llama.cpp and MLX](https://raw.githubusercontent.com/Desert-Ant-Labs/desert-ant-core/main/docs/models/assets/qwen35-4b/speed-sdk-7.1.0.png)

| Device | Desert Ant | llama.cpp | MLX |
| --- | ---: | ---: | ---: |
| NVIDIA RTX 5090 (32GB, CUDA) | 871 | 594 |  |
| Mac Studio M3 Ultra (96GB) | 275 |  |  |
| MacBook Pro M4 Max (36GB) | 189 |  |  |
| Mac mini M5 Pro (24GB) | 179 |  |  |
| MacBook Pro M1 Max (32GB) | 142 |  |  |
| Mac mini M6 (32GB) | 129 | 72.3 | 55.6 |
| AMD Radeon 780M (30GB, Vulkan) | 60.5 | 41.1 |  |
| Mac mini M1 (16GB) | 43.6 |  |  |

Decode speed in tokens/s, Desert Ant SDK 7.1.0.

### How we measured

Each engine generated 256 tokens after each of four prompts (code, math, JSON and prose, 48-58 tokens each), greedy, with no stop token. Each figure is the mean of the four prompts' medians over 5 alternating runs (3 runs for MLX on the Mac mini M6 and for llama.cpp on Vulkan; 9 for llama.cpp on RTX 5090).

Desert Ant ran Silver (`v0.2.3`, 2.66GB, sub-4-bit mixed NL3/NL4 with 4-bit `down_proj` across all layers and embedded Q8 vision encoder) with the SDK's default MTP drafting. Without drafting, Desert Ant decoded at 512 tokens/s on RTX 5090 (against llama.cpp Q4_K_M plain 365 and UD-Q3_K_XL plain 376), 60.8 tokens/s on Mac mini M6 (against llama.cpp UD-Q3_K_XL plain 50.8 and MLX 4-bit plain 55.6), and 31.2 tokens/s on AMD Radeon 780M (against llama.cpp plain 25.4). On a 1MP (1024x1024) image, warm 5-run median time to first token is 2.03s on RTX 5090 (0.08s text follow-up), 5.45s on Mac Studio M3 Ultra (0.59s follow-up), 11.8s on MacBook Pro M4 Max, 12.2s on AMD Radeon 780M, 12.6s on Mac mini M5 Pro, 20.2s on Mac mini M6, 22.8s on MacBook Pro M1 Max, and 75.8s on Mac mini M1. llama.cpp ran unsloth's Q4_K_M GGUF files with MTP drafting on CUDA (v1.2.0) and Vulkan (b13531), and UD-Q3_K_XL (2.53GB) with MTP drafting on Mac mini M6 (b13531; on RTX 5090 CUDA, UD-Q3_K_XL reached 598 tokens/s drafted in 3,334MiB VRAM). MLX ran mlx-lm 0.32.2 with the mlx-community 4-bit file without a draft model (mlx-community 3-bit decoded at 67.5 tokens/s plain on Mac mini M6 in 2,682MB active memory, but collapsed on GSM8K quality).

To measure Desert Ant on your own machine, run `da bench qwen3.5-4b --gen-tokens 256 --runs 5`. `da bench` generates 256 tokens greedy with the SDK's default drafting after one short prompt and reports the mean of the runs, so expect figures close to the table rather than equal to it.

## Memory

| Engine | Active memory (text) | With 1MP image | Total memory, weights counted |
| --- | ---: | ---: | ---: |
| Desert Ant (Silver, 2.66GB) | 532MB | 796MB | 3,073MB |
| llama.cpp (UD-Q3_K_XL, 2.53GB) | 886MB |  | 3,415MB |
| MLX (4-bit, 3.03GB) | 3,797MB |  | 3,797MB |

Peak memory while decoding on a Mac mini M6 (32GB), Desert Ant SDK 7.1.0. On AMD Radeon 780M (Vulkan), Desert Ant Silver peaked at 1,873MiB GTT on text and 2,310MiB GTT with a 1MP image. On NVIDIA RTX 5090 (CUDA), Desert Ant Silver peaked at 3,560MiB VRAM on text and 4,138MiB VRAM with a 1MP image, against llama.cpp v1.2.0 Q4_K_M at 3,568MiB VRAM (text-only).

Active memory is the process's peak physical footprint (`phys_footprint`) with the Swift SDK and tokenizer loaded, the memory macOS counts against the app. Desert Ant maps the weight file, so the weights don't count in active memory. MLX copies its weights into its own memory, so its active memory is its total. The total column adds the pages of the weight file held in memory.

## Quality

| Edition / Engine | GSM8K (1,319) | MMLU-Pro (2,000) | BFCL v3 (3,641) | IFBench (300) | LiveCodeBench v6 (131) | ChartQA-250 (vision) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Desert Ant Standard 4-bit (v0.2.1, 2.44GB) | 87.3% (220 items) | 65.5% (200 items) | 74.5% (365 items) | 10.3% |  |  |
| Desert Ant Silver (v0.2.3, 2.66GB) | 86.8% | 58.2% | 75.7% | 5.7% | 19.8% | 86.0% |
| llama.cpp Q4_K_M (2.74GB) | 86.8% (220 items) | 65.5% (200 items) | 82.7% (365 items) | 9.3% |  |  |

Greedy evaluation (`temperature=0`, 8K output cap), Desert Ant SDK 7.1.0. All non-vision text weights in `v0.2.3` are bit-identical to `v0.2.2`. ChartQA-250 ran on a balanced 250-item test subset (125 human, 125 augmented, seed 42, thinking enabled, 16K context, 8K cap, 18 caps, 0 errors), scoring 85.6% human and 86.4% augmented under standard ChartQA relaxed accuracy. On IFBench at an 8K cap, Qwen3.5-4B spends most of its budget in thinking tokens across every runtime (87-94% capped). On matched 200-item unbiased text subsets (`max_tokens=8192`), Desert Ant Silver scored 60.0% MMLU-Pro and 85.0% GSM8K against llama.cpp b13528 UD-Q3_K_XL (2.53GB) at 66.0% MMLU-Pro and 76.0% GSM8K, MLX 4-bit (3.03GB) at 63.0% MMLU-Pro and 80.0% strict (80.5% flexible) GSM8K, and mlx-community 3-bit (2.51GB) at 29.5% MMLU-Pro and 0.0% GSM8K (200/200 output-cap loops).

## Benchmark on your machine

With the Desert Ant CLI from [Install](#install), benchmark Qwen3.5-4B:

```bash
da bench qwen3.5-4b --gen-tokens 256 --runs 5
```

Speeds and memory on more devices: <https://desertant.com/kernels>

## Limitations

- Quantized 4-bit and sub-4-bit Silver weights are lossy relative to the upstream BF16 checkpoint.
- Capability boundaries, factual accuracy, and safety behavior follow the upstream `Qwen/Qwen3.5-4B` model.
- Sustained decode speeds on phones are lower than cold-run burst speeds under thermal throttling.
- On CUDA, autoregressive decoding samples with a top-k of at most 1024; a larger top-k runs on Vulkan or CPU.
- Image input is supported in the Swift SDK across Metal, CUDA, Vulkan, and CPU, and is not yet supported in the Kotlin Android SDK.
- The speed tables set Silver files, below 4 bits, against the 4-bit files llama.cpp and MLX ran, so they don't compare matched precision.

## Built on

- [Qwen/Qwen3.5-4B](https://huggingface.co/Qwen/Qwen3.5-4B) (commit `851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a`), Qwen Team, Alibaba Cloud, Apache-2.0.

<!-- model-footer:start -->
## License

Converted weights keep their upstream [Apache License 2.0](https://www.apache.org/licenses/LICENSE-2.0). The Desert Ant SDK and runtime ship under the [Desert Ant Labs Source-Available License](https://license.desertant.com/). Full terms are at the link. Licensing: <licensing@desertant.com>.

Third-party notices for the weights: [`THIRD_PARTY_NOTICES.md`](https://huggingface.co/desert-ant-labs/qwen35-4b/blob/main/THIRD_PARTY_NOTICES.md).

---

© 2026 Desert Ant Labs · <https://desertant.com>
<!-- model-footer:end -->
