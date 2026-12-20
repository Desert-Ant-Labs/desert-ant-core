<!-- model:start -->
# Qwen3.5-4B

Compact 4B hybrid model for fast local answers and code.

Converted .antk weights for Qwen3.5-4B, packaged for the Desert Ant SDK.

| | |
| --- | --- |
| **Platforms** | iOS, macOS, tvOS, visionOS, Android, Linux, Windows |
| **Upstream** | [Qwen/Qwen3.5-4B](https://huggingface.co/Qwen/Qwen3.5-4B) (Apache-2.0) |
| **Weights** | [v0.2.2](https://huggingface.co/desert-ant-labs/qwen35-4b/tree/v0.2.2) |
| **Status** | Beta |
<!-- model:end -->

Run Qwen3.5-4B on device with the Desert Ant SDK: on Macs, iPhones and iPads with Metal, on NVIDIA GPUs with CUDA, on other GPUs with Vulkan, on Android devices, and on the CPU. Qwen3.5-4B is an open-weight model from the Qwen team at Alibaba Cloud, not trained by Desert Ant Labs. This repository holds the weights converted to `.antk` for the SDK.

With the Desert Ant SDK, Qwen3.5-4B generates 78.5 tokens/s on a Mac mini M4 and 794 tokens/s on an NVIDIA RTX 5090.

Use Qwen3.5-4B for general chat, coding help, and reasoning on laptops, desktops, and phones with 6GB or more of memory.

<!-- model-install:start -->
## Install

**Swift** ([requirements](../../README.md#swift))

```swift
.package(url: "https://github.com/Desert-Ant-Labs/desert-ant-core.git", from: "7.0.3")
```

Then add the `LLM` product to your target.

**Kotlin** ([requirements](../../README.md#android))

```kotlin
implementation(platform("ai.desertant:bom:7.0.3"))
implementation("ai.desertant:llm")
```

**CLI** ([Desert Ant CLI](https://github.com/Desert-Ant-Labs/desert-ant-cli))

On macOS or Linux:

```bash
curl -fsSL https://raw.githubusercontent.com/Desert-Ant-Labs/desert-ant-cli/main/install.sh | sh
```

On Windows, from PowerShell:

```shell
irm https://raw.githubusercontent.com/Desert-Ant-Labs/desert-ant-cli/main/install.ps1 | iex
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

- **Desert Ant Silver (sub-4-bit):** Mixed 3-bit and 4-bit quantization (4-bit edge layers 0-3 and 28-31, 4-bit down projections across all 32 layers, 3-bit interior gate/up projections on layers 4-27, and 4-bit DeltaNet and full attention) with Qwen3.5's native multi-token prediction (MTP) head embedded inside the single weight file.
- **Standard 4-bit (NL4):** 4-bit nonlinear quantization across all layers.

| File | Edition | Size | SHA-256 |
| --- | --- | ---: | --- |
| `ant/qwen35-4b-silver.antk` | Desert Ant Silver (sub-4-bit: 4-bit edge layers and down projections, 3-bit interior gate/up, 4-bit attention, embedded native MTP) | 2.30GB | `496a9e96ae188fe7a685705cf412ba3c8882544026493832ed76774fb4783112` |
| `ant/qwen35-4b-nl4.antk` | Standard 4-bit (NL4) | 2.44GB | `4bc92f1f78b456abd12b7245a626ff33b7152aac1c646e0c5a9d2a3972f436bf` |
| `tokenizer.json` | Upstream tokenizer | 12.8MB | `5f9e4d4901a92b997e463c1f46055088b6cca5ca61a6522d1b9f64c4bb81cb42` |

Silver pins v0.2.2; Standard pins v0.2.1.

## Speed

![Qwen3.5-4B decode speed in tokens/s on each device, with Desert Ant, llama.cpp and MLX](https://raw.githubusercontent.com/Desert-Ant-Labs/desert-ant-core/main/docs/models/assets/qwen35-4b/speed-sdk-7.0.1.png)

| Device | Desert Ant | llama.cpp | MLX |
| --- | ---: | ---: | ---: |
| NVIDIA RTX 5090 (32GB) | 794 | 594 |  |
| Mac mini M6 (32GB) | 122 |  | 55.6 |
| Mac mini M4 (24GB) | 78.5 | 50.2 | 38.5 |

Decode speed in tokens/s, Desert Ant SDK 7.0.1.

### How we measured

Each engine generated 256 tokens after each of four prompts (code, math, JSON and prose, 51-65 tokens each), greedy, with no stop token. Each figure is the median over 5 runs of the four prompts, except 9 for llama.cpp on the RTX 5090 and 3 on the Mac mini M6.

Desert Ant ran with the SDK's default drafting. llama.cpp v1.2.0 ran unsloth's Q4_K_M GGUF files with MTP drafting from the MTP layers inside those files. MLX ran mlx-lm 0.32.2 with the mlx-community 4-bit file, without a draft model. Desert Ant ran Silver files, below 4 bits; llama.cpp and MLX ran 4-bit files, in the versions publicly available at the moment of testing.

To measure Desert Ant on your own machine, run `da bench qwen3.5-4b --gen-tokens 256 --runs 5`. `da bench` generates 256 tokens greedy with the SDK's default drafting after one short prompt and reports the mean of the runs, so expect figures close to the table rather than equal to it.

## Memory

| Engine | Active memory | Total memory, weights counted |
| --- | ---: | ---: |
| Desert Ant | 457MB | 2,518MB |
| llama.cpp | 1,332MB | 4,035MB |
| MLX | 3,676MB | 3,676MB |

Peak memory while decoding on a Mac mini M4 (24GB), Desert Ant SDK 7.0.1.

Active memory is the process's peak physical footprint, the memory macOS counts against the app. Desert Ant and llama.cpp map the weight file, so the weights don't count in it. MLX copies its weights into its own memory, so its active memory is its total. The total adds the pages of the weight file held in memory.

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
