<!-- model:start -->
# Gemma 4 E4B

Compact 4B-effective model for daily local chat.

Converted .antk weights for Google DeepMind's Gemma 4 E4B-it, packaged for the Desert Ant SDK.

| | |
| --- | --- |
| **Platforms** | iOS, macOS, tvOS, visionOS, Android, Linux, Windows |
| **Upstream** | [google/gemma-4-E4B-it](https://huggingface.co/google/gemma-4-E4B-it) (Apache-2.0) |
| **Weights** | [v0.2.2](https://huggingface.co/desert-ant-labs/gemma4-e4b/tree/v0.2.2) |
| **Status** | Beta |
<!-- model:end -->

Run Gemma 4 E4B on device with the Desert Ant SDK: on Macs, iPhones and iPads with Metal, on NVIDIA GPUs with CUDA, on other GPUs with Vulkan, on Android devices, and on the CPU. Gemma 4 E4B is an open-weight model from Google DeepMind, not trained by Desert Ant Labs. This repository holds the weights converted to `.antk` for the SDK.

With the Desert Ant SDK, Gemma 4 E4B generates 68.1 tokens/s on a Mac mini M4 and 483 tokens/s on an NVIDIA RTX 5090.

Use Gemma 4 E4B for daily local chat, writing, and summarization on laptops, desktops, and phones with 8GB or more of memory.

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

Run interactive chat or benchmark Gemma 4 E4B from the terminal with the Desert Ant CLI:

```bash
da run gemma-4-e4b
da bench gemma-4-e4b --share
```

### Swift

```swift
import LLM

let llm = try await LLM.load(.gemma4E4B)
for try await chunk in llm.stream("Summarize what a KV cache stores in two sentences.") {
    print(chunk, terminator: "")
}
```

### Kotlin

```kotlin
import ai.desertant.llm.LLM
import ai.desertant.llm.LLMDescriptor

val llm = LLM.load(context, LLMDescriptor.gemma4E4B)
llm.stream("Summarize what a KV cache stores in two sentences.").collect { print(it) }
```

For multi-turn sessions, thinking mode, and explicit backend selection, see the [LLM guide](../llm.md).

## Files and editions

This repository provides two quantized editions, two speculative draft heads, and the upstream tokenizer. `LLM.load(.gemma4E4B)` loads Desert Ant Silver; `.gemma4E4BStandard` loads Standard.

- **Desert Ant Silver (sub-4-bit):** Mixed 3-bit and 4-bit quantization (4-bit KV-owning layers 0-23 and final layer 41, 3-bit interior FFN layers 24-40, 4-bit attention).
- **Standard 4-bit (NL4):** 4-bit nonlinear quantization across transformer layers with 8-bit per-layer embeddings.

| File | Edition | Size | SHA-256 |
| --- | --- | ---: | --- |
| `ant/gemma4-e4b-silver.antk` | Desert Ant Silver (sub-4-bit: 4-bit KV-owning layers, 3-bit interior FFN, 4-bit attention) | 5.59GB | `35e4f9aa35a9114e1f3ccaade28c4f7233499d411ef0bb6eb2f15666ed1ada74` |
| `ant/gemma4-e4b-nl4.antk` | Standard 4-bit (NL4 + 8-bit PLE) | 5.75GB | `bb42ae3e63bcfb66d0796d9bb06e6762415c70ebd389f39ebd17e5a4d6dac3be` |
| `ant/gemma4-e4b-assistant-mtp.antk` | Google Gemma 4 E4B-it Assistant MTP draft head | 51.0MB | `f8611c10a044cf095389deda7a8cb033b833d0445d3aad5e830f750a87791f69` |
| `ant/gemma4-e4b-eagle3.antk` | EAGLE-3 speculative draft head (4-bit NL4) | 90.2MB | `774dadd7bfb6871b2b8131ca180fc82c5b75b7763705c49496f76e6011d0c6cc` |
| `tokenizer.json` | Upstream tokenizer | 32.2MB | `91d9cf86906f78e197021fda88214d448e5c120665d0243a8e776e046986c6bc` |

Silver pins v0.2.2; Standard pins v0.2.1.

## Speed

![Gemma 4 E4B decode speed in tokens/s on each device, with Desert Ant, llama.cpp and MLX](https://raw.githubusercontent.com/Desert-Ant-Labs/desert-ant-core/main/docs/models/assets/gemma4-e4b/speed-sdk-7.0.1.png)

| Device | Desert Ant | llama.cpp | MLX |
| --- | ---: | ---: | ---: |
| NVIDIA RTX 5090 (32GB) | 483 | 626 |  |
| Mac mini M4 (24GB) | 68.1 | 56.5 | 34.5 |

Decode speed in tokens/s, Desert Ant SDK 7.0.1.

### How we measured

Each engine generated 256 tokens after each of four prompts (code, math, JSON and prose, 50-61 tokens each), greedy, with no stop token. Each figure is the median over 5 runs of the four prompts, except 9 for llama.cpp on the RTX 5090.

Desert Ant ran with the SDK's default drafting. llama.cpp v1.2.0 ran Q4_K_M GGUF files with Google's MTP assistant draft model. MLX ran mlx-lm 0.32.2 with the mlx-community 4-bit file, without a draft model. Desert Ant ran Silver files, below 4 bits; llama.cpp and MLX ran 4-bit files, in the versions publicly available at the moment of testing.

To measure Desert Ant on your own machine, run `da bench gemma-4-e4b --gen-tokens 256 --runs 5`. `da bench` generates 256 tokens greedy with the SDK's default drafting after one short prompt and reports the mean of the runs, so expect figures close to the table rather than equal to it.

## Memory

| Engine | Active memory | Total memory, weights counted |
| --- | ---: | ---: |
| Desert Ant | 309MB | 5,326MB |
| llama.cpp | 544MB | 5,290MB |
| MLX | 5,158MB | 5,158MB |

Peak memory while decoding on a Mac mini M4 (24GB), Desert Ant SDK 7.0.1.

Active memory is the process's peak physical footprint, the memory macOS counts against the app. Desert Ant and llama.cpp map the weight file, so the weights don't count in it. MLX copies its weights into its own memory, so its active memory is its total. The total adds the pages of the weight file held in memory.

## Benchmark on your machine

With the Desert Ant CLI from [Install](#install), benchmark Gemma 4 E4B:

```bash
da bench gemma-4-e4b --gen-tokens 256 --runs 5
```

Speeds and memory on more devices: <https://desertant.com/kernels>

## Limitations

- Quantized 4-bit and sub-4-bit Silver weights are lossy relative to the upstream BF16 checkpoint.
- This repository contains text-only weights; multimodal encoders from the upstream Gemma 4 checkpoint are not included.
- Capability boundaries, factual accuracy, and safety behavior follow the upstream `google/gemma-4-E4B-it` model.
- Sustained decode speeds on phones are lower than cold-run burst speeds under thermal throttling.
- On CUDA, autoregressive decoding samples with a top-k of at most 1024; a larger top-k runs on Vulkan or CPU.
- The speed tables set Silver files, below 4 bits, against the 4-bit files llama.cpp and MLX ran, so they don't compare matched precision.

## Built on

- [google/gemma-4-E4B-it](https://huggingface.co/google/gemma-4-E4B-it) (commit `4ecc2ba63bcac23ba4a767fc87025b1450f84c9c`), Google DeepMind, Apache-2.0.
- [google/gemma-4-E4B-it-assistant](https://huggingface.co/google/gemma-4-E4B-it-assistant) (commit `8d0031ea8c2109e2b1e86bb9368a4539b537f80a`), Google DeepMind, Apache-2.0.

<!-- model-footer:start -->
## License

Converted weights keep their upstream [Apache License 2.0](https://www.apache.org/licenses/LICENSE-2.0). The Desert Ant SDK and runtime ship under the [Desert Ant Labs Source-Available License](https://license.desertant.com/). Full terms are at the link. Licensing: <licensing@desertant.com>.

Third-party notices for the weights: [`THIRD_PARTY_NOTICES.md`](https://huggingface.co/desert-ant-labs/gemma4-e4b/blob/main/THIRD_PARTY_NOTICES.md).

---

© 2026 Desert Ant Labs · <https://desertant.com>
<!-- model-footer:end -->
