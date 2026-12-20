<!-- model:start -->
# Qwen3.5-9B

All-purpose 9B model for local writing and code.

Converted .antk weights for Qwen3.5-9B, packaged for the Desert Ant SDK.

| | |
| --- | --- |
| **Platforms** | iOS, macOS, tvOS, visionOS, Android, Linux, Windows |
| **Upstream** | [Qwen/Qwen3.5-9B](https://huggingface.co/Qwen/Qwen3.5-9B) (Apache-2.0) |
| **Weights** | [v0.2.2](https://huggingface.co/desert-ant-labs/qwen35-9b/tree/v0.2.2) |
| **Status** | Beta |
<!-- model:end -->

Run Qwen3.5-9B on device with the Desert Ant SDK: on Apple silicon Macs with Metal, on NVIDIA GPUs with CUDA, on other GPUs with Vulkan, on Android devices, and on the CPU. Qwen3.5-9B is an open-weight model from the Qwen team at Alibaba Cloud, not trained by Desert Ant Labs. This repository holds the weights converted to `.antk` for the SDK.

With the Desert Ant SDK, Qwen3.5-9B generates 50.9 tokens/s on a Mac mini M4 and 584 tokens/s on an NVIDIA RTX 5090.

Use Qwen3.5-9B for writing, coding, and structured reasoning on laptops and desktops with 8GB or more of memory, and on Android devices with 12GB.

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

### Kotlin

```kotlin
import ai.desertant.llm.LLM
import ai.desertant.llm.LLMDescriptor

val llm = LLM.load(context, LLMDescriptor.qwen35_9B)
llm.stream("Summarize what a KV cache stores in two sentences.").collect { print(it) }
```

For multi-turn sessions, thinking mode, and explicit backend selection, see the [LLM guide](../llm.md).

## Files and editions

This repository provides two quantized editions plus the upstream tokenizer. `LLM.load(.qwen35_9B)` loads Desert Ant Silver; `.qwen35_9BStandard` loads Standard. Both editions carry Qwen3.5's native multi-token prediction (MTP) head inside the file.

- **Desert Ant Silver (sub-4-bit):** Mixed 3-bit and 4-bit quantization (4-bit edge layers 0-3 and 28-31, 4-bit down projections across all 32 layers, 3-bit interior gate/up projections on layers 4-27, and 4-bit DeltaNet and full attention).
- **Standard 4-bit (NL4):** 4-bit nonlinear quantization across all layers.

| File | Edition | Size | SHA-256 |
| --- | --- | ---: | --- |
| `ant/qwen35-9b-silver.antk` | Desert Ant Silver (sub-4-bit: 4-bit edge layers and down projections, 3-bit interior gate/up, 4-bit attention, embedded native MTP) | 4.89GB | `aa3a0e1410efda7fbb618b90bbceac3ddea9bd19dd5dd60a546adc9b1d38065d` |
| `ant/qwen35-9b-nl4.antk` | Standard 4-bit (NL4, embedded native MTP) | 5.19GB | `4abdb3faf22db93ac7d40a46d26a545200e9f69464928b7c01e7183b7ebcb8a5` |
| `tokenizer.json` | Upstream tokenizer | 12.8MB | `5f9e4d4901a92b997e463c1f46055088b6cca5ca61a6522d1b9f64c4bb81cb42` |

Silver pins v0.2.2; Standard pins v0.2.1.

## Speed

![Qwen3.5-9B decode speed in tokens/s on each device, with Desert Ant, llama.cpp and MLX](https://raw.githubusercontent.com/Desert-Ant-Labs/desert-ant-core/main/docs/models/assets/qwen35-9b/speed-sdk-7.0.1.png)

| Device | Desert Ant | llama.cpp | MLX |
| --- | ---: | ---: | ---: |
| NVIDIA RTX 5090 (32GB) | 584 | 441 |  |
| Mac mini M6 (32GB) | 76.0 |  | 31.3 |
| Mac mini M4 (24GB) | 50.9 | 32.2 | 21.5 |

Decode speed in tokens/s, Desert Ant SDK 7.0.1.

### How we measured

Each engine generated 256 tokens after each of four prompts (code, math, JSON and prose, 51-65 tokens each), greedy, with no stop token. Each figure is the median over 5 runs of the four prompts, except 9 for llama.cpp on the RTX 5090 and 3 on the Mac mini M6.

Desert Ant ran with the SDK's default drafting. llama.cpp v1.2.0 ran unsloth's Q4_K_M GGUF files with MTP drafting from the MTP layers inside those files. MLX ran mlx-lm 0.32.2 with the mlx-community 4-bit file, without a draft model. Desert Ant ran Silver files, below 4 bits; llama.cpp and MLX ran 4-bit files, in the versions publicly available at the moment of testing.

To measure Desert Ant on your own machine, run `da bench qwen3.5-9b --gen-tokens 256 --runs 5`. `da bench` generates 256 tokens greedy with the SDK's default drafting after one short prompt and reports the mean of the runs, so expect figures close to the table rather than equal to it.

## Memory

| Engine | Active memory | Total memory, weights counted |
| --- | ---: | ---: |
| Desert Ant | 479MB | 5,043MB |
| llama.cpp | 1,339MB | 6,935MB |
| MLX | 6,121MB | 6,121MB |

Peak memory while decoding on a Mac mini M4 (24GB), Desert Ant SDK 7.0.1.

Active memory is the process's peak physical footprint, the memory macOS counts against the app. Desert Ant and llama.cpp map the weight file, so the weights don't count in it. MLX copies its weights into its own memory, so its active memory is its total. The total adds the pages of the weight file held in memory.

## Benchmark on your machine

With the Desert Ant CLI from [Install](#install), benchmark Qwen3.5-9B:

```bash
da bench qwen3.5-9b --gen-tokens 256 --runs 5
```

Speeds and memory on more devices: <https://desertant.com/kernels>

## Limitations

- Quantized sub-4-bit Silver weights are lossy relative to the upstream BF16 checkpoint.
- Capability boundaries, factual accuracy, and safety behavior follow the upstream `Qwen/Qwen3.5-9B` model.
- The 4.89GB weight file needs 8GB or more of memory on laptops, desktops and GPUs, and 12GB on Android devices.
- On CUDA, autoregressive decoding samples with a top-k of at most 1024; a larger top-k runs on Vulkan or CPU.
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
