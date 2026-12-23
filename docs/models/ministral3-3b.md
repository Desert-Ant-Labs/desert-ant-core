<!-- model:start -->
# Ministral 3 3B

Fast 3B language model running natively on device.

Converted .antk weights for Mistral AI's Ministral 3 3B Instruct, packaged for the Desert Ant SDK.

| | |
| --- | --- |
| **Platforms** | iOS, macOS, tvOS, visionOS, Android, Linux, Windows |
| **Inputs** | Text |
| **Upstream** | [mistralai/Ministral-3-3B-Instruct-2512-BF16](https://huggingface.co/mistralai/Ministral-3-3B-Instruct-2512-BF16) (Apache-2.0) |
| **Weights** | [v0.2.2](https://huggingface.co/desert-ant-labs/ministral3-3b/tree/v0.2.2) |
| **Status** | Beta |
<!-- model:end -->

Run Ministral 3 3B locally with the Desert Ant SDK: on Macs, iPhones and iPads with Metal, on NVIDIA GPUs with CUDA, on other GPUs with Vulkan, on Android devices, and on the CPU. Ministral 3 3B is an open-weight model from Mistral AI, not trained by Desert Ant Labs. This repository holds the weights converted to `.antk` for the SDK.

With the Desert Ant SDK, Ministral 3 3B generates 121 tokens/s on a Mac mini M6 and 898 tokens/s on an NVIDIA RTX 5090.

Use Ministral 3 3B for low-latency chat, drafting, extraction, and local assistant tasks on laptops, desktops, and phones with 4GB or more of memory.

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

Run interactive chat or benchmark Ministral 3 3B from the terminal with the Desert Ant CLI:

```bash
da run ministral-3-3b
da bench ministral-3-3b --share
```

### Swift

```swift
import LLM

let llm = try await LLM.load(.ministral3_3B)
for try await chunk in llm.stream("Summarize what a KV cache stores in two sentences.") {
    print(chunk, terminator: "")
}
```

### Kotlin

```kotlin
import ai.desertant.llm.LLM
import ai.desertant.llm.LLMDescriptor

val llm = LLM.load(context, LLMDescriptor.ministral3_3B)
llm.stream("Summarize what a KV cache stores in two sentences.").collect { print(it) }
```

For multi-turn sessions, chat templates, and explicit backend selection, see the [LLM guide](../llm.md).

## Files and editions

This repository provides two quantized editions, a standalone EAGLE-3 speculative draft head, and the upstream tokenizer. `LLM.load(.ministral3_3B)` loads Desert Ant Silver; `.ministral3_3BStandard` loads Standard. Both editions carry the EAGLE-3 head inside the file.

- **Desert Ant Silver (sub-4-bit):** Mixed 3-bit and 4-bit quantization (4-bit boundary layers 0-3 and 24-25 plus 4-bit down projections across all 26 layers; 3-bit interior attention and gate/up projections on layers 4-23) for lower memory use and faster decode.
- **Standard 4-bit (NL4):** 4-bit nonlinear quantization across all transformer layers.

| File | Edition | Size | SHA-256 |
| --- | --- | ---: | --- |
| `ant/ministral-3-3b-silver.antk` | Desert Ant Silver (sub-4-bit: 4-bit layers 0-3, 24-25, and all down projections; 3-bit interior layers 4-23; EAGLE-3 head) | 1.84GB | `1f0fe700f7b7d595fe14a8f5db15119f49add105f944b8af039472e872383591` |
| `ant/ministral3-3b-nl4.antk` | Standard 4-bit (NL4, EAGLE-3 head) | 2.06GB | `962bb674764ac0d98ad16916bc5cfe7be0e38d96301757430fced1532b25ec6f` |
| `ant/ministral-3-3b-eagle3.antk` | EAGLE-3 speculative draft head (4-bit NL4) | 117.0MB | `17fcb8e3fbe5a5d31b848718234486cf3cce2b914189c6985a7efce574767798` |
| `tokenizer.json` | Upstream tokenizer | 17.1MB | `d5f6046775b112f0e2d456ee9dba450684ab964fe5c4e231599bdc6773028135` |

Silver pins v0.2.2; Standard pins v0.2.1.

## Speed

![Ministral 3 3B decode speed in tokens/s on each device, with Desert Ant, llama.cpp and MLX](https://raw.githubusercontent.com/Desert-Ant-Labs/desert-ant-core/main/docs/models/assets/ministral3-3b/speed-sdk-7.1.0.png)

| Device | Desert Ant | llama.cpp | MLX |
| --- | ---: | ---: | ---: |
| NVIDIA RTX 5090 (32GB, CUDA) | 898 | 448 |  |
| Mac Studio M3 Ultra (96GB) | 266 |  |  |
| MacBook Pro M4 Max (36GB) | 199 |  |  |
| Mac mini M5 Pro (24GB) | 177 |  |  |
| Mac mini M6 (32GB) | 121 | 70.9 | 69.9 |
| AMD Radeon 780M (30GB, Vulkan) | 64.5 | 34.1 |  |
| Mac mini M1 (16GB) | 39.5 |  |  |

Decode speed in tokens/s, Desert Ant SDK 7.1.0.

### How we measured

Each engine generated 256 tokens after each of four prompts (code, math, JSON and prose, 49-59 tokens each), greedy, with no stop token. Each figure is the mean of the four prompts' medians over 5 alternating runs (3 runs on Vulkan and for MLX on the Mac mini M6; 9 for llama.cpp on RTX 5090). Weights and decode kernels carried over unchanged from SDK 7.0.3, where these rows were originally measured.

Desert Ant ran Silver (`v0.2.2`, 1.84GB, sub-4-bit mixed NL3/NL4) with the SDK's default EAGLE-3 draft head. Neither llama.cpp nor MLX has a draft model for Ministral 3 3B. Without drafting, Desert Ant decoded at 677 tokens/s on RTX 5090 (against llama.cpp Q4_K_M plain 448 and UD-Q3_K_XL plain 459), 84.9 tokens/s on Mac mini M6 (against llama.cpp UD-Q3_K_XL plain 70.9 and MLX plain 69.9), and 41.5 tokens/s on AMD Radeon 780M (against llama.cpp plain 34.1). llama.cpp ran Q4_K_M GGUF files on CUDA (v1.2.0) and Vulkan (b13531), and UD-Q3_K_XL (1.86GB) on Mac mini M6 (b13531; on RTX 5090 CUDA, UD-Q3_K_XL decoded at 459 tokens/s plain in 2,832MiB VRAM). MLX ran mlx-lm 0.32.2 with the mlx-community 4-bit file.

To measure Desert Ant on your own machine, run `da bench ministral-3-3b --gen-tokens 256 --runs 5`. `da bench` generates 256 tokens greedy with the SDK's default drafting after one short prompt and reports the mean of the runs, so expect figures close to the table rather than equal to it.

## Memory

| Engine | Active memory | Total memory, weights counted |
| --- | ---: | ---: |
| Desert Ant (Silver, 1.84GB) | 708MB | 2,552MB |
| llama.cpp (UD-Q3_K_XL, 1.86GB) | 713MB | 2,569MB |
| MLX (4-bit, 2.75GB) | 2,778MB | 2,778MB |

Peak memory while decoding on a Mac mini M6 (32GB), Desert Ant SDK 7.0.3 (3-run median). On NVIDIA RTX 5090 (CUDA), Desert Ant Silver peaked at 2,980MiB VRAM against llama.cpp v1.2.0 Q4_K_M at 3,130MiB VRAM.

Active memory is the process's peak physical footprint, the memory macOS counts against the app. Desert Ant maps the weight file, so the weights don't count in active memory. MLX copies its weights into its own memory, so its active memory is its total. The total column adds the pages of the weight file held in memory.

## Quality

| Edition / Engine | GSM8K (1,319) | MMLU-Pro (2,000) | BFCL v3 (3,641) | IFBench (300) | LiveCodeBench v6 (131) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Upstream BF16 reference | 84.2% | 51.0% | 72.3% | 25.7% | 22.9% |
| Desert Ant Silver (v0.2.2, 1.84GB) | 82.1% | 49.7% | 71.9% | 23.7% | 19.8% |

On matched 200-item unbiased subsets (`temperature=0`, `max_tokens=8192`), Desert Ant Silver (1.84GB) scored 53.5% MMLU-Pro and 79.0% strict (82.5% flexible) GSM8K, against llama.cpp Q4_K_M (2.15GB) at 44.0% MMLU-Pro and 77.0% strict (84.5% flexible) GSM8K, llama.cpp b13528 UD-Q3_K_XL (1.86GB) at 47.5% MMLU-Pro and 68.5% strict (82.0% flexible) GSM8K, and MLX 4-bit (2.75GB) at 57.5% MMLU-Pro and 68.5% strict (82.0% flexible) GSM8K.

## Benchmark on your machine

With the Desert Ant CLI from [Install](#install), benchmark Ministral 3 3B:

```bash
da bench ministral-3-3b --gen-tokens 256 --runs 5
```

Speeds and memory on more devices: <https://desertant.com/kernels>

## Limitations

- Quantized 4-bit and sub-4-bit Silver weights are lossy relative to the upstream BF16 checkpoint.
- Capability boundaries, factual accuracy, and safety behavior follow the upstream `mistralai/Ministral-3-3B-Instruct-2512-BF16` model.
- Sustained decode speeds on phones are lower than cold-run burst speeds under thermal throttling.
- On CUDA, autoregressive decoding samples with a top-k of at most 1024; a larger top-k runs on Vulkan or CPU.
- The speed tables set Silver files, below 4 bits, against the 4-bit files llama.cpp and MLX ran, so they don't compare matched precision.

## Built on

- [mistralai/Ministral-3-3B-Instruct-2512-BF16](https://huggingface.co/mistralai/Ministral-3-3B-Instruct-2512-BF16) (commit `ef287ce8b4b5f858eaf679e9d6402265beb8624f`), Mistral AI, Apache-2.0.

<!-- model-footer:start -->
## License

Converted weights keep their upstream [Apache License 2.0](https://www.apache.org/licenses/LICENSE-2.0). The Desert Ant SDK and runtime ship under the [Desert Ant Labs Source-Available License](https://license.desertant.com/). Full terms are at the link. Licensing: <licensing@desertant.com>.

Third-party notices for the weights: [`THIRD_PARTY_NOTICES.md`](https://huggingface.co/desert-ant-labs/ministral3-3b/blob/main/THIRD_PARTY_NOTICES.md).

---

© 2026 Desert Ant Labs · <https://desertant.com>
<!-- model-footer:end -->
