<!-- model:start -->
# Ministral 3 3B

Fast 3B language model running natively on device.

Converted .antk weights for Mistral AI's Ministral 3 3B Instruct, packaged for the Desert Ant SDK.

| | |
| --- | --- |
| **Platforms** | iOS, macOS, tvOS, visionOS, Android, Linux, Windows |
| **Upstream** | [mistralai/Ministral-3-3B-Instruct-2512-BF16](https://huggingface.co/mistralai/Ministral-3-3B-Instruct-2512-BF16) (Apache-2.0) |
| **Weights** | [v0.2.2](https://huggingface.co/desert-ant-labs/ministral3-3b/tree/v0.2.2) |
| **Status** | Beta |
<!-- model:end -->

Run Ministral 3 3B on device with the Desert Ant SDK: on Macs, iPhones and iPads with Metal, on NVIDIA GPUs with CUDA, on other GPUs with Vulkan, on Android devices, and on the CPU. Ministral 3 3B is an open-weight model from Mistral AI, not trained by Desert Ant Labs. This repository holds the weights converted to `.antk` for the SDK.

With the Desert Ant SDK, Ministral 3 3B generates 71.9 tokens/s on a Mac mini M4 and 834 tokens/s on an NVIDIA RTX 5090.

Use Ministral 3 3B for low-latency chat, drafting, extraction, and local assistant tasks on laptops, desktops, and phones with 4GB or more of memory.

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

![Ministral 3 3B decode speed in tokens/s on each device, with Desert Ant, llama.cpp and MLX](https://raw.githubusercontent.com/Desert-Ant-Labs/desert-ant-core/main/docs/models/assets/ministral3-3b/speed-sdk-7.0.1.png)

| Device | Desert Ant | llama.cpp | MLX |
| --- | ---: | ---: | ---: |
| NVIDIA RTX 5090 (32GB) | 834 | 448 |  |
| Mac mini M4 (24GB) | 71.9 | 43.1 | 49.4 |

Decode speed in tokens/s, Desert Ant SDK 7.0.1.

### How we measured

Each engine generated 256 tokens after each of four prompts (code, math, JSON and prose, 48-56 tokens each), greedy, with no stop token. Each figure is the median over 5 runs of the four prompts, except 9 for llama.cpp on the RTX 5090.

Desert Ant ran with the SDK's default drafting. llama.cpp v1.2.0 ran Q4_K_M GGUF files without drafting, since it has no draft model for Ministral 3 3B. On the RTX 5090 its only drafting mode, ngram-mod, drafts from earlier replies to the same prompt, so we left it out. MLX ran mlx-lm 0.32.2 with the mlx-community 4-bit file, without a draft model. Desert Ant ran Silver files, below 4 bits; llama.cpp and MLX ran 4-bit files, in the versions publicly available at the moment of testing.

To measure Desert Ant on your own machine, run `da bench ministral-3-3b --gen-tokens 256 --runs 5`. `da bench` generates 256 tokens greedy with the SDK's default drafting after one short prompt and reports the mean of the runs, so expect figures close to the table rather than equal to it.

## Memory

| Engine | Active memory | Total memory, weights counted |
| --- | ---: | ---: |
| Desert Ant | 704MB | 2,367MB |
| llama.cpp | 867MB | 2,914MB |
| MLX | 2,685MB | 2,685MB |

Peak memory while decoding on a Mac mini M4 (24GB), Desert Ant SDK 7.0.1.

Active memory is the process's peak physical footprint, the memory macOS counts against the app. Desert Ant and llama.cpp map the weight file, so the weights don't count in it. MLX copies its weights into its own memory, so its active memory is its total. The total adds the pages of the weight file held in memory.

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
