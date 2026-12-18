<!-- model:start -->
# Gemma 4 E4B

Compact 4B-effective model for daily local chat.

Converted .antk weights for Google DeepMind's Gemma 4 E4B-it, packaged for the Desert Ant SDK.

| | |
| --- | --- |
| **Platforms** | iOS, macOS, tvOS, visionOS, Android, Linux, Windows |
| **Upstream** | [google/gemma-4-E4B-it](https://huggingface.co/google/gemma-4-E4B-it) (Apache-2.0) |
| **Weights** | [v0.2.1](https://huggingface.co/desert-ant-labs/gemma4-e4b/tree/v0.2.1) |
| **Status** | Beta |
<!-- model:end -->

Run Gemma 4 E4B on device with the Desert Ant SDK: on Macs, iPhones and iPads with Metal, on NVIDIA GPUs with CUDA, on other GPUs with Vulkan, on Android devices, and on the CPU. Gemma 4 E4B is an open-weight model from Google DeepMind, not trained by Desert Ant Labs. This repository holds the weights converted to `.antk` for the SDK.

Speeds and memory on each device: <https://desertant.com/kernels>

Use Gemma 4 E4B for daily local chat, writing, and summarization on laptops, desktops, and phones with 8GB or more of memory. Per-layer embeddings stream from memory-mapped storage, keeping active GPU memory at 2.13GB for the Silver edition.

<!-- model-install:start -->
## Install

**Swift** ([requirements](../../README.md#swift))

```swift
.package(url: "https://github.com/Desert-Ant-Labs/desert-ant-core.git", from: "7.0.2")
```

Then add the `LLM` product to your target.

**Kotlin** ([requirements](../../README.md#android))

```kotlin
implementation(platform("ai.desertant:bom:7.0.2"))
implementation("ai.desertant:llm")
```
<!-- model-install:end -->

## Quickstart

### CLI

Run interactive chat or benchmark Gemma 4 E4B from the terminal with the Desert Ant CLI:

```bash
da run gemma-4-e4b
da bench gemma-4-e4b --compare --share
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

- **Desert Ant Silver (sub-4-bit):** Mixed 3-bit and 4-bit quantization (3-bit FFN, 4-bit attention, 2.13GB GPU-active weights). Silver keeps 2.13GB of weights GPU-active and leaves the most room on 8GB phones.
- **Standard 4-bit (NL4):** 4-bit nonlinear quantization across transformer layers with 8-bit per-layer embeddings.

| File | Edition | Size | SHA-256 |
| --- | --- | ---: | --- |
| `ant/gemma4-e4b-silver.antk` | Desert Ant Silver (sub-4-bit: 3-bit FFN, 4-bit attention, 2.13GB GPU-active) | 5.26GB | `04a0c00201666955f39dcfdcab00432a28930ce87937e134a16c8fde987a1d80` |
| `ant/gemma4-e4b-nl4.antk` | Standard 4-bit (NL4 + 8-bit PLE) | 5.75GB | `bb42ae3e63bcfb66d0796d9bb06e6762415c70ebd389f39ebd17e5a4d6dac3be` |
| `ant/gemma4-e4b-assistant-mtp.antk` | Google Gemma 4 E4B-it Assistant MTP draft head | 51.0MB | `f8611c10a044cf095389deda7a8cb033b833d0445d3aad5e830f750a87791f69` |
| `ant/gemma4-e4b-eagle3.antk` | EAGLE-3 speculative draft head (4-bit NL4) | 90.2MB | `774dadd7bfb6871b2b8131ca180fc82c5b75b7763705c49496f76e6011d0c6cc` |
| `tokenizer.json` | Upstream tokenizer | 32.2MB | `91d9cf86906f78e197021fda88214d448e5c120665d0243a8e776e046986c6bc` |

## Quality evaluation

Measured on NVIDIA CUDA with identical token IDs from the upstream tokenizer, identical stop tokens, greedy decoding (`temperature=0.0`), and the same grading harness across all four engines (`enable_thinking=False` on GSM8K). MMLU covers the first 10 test questions of all 57 subjects (5-shot, 570 questions), GSM8K covers the first 200 test problems, and HumanEval runs all 164 test problems in a sandboxed Python subprocess (`5s` timeout per problem).

| Engine | Precision / Size | MMLU (570, 5-shot) | GSM8K (200, greedy) | HumanEval (164, pass@1) |
| --- | --- | ---: | ---: | ---: |
| Upstream BF16 | BF16 (`google/gemma-4-E4B-it`) | 62.46% (356/570) | 85.50% (171/200) | 80.49% (132/164) |
| `llama.cpp` Q4_K_M | 4-bit Q4_K_M (4.98GB) | 59.47% (339/570) | 86.00% (172/200) | 79.88% (131/164) |
| Desert Ant Standard (NL4) | 4-bit NL4 (5.75GB) | 55.96% (319/570) | 84.00% (168/200) | 75.00% (123/164) |
| Desert Ant Silver | Sub-4-bit: 3-bit NL3 FFN AWQ+GPTQ + 4-bit NL4 attention (5.26GB, 2.13GB GPU-active) | 56.32% (321/570) | 89.00% (178/200) | 75.00% (123/164) |

The v0.2.1 Standard and Silver files add the EAGLE-3 and assistant draft heads. Their model weights are byte-identical to the v0.2.0 files these results were measured on.

## Limitations

- Quantized 4-bit and sub-4-bit Silver weights are lossy relative to the upstream BF16 checkpoint.
- This repository contains text-only weights; multimodal encoders from the upstream Gemma 4 checkpoint are not included.
- Capability boundaries, factual accuracy, and safety behavior follow the upstream `google/gemma-4-E4B-it` model.
- Sustained decode speeds on phones are lower than cold-run burst speeds under thermal throttling, as shown in the table above.
- On CUDA, autoregressive decoding samples with a top-k of at most 1024; a larger top-k runs on Vulkan or CPU.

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
