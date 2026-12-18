<!-- model:start -->
# Gemma 4 E2B

Compact 2B-effective edge model for instant local replies.

Converted .antk weights for Google DeepMind's Gemma 4 E2B-it, packaged for the Desert Ant SDK.

| | |
| --- | --- |
| **Platforms** | iOS, macOS, tvOS, visionOS, Android, Linux, Windows |
| **Upstream** | [google/gemma-4-E2B-it](https://huggingface.co/google/gemma-4-E2B-it) (Apache-2.0) |
| **Weights** | [v0.2.1](https://huggingface.co/desert-ant-labs/gemma4-e2b/tree/v0.2.1) |
| **Status** | Beta |
<!-- model:end -->

Run Gemma 4 E2B on device with the Desert Ant SDK: on Macs, iPhones and iPads with Metal, on NVIDIA GPUs with CUDA, on other GPUs with Vulkan, on Android devices, and on the CPU. Gemma 4 E2B is an open-weight model from Google DeepMind, not trained by Desert Ant Labs. This repository holds the weights converted to `.antk` for the SDK.

Speeds and memory on each device: <https://desertant.com/kernels>

Use Gemma 4 E2B for instant on-device replies, summarization, and lightweight chat on phones, laptops, and desktops with 6GB or more of memory. Per-layer embeddings stream from memory-mapped storage, keeping active GPU memory at 1.16GB for the Silver edition.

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

Run interactive chat or benchmark Gemma 4 E2B from the terminal with the Desert Ant CLI:

```bash
da run gemma-4-e2b
da bench gemma-4-e2b --compare --share
```

### Swift

```swift
import LLM

let llm = try await LLM.load(.gemma4E2B)
for try await chunk in llm.stream("Summarize what a KV cache stores in two sentences.") {
    print(chunk, terminator: "")
}
```

### Kotlin

```kotlin
import ai.desertant.llm.LLM
import ai.desertant.llm.LLMDescriptor

val llm = LLM.load(context, LLMDescriptor.gemma4E2B)
llm.stream("Summarize what a KV cache stores in two sentences.").collect { print(it) }
```

For multi-turn sessions, thinking mode, and explicit backend selection, see the [LLM guide](../llm.md).

## Files and editions

This repository provides two quantized editions, two speculative draft heads, and the upstream tokenizer. `LLM.load(.gemma4E2B)` loads Desert Ant Silver; `.gemma4E2BStandard` loads Standard.

- **Desert Ant Silver (sub-4-bit):** Mixed 3-bit and 4-bit quantization (3-bit FFN, 4-bit attention, 1.16GB GPU-active weights).
- **Standard 4-bit (NL4):** 4-bit nonlinear quantization across transformer layers with 8-bit per-layer embeddings.

| File | Edition | Size | SHA-256 |
| --- | --- | ---: | --- |
| `ant/gemma4-e2b-silver.antk` | Desert Ant Silver (sub-4-bit: 3-bit FFN, 4-bit attention, 1.16GB GPU-active) | 3.75GB | `54eaa160878d47b4ff5ac43208f8c53c507da8ab27bea0b92164d203b64392dc` |
| `ant/gemma4-e2b-nl4.antk` | Standard 4-bit (NL4 + 8-bit PLE) | 3.88GB | `fb2f17fda55eeefedb05c03ef93df689d876030d16e023c0db41d1b18412e1b2` |
| `ant/gemma4-e2b-assistant-mtp.antk` | Google Gemma 4 E2B-it Assistant MTP draft head | 50.2MB | `5759114b4388f288d01849bf3d6b6187b0116b1d18c41838efff8625ee81a59b` |
| `ant/gemma4-e2b-eagle3.antk` | EAGLE-3 speculative draft head (4-bit NL4) | 48.9MB | `cfc066a3d36ffbd7cc0a5341c2c249951641fa50e7dbb8c1a55a6b367e8401e1` |
| `tokenizer.json` | Upstream tokenizer | 32.2MB | `ab26b2add729e6f645bd869f228f14190a06615538f3be6f7786f33d13d78ad2` |

## Quality evaluation

Measured on NVIDIA CUDA with identical token IDs from the upstream tokenizer, identical stop tokens, greedy decoding (`temperature=0.0`), and the same grading harness across all four engines (`enable_thinking=False` on GSM8K). MMLU covers the first 10 test questions of all 57 subjects (5-shot, 570 questions), GSM8K covers the first 200 test problems, and HumanEval runs all 164 test problems in a sandboxed Python subprocess (`5s` timeout per problem).

| Engine | Precision / Size | MMLU (570, 5-shot) | GSM8K (200, greedy) | HumanEval (164, pass@1) |
| --- | --- | ---: | ---: | ---: |
| Upstream BF16 | BF16 (`google/gemma-4-E2B-it`) | 47.02% (268/570) | 81.50% (163/200) | 68.29% (112/164) |
| `llama.cpp` Q4_K_M | 4-bit Q4_K_M (3.11GB) | 48.60% (277/570) | 78.00% (156/200) | 65.24% (107/164) |
| Desert Ant Standard (NL4) | 4-bit NL4 (3.88GB) | 45.61% (260/570) | 75.00% (150/200) | 69.51% (114/164) |
| Desert Ant Silver | Sub-4-bit: 3-bit NL3 FFN AWQ+GPTQ + 4-bit NL4 attention (3.75GB, 1.16GB GPU-active) | 46.84% (267/570) | 79.00% (158/200) | 64.02% (105/164) |

The v0.2.1 Standard and Silver files add the EAGLE-3 and assistant draft heads. Their model weights are byte-identical to the v0.2.0 files these results were measured on.

## Limitations

- Quantized 4-bit and sub-4-bit Silver weights are lossy relative to the upstream BF16 checkpoint.
- This repository contains text-only weights; multimodal encoders from the upstream Gemma 4 checkpoint are not included.
- Capability boundaries, factual accuracy, and safety behavior follow the upstream `google/gemma-4-E2B-it` model.
- Sustained decode speeds on phones are lower than cold-run burst speeds under thermal throttling, as shown in the table above.
- On CUDA, autoregressive decoding samples with a top-k of at most 1024; a larger top-k runs on Vulkan or CPU.

## Built on

- [google/gemma-4-E2B-it](https://huggingface.co/google/gemma-4-E2B-it) (commit `4adf15748de9e1a0097b6274cee9c15836c41c37`), Google DeepMind, Apache-2.0.
- [google/gemma-4-E2B-it-assistant](https://huggingface.co/google/gemma-4-E2B-it-assistant) (commit `2d874ef7d29f9a30599a1e4b3c1cbc9595f005df`), Google DeepMind, Apache-2.0.

<!-- model-footer:start -->
## License

Converted weights keep their upstream [Apache License 2.0](https://www.apache.org/licenses/LICENSE-2.0). The Desert Ant SDK and runtime ship under the [Desert Ant Labs Source-Available License](https://license.desertant.com/). Full terms are at the link. Licensing: <licensing@desertant.com>.

Third-party notices for the weights: [`THIRD_PARTY_NOTICES.md`](https://huggingface.co/desert-ant-labs/gemma4-e2b/blob/main/THIRD_PARTY_NOTICES.md).

---

© 2026 Desert Ant Labs · <https://desertant.com>
<!-- model-footer:end -->
