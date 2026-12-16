<!-- model:start -->
# Gemma 4 E4B

Compact 4B-effective model for daily local chat.

Converted .antk weights for Google DeepMind's Gemma 4 E4B-it, packaged for the Desert Ant SDK.

| | |
| --- | --- |
| **Platforms** | iOS, macOS, tvOS, visionOS, Linux, Windows |
| **Upstream** | [google/gemma-4-E4B-it](https://huggingface.co/google/gemma-4-E4B-it) (Apache-2.0) |
| **Weights** | [v0.2.1](https://huggingface.co/desert-ant-labs/gemma4-e4b/tree/v0.2.1) |
| **Status** | Beta |
<!-- model:end -->

This repository holds converted `.antk` weights for [google/gemma-4-E4B-it](https://huggingface.co/google/gemma-4-E4B-it) to run natively on Apple Silicon, iPhone, NVIDIA CUDA, Vulkan, and CPU through the Desert Ant SDK. Gemma 4 E4B-it is an external open-weight model from Google DeepMind and is not trained by Desert Ant Labs.

Use Gemma 4 E4B for daily local chat, writing, and summarization on laptops, desktops, and phones with 8GB or more of memory. Per-layer embeddings stream from memory-mapped storage, keeping active GPU memory at 2.13GB for the Silver edition.

<!-- model-install:start -->
## Install

**Swift** ([requirements](../../README.md#swift))

```swift
.package(url: "https://github.com/Desert-Ant-Labs/desert-ant-core.git", from: "7.0.1")
```

Then add the `LLM` product to your target.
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

## Performance (Desert Ant SDK 7.0)

Single-stream decode speeds (`B=1`) measured on Desert Ant Silver unless noted, with plain and speculative decoding shown separately:

| Device (backend) | Plain (tok/s) | Speculative (tok/s) | Speculative head | Memory footprint |
| --- | ---: | ---: | --- | --- |
| NVIDIA RTX 5090 (CUDA) | 356.7 | 531.4 | EAGLE-3 | 5.93GB VRAM (Standard NL4: 358.6 tok/s plain) |
| Apple M6 (Metal) | 60.8 | 130.7 | Assistant MTP | 2.13GB GPU-active mmap, 224MB dirty RAM |
| Apple M3 Ultra (Metal) | 135.4 | 234.3 | Assistant MTP | 2.13GB GPU-active mmap, 462MB dirty RAM |
| iPhone 18 Pro (Metal) | 37.3 burst (25.6 steady) | 34.5 steady | EAGLE-3 | 2.13GB GPU-active mmap, 262MB dirty RAM |
| AMD Radeon 780M (Vulkan) | 29.5 | 77.3 | Assistant MTP | 2.13GB GPU-active mmap |

100% greedy token-for-token parity between speculative and non-speculative decoding on the same .antk file (1024/1024 desktop, 512/512 iPhone). 4-prompt 3-run clean medians on idle hardware.

## Quality evaluation

Measured on NVIDIA CUDA with identical token IDs from the upstream tokenizer, identical stop tokens, greedy decoding (`temperature=0.0`), and the same grading harness across all four engines (`enable_thinking=False` on GSM8K). MMLU covers the first 10 test questions of all 57 subjects (5-shot, 570 questions), GSM8K covers the first 200 test problems, and HumanEval runs all 164 test problems in a sandboxed Python subprocess (`5s` timeout per problem).

| Engine | Precision / Size | MMLU (570, 5-shot) | GSM8K (200, greedy) | HumanEval (164, pass@1) |
| --- | --- | ---: | ---: | ---: |
| Upstream BF16 | BF16 (`google/gemma-4-E4B-it`) | 62.46% (356/570) | 85.50% (171/200) | 80.49% (132/164) |
| `llama.cpp` Q4_K_M | 4-bit Q4_K_M (4.98GB) | 59.47% (339/570) | 86.00% (172/200) | 79.88% (131/164) |
| Desert Ant Standard (NL4) | 4-bit NL4 (5.75GB) | 55.96% (319/570) | 84.00% (168/200) | 75.00% (123/164) |
| Desert Ant Silver | Sub-4-bit: 3-bit NL3 FFN AWQ+GPTQ + 4-bit NL4 attention (5.26GB, 2.13GB GPU-active) | 56.32% (321/570) | 89.00% (178/200) | 75.00% (123/164) |

The v0.2.1 Standard and Silver files add the EAGLE-3 and assistant draft heads. Their model weights are byte-identical to the v0.2.0 files these results were measured on.

Speculative decoding on `gemma4-e4b-silver.antk` with EAGLE-3 (`K=4`) matched non-speculative greedy output on 1024/1024 tokens (100.00% parity across 4 GSM8K and 4 HumanEval prompts, 128 tokens each).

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
