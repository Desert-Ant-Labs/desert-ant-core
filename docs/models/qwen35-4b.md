<!-- model:start -->
# Qwen3.5-4B

Compact 4B hybrid model for fast local answers and code.

Converted .antk weights for Qwen3.5-4B, packaged for the Desert Ant SDK.

| | |
| --- | --- |
| **Platforms** | iOS, macOS, tvOS, visionOS, Linux, Windows |
| **Upstream** | [Qwen/Qwen3.5-4B](https://huggingface.co/Qwen/Qwen3.5-4B) (Apache-2.0) |
| **Weights** | [v0.2.1](https://huggingface.co/desert-ant-labs/qwen35-4b/tree/v0.2.1) |
| **Status** | Beta |
<!-- model:end -->

This repository holds converted `.antk` weights for [Qwen/Qwen3.5-4B](https://huggingface.co/Qwen/Qwen3.5-4B) to run natively on Apple Silicon, iPhone, NVIDIA CUDA, Vulkan, and CPU through the Desert Ant SDK. Qwen3.5-4B is an external open-weight model from the Qwen Team at Alibaba Cloud and is not trained by Desert Ant Labs.

Use Qwen3.5-4B for general chat, coding help, and reasoning on laptops, desktops, and phones with 6GB or more of memory.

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

Run interactive chat or benchmark Qwen3.5-4B from the terminal with the Desert Ant CLI:

```bash
da run qwen3.5-4b
da bench qwen3.5-4b --compare --share
```

### Swift

```swift
import LLM

let llm = try await LLM.load(.qwen35_4B)
for try await chunk in llm.stream("Summarize what a KV cache stores in two sentences.") {
    print(chunk, terminator: "")
}
```

For multi-turn sessions, thinking mode, and explicit backend selection, see the [LLM guide](../llm.md).

## Files and editions

This repository provides two quantized editions plus the upstream tokenizer. `LLM.load(.qwen35_4B)` loads Desert Ant Silver; `.qwen35_4BStandard` loads Standard.

- **Desert Ant Silver (sub-4-bit):** Mixed 3-bit and 4-bit quantization (3-bit FFN layers, 4-bit DeltaNet and full attention) with Qwen3.5's native multi-token prediction (MTP) head embedded inside the single weight file.
- **Standard 4-bit (NL4):** 4-bit nonlinear quantization across all layers.

| File | Edition | Size | SHA-256 |
| --- | --- | ---: | --- |
| `ant/qwen35-4b-silver.antk` | Desert Ant Silver (sub-4-bit: 3-bit FFN, 4-bit attention, embedded native MTP) | 2.16GB | `8e2278343faf6f6a8847d64b6fa6a6da6eac0f0a0db64e8a8c45e9294fc2a54e` |
| `ant/qwen35-4b-nl4.antk` | Standard 4-bit (NL4) | 2.44GB | `4bc92f1f78b456abd12b7245a626ff33b7152aac1c646e0c5a9d2a3972f436bf` |
| `tokenizer.json` | Upstream tokenizer | 12.8MB | `5f9e4d4901a92b997e463c1f46055088b6cca5ca61a6522d1b9f64c4bb81cb42` |

`ant/qwen35-4b-silver.antk` pins v0.2.0, the tag it was first published under, since its bytes did not change. The Standard file pins v0.2.1.

## Performance (Desert Ant SDK 7.0)

Single-stream decode speeds (`B=1`) measured on Desert Ant Silver unless noted, with plain and speculative decoding shown separately:

| Device (backend) | Plain (tok/s) | Speculative (tok/s) | Speculative head | Memory footprint |
| --- | ---: | ---: | --- | --- |
| NVIDIA RTX 5090 (CUDA) | 502.1 | 836.6 | Native MTP | 2.73GB VRAM (Standard NL4: 483.9 tok/s plain) |
| Apple M6 (Metal) | 63.8 | 119.3 | Native MTP | 2.16GB mmap, 277MB dirty RAM |
| Apple M3 Ultra (Metal) | 195.0 | 262.8 | Native MTP | 2.16GB mmap, 541MB dirty RAM |
| iPhone 18 Pro (Metal) | 42.6 burst (30.5 steady) | 60.5 burst | Native MTP | 2.16GB mmap, 320MB dirty RAM |
| AMD Radeon 780M (Vulkan) | 32.3 | 58.7 | Native MTP | 2.16GB mmap |

100% greedy token-for-token parity between speculative and non-speculative decoding on the same .antk file (1024/1024 desktop, 512/512 iPhone). 4-prompt 3-run clean medians on idle hardware.

## Quality evaluation

Measured on NVIDIA CUDA with identical token IDs from the upstream tokenizer, identical stop tokens, greedy decoding (`temperature=0.0`), and the same grading harness across all four engines (`enable_thinking=False` on GSM8K). MMLU covers the first 10 test questions of all 57 subjects (5-shot, 570 questions), GSM8K covers the first 200 test problems, and HumanEval runs all 164 test problems in a sandboxed Python subprocess (`5s` timeout per problem).

| Engine | Precision / Size | MMLU (570, 5-shot) | GSM8K (200, greedy) | HumanEval (164, pass@1) |
| --- | --- | ---: | ---: | ---: |
| Upstream BF16 | BF16 (`Qwen/Qwen3.5-4B`) | 72.11% (411/570) | 89.00% (178/200) | 81.71% (134/164) |
| `llama.cpp` Q4_K_M | 4-bit Q4_K_M (2.74GB) | 70.70% (403/570) | 85.00% (170/200) | 84.15% (138/164) |
| Desert Ant Standard (NL4) | 4-bit NL4 (2.44GB) | 71.23% (406/570) | 87.50% (175/200) | 78.66% (129/164) |
| Desert Ant Silver | Sub-4-bit: 3-bit NL3 FFN AWQ+GPTQ + 4-bit NL4 DeltaNet/attention, embedded native MTP (2.16GB) | 72.81% (415/570) | 89.00% (178/200) | 70.12% (115/164) |

The v0.2.1 Standard file adds the native MTP head. Its model weights are byte-identical to the v0.2.0 file these results were measured on.

Speculative decoding on `qwen35-4b-silver.antk` with native MTP (`K=2`, 32k shortlist) matched non-speculative greedy output on 1024/1024 tokens (100.00% parity across 4 GSM8K and 4 HumanEval prompts, 128 tokens each).

## Limitations

- Quantized 4-bit and sub-4-bit Silver weights are lossy relative to the upstream BF16 checkpoint.
- Capability boundaries, factual accuracy, and safety behavior follow the upstream `Qwen/Qwen3.5-4B` model.
- Sustained decode speeds on phones are lower than cold-run burst speeds under thermal throttling, as shown in the table above.
- On CUDA, autoregressive decoding samples with a top-k of at most 1024; a larger top-k runs on Vulkan or CPU.

## Built on

- [Qwen/Qwen3.5-4B](https://huggingface.co/Qwen/Qwen3.5-4B) (commit `851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a`), Qwen Team, Alibaba Cloud, Apache-2.0.

<!-- model-footer:start -->
## License

Converted weights keep their upstream [Apache License 2.0](https://www.apache.org/licenses/LICENSE-2.0). The Desert Ant SDK and runtime ship under the [Desert Ant Labs Source-Available License](https://license.desertant.com/). Full terms are at the link. Licensing: <licensing@desertant.com>.

Third-party notices for the weights: [`THIRD_PARTY_NOTICES.md`](https://huggingface.co/desert-ant-labs/qwen35-4b/blob/main/THIRD_PARTY_NOTICES.md).

---

© 2026 Desert Ant Labs · <https://desertant.com>
<!-- model-footer:end -->
