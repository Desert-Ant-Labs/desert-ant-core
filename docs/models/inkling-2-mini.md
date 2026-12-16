<!-- model:start -->
# Inkling-2-Mini

Mixture-of-experts model built for local code and math.

Converted .antk weights for Thinking Machines Lab's Inkling-2-Mini, packaged for the Desert Ant SDK.

| | |
| --- | --- |
| **Platforms** | iOS, macOS, tvOS, visionOS, Linux |
| **Upstream** | [thinkingmachines/Inkling-2-Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini) (Apache-2.0) |
| **Weights** | [v0.2.1](https://huggingface.co/desert-ant-labs/inkling-2-mini/tree/v0.2.1) |
| **Status** | Beta |
<!-- model:end -->

This repository holds converted `.antk` weights for [thinkingmachines/Inkling-2-Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini) to run natively on Apple Silicon, NVIDIA CUDA, Vulkan, and CPU through the Desert Ant SDK. Inkling-2-Mini is an external open-weight model from Thinking Machines Lab and is not trained by Desert Ant Labs.

Use Inkling-2-Mini for coding, math, and technical reasoning on desktops and laptops with 24GB or more of memory (or 16GB+ for the Silver edition).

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

Run interactive chat or benchmark Inkling-2-Mini from the terminal with the Desert Ant CLI:

```bash
da run inkling-2-mini
da bench inkling-2-mini --compare --share
```

### Swift

```swift
import LLM

let llm = try await LLM.load(.inkling2Mini)
for try await chunk in llm.stream("Summarize what a KV cache stores in two sentences.") {
    print(chunk, terminator: "")
}
```

For multi-turn sessions, thinking mode, and explicit backend selection, see the [LLM guide](../llm.md).

## Files and editions

This repository provides two quantized editions plus the upstream tokenizer. `LLM.load(.inkling2Mini)` loads Desert Ant Silver; `.inkling2MiniStandard` loads Standard.

- **Desert Ant Silver (sub-4-bit):** Mixed 2-bit and 3-bit routed MoE experts (2-bit routed up projections on layers 0-19, 3-bit down projections and layers 20-23, 8-bit embeddings) with the native DSpark multi-token prediction head embedded inside the single weight file (10.67GB).
- **Standard 4-bit (NVFP4 and NL4):** 4-bit conversion preserving the upstream NVFP4 and nonlinear 4-bit structure, with the same DSpark multi-token prediction head embedded in the weight file (17.78GB).

| File | Edition | Size | SHA-256 |
| --- | --- | ---: | --- |
| `ant/inkling-2-mini-silver.antk` | Desert Ant Silver (sub-4-bit: 2-bit routed MoE up on layers 0-19, 3-bit down and layers 20-23, embedded DSpark MTP) | 10.67GB | `c7d4a1d32c61a272b1e5f0fb7ee92d35959063da7ec515103223ec34d011c77b` |
| `ant/inkling2-mini-nv4-nl4.antk` | Standard 4-bit (NVFP4 and NL4, embedded DSpark MTP) | 17.78GB | `17bbf54b73653e56b0aa0205734237b0a29a1b452c1fccedf6bd0aac384d44d9` |
| `tokenizer.json` | Upstream tokenizer | 26.2MB | `7f332727f9a3f093dd452a39cc978e6757627e5dad1b0673aa4e75174f236dd6` |

Both files pin v0.2.1.

## Performance (Desert Ant SDK 7.0)

Single-stream decode speeds (`B=1`) measured on Desert Ant Silver (2-bit and 3-bit routed MoE experts) unless noted, with plain and speculative decoding shown separately:

| Device (backend) | Plain (tok/s) | Speculative (tok/s) | Speculative head | Memory footprint |
| --- | ---: | ---: | --- | --- |
| NVIDIA RTX 5090 (CUDA) | 304.7 | 370.4 | DSpark MTP (3-prompt mean) | 10.67GB weights (Standard NL4: 266.8 tok/s plain, 18.74GB VRAM) |
| Apple M6 (Metal) | 51.2 | 72.4 | DSpark MTP | 10.67GB mmap, 578MB dirty RAM |
| Apple M3 Ultra (Metal) | 100.0 | 138.7 | DSpark MTP | 10.67GB mmap, 827MB dirty RAM |
| AMD Radeon 780M (Vulkan) | 23.9 | 29.8 | DSpark MTP | 10.67GB mmap |

100% greedy token-for-token parity between speculative and non-speculative decoding on the same .antk file (1024/1024 desktop, 512/512 iPhone). 4-prompt 3-run clean medians on idle hardware.

## Limitations

- Quantized 4-bit and sub-4-bit Silver weights (which use 2-bit routed MoE up projections on layers 0-19) are lossy relative to the upstream checkpoint.
- Capability boundaries, factual accuracy, and safety behavior follow the upstream `thinkingmachines/Inkling-2-Mini` model.
- Inkling-2-Mini requires desktop-class memory (24GB minimum for Standard 4-bit, 16GB+ for Silver) and does not target phones.
- On CUDA, autoregressive decoding samples with a top-k of at most 1024; a larger top-k runs on Vulkan or CPU.

## Built on

- [thinkingmachines/Inkling-2-Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini) (commit `5703cc202c340ac1bfcaa761345d5fd4cfc1d21c`), Thinking Machines Lab, Apache-2.0.

<!-- model-footer:start -->
## License

Converted weights keep their upstream [Apache License 2.0](https://www.apache.org/licenses/LICENSE-2.0). The Desert Ant SDK and runtime ship under the [Desert Ant Labs Source-Available License](https://license.desertant.com/). Full terms are at the link. Licensing: <licensing@desertant.com>.

Third-party notices for the weights: [`THIRD_PARTY_NOTICES.md`](https://huggingface.co/desert-ant-labs/inkling-2-mini/blob/main/THIRD_PARTY_NOTICES.md).

---

© 2026 Desert Ant Labs · <https://desertant.com>
<!-- model-footer:end -->
