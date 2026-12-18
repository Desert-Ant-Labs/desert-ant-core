<!-- model:start -->
# Inkling-2-Mini

Mixture-of-experts model built for local code and math.

Converted .antk weights for Thinking Machines Lab's Inkling-2-Mini, packaged for the Desert Ant SDK.

| | |
| --- | --- |
| **Platforms** | iOS, macOS, tvOS, visionOS, Linux |
| **Upstream** | [thinkingmachines/Inkling-2-Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini) (Apache-2.0) |
| **Weights** | [v0.2.2](https://huggingface.co/desert-ant-labs/inkling-2-mini/tree/v0.2.2) |
| **Status** | Beta |
<!-- model:end -->

Run Inkling-2-Mini on device with the Desert Ant SDK: on Apple silicon Macs with Metal, on NVIDIA GPUs with CUDA, on other GPUs with Vulkan, and on the CPU. Inkling-2-Mini is an open-weight model from Thinking Machines Lab, not trained by Desert Ant Labs. This repository holds the weights converted to `.antk` for the SDK.

Speeds and memory on each device: <https://desertant.com/kernels>

Use Inkling-2-Mini for coding, math, and technical reasoning on desktops and laptops with 24GB or more of memory (or 16GB+ for the Silver edition).

<!-- model-install:start -->
## Install

**Swift** ([requirements](../../README.md#swift))

```swift
.package(url: "https://github.com/Desert-Ant-Labs/desert-ant-core.git", from: "7.0.2")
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
| `ant/inkling-2-mini-silver.antk` | Desert Ant Silver (sub-4-bit: 2-bit routed MoE up on layers 0-19, 3-bit down and layers 20-23, embedded DSpark MTP) | 10.67GB | `1f345876575f8a3cab7d49eaf4a12cccbd924fa5d6fe77974932c5afd220361b` |
| `ant/inkling2-mini-nv4-nl4.antk` | Standard 4-bit (NVFP4 and NL4, embedded DSpark MTP) | 17.78GB | `d11a6e57a735b7d268609a51cb6b0b239fefb6908198f3650ebf11e87bf40f5f` |
| `tokenizer.json` | Upstream tokenizer | 26.2MB | `7f332727f9a3f093dd452a39cc978e6757627e5dad1b0673aa4e75174f236dd6` |

Both files pin v0.2.2.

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
