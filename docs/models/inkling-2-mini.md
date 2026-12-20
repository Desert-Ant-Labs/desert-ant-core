<!-- model:start -->
# Inkling-2-Mini

Mixture-of-experts model built for local code and math.

Converted .antk weights for Thinking Machines Lab's Inkling-2-Mini, packaged for the Desert Ant SDK.

| | |
| --- | --- |
| **Platforms** | macOS, Linux, Windows |
| **Upstream** | [thinkingmachines/Inkling-2-Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini) (Apache-2.0) |
| **Weights** | [v0.2.3](https://huggingface.co/desert-ant-labs/inkling-2-mini/tree/v0.2.3) |
| **Status** | Beta |
<!-- model:end -->

Run Inkling-2-Mini on device with the Desert Ant SDK: on Apple silicon Macs with Metal, on NVIDIA GPUs with CUDA, on other GPUs with Vulkan, and on the CPU. Inkling-2-Mini is an open-weight model from Thinking Machines Lab, not trained by Desert Ant Labs. This repository holds the weights converted to `.antk` for the SDK.

With the Desert Ant SDK, Inkling-2-Mini generates 38.4 tokens/s on a Mac mini M4 and 325 tokens/s on an NVIDIA RTX 5090.

Use Inkling-2-Mini for coding, math, and technical reasoning on desktops and laptops with 24GB or more of memory (or 16GB+ on CPU for the Silver edition).

<!-- model-install:start -->
## Install

**Swift** ([requirements](../../README.md#swift))

```swift
.package(url: "https://github.com/Desert-Ant-Labs/desert-ant-core.git", from: "7.0.3")
```

Then add the `LLM` product to your target.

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

Run interactive chat or benchmark Inkling-2-Mini from the terminal with the Desert Ant CLI:

```bash
da run inkling-2-mini
da bench inkling-2-mini --share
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

- **Desert Ant Silver (sub-4-bit):** 3-bit routed MoE experts across all 24 layers and 8-bit embeddings, with the native DSpark multi-token prediction head embedded inside the single weight file (12.37GB).
- **Standard 4-bit (NVFP4 and NL4):** 4-bit conversion preserving the upstream NVFP4 and nonlinear 4-bit structure, with the same DSpark multi-token prediction head embedded in the weight file (17.78GB).

| File | Edition | Size | SHA-256 |
| --- | --- | ---: | --- |
| `ant/inkling-2-mini-silver.antk` | Desert Ant Silver (sub-4-bit: 3-bit routed MoE experts across all 24 layers, embedded DSpark MTP) | 12.37GB | `99c2506ea8e389ca64d4c41ad6bbe629ba5dff963945c4d62c0d1a274f6597f1` |
| `ant/inkling2-mini-nv4-nl4.antk` | Standard 4-bit (NVFP4 and NL4, embedded DSpark MTP) | 17.78GB | `d11a6e57a735b7d268609a51cb6b0b239fefb6908198f3650ebf11e87bf40f5f` |
| `tokenizer.json` | Upstream tokenizer | 26.2MB | `7f332727f9a3f093dd452a39cc978e6757627e5dad1b0673aa4e75174f236dd6` |

Silver pins v0.2.3; Standard pins v0.2.2.

## Speed

![Inkling-2-Mini decode speed in tokens/s on each device, with Desert Ant, llama.cpp and MLX](https://raw.githubusercontent.com/Desert-Ant-Labs/desert-ant-core/main/docs/models/assets/inkling-2-mini/speed-sdk-7.0.1.png)

| Device | Desert Ant | llama.cpp | MLX |
| --- | ---: | ---: | ---: |
| NVIDIA RTX 5090 (32GB) | 325 | 238 |  |
| Mac mini M6 (32GB) | 60.1 |  | 33.6 |
| Mac mini M4 (24GB) | 38.4 | 17.1 |  |

Decode speed in tokens/s, Desert Ant SDK 7.0.1. Measured on the v0.2.1 Silver weights (10.67GB), before the v0.2.3 Silver weights (12.37GB) this page pins.

### How we measured

Each engine generated 256 tokens after each of four prompts (code, math, JSON and prose, 60-66 tokens each), greedy, with no stop token. Each figure is the median over 5 runs of the four prompts, except 9 for llama.cpp on the RTX 5090 and 3 on the Mac mini M6.

Desert Ant ran with the SDK's default drafting. llama.cpp v1.2.0 ran the UD-Q4_K_M GGUF file with its DSpark draft model. MLX ran the mlx-community 4-bit file without a draft model on mlx-lm 0.32.3.dev30 (commit [de9a97b30](https://github.com/ml-explore/mlx-lm/commit/de9a97b3080b56a8f8de5846c0562c7a84ffba85), the head of the open mlx-lm [pull request that adds Inkling-2-Mini](https://github.com/ml-explore/mlx-lm/pull/2086) when we tested) with mlx 0.32.5, since the released mlx-lm 0.32.2 can't load Inkling-2-Mini, which is also why the Mac mini M4 has no MLX figure. Desert Ant ran Silver files, below 4 bits; llama.cpp and MLX ran 4-bit files, in the versions publicly available at the moment of testing.

To measure Desert Ant on your own machine, run `da bench inkling-2-mini --gen-tokens 256 --runs 5`. `da bench` generates 256 tokens greedy with the SDK's default drafting after one short prompt and reports the mean of the runs, so expect figures close to the table rather than equal to it.

## Memory

| Engine | Active memory | Total memory, weights counted |
| --- | ---: | ---: |
| Desert Ant | 1,333MB | 11,303MB |
| llama.cpp | 1,371MB | 17,212MB |

Peak memory while decoding on a Mac mini M4 (24GB), Desert Ant SDK 7.0.1. Measured on the v0.2.1 Silver weights (10.67GB), before the v0.2.3 Silver weights (12.37GB) this page pins.

Active memory is the process's peak physical footprint, the memory macOS counts against the app. Desert Ant and llama.cpp map the weight file, so the weights don't count in it. The total adds the pages of the weight file held in memory.

## Benchmark on your machine

With the Desert Ant CLI from [Install](#install), benchmark Inkling-2-Mini:

```bash
da bench inkling-2-mini --gen-tokens 256 --runs 5
```

Speeds and memory on more devices: <https://desertant.com/kernels>

## Limitations

- Quantized 4-bit and sub-4-bit Silver weights (which use 3-bit routed MoE experts across all 24 layers) are lossy relative to the upstream checkpoint.
- Capability boundaries, factual accuracy, and safety behavior follow the upstream `thinkingmachines/Inkling-2-Mini` model.
- Inkling-2-Mini requires desktop-class memory (24GB minimum for Standard 4-bit; 16GB+ for Silver on CPU, or 24GB+ on Apple silicon for Metal) and does not target phones.
- On CUDA, autoregressive decoding samples with a top-k of at most 1024; a larger top-k runs on Vulkan or CPU.
- The speed tables set Silver files, below 4 bits, against the 4-bit files llama.cpp and MLX ran, so they don't compare matched precision.

## Built on

- [thinkingmachines/Inkling-2-Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini) (commit `5703cc202c340ac1bfcaa761345d5fd4cfc1d21c`), Thinking Machines Lab, Apache-2.0.

<!-- model-footer:start -->
## License

Converted weights keep their upstream [Apache License 2.0](https://www.apache.org/licenses/LICENSE-2.0). The Desert Ant SDK and runtime ship under the [Desert Ant Labs Source-Available License](https://license.desertant.com/). Full terms are at the link. Licensing: <licensing@desertant.com>.

Third-party notices for the weights: [`THIRD_PARTY_NOTICES.md`](https://huggingface.co/desert-ant-labs/inkling-2-mini/blob/main/THIRD_PARTY_NOTICES.md).

---

© 2026 Desert Ant Labs · <https://desertant.com>
<!-- model-footer:end -->
