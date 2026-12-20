<!-- model:start -->
# Qwen4-35B-A3B

Flagship 35B MoE model with 3B active parameters.

Converted .antk weights for Qwen4-35B-A3B, packaged for the Desert Ant SDK.

| | |
| --- | --- |
| **Platforms** | macOS, Linux, Windows |
| **Upstream** | [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) (Apache-2.0) |
| **Weights** | [v0.2.3](https://huggingface.co/desert-ant-labs/qwen4-35b-a3b/tree/v0.2.3) |
| **Status** | Beta |
<!-- model:end -->

Run Qwen4-35B-A3B on device with the Desert Ant SDK: on Apple silicon Macs with Metal, on NVIDIA GPUs with CUDA, on other GPUs with Vulkan, and on the CPU. Qwen4-35B-A3B is an open-weight model from the Qwen team at Alibaba Cloud, not trained by Desert Ant Labs. This repository holds the weights converted to `.antk` for the SDK.

With the Desert Ant SDK, Qwen4-35B-A3B generates 69.2 tokens/s on a 32GB Mac mini M4 and 724 tokens/s on an NVIDIA RTX 5090.

Use Qwen4-35B-A3B for complex coding, writing, and multi-step reasoning on desktops and workstations with 32GB or more of memory.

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

Run interactive chat or benchmark Qwen4-35B-A3B from the terminal with the Desert Ant CLI:

```bash
da run qwen4-35b-a3b
da bench qwen4-35b-a3b --share
```

### Swift

```swift
import LLM

let llm = try await LLM.load(.qwen4_35B_A3B)
for try await chunk in llm.stream("Summarize what a KV cache stores in two sentences.") {
    print(chunk, terminator: "")
}
```

For multi-turn sessions, thinking mode, and explicit backend selection, see the [LLM guide](../llm.md).

## Files and editions

This repository provides a Desert Ant Silver edition, two Standard profiles, and the upstream tokenizer. `LLM.load(.qwen4_35B_A3B)` loads Desert Ant Silver; `.qwen4_35B_A3BStandard` loads the default Standard profile.

- **Desert Ant Silver (sub-4-bit, `qwen4-35b-a3b-silver.antk`):** Mixed 3-bit and 4-bit routed MoE experts (3-bit routed up projections and 4-bit down projections across all 40 layers, 8-bit embeddings, embedded native MTP; 24.24GB).
- **Standard 4-bit (MXFP4/NL4, `qwen4-m3.antk`):** Default 4-bit mixed-precision profile (27.40GB).
- **Compact 32GB Mac profile (`qwen4-x.antk`):** Reduced-footprint Standard profile tuned for 32GB unified-memory Macs (24.72GB).

| File | Edition | Size | SHA-256 |
| --- | --- | ---: | --- |
| `ant/qwen4-35b-a3b-silver.antk` | Desert Ant Silver (sub-4-bit: 3-bit routed MoE up, 4-bit down, embedded native MTP) | 24.24GB | `3cf56eeaf96cfc53ff36f4a0b2b5a45a2aeb14d918a85b10ceb172ca7f9d3d49` |
| `ant/qwen4-m3.antk` | Standard 4-bit (MXFP4/NL4) | 27.40GB | `e97348a1f18eda254a35d5d82643e89691f4a997e901ccc152ccf9383dda0abc` |
| `ant/qwen4-x.antk` | Compact 32GB Mac profile | 24.72GB | `fd3a638e31823c60eec1e001fbcaff6a70c8932fa039b4ef79127f3a6aad57e2` |
| `tokenizer.json` | Upstream tokenizer | 13.3MB | `acfb8b5f1aefe5b6705cb33f4bd82e0525efcd6c26658f26a15397696983262e` |

Silver pins v0.2.3; Standard pins v0.2.2.

## Speed

![Qwen4-35B-A3B decode speed in tokens/s on each device, with Desert Ant, llama.cpp and MLX](https://raw.githubusercontent.com/Desert-Ant-Labs/desert-ant-core/main/docs/models/assets/qwen4-35b-a3b/speed-sdk-7.0.1.png)

| Device | Desert Ant | llama.cpp | MLX |
| --- | ---: | ---: | ---: |
| NVIDIA RTX 5090 (32GB) | 724 | 404 |  |
| Mac Studio M3 Ultra (96GB) | 220 | 124 | 66.1 |
| Mac mini M6 (32GB) | 113 | 79.0 |  |
| Mac mini M4 (32GB) | 69.2 | 36.1 |  |

Decode speed in tokens/s, Desert Ant SDK 7.0.1. Measured on the v0.2.1 Silver weights (20.62GB), before the v0.2.3 Silver weights (24.24GB) this page pins.

### How we measured

Each engine generated 256 tokens after each of four prompts (code, math, JSON and prose, 62-76 tokens each), greedy, with no stop token. Each figure is the median over 5 runs of the four prompts, except 9 for llama.cpp on the RTX 5090, and 3 on the Mac mini M6 and for llama.cpp and MLX on the Mac Studio.

Desert Ant ran with the SDK's default drafting. llama.cpp v1.2.0 ran with its MTP draft model. llama.cpp's file is Q4_K_M GGUF on the RTX 5090 and the Mac Studio, UD-Q4_K_S on the Mac mini M4, and the 2-bit UD-IQ2_XXS on the Mac mini M6, the largest llama.cpp file that fits its 32GB. MLX ran mlx-community/Qwen4-35B-A3B-4bit-text without a draft model on mlx-lm 0.32.3.dev27 (commit [7b35ab57](https://github.com/ml-explore/mlx-lm/commit/7b35ab57159442082a64f0a8282ea61b4940cd17) from the open mlx-lm [pull request that adds Qwen4 MoE](https://github.com/ml-explore/mlx-lm/pull/2140)) with mlx 0.32.5, since the released mlx-lm 0.32.2 can't load Qwen4-35B-A3B. MLX's 4-bit file fits only the Mac Studio. Desert Ant ran Silver files, below 4 bits; llama.cpp and MLX ran 4-bit files (llama.cpp's 2-bit file on the Mac mini M6), in the versions publicly available at the moment of testing.

To measure Desert Ant on your own machine, run `da bench qwen4-35b-a3b --gen-tokens 256 --runs 5`. `da bench` generates 256 tokens greedy with the SDK's default drafting after one short prompt and reports the mean of the runs, so expect figures close to the table rather than equal to it.

## Memory

| Engine | Active memory | Total memory, weights counted |
| --- | ---: | ---: |
| Desert Ant | 827MB | 13,131MB |
| llama.cpp | 1,532MB | 23,137MB |

Peak memory while decoding on a Mac mini M4 (32GB), Desert Ant SDK 7.0.1. Measured on the v0.2.1 Silver weights (20.62GB), before the v0.2.3 Silver weights (24.24GB) this page pins.

Active memory is the process's peak physical footprint, the memory macOS counts against the app. Desert Ant and llama.cpp map the weight file, so the weights don't count in it. The total adds the pages of the weight file held in memory. This Mac's page cache wasn't emptied before the runs, so both totals are upper bounds.

## Benchmark on your machine

With the Desert Ant CLI from [Install](#install), benchmark Qwen4-35B-A3B:

```bash
da bench qwen4-35b-a3b --gen-tokens 256 --runs 5
```

Speeds and memory on more devices: <https://desertant.com/kernels>

## Limitations

- Quantized weights are lossy relative to the upstream BF16 checkpoint.
- Capability boundaries, factual accuracy, and safety behavior follow the upstream `Qwen/Qwen4-35B-A3B` model.
- Qwen4-35B-A3B requires 32GB or more of system memory or GPU VRAM and does not target phones.
- On CUDA, autoregressive decoding samples with a top-k of at most 1024; a larger top-k runs on Vulkan or CPU.
- The speed tables set Silver files, below 4 bits, against llama.cpp's and MLX's 4-bit files and llama.cpp's 2-bit file on the Mac mini M6, so they don't compare matched precision.

## Built on

- [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) (commit `c93e56b88723044caa5fb44d752795e41f7a0cc8`), Qwen Team, Alibaba Cloud, Apache-2.0.

<!-- model-footer:start -->
## License

Converted weights keep their upstream [Apache License 2.0](https://www.apache.org/licenses/LICENSE-2.0). The Desert Ant SDK and runtime ship under the [Desert Ant Labs Source-Available License](https://license.desertant.com/). Full terms are at the link. Licensing: <licensing@desertant.com>.

Third-party notices for the weights: [`THIRD_PARTY_NOTICES.md`](https://huggingface.co/desert-ant-labs/qwen4-35b-a3b/blob/main/THIRD_PARTY_NOTICES.md).

---

© 2026 Desert Ant Labs · <https://desertant.com>
<!-- model-footer:end -->
