<!-- model:start -->
# Qwen4-35B-A3B

Flagship 35B MoE model with 3B active parameters.

Converted .antk weights for Qwen4-35B-A3B, packaged for the Desert Ant SDK.

| | |
| --- | --- |
| **Platforms** | macOS, Linux, Windows |
| **Inputs** | Text, image |
| **Upstream** | [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) (Apache-2.0) |
| **Weights** | [v0.2.4](https://huggingface.co/desert-ant-labs/qwen4-35b-a3b/tree/v0.2.4) |
| **Status** | Beta |
<!-- model:end -->

Run Qwen4-35B-A3B locally with the Desert Ant SDK: on Apple silicon Macs with Metal, on NVIDIA GPUs with CUDA, on other GPUs with Vulkan, and on the CPU. Qwen4-35B-A3B is an open-weight model from the Qwen team at Alibaba Cloud, not trained by Desert Ant Labs. This repository holds the weights converted to `.antk` for the SDK.

With the Desert Ant SDK, Qwen4-35B-A3B generates 105 tokens/s on a 32GB Mac mini M6 and 688 tokens/s on an NVIDIA RTX 5090.

Use Qwen4-35B-A3B for complex coding, writing, multi-step reasoning, and questions about images on desktops and workstations with 32GB or more of memory.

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

Pass images alongside text on Apple silicon, CUDA, Vulkan, or CPU:

```swift
import Foundation
import LLM

let llm = try await LLM.load(.qwen4_35B_A3B)
let image = try LLMImage(encodedData: Data(contentsOf: imageURL))
let session = try llm.session()
let answer = try await session.respond(to: "What is shown in this image?", images: [image])
```

For multi-turn sessions, thinking mode, and explicit backend selection, see the [LLM guide](../llm.md).

## Files and editions

This repository provides a Desert Ant Silver edition, a Standard 4-bit edition, and the upstream tokenizer. `LLM.load(.qwen4_35B_A3B)` loads Desert Ant Silver; `.qwen4_35B_A3BStandard` loads Standard 4-bit.

- **Desert Ant Silver (sub-4-bit, `qwen4-35b-a3b-silver.antk`):** Mixed 3-bit and 4-bit routed MoE experts (3-bit routed up projections and 4-bit down projections across all 40 layers, 8-bit embeddings, embedded native MTP and Q8 vision encoder; 24.72GB).
- **Standard 4-bit (MXFP4/NL4, `qwen4-m3.antk`):** Default 4-bit mixed-precision profile with embedded Q8 vision encoder (27.89GB).

The embedded Q8 vision encoder adds 484MB to both files (loaded lazily on first image on Metal and Vulkan).

| File | Edition | Size | SHA-256 |
| --- | --- | ---: | --- |
| `ant/qwen4-35b-a3b-silver.antk` | Desert Ant Silver (sub-4-bit: 3-bit routed MoE up, 4-bit down, embedded native MTP and Q8 vision encoder) | 24.72GB | `923d3fd62e2c641a6269444acbae2a5637c0284eec6735983850dfef0a33ddcd` |
| `ant/qwen4-m3.antk` | Standard 4-bit (MXFP4/NL4, embedded Q8 vision encoder) | 27.89GB | `6b24dcdbdaf5ba5fe42dfbb768e47a4456e9a0d260326b19c37ec96cca5f3054` |
| `tokenizer.json` | Upstream tokenizer | 13.3MB | `acfb8b5f1aefe5b6705cb33f4bd82e0525efcd6c26658f26a15397696983262e` |

Both editions pin v0.2.4.

## Speed

![Qwen4-35B-A3B decode speed in tokens/s on each device, with Desert Ant, llama.cpp and MLX](https://raw.githubusercontent.com/Desert-Ant-Labs/desert-ant-core/main/docs/models/assets/qwen4-35b-a3b/speed-sdk-7.1.0.png)

| Device | Desert Ant | llama.cpp | MLX |
| --- | ---: | ---: | ---: |
| NVIDIA RTX 5090 (32GB, CUDA) | 688 | 404 |  |
| Mac Studio M3 Ultra (96GB) | 204 | 124 | 66.1 |
| MacBook Pro M4 Max (36GB) | 157 |  |  |
| Mac mini M6 (32GB) | 105 | 79.0 |  |
| MacBook Pro M1 Max (32GB) | 84.2 |  |  |
| AMD Radeon 780M (30GB, Vulkan) | 25.5 |  |  |

Decode speed in tokens/s, Desert Ant SDK 7.1.0.

### How we measured

Each engine generated 256 tokens after each of four prompts (code, math, JSON and prose, 62-76 tokens each), greedy, with no stop token. Each figure is the mean of the four prompts' medians over 5 alternating runs (3 runs on the Mac mini M6 for llama.cpp, and for llama.cpp and MLX on the Mac Studio; 9 for llama.cpp on RTX 5090).

Desert Ant ran Silver (`v0.2.4`, 24.72GB, 3-bit NL3 routed `gate_up`, 4-bit NL4 routed `down_proj` and dense layers, embedded Q8 vision encoder) with the SDK's default MTP drafting. Without drafting, Desert Ant decoded at 494 tokens/s on RTX 5090 (against llama.cpp plain 221), 157 tokens/s on Mac Studio M3 Ultra (against MLX plain 66.1), 121 tokens/s on MacBook Pro M4 Max, 65.1 tokens/s on Mac mini M6, 72.9 tokens/s on MacBook Pro M1 Max, and 25.5 tokens/s on AMD Radeon 780M. On a 1MP (1024x1024) image, warm 5-run median time to first token is 4.18s on RTX 5090 (0.15s text follow-up), 10.5s on Mac Studio M3 Ultra (0.65s follow-up), 18.4s on AMD Radeon 780M, 23.2s on MacBook Pro M4 Max, 26.0s on Mac mini M6, and 30.0s on MacBook Pro M1 Max. llama.cpp v1.2.0 ran with its MTP draft model: Q4_K_M on RTX 5090 and Mac Studio, and 2-bit UD-IQ2_XXS on Mac mini M6 (the largest llama.cpp file that fits 32GB). On Radeon 780M (30GB unified memory), mainline llama.cpp b13531 failed on the 15.1GiB GTT cap on Q4_K_M/Q4_K_S and OOM-killed on IQ3_S; Desert Ant ran on Vulkan via RADV host-spill. MLX ran mlx-community/Qwen4-35B-A3B-4bit-text (32.15GB, fits only the 96GB Mac Studio) without a draft model on mlx-lm 0.32.3.dev27 (commit [7b35ab57](https://github.com/ml-explore/mlx-lm/commit/7b35ab57159442082a64f0a8282ea61b4940cd17) from the open mlx-lm [pull request that adds Qwen4 MoE](https://github.com/ml-explore/mlx-lm/pull/2140)) with mlx 0.32.5, since released mlx-lm 0.32.2 could not load Qwen4-35B-A3B.

To measure Desert Ant on your own machine, run `da bench qwen4-35b-a3b --gen-tokens 256 --runs 5`. `da bench` generates 256 tokens greedy with the SDK's default drafting after one short prompt and reports the mean of the runs, so expect figures close to the table rather than equal to it.

## Memory

| Device / Engine | Active memory / VRAM (text) | With 1MP image | Notes |
| --- | ---: | ---: | --- |
| Mac mini M6 (32GB), Desert Ant Silver (24.72GB) | 886MB active | 1,077MB active | 24,465MB total with mapped weights |
| MacBook Pro M1 Max (32GB), Desert Ant Silver | 847MB active | 1,025MB active | Weight file mapped from disk |
| MacBook Pro M4 Max (36GB), Desert Ant Silver | 945MB active | 1,231MB active | Weight file mapped from disk |
| Mac Studio M3 Ultra (96GB), Desert Ant Silver | 1,121MB active | 1,456MB active | Weight file mapped from disk |
| AMD Radeon 780M (Vulkan), Desert Ant Silver | 13,350MiB GTT | 13,939MiB GTT | Peak GTT memory |
| NVIDIA RTX 5090 (CUDA), Desert Ant Silver | 18,832MiB VRAM | 19,612MiB VRAM | Peak GPU VRAM |
| NVIDIA RTX 5090 (CUDA), llama.cpp v1.2.0 Q4_K_M | 20,906MiB VRAM |  | Peak GPU VRAM (text-only) |

Peak memory while decoding, Desert Ant SDK 7.1.0. On Apple silicon, active memory is the process's peak physical footprint (`phys_footprint`) with the Swift SDK and tokenizer loaded, which excludes the mapped 24.72GB weight file; total memory including resident mapped pages is up to the file size plus active memory.

## Quality

| Edition / Engine | GSM8K (1,319) | MMLU-Pro (2,000) | BFCL v3 (3,641) | IFBench (300) | LiveCodeBench v6 (131) | ChartQA-250 (vision) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Upstream BF16 reference | 93.1% | 85.2% | 67.2% | 55.3% | 53.4% |  |
| Desert Ant Standard 4-bit (v0.2.2, 27.40GB) | 94.5% (220 items) | 85.0% (334 items) | 52.6% (304 items) | 44.3% |  |  |
| Desert Ant Silver (v0.2.4, 24.72GB) | 92.7% | 82.9% | 45.1% | 46.0% | 51.1% | 90.0% |

Greedy evaluation (`temperature=0`), Desert Ant SDK 7.1.0. All non-vision text weights in `v0.2.4` are bit-identical to `v0.2.3` (32K max tokens on text benchmarks; BFCL v3 ran through CLI 1.0.4 before XML tool-call parsing for Qwen4 was fixed in CLI 1.0.6, which affected both Standard and Silver equally). ChartQA-250 ran on a balanced 250-item test subset (125 human, 125 augmented, seed 42, thinking enabled, 16K context, 8K cap, 0 caps, 0 errors), scoring 91.2% human and 88.8% augmented under standard ChartQA relaxed accuracy. On matched 200-item unbiased text subsets (`max_tokens=8192`), Desert Ant Silver scored 88.5% MMLU-Pro and 92.5% strict (94.0% flexible) GSM8K, against upstream BF16 at 89.5% MMLU-Pro and 94.0% GSM8K, llama.cpp UD-IQ3_S (29.81GB) at 84.5% MMLU-Pro and 93.5% strict (93.0% flexible) GSM8K, llama.cpp UD-IQ2_XXS (23.40GB) at 85.0% MMLU-Pro and 93.5% strict (92.5% flexible) GSM8K, MLX 4-bit (32.15GB) at 83.0% MMLU-Pro and 92.0% strict (92.5% flexible) GSM8K, and mlx-community 3-bit (25.22GB) at 39.5% MMLU-Pro and 78.5% strict (79.5% flexible) GSM8K.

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
