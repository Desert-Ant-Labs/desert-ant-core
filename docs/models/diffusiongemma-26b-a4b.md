<!-- model:start -->
# DiffusionGemma 26B-A4B

26B block-diffusion model with parallel token decoding.

Converted .antk weights for Google DeepMind's DiffusionGemma-26B-A4B-it, packaged for the Desert Ant SDK.

| | |
| --- | --- |
| **Platforms** | iOS, macOS, tvOS, visionOS, Linux, Windows |
| **Upstream** | [google/diffusiongemma-26B-A4B-it](https://huggingface.co/google/diffusiongemma-26B-A4B-it) (Apache-2.0) |
| **Weights** | [v0.1.0](https://huggingface.co/desert-ant-labs/diffusiongemma-26b-a4b/tree/v0.1.0) |
| **Status** | Beta |
<!-- model:end -->

This repository holds converted `.antk` weights for [google/diffusiongemma-26B-A4B-it](https://huggingface.co/google/diffusiongemma-26B-A4B-it) to run natively on Apple Silicon, NVIDIA CUDA, Vulkan, and CPU through the Desert Ant SDK. DiffusionGemma-26B-A4B-it is an external open-weight model from Google DeepMind and is not trained by Desert Ant Labs.

DiffusionGemma is a 26B Mixture-of-Experts model (4B active parameters per forward pass) that denoises blocks of tokens in parallel using bidirectional attention over a 256-token canvas. Use DiffusionGemma for code generation, structured rewrites, and longer reasoning answers on desktops and servers with 24GB or more of memory.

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

Run interactive generation or benchmark DiffusionGemma 26B-A4B from the terminal with the Desert Ant CLI:

```bash
da run diffusion-gemma-26b
da bench diffusion-gemma-26b --compare --share
```

### Swift

```swift
import LLM

let llm = try await LLM.load(.diffusionGemma26B)
for try await chunk in llm.stream("Write a Swift function that merges two sorted integer arrays.") {
    print(chunk, terminator: "")
}
```

For canvas controls (`LLMDiffusionOptions`), live denoising previews, and CUDA C ABI usage, see the [DiffusionGemma guide](../diffusion.md).

## Files and editions

This repository provides two quantized editions plus the upstream tokenizer. `LLM.load(.diffusionGemma26B)` loads Desert Ant Silver; `.diffusionGemma26BStandard` loads Standard.

- **Desert Ant Silver (NL3):** 3-bit nonlinear quantization for 16GB machines (11.37GB).
- **Standard 4-bit (NL4):** 4-bit nonlinear quantization across MoE experts, dense attention, MLP, self-conditioning, and tied embeddings (14.23GB).

| File | Edition | Size | SHA-256 |
| --- | --- | ---: | --- |
| `ant/diffusiongemma-26b-a4b-silver.antk` | Desert Ant Silver (NL3) | 11.37GB | `aed8f686199ff7dbd66a0c0b060ddde58548bb4c1e46debac4357151d0d96021` |
| `ant/diffusiongemma-26b-a4b-nl4.antk` | Standard 4-bit (NL4) | 14.23GB | `ba16588d796c43d9e1c7b24a9e776a8f273a0b095aa98c6dbcc702bd585166f4` |
| `tokenizer.json` | Upstream tokenizer | 32.2MB | `cc8d3a0ce36466ccc1278bf987df5f71db1719b9ca6b4118264f45cb627bfe0f` |

`ant/diffusiongemma-26b-a4b-nl4.antk` pins v0.1.0, the tag it was first published under, since its bytes did not change. The Silver file pins v0.2.1.

## Performance (Desert Ant SDK 7.0)

Measured on Standard 4-bit (NL4) with the official Entropy-Bound sampler (`canvas_length=256`, `max_denoising_steps=48`, `entropy_bound=0.1`, temperature 0.8 to 0.4). Single-stream (`B=1`) and aggregate batched (`B=4`, `B=8` total across streams on the 2-prompt Math and Code suite) are shown separately, alongside matched 4-bit baselines on the same hardware:

| Device (backend) | Runtime / precision | Batch | Math (tok/s) | Code (tok/s) | Prose (tok/s) | Peak memory |
| --- | --- | --- | ---: | ---: | ---: | --- |
| NVIDIA RTX 5090 (CUDA) | Desert Ant SDK 7.0 (Standard 4-bit NL4) | B=1 (single-stream) | 1,259.7 (1,482.8 peak) | 847.7 (1,143.9 peak) | 324.5 (576.5 peak) | 16.94GB VRAM (3.8s load) |
| NVIDIA RTX 5090 (CUDA) | vLLM 0.35 (NVFP4, matched 4-bit) | B=1 (single-stream) | 1,189.7 | 819.1 | 310.3 | 28.09GB VRAM (176.6s warm load) |
| NVIDIA RTX 5090 (CUDA) | Desert Ant SDK 7.0 (Standard 4-bit NL4) | B=4 (aggregate total, 2-prompt suite) | 1,771.8 | 1,383.4 | - | 16.94GB VRAM |
| NVIDIA RTX 5090 (CUDA) | vLLM 0.35 (NVFP4, matched 4-bit) | B=4 (aggregate total, 2-prompt suite) | 1,446.9 | 805.8 | - | 28.09GB VRAM |
| NVIDIA RTX 5090 (CUDA) | Desert Ant SDK 7.0 (Standard 4-bit NL4) | B=8 (aggregate total, 2-prompt suite) | 1,976.1 | 1,431.7 | - | 16.94GB VRAM |
| Apple M6 (Metal) | Desert Ant SDK 7.0 (Standard 4-bit NL4) | B=1 (single-stream) | 94.8 (121.6 peak) | 61.9 | 31.2 | 14.71GB peak (0.05s warm load) |
| Apple M6 (Metal) | llama.cpp PR #24423 (Q4_K_M, matched 4-bit) | B=1 (single-stream) | 29.6 | 22.1 | 25.8 | 19.69GB peak |
| Apple M6 (Metal) | mlx-optiq (OptiQ-4bit, matched 4-bit) | B=1 (single-stream) | 16.7 | 19.4 | 4.6 | 19.33GB peak (23.45s warm load) |

Parallel block-diffusion decoding uses native non-autoregressive token unmasking rather than an autoregressive speculative draft head. Benchmarks are 3-run clean medians on idle hardware.

## Limitations

- Quantized 4-bit (NL4) weights are lossy relative to the upstream BF16 checkpoint.
- Capability boundaries, factual accuracy, and safety behavior follow the upstream `google/diffusiongemma-26B-A4B-it` model.
- Short replies under 30 tokens do not amortize a 256-token denoising canvas; lower `canvasLength` to 64 or 128 for short turns.
- A 14.23GB weight footprint requires at least 24GB of unified memory or VRAM and targets desktop machines and servers rather than phones.

## Built on

- [google/diffusiongemma-26B-A4B-it](https://huggingface.co/google/diffusiongemma-26B-A4B-it) (commit `cd40195554d3cfcb56f34b9adfb66efc790ed5b6`), Google DeepMind, Apache-2.0.

<!-- model-footer:start -->
## License

Converted weights keep their upstream [Apache License 2.0](https://www.apache.org/licenses/LICENSE-2.0). The Desert Ant SDK and runtime ship under the [Desert Ant Labs Source-Available License](https://license.desertant.com/). Full terms are at the link. Licensing: <licensing@desertant.com>.

Third-party notices for the weights: [`THIRD_PARTY_NOTICES.md`](https://huggingface.co/desert-ant-labs/diffusiongemma-26b-a4b/blob/main/THIRD_PARTY_NOTICES.md).

---

© 2026 Desert Ant Labs · <https://desertant.com>
<!-- model-footer:end -->
