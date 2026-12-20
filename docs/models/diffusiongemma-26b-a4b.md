<!-- model:start -->
# DiffusionGemma 26B-A4B

26B block-diffusion model with parallel token decoding.

Converted .antk weights for Google DeepMind's DiffusionGemma-26B-A4B-it, packaged for the Desert Ant SDK.

| | |
| --- | --- |
| **Platforms** | macOS, Linux, Windows |
| **Upstream** | [google/diffusiongemma-26B-A4B-it](https://huggingface.co/google/diffusiongemma-26B-A4B-it) (Apache-2.0) |
| **Weights** | [v0.2.1](https://huggingface.co/desert-ant-labs/diffusiongemma-26b-a4b/tree/v0.2.1) |
| **Status** | Beta |
<!-- model:end -->

Run DiffusionGemma 26B-A4B on device with the Desert Ant SDK: on Apple silicon Macs with Metal, on NVIDIA GPUs with CUDA, on other GPUs with Vulkan, and on the CPU. DiffusionGemma 26B-A4B is an open-weight model from Google DeepMind, not trained by Desert Ant Labs. This repository holds the weights converted to `.antk` for the SDK.

With the Desert Ant SDK, DiffusionGemma 26B-A4B generates 1,354 tokens/s on an NVIDIA RTX 5090 and 77.3 tokens/s on a Mac Studio M3 Ultra, averaged over four prompts.


DiffusionGemma is a 26B Mixture-of-Experts model (4B active parameters per forward pass) that denoises blocks of tokens in parallel using bidirectional attention over a 256-token canvas. Use DiffusionGemma for code generation, structured rewrites, and longer reasoning answers on desktops and servers with 24GB or more of memory.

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

Run interactive generation or benchmark DiffusionGemma 26B-A4B from the terminal with the Desert Ant CLI:

```bash
da run diffusion-gemma-26b
da bench diffusion-gemma-26b --share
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

## Speed

| Device | Desert Ant Silver | Standard 4-bit |
| --- | ---: | ---: |
| NVIDIA RTX 5090 (32GB) | 1,354 | 1,328 |
| Mac Studio M3 Ultra (96GB) | 77.3 | 145 |
| Mac mini M6 (32GB) | 62.5 | 103 |

Decode speed in tokens/s, Desert Ant SDK 7.0.1.

### How we measured

Each run generated 256 tokens after each of four prompts (code, math, JSON and prose) with the library's default diffusion options and seed 42. Each figure is the mean of the four prompts' medians over 5 runs, and every run of a prompt gave the same tokens. DiffusionGemma writes a block of tokens at a time, so it has no drafting setting. We didn't measure llama.cpp or MLX on it.

To measure DiffusionGemma on your own machine, run `da bench diffusion-gemma-26b --gen-tokens 256 --runs 5`. `da bench` times one short prompt and reports the mean of the runs, so expect figures close to the table rather than equal to it.

## Benchmark on your machine

With the Desert Ant CLI from [Install](#install), benchmark DiffusionGemma 26B-A4B:

```bash
da bench diffusion-gemma-26b --gen-tokens 256 --runs 5
```

Speeds and memory on more devices: <https://desertant.com/kernels>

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
