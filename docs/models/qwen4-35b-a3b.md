<!-- model:start -->
# Qwen4-35B-A3B

Flagship 35B MoE model with 3B active parameters.

Converted .antk weights for Qwen4-35B-A3B, packaged for the Desert Ant SDK.

| | |
| --- | --- |
| **Platforms** | iOS, macOS, tvOS, visionOS, Linux |
| **Upstream** | [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) (Apache-2.0) |
| **Weights** | [v0.2.1](https://huggingface.co/desert-ant-labs/qwen4-35b-a3b/tree/v0.2.1) |
| **Status** | Beta |
<!-- model:end -->

This repository holds converted `.antk` weights for [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) to run natively on Apple Silicon, NVIDIA CUDA, Vulkan, and CPU through the Desert Ant SDK. Qwen4-35B-A3B is an external open-weight model from the Qwen Team at Alibaba Cloud and is not trained by Desert Ant Labs.

Use Qwen4-35B-A3B for complex coding, writing, and multi-step reasoning on desktops and workstations with 32GB or more of memory.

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

Run interactive chat or benchmark Qwen4-35B-A3B from the terminal with the Desert Ant CLI:

```bash
da run qwen4-35b-a3b
da bench qwen4-35b-a3b --compare --share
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

- **Desert Ant Silver (sub-4-bit, `qwen4-35b-a3b-silver.antk`):** Mixed 2-bit and 3-bit routed MoE experts (20.62GB).
- **Standard 4-bit (MXFP4/NL4, `qwen4-m3.antk`):** Default 4-bit mixed-precision profile (27.40GB).
- **Compact 32GB Mac profile (`qwen4-x.antk`):** Reduced-footprint Standard profile tuned for 32GB unified-memory Macs (24.72GB).

| File | Edition | Size | SHA-256 |
| --- | --- | ---: | --- |
| `ant/qwen4-35b-a3b-silver.antk` | Desert Ant Silver (sub-4-bit: 2-bit/3-bit routed MoE) | 20.62GB | `3fd0097bfa015c43070230772a5e42c26033d42b4988023762b7a88e88a32259` |
| `ant/qwen4-m3.antk` | Standard 4-bit (MXFP4/NL4) | 27.40GB | `23db5ca2f694146baed613eeb12e8eda65abfc6a0e016131bb7ab5f738552581` |
| `ant/qwen4-x.antk` | Compact 32GB Mac profile | 24.72GB | `3608500ae3316242999e6495d4f3c67ede00d44cfa32f87899309dd7518ca430` |
| `tokenizer.json` | Upstream tokenizer | 13.3MB | `acfb8b5f1aefe5b6705cb33f4bd82e0525efcd6c26658f26a15397696983262e` |

## Performance (Desert Ant SDK 7.0)

Single-stream decode speeds (`B=1`), with plain and speculative decoding shown separately:

| Device (backend) | Profile | Plain (tok/s) | Speculative (tok/s) | Speculative head | Memory footprint |
| --- | --- | ---: | ---: | --- | --- |
| NVIDIA RTX 5090 (CUDA) | Standard 4-bit (`qwen4-m3`) | 527.2 | - | - | 24.81GB VRAM |
| NVIDIA RTX 5090 (CUDA) | Silver (sub-4-bit: 2-bit/3-bit routed MoE) | 546.0 | 762.6 | Native MTP | 15.3GB VRAM + 5.95GiB pinned host RAM (n-gram table) |
| Apple M6 (Metal) | Silver (sub-4-bit: 2-bit/3-bit routed MoE) | 72.0 | 119.2 | Native MTP | 20.6GB mmap, 657MB dirty RAM |
| Apple M3 Ultra (Metal) | Silver (sub-4-bit: 2-bit/3-bit routed MoE) | 160.0 | 223.1 | Native MTP | 20.6GB mmap, 935MB dirty RAM |
| AMD Radeon 780M (Vulkan) | Silver (sub-4-bit: 2-bit/3-bit routed MoE) | 30.6 | 52.0 | Native MTP | 15.3GB GPU + 5.95GiB host RAM |

100% greedy token-for-token parity between speculative and non-speculative decoding on the same .antk file (1024/1024 desktop, 512/512 iPhone). 4-prompt 3-run clean medians on idle hardware.

## Limitations

- Quantized weights are lossy relative to the upstream BF16 checkpoint.
- Capability boundaries, factual accuracy, and safety behavior follow the upstream `Qwen/Qwen4-35B-A3B` model.
- Qwen4-35B-A3B requires 32GB or more of system memory or GPU VRAM and does not target phones.
- On CUDA, autoregressive decoding samples with a top-k of at most 1024; a larger top-k runs on Vulkan or CPU.

## Built on

- [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) (commit `c93e56b88723044caa5fb44d752795e41f7a0cc8`), Qwen Team, Alibaba Cloud, Apache-2.0.

<!-- model-footer:start -->
## License

Converted weights keep their upstream [Apache License 2.0](https://www.apache.org/licenses/LICENSE-2.0). The Desert Ant SDK and runtime ship under the [Desert Ant Labs Source-Available License](https://license.desertant.com/). Full terms are at the link. Licensing: <licensing@desertant.com>.

Third-party notices for the weights: [`THIRD_PARTY_NOTICES.md`](https://huggingface.co/desert-ant-labs/qwen4-35b-a3b/blob/main/THIRD_PARTY_NOTICES.md).

---

© 2026 Desert Ant Labs · <https://desertant.com>
<!-- model-footer:end -->
