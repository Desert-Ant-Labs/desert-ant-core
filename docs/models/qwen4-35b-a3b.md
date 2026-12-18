<!-- model:start -->
# Qwen4-35B-A3B

Flagship 35B MoE model with 3B active parameters.

Converted .antk weights for Qwen4-35B-A3B, packaged for the Desert Ant SDK.

| | |
| --- | --- |
| **Platforms** | iOS, macOS, tvOS, visionOS, Linux |
| **Upstream** | [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) (Apache-2.0) |
| **Weights** | [v0.2.2](https://huggingface.co/desert-ant-labs/qwen4-35b-a3b/tree/v0.2.2) |
| **Status** | Beta |
<!-- model:end -->

Run Qwen4-35B-A3B on device with the Desert Ant SDK: on Apple silicon Macs with Metal, on NVIDIA GPUs with CUDA, on other GPUs with Vulkan, and on the CPU. Qwen4-35B-A3B is an open-weight model from the Qwen team at Alibaba Cloud, not trained by Desert Ant Labs. This repository holds the weights converted to `.antk` for the SDK.

Speeds and memory on each device: <https://desertant.com/kernels>

Use Qwen4-35B-A3B for complex coding, writing, and multi-step reasoning on desktops and workstations with 32GB or more of memory.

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
| `ant/qwen4-35b-a3b-silver.antk` | Desert Ant Silver (sub-4-bit: 2-bit/3-bit routed MoE) | 20.62GB | `c65f0f1533e2ec2f9eb7898b8e16f0c52b68684f31d6a296d8a3040981e0a4bd` |
| `ant/qwen4-m3.antk` | Standard 4-bit (MXFP4/NL4) | 27.40GB | `e97348a1f18eda254a35d5d82643e89691f4a997e901ccc152ccf9383dda0abc` |
| `ant/qwen4-x.antk` | Compact 32GB Mac profile | 24.72GB | `fd3a638e31823c60eec1e001fbcaff6a70c8932fa039b4ef79127f3a6aad57e2` |
| `tokenizer.json` | Upstream tokenizer | 13.3MB | `acfb8b5f1aefe5b6705cb33f4bd82e0525efcd6c26658f26a15397696983262e` |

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
