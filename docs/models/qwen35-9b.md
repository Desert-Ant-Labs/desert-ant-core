<!-- model:start -->
# Qwen3.5-9B

All-purpose 9B model for local writing and code.

Converted .antk weights for Qwen3.5-9B, packaged for the Desert Ant SDK.

| | |
| --- | --- |
| **Platforms** | iOS, macOS, tvOS, visionOS, Linux, Windows |
| **Upstream** | [Qwen/Qwen3.5-9B](https://huggingface.co/Qwen/Qwen3.5-9B) (Apache-2.0) |
| **Weights** | [v0.1.0](https://huggingface.co/desert-ant-labs/qwen35-9b/tree/v0.1.0) |
| **Status** | Beta |
<!-- model:end -->

This repository holds converted `.antk` weights for [Qwen/Qwen3.5-9B](https://huggingface.co/Qwen/Qwen3.5-9B) to run natively on Apple Silicon, NVIDIA CUDA, Vulkan, and CPU through the Desert Ant SDK. Qwen3.5-9B is an external open-weight model from the Qwen Team at Alibaba Cloud and is not trained by Desert Ant Labs.

Use Qwen3.5-9B for writing, coding, and structured reasoning on laptops and desktops with 8GB or more of memory.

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

Run interactive chat or benchmark Qwen3.5-9B from the terminal with the Desert Ant CLI:

```bash
da run qwen3.5-9b
da bench qwen3.5-9b --compare --share
```

### Swift

```swift
import LLM

let llm = try await LLM.load(.qwen35_9B)
for try await chunk in llm.stream("Summarize what a KV cache stores in two sentences.") {
    print(chunk, terminator: "")
}
```

For multi-turn sessions, thinking mode, and explicit backend selection, see the [LLM guide](../llm.md).

## Files and editions

This repository provides two quantized editions plus the upstream tokenizer. `LLM.load(.qwen35_9B)` loads Desert Ant Silver; `.qwen35_9BStandard` loads Standard. Both editions carry Qwen3.5's native multi-token prediction (MTP) head inside the file.

- **Desert Ant Silver (sub-4-bit):** Mixed 3-bit and 4-bit quantization (3-bit FFN across all 32 layers, 4-bit DeltaNet and full attention).
- **Standard 4-bit (NL4):** 4-bit nonlinear quantization across all layers.

| File | Edition | Size | SHA-256 |
| --- | --- | ---: | --- |
| `ant/qwen35-9b-silver.antk` | Desert Ant Silver (sub-4-bit: 3-bit FFN, 4-bit attention, embedded native MTP) | 4.79GB | `296e1b54c7d10984c314dc3622fbd7a62fa3f6515ad04f5c5f62a4666c7329ff` |
| `ant/qwen35-9b-nl4.antk` | Standard 4-bit (NL4, embedded native MTP) | 5.19GB | `4abdb3faf22db93ac7d40a46d26a545200e9f69464928b7c01e7183b7ebcb8a5` |
| `tokenizer.json` | Upstream tokenizer | 12.8MB | `5f9e4d4901a92b997e463c1f46055088b6cca5ca61a6522d1b9f64c4bb81cb42` |

`ant/qwen35-9b-silver.antk` pins v0.1.0, the tag it was first published under, since its bytes did not change. The Standard file pins v0.2.1.

## Performance (Desert Ant SDK 7.0)

Single-stream decode speeds (`B=1`) measured on Desert Ant Silver, with plain and speculative decoding shown separately:

| Device (backend) | Plain (tok/s) | Speculative (tok/s) | Speculative head | Memory footprint |
| --- | ---: | ---: | --- | --- |
| NVIDIA RTX 5090 (CUDA) | 310.5 | 607.0 | Native MTP | 4.79GB weights |
| Apple M6 (Metal) | 34.8 | 77.4 | Native MTP | 4.79GB mmap, 261MB dirty RAM |
| Apple M3 Ultra (Metal) | 122.9 | 180.8 | Native MTP | 4.79GB mmap, 544MB dirty RAM |

100% greedy token-for-token parity between speculative and non-speculative decoding on the same .antk file (1024/1024 desktop, 512/512 iPhone). 4-prompt 3-run clean medians on idle hardware.

## Limitations

- Quantized sub-4-bit Silver weights are lossy relative to the upstream BF16 checkpoint.
- Capability boundaries, factual accuracy, and safety behavior follow the upstream `Qwen/Qwen3.5-9B` model.
- A 4.79GB weight footprint targets laptops, desktops, and GPUs with 8GB or more of memory rather than phones.
- On CUDA, autoregressive decoding samples with a top-k of at most 1024; a larger top-k runs on Vulkan or CPU.

## Built on

- [Qwen/Qwen3.5-9B](https://huggingface.co/Qwen/Qwen3.5-9B) (commit `c202236235762e1c871ad0ccb60c8ee5ba337b9a`), Qwen Team, Alibaba Cloud, Apache-2.0.

<!-- model-footer:start -->
## License

Converted weights keep their upstream [Apache License 2.0](https://www.apache.org/licenses/LICENSE-2.0). The Desert Ant SDK and runtime ship under the [Desert Ant Labs Source-Available License](https://license.desertant.com/). Full terms are at the link. Licensing: <licensing@desertant.com>.

Third-party notices for the weights: [`THIRD_PARTY_NOTICES.md`](https://huggingface.co/desert-ant-labs/qwen35-9b/blob/main/THIRD_PARTY_NOTICES.md).

---

© 2026 Desert Ant Labs · <https://desertant.com>
<!-- model-footer:end -->
