<!-- model:start -->
# Ministral 3 3B

Fast 3B language model running natively on device.

Converted .antk weights for Mistral AI's Ministral 3 3B Instruct, packaged for the Desert Ant SDK.

| | |
| --- | --- |
| **Platforms** | iOS, macOS, tvOS, visionOS, Linux, Windows |
| **Upstream** | [mistralai/Ministral-3-3B-Instruct-2512-BF16](https://huggingface.co/mistralai/Ministral-3-3B-Instruct-2512-BF16) (Apache-2.0) |
| **Weights** | [v0.2.1](https://huggingface.co/desert-ant-labs/ministral3-3b/tree/v0.2.1) |
| **Status** | Beta |
<!-- model:end -->

This repository holds converted `.antk` weights for [mistralai/Ministral-3-3B-Instruct-2512-BF16](https://huggingface.co/mistralai/Ministral-3-3B-Instruct-2512-BF16) to run natively on Apple Silicon, iPhone, NVIDIA CUDA, Vulkan, and CPU through the Desert Ant SDK. Ministral 3 3B is an external open-weight model from Mistral AI and is not trained by Desert Ant Labs.

Use Ministral 3 3B for low-latency chat, drafting, extraction, and local assistant tasks on laptops, desktops, and phones with 4GB or more of memory.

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

Run interactive chat or benchmark Ministral 3 3B from the terminal with the Desert Ant CLI:

```bash
da run ministral-3-3b
da bench ministral-3-3b --compare --share
```

### Swift

```swift
import LLM

let llm = try await LLM.load(.ministral3_3B)
for try await chunk in llm.stream("Summarize what a KV cache stores in two sentences.") {
    print(chunk, terminator: "")
}
```

For multi-turn sessions, chat templates, and explicit backend selection, see the [LLM guide](../llm.md).

## Files and editions

This repository provides two quantized editions, a standalone EAGLE-3 speculative draft head, and the upstream tokenizer. `LLM.load(.ministral3_3B)` loads Desert Ant Silver; `.ministral3_3BStandard` loads Standard. Both editions carry the EAGLE-3 head inside the file.

- **Desert Ant Silver (sub-4-bit):** Mixed 3-bit and 4-bit quantization (3-bit interior layers 3-24; 4-bit layers 0-2 and 25) for lower memory use and faster decode.
- **Standard 4-bit (NL4):** 4-bit nonlinear quantization across all transformer layers.

| File | Edition | Size | SHA-256 |
| --- | --- | ---: | --- |
| `ant/ministral-3-3b-silver.antk` | Desert Ant Silver (sub-4-bit: 3-bit layers 3-24, 4-bit layers 0-2 and 25, EAGLE-3 head) | 1.74GB | `8b28a5bc7740a0748f2ea10c7b275186594b854db485d3f7d110eb801a162894` |
| `ant/ministral3-3b-nl4.antk` | Standard 4-bit (NL4, EAGLE-3 head) | 2.06GB | `962bb674764ac0d98ad16916bc5cfe7be0e38d96301757430fced1532b25ec6f` |
| `ant/ministral-3-3b-eagle3.antk` | EAGLE-3 speculative draft head (4-bit NL4) | 117.0MB | `17fcb8e3fbe5a5d31b848718234486cf3cce2b914189c6985a7efce574767798` |
| `tokenizer.json` | Upstream tokenizer | 17.1MB | `d5f6046775b112f0e2d456ee9dba450684ab964fe5c4e231599bdc6773028135` |

## Performance (Desert Ant SDK 7.0)

Single-stream decode speeds (`B=1`) measured on Desert Ant Silver unless noted, with plain and speculative decoding shown separately:

| Device (backend) | Plain (tok/s) | Speculative (tok/s) | Speculative head | Memory footprint |
| --- | ---: | ---: | --- | --- |
| NVIDIA RTX 5090 (CUDA) | 683.4 | 882.2 | EAGLE-3 | 2.51GB VRAM (Standard NL4: 651.3 tok/s plain) |
| Apple M6 (Metal) | 85.0 | 118.4 | EAGLE-3 | 1.63GB mmap, 374MB dirty RAM |
| Apple M3 Ultra (Metal) | 247.1 | 247.1 | Plain (auto off) | 1.63GB mmap, 760MB dirty RAM |
| iPhone 18 Pro (Metal) | 59.3 burst (28.9 steady) | 50.5 burst (35.7 steady) | EAGLE-3 | 1.63GB mmap, 361MB dirty RAM |
| AMD Radeon 780M (Vulkan) | 42.5 | 66.7 | EAGLE-3 | 1.63GB mmap |

100% greedy token-for-token parity between speculative and non-speculative decoding on the same .antk file (1024/1024 desktop, 512/512 iPhone). 4-prompt 3-run clean medians on idle hardware.

## Quality evaluation

Measured on NVIDIA CUDA with identical token IDs from the upstream tokenizer, identical stop tokens, greedy decoding (`temperature=0.0`), and the same grading harness across all four engines. MMLU covers the first 10 test questions of all 57 subjects (5-shot, 570 questions), GSM8K covers the first 200 test problems, and HumanEval runs all 164 test problems in a sandboxed Python subprocess (`5s` timeout per problem).

| Engine | Precision / Size | MMLU (570, 5-shot) | GSM8K (200, greedy) | HumanEval (164, pass@1) |
| --- | --- | ---: | ---: | ---: |
| Upstream BF16 | BF16 (`mistralai/Ministral-3-3B-Instruct-2512-BF16`) | 72.63% (414/570) | 89.50% (179/200) | 72.56% (119/164) |
| `llama.cpp` Q4_K_M | 4-bit Q4_K_M (2.15GB) | 71.23% (406/570) | 90.50% (181/200) | 73.78% (121/164) |
| Desert Ant Standard (NL4) | 4-bit NL4 (2.06GB) | 71.40% (407/570) | 87.50% (175/200) | 76.22% (125/164) |
| Desert Ant Silver | Sub-4-bit: 3-bit NL3 AWQ+GPTQ layers 3-24, 4-bit NL4 layers 0-2 and 25 (1.74GB) | 69.30% (395/570) | 87.00% (174/200) | 70.12% (115/164) |

The v0.2.1 Standard and Silver files add the EAGLE-3 draft head. Their model weights are byte-identical to the v0.2.0 files these results were measured on.

Speculative decoding on `ministral-3-3b-silver.antk` with EAGLE-3 (`K=4`) matched non-speculative greedy output on 1024/1024 tokens (100.00% parity across 4 GSM8K and 4 HumanEval prompts, 128 tokens each).

## Limitations

- Quantized 4-bit and sub-4-bit Silver weights are lossy relative to the upstream BF16 checkpoint.
- Capability boundaries, factual accuracy, and safety behavior follow the upstream `mistralai/Ministral-3-3B-Instruct-2512-BF16` model.
- Sustained decode speeds on phones are lower than cold-run burst speeds under thermal throttling, as shown in the table above.
- On CUDA, autoregressive decoding samples with a top-k of at most 1024; a larger top-k runs on Vulkan or CPU.

## Built on

- [mistralai/Ministral-3-3B-Instruct-2512-BF16](https://huggingface.co/mistralai/Ministral-3-3B-Instruct-2512-BF16) (commit `ef287ce8b4b5f858eaf679e9d6402265beb8624f`), Mistral AI, Apache-2.0.

<!-- model-footer:start -->
## License

Converted weights keep their upstream [Apache License 2.0](https://www.apache.org/licenses/LICENSE-2.0). The Desert Ant SDK and runtime ship under the [Desert Ant Labs Source-Available License](https://license.desertant.com/). Full terms are at the link. Licensing: <licensing@desertant.com>.

Third-party notices for the weights: [`THIRD_PARTY_NOTICES.md`](https://huggingface.co/desert-ant-labs/ministral3-3b/blob/main/THIRD_PARTY_NOTICES.md).

---

© 2026 Desert Ant Labs · <https://desertant.com>
<!-- model-footer:end -->
