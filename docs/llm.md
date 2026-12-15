# Open-weight LLMs

Run seven open-weight LLMs and DiffusionGemma on device with the `LLM` Swift SDK and CUDA C ABI, using single `.antk` weight files.

The `LLM` product runs on the same Desert Ant runtime as our specialized models. You don't need an external tokenizer or third-party inference runtime. Each model runs locally across Apple Metal (Metal 4 MPP and Metal 3.1), NVIDIA CUDA, Vulkan, and SIMD CPU fallback. For block-diffusion generation with DiffusionGemma-26B-A4B-it, see [DiffusionGemma](diffusion.md).

## Install

Add `desert-ant-core` with Swift Package Manager and depend on the `LLM` product:

```swift
.package(url: "https://github.com/Desert-Ant-Labs/desert-ant-core.git", from: "7.0.0")
```

```swift
.product(name: "LLM", package: "desert-ant-core")
```

On Apple platforms, `desert-ant-core` requires iOS 18+, macOS 15+, tvOS 18+, visionOS 2+, and Swift 6.2+. On Linux and Windows, `desert-ant-core` requires x64 or arm64 and Swift 6.2+.

## Quickstart

Load an `.antk` file directly from disk, or download a curated preset on demand with `LLM.load(_:)`. The tokenizer loads automatically from the embedded `tokenizer.json` entry inside the `.antk` file or a sibling `tokenizer.json` in the same folder.

### One-shot response

```swift
import LLM

let llm = try LLM.load(path: "/path/to/gemma4-e4b-nl4.antk")
let reply = try await llm.respond(
    to: "Summarize what a KV cache stores in two sentences.",
    instructions: "Be concise."
)
```

You can also pass explicit message arrays without opening a session:

```swift
let llm = try await LLM.load(.ministral3_3B)
let answer = try await llm.respond(to: [
    .system("Be brief."),
    .user("Explain KV caching in two sentences."),
])
```

### Streaming text

`stream(...)` returns an `AsyncThrowingStream<String, Error>` that yields UTF-8 text chunks as tokens arrive and cancels cleanly when the enclosing `Task` is cancelled:

```swift
import LLM

let llm = try await LLM.load(.gemma4E4B)
for try await chunk in llm.stream("List three advantages of local inference.") {
    print(chunk, terminator: "")
}
```

### Multi-turn sessions

Use `llm.session(instructions:context:)` (or `LLMSession.open(_:instructions:)` for curated presets) to reuse the KV cache across turns:

```swift
import LLM

let llm = try LLM.load(path: "/path/to/qwen35-4b-nl4.antk")
let session = try llm.session(instructions: "Answer in one short sentence.")

for try await chunk in session.stream("What is the capital of France?") {
    print(chunk, terminator: "")
}

let followUp = try await session.respond(
    to: "What is its population?",
    options: LLMOptions(maxTokens: 128, temperature: 0.7)
)

session.reset()
```

To download a curated preset with progress reporting and open a session in one call:

```swift
let session = try await LLMSession.open(
    .gemma4E4B,
    instructions: "Answer in one short sentence."
) { progress in
    print("\(Int(progress.fraction * 100))%")
}
```

### Thinking mode

Models that support reasoning blocks (such as Qwen3.5, Qwen4, Gemma 4, Inkling-2-Mini, and DiffusionGemma) accept `LLMOptions(thinking:)`. Use `LLMThinkingParser.split(_:)` to separate reasoning blocks (`<think>...</think>`, `<|channel>thought...<channel|>`, and Inkling `<|content_thinking|>...<|end_message|>`) from the final answer:

```swift
let raw = try await session.respond(
    to: "A bat and a ball cost €1.10 in total. The bat costs €1.00 more than the ball. How much does the ball cost?",
    options: LLMOptions(maxTokens: 512, thinking: true)
)

let parsed = LLMThinkingParser.split(raw)
if let thought = parsed.thought {
    print("Reasoning:\n\(thought)")
}
print("Answer:\n\(parsed.answer)")
```

Set `thinking: false` on Qwen3.5, Qwen4, or Inkling-2-Mini to skip the reasoning block and respond directly.

### Chat templates

`LLM` formats conversations with a pure-Swift Hugging Face Jinja2 engine (`LLMJinjaTemplate` and `LLMChatTemplate`) with no external dependencies. When loading a model, `LLM.load(...)` checks for a chat template in this order:

1. An explicit `chatTemplate:` passed to `LLM.load(path:chatTemplate:)`.
2. An embedded `chat_template.jinja` or `tokenizer_config.json` entry inside the `.antk` file.
3. A sibling `chat_template.jinja` or `tokenizer_config.json` file next to the tokenizer or `.antk` file.
4. The bundled upstream Hugging Face template for the model family (Gemma 4, Qwen3.5, Qwen4, Ministral 3, and Inkling-2-Mini).

You can also compile and run custom Hugging Face Jinja2 templates directly with `LLMJinjaTemplate(template:)`:

```swift
let template = try LLMJinjaTemplate(template: jinjaSource)
let prompt = try template.renderChat(
    messages: [
        ["role": "system", "content": "Be brief."],
        ["role": "user", "content": "Hi"],
    ],
    addGenerationPrompt: true,
    enableThinking: false
)
```

### Context windows

When you omit `context:` in `LLM.load(...)` or `LLMSession.open(...)`, `LLM.recommendedDefaultContext(for:maxPositions:capabilities:)` picks a default KV-cache window from the model family and device memory, clamped to the model's `info.maxPositions`:

| Platform and memory | Sliding-window (`gemma4`, `diffusionGemma`) | Hybrid (`qwen35`, `hybrid`, `inkling`) | Full attention (`dense`) |
| --- | --- | --- | --- |
| Desktop, 32GB+ | 131,072 (128K) | 65,536 (64K) | 32,768 (32K) |
| Desktop, 16GB to 31GB | 65,536 (64K) | 32,768 (32K) | 16,384 (16K) |
| Desktop, under 16GB | 16,384 (16K) | 16,384 (16K) | 8,192 (8K) |
| Mobile (`iOS`, `tvOS`, `visionOS`) | 8,192 (8K) | 8,192 (8K) | 4,096 (4K) |

Pass an explicit `context:` to `LLM.load(...)` or `llm.session(context:)` to override the default up to `info.maxPositions`.

### Multi-model workflows

You can combine `LLM` with Desert Ant's specialized models in the same process:

```swift
import LLM
import Redact
import Voz

let transcript = try await Voz().transcribe(audioURL)
let clean = try await Redact().redaction(of: transcript.text)
let summary = try await LLM.load(.gemma4E4B).respond(to: "Summarize:\n\(clean)")
```

## Model catalog

Desert Ant supports seven open-weight autoregressive models plus [DiffusionGemma-26B-A4B-it](diffusion.md). Every supported open-weight model uses the Apache-2.0 license. We exclude models under non-permissive community licenses.

| Model | Upstream | Architecture | Footprint | Min memory | Preset | Backends | License |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Qwen4-35B-A3B | `Qwen/Qwen4-35B-A3B` | 35B MoE (3B active), hybrid | 25GB (`m3`) / 23GB (`x`) | 32GB | `.qwen4_35B_A3B` | Metal, CUDA, Vulkan, CPU | Apache-2.0 |
| Inkling-2-Mini | `thinkingmachines/Inkling-2-Mini` | MoE with short-conv layers | 16GB | 24GB | `.inkling2Mini` | Metal, CUDA, Vulkan, CPU | Apache-2.0 |
| Qwen3.5-9B | `Qwen/Qwen3.5-9B` | 9B hybrid DeltaNet + GQA | Local `.antk` | 12GB | `LLM.load(path:)` | Metal, CUDA, Vulkan, CPU | Apache-2.0 |
| Qwen3.5-4B | `Qwen/Qwen3.5-4B` | 4B hybrid DeltaNet + GQA | 2.2GB | 6GB | `.qwen35_4B` | Metal, CUDA, Vulkan, CPU | Apache-2.0 |
| Gemma 4 E4B | `google/gemma-4-E4B-it` | 4B effective, PLE hybrid | 5.2GB | 8GB | `.gemma4E4B` | Metal, CUDA, Vulkan, CPU | Apache-2.0 |
| Gemma 4 E2B | `google/gemma-4-E2B-it` | 2B effective, PLE hybrid | 3.5GB | 6GB | `.gemma4E2B` | Metal, CUDA, Vulkan, CPU | Apache-2.0 |
| Ministral 3 3B | `mistralai/Ministral-3-3B-Instruct-2512-BF16` | 3B dense GQA | 1.8GB | 4GB | `.ministral3_3B` | Metal, CUDA, Vulkan, CPU | Apache-2.0 |
| DiffusionGemma-26B-A4B-it | `google/diffusiongemma-26B-A4B-it` | 26B MoE (4B active), block diffusion | 14.23GB (NL4) / 11.37GB (NL3 Silver) | 24GB / 16GB | [Diffusion guide](diffusion.md) | Metal, CUDA, Vulkan, CPU | Apache-2.0 |

Curated presets download on demand through `ModelStore`, cache locally, and verify SHA-256 checksums before loading. Models without a preset (such as `Qwen3.5-9B` or custom conversions) load with `LLM.load(path:)`.

## Editions and speculative decoding

### Standard and Desert Ant Silver editions

Each model ships as a single `.antk` file:

- **Standard (NL4 / MXFP4):** Default 4-bit nonlinear quantization for full quality on machines with enough memory (for example 24GB+ Macs and 24GB+ GPUs for large MoE models).
- **Desert Ant Silver (NL3 / compact profiles):** Higher-compression 3-bit and mixed-precision profiles that shrink memory footprints to fit tighter devices (such as 16GB Macs for DiffusionGemma Silver or 32GB Macs for the `qwen4-x` profile) while keeping the same API and `.antk` format.

### Speculative decoding

When an `.antk` file includes draft weights, `LLMSession` accelerates greedy decoding automatically with lossless target verification:

- **Native MTP (Multi-Token Prediction):** `Qwen3.5` (Metal and non-streaming single-turn CPU; streaming and multi-turn CPU continuations fall back to standard greedy decode) and `Inkling-2-Mini` (Metal and Vulkan) predict and verify multiple tokens per forward pass.
- **Assistant MTP:** `Gemma 4` (`E2B` and `E4B`) on Metal and Vulkan runs a baked-in assistant draft head verified in one batched forward pass on fresh-cache turns.
- **EAGLE-3:** `Ministral 3 3B` and `Gemma 4` on Metal and Vulkan run EAGLE-3 on fresh-cache turns when an EAGLE-3 draft head is present.

## Hardware preflight

`LLM.load(_:)` and `LLMSession.open(_:)` inspect physical memory, dirty app memory budgets on Apple mobile platforms, GPU memory on discrete GPUs, free disk space, and backend availability before downloading weights. If a device cannot run the model, the call throws `LLMError.incompatibleHardware` immediately without downloading.

`LLM.load(path:)` also checks that local `.antk` weight files fit in physical memory. Pass `checkHardware: false` to override the check when testing on tight hardware.

Use `LLMDescriptor` ahead of time to filter compatible models for a picker UI (`LLMDescriptor` conforms to `Identifiable` and `Hashable`, and `LLMError` conforms to `LocalizedError`):

```swift
let available = LLMDescriptor.recommended()
let status = LLM.checkCompatibility(for: .qwen4_35B_A3B, preferredBackend: .gpu)

if case .unsupported(let reason) = status {
    print(reason)
}
```

## Low-level token generation and telemetry

Token-ID generation stays available for custom prompts, chat templates, and benchmarks. After any generation call, `session.lastGenerationStats` reports prompt count, generated count, prefill latency (`timeToFirstToken`), and decode throughput (`tokensPerSecond`):

```swift
let session = try llm.session(context: 4096)
let gen = try session.generate(
    prompt: [2, 105, 2364, 107],
    options: LLMOptions(maxTokens: 64)
)
if let stats = session.lastGenerationStats {
    print(String(format: "prefill: %.1f tok/s, decode: %.1f tok/s",
                 stats.prefillTokensPerSecond, stats.tokensPerSecond))
}
```

## Backends

The `LLM` product picks the fastest available backend automatically with no manual shader compilation:

- **Apple (macOS, iOS, tvOS, visionOS):** Metal GPU kernels (Metal 4 MPP matrix prefill on supported hardware and Metal 3.1 compute kernels across Apple silicon), falling back to NEON and Accelerate CPU.
- **Linux and Windows with NVIDIA GPU:** CUDA via `libantcuda_llm.so` or `antcuda_llm.dll`, loaded dynamically with zero overhead when absent. On CUDA, autoregressive `LLM` calls use greedy sampling (`temperature: 0`); non-greedy autoregressive calls fall back to Vulkan or CPU.
- **Linux and Windows with AMD, Intel, or other GPUs:** Vulkan compute kernels (`CAntGPU`), falling back to AVX2/AVX-512 or Arm64 SDOT/i8mm CPU.

### Explicit backend selection and fallback

`LLM.load(...)`, `LLM.session(...)`, `LLMSession.open(...)`, and `checkCompatibility(on:preferredBackend:alreadyDownloaded:)` accept `LLMBackendPreference`:

- `.auto` (default): Selects the fastest available GPU backend and falls back to CPU if GPU initialization fails.
- `.gpu`: Requires Metal, CUDA, or Vulkan and throws `LLMError.unsupportedBackend` instead of falling back to CPU.
- `.metal`, `.cuda`, `.vulkan`, `.cpu`: Pins execution to that backend and throws `LLMError.unsupportedBackend` if unavailable or unsupported by the model.

When `.auto` falls back from a GPU backend to CPU, `session.backendFallbackReason` and `llm.lastBackendFallbackReason` record the reason:

```swift
let llm = try LLM.load(path: "/path/to/gemma4-e4b-nl4.antk", backend: .auto)
let session = try llm.session()
if let reason = session.backendFallbackReason {
    print("Running on CPU: \(reason)")
}
```

### Error handling

Every runtime failure throws a typed `LLMError`:

- `.incompatibleHardware(String)`: The device does not meet memory, disk, or GPU requirements.
- `.unsupportedBackend(String)`: The requested backend is unavailable on this platform or does not support the model.
- `.missingTokenizer(String)`: No embedded or sibling `tokenizer.json` was found.
- `.loadFailed(String)`: The `.antk` file could not be opened or parsed.
- `.unsupportedFamily(String)`: The container family ID is not a supported LLM family.
- `.invalidInput(String)`: Prompt, token IDs, context budget, or diffusion options are out of range.
- `.nonFiniteLogits(step: Int)`: Generation produced NaN or infinite logits at the given decode step.

## C ABI

Linux and Windows applications written in C, C++, Rust, or Python can call the CUDA LLM runtime directly through `antcuda_llm.h` (`AKC_LLM_ABI_VERSION == 1`):

```c
#include "antcuda_llm.h"

akc_llm_options opts = {
    .struct_size = sizeof(akc_llm_options),
    .device = 0,
    .path = "/path/to/qwen35-4b-nl4.antk",
    .context = 4096,
    .open_timeout_ms = 0,
};
akc_llm *model = NULL;
akc_llm_info info = {0};
if (akc_llm_open(&opts, &model, &info) == AKC_OK) {
    int32_t prompt[] = {1, 2, 3};
    int32_t out[128];
    int count = 0, stopped = 0;
    akc_llm_generate(model, prompt, 3, 128, &info.eos, 1, out, &count, &stopped, NULL, NULL, 0);
    akc_llm_close(model);
}
```

For diffusion-specific C ABI usage (`akc_llm_generate_diffusion`), see [DiffusionGemma](diffusion.md#c-abi).

## Limits

- Large MoE models (`Qwen4-35B-A3B`, `Inkling-2-Mini`, `DiffusionGemma-26B-A4B-it`) require desktop-class memory (16GB to 32GB+) and do not fit in iOS app memory limits.
- CUDA autoregressive generation supports greedy sampling (`temperature: 0`). Requesting temperature sampling switches to Vulkan or CPU.
- The `LLM` product supports Swift and the CUDA C ABI. Kotlin and JavaScript SDKs currently cover Desert Ant's specialized models only.

## License

The Desert Ant SDK and runtime ship under the [Desert Ant Labs Source-Available License](https://license.desertant.com). Each converted open-weight model keeps its upstream Apache-2.0 license. For commercial licensing above the free tier, see [license.desertant.com](https://license.desertant.com) or email <licensing@desertant.com>.
