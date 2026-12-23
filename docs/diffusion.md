# DiffusionGemma

Run `DiffusionGemma-26B-A4B-it` on device with the `LLM` Swift SDK and CUDA C ABI, generating multiple tokens per forward pass in parallel.

DiffusionGemma is a 26B Mixture-of-Experts model (4B active parameters per forward pass) that generates text in parallel blocks rather than one token at a time. DiffusionGemma uses the same `LLM` and `LLMSession` API as Desert Ant's [open-weight autoregressive LLMs](llm.md), and ships in Standard NL4 (`14.23GB`) and Desert Ant Silver NL3 (`11.37GB`) editions.

## Block-autoregressive diffusion

An autoregressive model predicts one next token per forward pass, reading all weights from memory for every single token. DiffusionGemma instead denoises a canvas of `canvasLength` token slots in parallel (default `256` tokens, or `64` and `128` for shorter outputs) using bidirectional attention inside the active canvas while keeping causal KV-cache attention over the prompt and previous finalized canvases.

At each denoising step, the runtime runs Google's Entropy-Bound sampler: it ranks slots by Shannon entropy, locks in the confident tokens whose cumulative entropy stays within `entropyBound` (`0.1` by default), and renoises the remaining slots for the next step. Once a canvas converges or accepts a stop token (`earlyEosStop`), the runtime commits the canvas to the KV cache and starts the next canvas.

### Strengths and trade-offs

- **Where diffusion wins:** Longer generations such as code synthesis, structured refactors, and multi-step reasoning (`thinking: true`). Across a full 256-token canvas, parallel denoising produces multiple accepted tokens per forward pass instead of paying one full weight read per token.
- **Short replies:** A 256-token canvas still pays compute over 256 slots even if the answer is ten words long. For short chat replies or tight latency budgets, set `canvasLength: 64` or `128`, or use a smaller autoregressive model from the [LLM catalog](llm.md#model-catalog).
- **Platform support:** DiffusionGemma runs natively on Apple Metal, NVIDIA CUDA, Vulkan GPUs, and CPU. Metal, CUDA, and Vulkan deliver full GPU throughput, while CPU provides a portable fallback on machines without a supported GPU.

## Install

DiffusionGemma uses the `LLM` product from `desert-ant-core`:

```swift
.package(url: "https://github.com/Desert-Ant-Labs/desert-ant-core.git", from: "7.1.1")
```

```swift
.product(name: "LLM", package: "desert-ant-core")
```

## Quickstart

Loading, one-shot responses, and text streaming use the exact same API as autoregressive models. The runtime detects DiffusionGemma `.antk` weights automatically.

```swift
import LLM

let llm = try LLM.load(path: "/path/to/diffusiongemma-26b-a4b-nl4.antk")
let reply = try await llm.respond(
    to: "Write a Swift function that merges two sorted integer arrays.",
    options: LLMOptions(maxTokens: 512)
)
```

Streaming yields the monotonic committed prefix as slots lock in from left to right, so standard chat UIs receive clean append-only text with zero flicker:

```swift
let session = try llm.session(instructions: "Write clean, idiomatic Swift.")

for try await chunk in session.stream(
    "Implement a thread-safe ring buffer.",
    options: LLMOptions(maxTokens: 512)
) {
    print(chunk, terminator: "")
}
```

Thinking mode works identically to Gemma 4: pass `thinking: true` in `LLMOptions` and split the `<|channel>thought...<channel|>` reasoning block with `LLMThinkingParser.split(_:)`:

```swift
let raw = try await session.respond(
    to: "Prove why there are infinitely many prime numbers.",
    options: LLMOptions(maxTokens: 768, thinking: true)
)
let parsed = LLMThinkingParser.split(raw)
print(parsed.answer)
```

## Diffusion controls

Customize denoising behavior by passing `LLMDiffusionOptions` inside `LLMOptions.diffusion`:

```swift
let diffusion = LLMDiffusionOptions(
    canvasLength: 128,
    maxDenoisingSteps: 48,
    entropyBound: 0.1,
    temperatureStart: 0.8,
    temperatureEnd: 0.4,
    earlyEosStop: true
)

let options = LLMOptions(
    maxTokens: 512,
    diffusion: diffusion
)

let answer = try await session.respond(to: "Explain actors in Swift.", options: options)
```

| Parameter | Default | Accepted values | Effect |
| --- | --- | --- | --- |
| `canvasLength` | `256` | `64`, `128`, `256` | Number of token slots denoised in parallel per canvas. Use `64` or `128` for short answers and `256` for long code or reasoning. |
| `maxDenoisingSteps` | `48` | `>= 1` | Maximum denoising iterations per canvas before finalizing remaining slots. |
| `entropyBound` | `0.1` | `>= 0` | Cumulative Shannon entropy budget for Entropy-Bound token acceptance. Higher values accept more tokens per step at the cost of lower fidelity. |
| `temperatureStart` | `0.8` | `>= 0` | Initial sampling temperature on step 1 of each canvas. |
| `temperatureEnd` | `0.4` | `>= 0` | Final sampling temperature on the last step (decays linearly from `temperatureStart`). |
| `confidenceThreshold` | `0.005` | `>= 0` | Mean canvas entropy threshold for adaptive convergence stopping. |
| `stabilityThreshold` | `1` | `>= 0` | Consecutive unchanged argmax steps required before adaptive convergence stops the canvas. |
| `earlyEosStop` | `true` | `Bool` | Stops a canvas as soon as an EOS token and every slot before it are accepted. |
| `seed` | `42` | `UInt64` | Deterministic seed for initial canvas noise, renoising, and sampling. |

Invalid values throw `LLMError.invalidInput` before any GPU work runs.

## Live canvas progress

To build a live parallel-denoising UI that renders draft tokens settling in place alongside the locked prefix, pass an `onDiffusionStep` callback to `stream(...)` or `generate(...)`. Return `true` to continue or `false` to cancel immediately:

```swift
let stream = session.stream(
    "Write a recursive descent parser for arithmetic expressions in Swift.",
    options: LLMOptions(maxTokens: 512, diffusion: .default)
) { event in
    let locked = event.acceptedMask.filter { $0 }.count
    print(
        "canvas \(event.canvasIndex) step \(event.step)/\(event.maxSteps): " +
        "\(locked)/\(event.acceptedMask.count) accepted, " +
        "mean H=\(String(format: "%.3f", event.meanEntropy))"
    )
    // event.committedText holds the locked append-only prefix.
    // event.draftText holds the full canvas preview for live rendering.
    return true
}

for try await chunk in stream {
    print(chunk, terminator: "")
}
```

Each `LLMDiffusionEvent` contains `canvasIndex`, `step`, `maxSteps`, `committedTokens`, `committedText`, `draftTokens`, `draftText`, `acceptedMask`, `meanEntropy`, `tokensAcceptedThisStep`, and `isFinalStep`. Both `committedText` and `draftText` omit leading reasoning channels (such as `<|channel>thought...<channel|>`) and stay empty while the model is still thinking so live canvas UIs show only visible answer text; inspect `committedTokens` and `draftTokens` if you need the raw canvas tokens.

## Telemetry

After a generation finishes, inspect `session.lastGenerationStats` and `session.lastDiffusionMetrics`:

```swift
if let stats = session.lastGenerationStats,
   let metrics = session.lastDiffusionMetrics {
    print(String(format: "throughput: %.1f tok/s", stats.tokensPerSecond))
    print(String(format: "tokens per forward: %.2f", metrics.tokensPerForward))
    print("steps: \(metrics.denoisingSteps), canvases: \(metrics.canvasesCompleted)")
    print(String(format: "mean step: %.1fms", metrics.meanStepMilliseconds))
}
```

For autoregressive models, `session.lastDiffusionMetrics` is `nil` while `session.lastGenerationStats` stays populated.

## Editions and hardware preflight

DiffusionGemma ships in two `.antk` editions for the same `google/diffusiongemma-26B-A4B-it` model (Apache-2.0):

| Edition | Descriptor | Quantization | Weight size | Minimum memory | Recommended hardware |
| --- | --- | --- | --- | --- | --- |
| Standard | `.diffusionGemma26BStandard` | NL4 | 14.23GB | 24GB | 24GB+ Apple silicon Macs, RTX 4090 / 5090, datacenter NVIDIA GPUs, Vulkan GPUs |
| Desert Ant Silver (default) | `.diffusionGemma26B` | NL3 | 11.37GB | 16GB | 16GB Apple silicon Macs, 16GB NVIDIA or Vulkan GPUs |

`.diffusionGemma26B` loads Silver, and `.diffusionGemma26BSilver` names the same file. Check device compatibility before loading or prompting the user to pick an edition:

```swift
let standard = LLMDescriptor.diffusionGemma26BStandard.checkCompatibility()
let silver = LLMDescriptor.diffusionGemma26B.checkCompatibility()

switch standard {
case .supported(let backend):
    print("Standard NL4 supported on \(backend.displayName)")
case .unsupported(let reason):
    print("Standard unavailable: \(reason)")
    if silver.isSupported {
        print("Use DiffusionGemma Silver (11.37GB) on this machine.")
    }
}
```

Under `.auto`, the runtime selects Metal on Apple silicon, CUDA on NVIDIA GPUs, Vulkan on Linux and Windows GPUs, and falls back to CPU when no GPU fits the weights.

## C ABI

On Linux and Windows with NVIDIA GPUs, `antcuda_llm.h` exposes block-diffusion generation directly through `akc_llm_generate_diffusion` and `AKC_LLM_FAMILY_DIFFUSION_GEMMA`:

```c
#include "antcuda_llm.h"

akc_llm_options open_opts = {
    .struct_size = sizeof(akc_llm_options),
    .device = 0,
    .path = "/path/to/diffusiongemma-26b-a4b-nl4.antk",
    .context = 4096,
    .open_timeout_ms = 0,
};
akc_llm *model = NULL;
akc_llm_info info = {0};

if (akc_llm_open(&open_opts, &model, &info) == AKC_OK &&
    info.family == AKC_LLM_FAMILY_DIFFUSION_GEMMA) {
    akc_llm_diffusion_options diff_opts = {
        .struct_size = sizeof(akc_llm_diffusion_options),
        .canvas_length = 256,
        .max_denoising_steps = 48,
        .entropy_bound = 0.1f,
        .temperature_start = 0.8f,
        .temperature_end = 0.4f,
        .confidence_threshold = 0.005f,
        .stability_threshold = 1,
        .early_eos_stop = 1,
        .seed = 42,
    };
    akc_llm_diffusion_stats stats = { .struct_size = sizeof(akc_llm_diffusion_stats) };
    int32_t prompt[] = {2, 105, 2364, 107};
    int32_t out[512];
    int count = 0, stopped = 0;

    akc_llm_generate_diffusion(
        model, prompt, 4, 512, &info.eos, 1,
        &diff_opts, out, &count, &stopped, &stats,
        NULL, NULL, NULL, 0
    );
    akc_llm_close(model);
}
```

Pass an `akc_llm_token_cb` for monotonic committed tokens and an `akc_llm_diffusion_step_cb` to receive `akc_llm_diffusion_event` snapshots after each denoising step. Return `0` from either callback to cancel generation early.

## Limits

- DiffusionGemma runs fastest on Apple Metal, NVIDIA CUDA, and Vulkan GPUs. CPU execution works everywhere as a fallback, though a 26B model is much slower on CPU than on a GPU.
- Even the 11.37GB Desert Ant Silver edition requires at least 16GB of memory, so DiffusionGemma targets desktop machines and servers rather than phones.
- Short replies under 30 tokens do not amortize a 256-token canvas; lower `canvasLength` to `64` or `128` for short turns.

## License

The Desert Ant SDK and runtime ship under the [Desert Ant Labs Source-Available License](https://license.desertant.com). `DiffusionGemma-26B-A4B-it` keeps its upstream Apache-2.0 license. For commercial licensing above the free tier, see [license.desertant.com](https://license.desertant.com) or email <licensing@desertant.com>.
