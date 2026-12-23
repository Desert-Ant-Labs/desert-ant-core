# Open-weight LLMs

Run eight open-weight LLMs and DiffusionGemma on device with the `LLM` Swift SDK and CUDA C ABI, using single `.antk` weight files. On Android devices, the `ai.desertant:llm` Kotlin SDK runs Gemma 4 E2B and E4B, Qwen3.5-4B and 9B, and Ministral 3 3B.

The `LLM` product runs on the same Desert Ant runtime as our specialized models. You don't need an external tokenizer or third-party inference runtime. Each model runs locally across Apple Metal (Metal 4 MPP and Metal 3.1), NVIDIA CUDA, Vulkan, and SIMD CPU fallback. For block-diffusion generation with DiffusionGemma-26B-A4B-it, see [DiffusionGemma](diffusion.md).

## Install

Add `desert-ant-core` with Swift Package Manager and depend on the `LLM` product:

```swift
.package(url: "https://github.com/Desert-Ant-Labs/desert-ant-core.git", from: "7.1.0")
```

```swift
.product(name: "LLM", package: "desert-ant-core")
```

On Apple platforms, `desert-ant-core` requires iOS 18+, macOS 15+, tvOS 18+, visionOS 2+, and Swift 6.2+. On Linux and Windows, `desert-ant-core` requires x64 or arm64 and Swift 6.2+.

On Android, add `ai.desertant:llm` with the BOM, as for the specialized models ([requirements](../README.md#android)):

```kotlin
implementation(platform("ai.desertant:bom:7.1.0"))
implementation("ai.desertant:llm")
```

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

### Images

Qwen3.5-4B, Qwen3.5-9B, Qwen4-35B-A3B, and Inkling-2-Mini ship with embedded Q8 vision encoders in both Silver and Standard editions (`LLMDescriptor.supportsVision == true`). Models with embedded vision weights (`llm.info.supportsVision == true` and `session.supportsVision == true`) accept images alongside text through `respond(to:images:options:)`, `stream(_:images:options:)`, or multipart `LLMMessage.user(_:images:)` messages across Metal, CUDA, Vulkan, and CPU. On Apple platforms, `LLMImage(encodedData:)` decodes PNG, JPEG, WebP, and HEIC bytes (capped at 2^25 pixels, upright per EXIF orientation, straight RGB); cross-platform callers can construct `LLMImage(width:height:rgb:)` or `LLMImage(width:height:rgba:)` directly:

```swift
import Foundation
import LLM

let llm = try await LLM.load(.qwen35_4B)
if llm.info.supportsVision {
    let image = try LLMImage(encodedData: Data(contentsOf: imageURL))
    let session = try llm.session()
    let answer = try await session.respond(
        to: "What is shown in this image?",
        images: [image],
        options: LLMOptions(maxTokens: 256)
    )
    print(answer)
}
```

The embedded vision weights load only on the first call that includes an image, so text-only sessions keep their text-only memory footprint. By default, images scale to about 1MP (and fit the session's remaining context budget across all images in the turn). Pass `LLMOptions(maxImagePixels:)` to raise or lower the per-image pixel ceiling. Follow-up text turns reuse the live KV cache without re-encoding earlier images.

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

Set `thinking: false` on Qwen3.5 or Qwen4 to skip the reasoning block and respond directly.

Inkling-2-Mini always reasons first, as its model card says, and `thinking: false` sets its reasoning effort to the lowest level. `respond` and `stream` then give the answer alone, and the session's `lastThought` holds the reasoning:

```swift
let session = try llm.session()
let answer = try await session.respond(to: "What is 17 * 23?", options: LLMOptions(thinking: false))
let reasoning = session.lastThought
```

Left unset, `maxTokens` is 256 for every model except Inkling-2-Mini, whose `respond` and `stream` calls allow `LLMOptions.inklingMaxTokens` (4096) or what the context has left, so the reasoning doesn't use up the reply before the answer.

### Chat templates

`LLM` formats conversations with a pure-Swift Hugging Face Jinja2 engine (`LLMJinjaTemplate` and `LLMChatTemplate`) with no external dependencies. When loading a model, `LLM.load(...)` checks for a chat template in this order:

1. An explicit `chatTemplate:` passed to `LLM.load(path:chatTemplate:)`.
2. An embedded `chat_template.jinja` or `tokenizer_config.json` entry inside the `.antk` file.
3. A sibling `chat_template.jinja` or `tokenizer_config.json` file next to the tokenizer or `.antk` file.
4. The bundled upstream Hugging Face template for the model family (Gemma 4, Qwen3.5, Qwen4, Muse Glimmer 1.5, Ministral 3, and Inkling-2-Mini).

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

When you omit `context:` in `LLM.load(...)` or `LLMSession.open(...)`, the default KV-cache window depends on the backend and device memory:

- **Mac Metal on 16GB+ desktop Macs (lazy-growing models):** `LLM.load` targets the model's full `info.maxPositions` (since lazy-growing caches start at 4K and allocate only what the conversation uses) and steps down in 4K increments to the largest context that fits inside available GPU memory with 512MiB of headroom. On Metal, `.hybrid` models such as Qwen4 keep a hot GPU pool and page older context to SSD up to `info.maxPositions` when the disk has room for the page file plus 10GB free. Check `llm.defaultContext` and `llm.defaultContextNote` for the resolved window and explanation.
- **CPU, Vulkan, fixed-allocation models (DiffusionGemma), 8GB Macs, and mobile devices:** `LLM.recommendedDefaultContext(for:maxPositions:capabilities:)` picks a static default from the table below, clamped to `info.maxPositions`. Non-Metal sessions (including `llm.session(backend: .cpu)` or `.auto` CPU fallback on a Mac) stay capped at this table rather than inheriting a larger Metal ceiling:

| Platform and memory | Sliding-window (`gemma4`, `diffusionGemma`, `museGlimmer`) | Hybrid (`qwen35`, `hybrid`, `inkling`) | Full attention (`dense`) |
| --- | --- | --- | --- |
| Desktop, 32GB+ | 131,072 (128K) | 65,536 (64K) | 32,768 (32K) |
| Desktop, 16GB to 31GB | 65,536 (64K) | 32,768 (32K) | 16,384 (16K) |
| Desktop, under 16GB | 16,384 (16K) | 16,384 (16K) | 8,192 (8K) |
| Mobile (`iOS`, `tvOS`, `visionOS`) | 8,192 (8K) | 8,192 (8K) | 4,096 (4K) |

Pass an explicit `context:` to `LLM.load(...)` or `llm.session(context:)` to override the default up to `info.maxPositions`, or pass `contextPolicy:` to control fitting behavior:

- `.auto` (default): targets `info.maxPositions` on 16GB+ Mac Metal (using SSD paging when supported and disk headroom permits), or the static device table elsewhere.
- `.inMemoryMax`: uses the largest context that fits in memory without SSD paging on desktop Mac Metal and on CUDA or Vulkan for curated descriptors (staying wholly in GPU memory on shared-memory Vulkan when at least 4K fits whole, or staying at the static default with host expert spill when it does not); uses the static device table on mobile, CPU, and local `load(path:)` on non-Metal GPUs.
- `.upTo(tokens)`: caps the window at `tokens` (clamped to `info.maxPositions`), sizing against GPU memory on desktop Mac Metal and on CUDA or Vulkan for curated descriptors (stepping down cleanly without throwing and without SSD paging); on mobile, CPU, and local `load(path:)` on non-Metal GPUs, clamps the static device default to `tokens`.
- `.exact(tokens)`: requires an exact window of `tokens`, throwing `LLMError.incompatibleHardware` when an explicit GPU backend (`.metal`, `.cuda`, `.vulkan`, `.gpu`) cannot hold it, or falling back to the CPU under `backend: .auto`.

### Persistent session cache

On Hybrid Metal models (`session.supportsSessionCache == true`), you can checkpoint a long session's KV cache, sparse indexer, recurrent GDN state, MTP draft state, and chat history to disk and resume it without re-prefilling the conversation:

```swift
let store = LLMSessionCacheStore(rootDirectory: cacheRoot) // default 30GB LRU cap
let saved = try store.save(session, sessionID: "chat-01")
print("Saved \(saved.position) tokens (\(saved.totalBytes) bytes)")

// Later, on a fresh session for the same model weights:
let resumed = try store.load(into: newSession, sessionID: "chat-01")
```

You can also call `session.saveSessionCache(to:)`, `session.loadSessionCache(from:)`, and `LLMSession.inspectSessionCache(at:)` directly on a checkpoint directory. On builds whose kernels do not yet include paged-KV checkpoints, `supportsSessionCache` is `false` and the direct methods throw `LLMError.unsupportedBackend`.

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

## Android

The Kotlin SDK mirrors the Swift API: `LLM.load` downloads a curated model into the app's cache on first use, `stream` returns a `Flow<String>` of text pieces, and `session` keeps the KV cache between turns. Every call that generates text runs off the caller's thread, and cancelling the collecting coroutine stops the reply at the next token.

```kotlin
import ai.desertant.llm.LLM
import ai.desertant.llm.LLMCompatibility
import ai.desertant.llm.LLMDescriptor
import ai.desertant.llm.LLMOptions

val llm = LLM.load(context, LLMDescriptor.gemma4E2B) { progress ->
    println("${(progress.fraction * 100).toInt()}%")
}
llm.stream("List three advantages of local inference.").collect { print(it) }

llm.session(instructions = "Answer in one short sentence.").use { chat ->
    chat.stream("What is the capital of France?").collect { print(it) }
    val followUp = chat.respond("What is its population?", LLMOptions(maxTokens = 128, temperature = 0.7f))
}
llm.close()
```

`LLMOptions` takes `maxTokens`, `temperature`, `topP`, `topK`, `seed`, `thinking` and `speculative`, with the same defaults as Swift: greedy decoding, 256 tokens. `LLMThinkingParser.split` separates a reasoning block from the answer. To load a custom conversion, pass its path: `LLM.load(context, "/path/to/model.antk")`.

On Android the models run on the CPU kernels of arm64 devices. `LLMBackendPreference.AUTO` picks the CPU, and `VULKAN` runs on the device's GPU, which no Android device has been tested on for LLMs. Sessions open with a context of 8,192 tokens for Gemma 4 and Qwen3.5 and 4,096 for Ministral 3, unless you pass `contextLength`.

Check that a model fits the device before you offer it, as with Swift's `checkCompatibility`. `LLM.load` runs the same check and throws `LLMIncompatibleHardwareException` before it downloads anything:

```kotlin
when (val fit = LLM.checkCompatibility(context, LLMDescriptor.gemma4E4B)) {
    is LLMCompatibility.Supported -> println("runs on ${fit.backend}")
    is LLMCompatibility.Unsupported -> println(fit.reason)
}
```

A device with 8GB of memory runs Gemma 4 E2B and E4B, Qwen3.5-4B and Ministral 3 3B. Qwen3.5-9B needs 8GiB of memory, more than an 8GB device reports, so it runs on devices with 12GB. Qwen4-35B-A3B, Muse Glimmer 1.5, Inkling-2-Mini and DiffusionGemma need more memory than an Android device has, so the check refuses them.

## Model catalog

Desert Ant supports eight open-weight autoregressive models plus [DiffusionGemma-26B-A4B-it](diffusion.md). Every supported open-weight model uses the Apache-2.0 license (Meta also ships a companion usage policy alongside Apache-2.0 for Muse Glimmer 1.5). We exclude models under non-permissive community licenses.

| Model | Upstream | Architecture | Silver / Standard download | Silver / Standard min memory | Preset | Backends | License |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Qwen4-35B-A3B | `Qwen/Qwen4-35B-A3B` | 35B MoE (3B active), hybrid, vision | 24.72GB / 27.89GB | 32GB / 32GB | `.qwen4_35B_A3B` | Metal, CUDA, Vulkan, CPU | Apache-2.0 |
| Muse Glimmer 1.5 | `meta-models/Muse-Glimmer-1.5-30B-NVFP4` | 30B dense, 3:1 sliding + global NoPE | 17.44GB / 15.68GB | 24GB / 24GB | `.museGlimmer15` | Metal, CUDA, Vulkan, CPU | Apache-2.0 |
| Inkling-2-Mini | `thinkingmachines/Inkling-2-Mini` | MoE with short-conv layers, vision | 12.72GB / 18.12GB | 16GB (24GB Mac for Metal) / 24GB | `.inkling2Mini` | Metal, CUDA, Vulkan, CPU | Apache-2.0 |
| Qwen3.5-9B | `Qwen/Qwen3.5-9B` | 9B hybrid DeltaNet + GQA, vision | 5.38GB / 5.68GB | 8GB / 12GB | `.qwen35_9B` | Metal, CUDA, Vulkan, CPU | Apache-2.0 |
| Qwen3.5-4B | `Qwen/Qwen3.5-4B` | 4B hybrid DeltaNet + GQA, vision | 2.66GB / 2.81GB | 4GB / 6GB | `.qwen35_4B` | Metal, CUDA, Vulkan, CPU | Apache-2.0 |
| Gemma 4 E4B | `google/gemma-4-E4B-it` | 4B effective, PLE hybrid | 5.59GB / 5.75GB | 6GB / 8GB devices | `.gemma4E4B` | Metal, CUDA, Vulkan, CPU | Apache-2.0 |
| Gemma 4 E2B | `google/gemma-4-E2B-it` | 2B effective, PLE hybrid | 3.76GB / 3.90GB | 4GB / 6GB | `.gemma4E2B` | Metal, CUDA, Vulkan, CPU | Apache-2.0 |
| Ministral 3 3B | `mistralai/Ministral-3-3B-Instruct-2512-BF16` | 3B dense GQA | 1.84GB / 2.06GB | 3GB / 4GB | `.ministral3_3B` | Metal, CUDA, Vulkan, CPU | Apache-2.0 |
| DiffusionGemma-26B-A4B-it | `google/diffusiongemma-26B-A4B-it` | 26B MoE (4B active), block diffusion | 11.37GB / 14.23GB | 16GB / 24GB | `.diffusionGemma26B` ([guide](diffusion.md)) | Metal, CUDA, Vulkan, CPU | Apache-2.0 |

In the min memory column, 8GB devices means 7.25GiB of physical memory: an 8GB device reports a little less than 8GiB, and an 8GB iPhone reports 7.5GiB. A plain 8GB means 8GiB, which those devices don't reach.

Each preset in the table loads the Desert Ant Silver edition. Add `Standard` to the name for the Standard file, as in `.gemma4E2BStandard`; `.gemma4E2BSilver` and the other `Silver` names still work and load the same file as the plain name. `LLMDescriptor.silver` and `LLMDescriptor.standard` list every model's preset in one edition.

Curated presets download on demand through `ModelStore`, cache locally, and verify SHA-256 checksums before loading. Custom conversions load with `LLM.load(path:)`.

## Editions and speculative decoding

### Standard and Desert Ant Silver editions

Each model ships as two `.antk` files in the same Hub repo, with the same API:

- **Desert Ant Silver (default):** 3-bit and mixed-precision profiles that fit tighter devices, such as 16GB Macs for DiffusionGemma, or native NVFP4 with a baked-in DFlash-2 draft head for Muse Glimmer 1.5. The plain presets (`.gemma4E2B`, `.qwen35_4B` and the rest) load this file.
- **Standard (NL4 / MXFP4):** 4-bit nonlinear quantization, for machines with memory to spare. Load it with the `Standard` presets (`.gemma4E2BStandard`, `.qwen35_4BStandard` and the rest).

### Speculative decoding

When an `.antk` file includes draft weights, `LLMSession` drafts several tokens ahead and has the model verify them in one pass:

- **Native MTP (Multi-Token Prediction):** `Qwen3.5`, `Qwen4-35B-A3B` and `Inkling-2-Mini` on Metal, CUDA, and Vulkan, and `Qwen3.5` on AMD Zen 4 and Zen 5 CPUs (the AMD parts with AVX-512) for a greedy call that resets the cache and doesn't stream. Other CPUs decode `Qwen3.5` one token at a time, with `speculative` on or off: drafting measured slower than plain on an Apple M4 and an Intel Lunar Lake. On every CPU, a drafted reply has the tokens plain decoding gives. A CPU call that drafts keeps drafting to its end, with no backoff to plain decoding when drafts miss.
- **Assistant MTP:** `Gemma 4` (`E2B` and `E4B`) on Metal and Vulkan runs a baked-in assistant draft head verified in one batched forward pass.
- **EAGLE-3:** `Ministral 3 3B` and `Gemma 4` on Metal, Vulkan and CUDA when an EAGLE-3 draft head is present. CUDA runs EAGLE-3 for Gemma 4, since it has no assistant support.
- **DFlash-2:** `Muse Glimmer 1.5` Silver (`ant/muse-glimmer-1.5-silver.antk`) embeds Meta's DFlash-2 block-diffusion drafter on Metal, CUDA, Vulkan, and CPU.

Pass `LLMOptions(speculative: false)` to decode one token at a time, for example to measure what the draft adds. `session.lastGenerationStats` says what speculation did in the last call: `usedSpeculation`, `speculativeMethod` (`.mtp`, `.eagle3`, `.assistant` or `.dflash`), `verifySteps` (verify rounds), `draftedTokens`, `acceptedDraftTokens`, and `draftAcceptance`, the share of drafted tokens the model kept.

| Backend | Models that draft | `speculative: false` | `usedSpeculation` |
| --- | --- | --- | --- |
| Metal | Gemma 4, Ministral 3 3B, Qwen3.5, Qwen4-35B-A3B, Inkling-2-Mini, Muse Glimmer 1.5 Silver | Turns drafting off | Reported |
| CUDA | Gemma 4, Ministral 3 3B, Qwen3.5, Qwen4-35B-A3B, Inkling-2-Mini, Muse Glimmer 1.5 Silver | Turns drafting off | Reported |
| Vulkan | Gemma 4, Ministral 3 3B, Qwen3.5, Qwen4-35B-A3B, Inkling-2-Mini, Muse Glimmer 1.5 Silver | Turns drafting off | Reported |
| CPU | Qwen3.5 (AMD Zen 4 and Zen 5), Muse Glimmer 1.5 Silver | Turns drafting off | Reported |
| Every other backend and model | None | No draft runs | `false` |

`speculativeMethod` names the draft on every row that reports, except Gemma 4 on Metal where `speculativeMethod` is `nil` while the counts are real.

```swift
let gen = try session.generate(prompt: ids, options: LLMOptions(maxTokens: 256))
if let stats = session.lastGenerationStats, stats.usedSpeculation == true, let acceptance = stats.draftAcceptance {
    let method = stats.speculativeMethod?.rawValue ?? "draft"
    print("\(method): \(stats.verifySteps) rounds, \(Int(acceptance * 100))% of drafts accepted")
}
```

With a Standard file, drafting never changes a reply. With a Silver file, drafting is chosen for speed and checked for quality: a drafted reply can differ from plain decoding with the same seed, and the same seed, device and settings always give the same reply.

On a Mac, a model file drafts only when drafting runs at least 1.05x faster than plain decoding on M4 and newer Macs, and no more than 5% slower on average on any Mac. By default, models on iPhone and iPad decode one token at a time.

To turn drafting off for one call, pass `speculative: false` in `LLMOptions`:

```swift
let reply = try await session.respond(
    to: "Write a haiku about sand.",
    options: LLMOptions(maxTokens: 128, temperature: 0.7, seed: 42, speculative: false)
)
```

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
- **Linux and Windows with NVIDIA GPU:** CUDA via `libantcuda_llm.so` or `antcuda_llm.dll`, loaded dynamically with zero overhead when absent. On CUDA, autoregressive `LLM` calls decode greedily or sample with a top-k of at most 1024; other sampling settings, or a CUDA library from kernels v0.1.1 or earlier, fall back to Vulkan or CPU.
- **Linux and Windows with AMD, Intel, or other GPUs:** Vulkan compute kernels (`CAntGPU`), falling back to AVX2/AVX-512 or Arm64 SDOT/i8mm CPU.

### Explicit backend selection and fallback

`LLM.load(...)`, `LLM.session(...)`, `LLMSession.open(...)`, and `checkCompatibility(on:preferredBackend:alreadyDownloaded:)` accept `LLMBackendPreference`:

- `.auto` (default): Selects the fastest available GPU backend and falls back to CPU if GPU initialization fails. A Vulkan GPU that opens but stops responding on a session's first call (a lost device, or a submission still running after 10s) hands that session to the CPU, which runs the call again; `.auto` then skips that GPU for the rest of the process, and `checkCompatibility` reports the CPU for it. On a Vulkan GPU that shares system memory (an integrated GPU), `.auto` runs a model whose file is larger than half the system memory on the CPU from the start, except on Linux RADV GPUs for Qwen4, Inkling, and DiffusionGemma: those engines can keep routed expert layers and the output head in host memory (`LLMDescriptor.hostMemoryBytes` estimates the host share, and `LLMSession.placement` reports what Qwen4 and Inkling moved) and run on Vulkan when the file, KV caches, and 6GiB of system headroom fit system memory. Desktops within an eighth of a model's nominal memory minimum pass `checkCompatibility` so integrated GPU BIOS carve-outs do not reject a 16GB or 32GB machine.
- On a Mac, a model has to fit the Metal working set (`recommendedMaxWorkingSetSize`) with its KV caches at the session's context and 512MiB of headroom, or Metal opens it and then runs out of GPU memory on a call. Every model but DiffusionGemma starts its caches at 4096 tokens and grows them lazily as a conversation grows, counting the temporary peak of the old and new cache buffers during growth (or one layer at a time for families that grow buffer by buffer). With no context set, `LLM.load` targets the model's native maximum context for lazy-growing Metal models on Macs with at least 16GB of memory, stepping down to the largest 4096-token multiple that fits (at least 4096 tokens), and `defaultContext` and `defaultContextNote` say what it picked and why. A context you set that doesn't fit is refused, and the error names the largest one that does. A model that doesn't fit at 4096 tokens runs on the CPU under `.auto`; `.metal` and `.gpu` refuse it, as does `checkCompatibility`. On a 16GB M1, DiffusionGemma Silver gets 20480 tokens, while Inkling-2-Mini Silver (12.72GB) exceeds the 12.71GB Metal working set and runs on the CPU under `.auto` (or on Metal on a 24GB+ Mac).
- `.gpu`: Requires Metal, CUDA, or Vulkan and throws `LLMError.incompatibleHardware` when the device's GPU memory or working set cannot hold the model at the requested context, or `LLMError.unsupportedBackend` when no supported GPU backend is available, instead of falling back to CPU.
- `.metal`, `.cuda`, `.vulkan`, `.cpu`: Pins execution to that backend and throws `LLMError.incompatibleHardware` when the Metal working set or Linux RADV shared-memory budget cannot hold the model at the requested context, or `LLMError.unsupportedBackend` if the backend is unavailable or unsupported by the model.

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
- `.unsupportedBackend(String)`: The requested backend is unavailable on this platform or does not support the model, or its GPU stopped responding.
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

- Large desktop models (`Qwen4-35B-A3B`, `Muse Glimmer 1.5`, `Inkling-2-Mini`, `DiffusionGemma-26B-A4B-it`) require desktop-class memory (16GB to 32GB+) and do not fit in iOS app memory limits.
- CUDA autoregressive generation samples with a top-k of at most 1024. A larger top-k switches to Vulkan or CPU.
- The `LLM` product supports Swift, Kotlin on Android, and the CUDA C ABI. The JavaScript SDK covers Desert Ant's specialized models only.
- On Android, the LLMs run on the CPU kernels of arm64 devices. The Kotlin SDK has no token-level generation or image input yet, and doesn't run DiffusionGemma.

## API key and server use

The `LLM` module checks licenses on load and on every run, matching the specialized models. Set your API key once at startup before loading a model (see [SDK setup](setup.md)):

```swift
import DesertAnt
import LLM

DesertAnt.configure(apiKey: apiKey)
let llm = try await LLM.load(.gemma4E2B)
```

On a server serving multiple end-user devices, configure `deviceIdSecret` once, bind each call's `InferenceContext.deviceId` around `respond`, `stream`, `generate`, `send`, or `prefill` (call `stream(...)` inside `withValue`), and call `await DesertAnt.flushLicenses()` before exit. See [Run on a server](notes/server.md).

## License

The Desert Ant SDK, `.antk` packaging, and runtime ship under the [Desert Ant Labs Source-Available License](https://license.desertant.com) (free up to 100,000 monthly active devices; see [SDK setup](setup.md)). Each converted open-weight model keeps its upstream Apache-2.0 license. For commercial licensing above the free tier, see [license.desertant.com](https://license.desertant.com) or email <licensing@desertant.com>.
