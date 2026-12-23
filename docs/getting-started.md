# Get started with the Desert Ant SDK

Install the Desert Ant SDK and run your first on-device model in minutes. You don't need an API key to build and test locally.

Every model runs locally with no server call and no per-call cost. Desert Ant ships 18 specialized models for audio, text, and vision on Apple, Android, the browser, and Node, plus local [open-weight LLMs](llm.md) and [DiffusionGemma](diffusion.md) in Swift, Kotlin, and C. This guide installs [Emo](models/emo.md), a small emoji suggestion model, to verify your setup end to end. To use another model, swap the package name and class from that model's docs page.

## Install

Choose your platform. Every platform ships together from [desert-ant-core](https://github.com/Desert-Ant-Labs/desert-ant-core).

**Swift**

Requires iOS 18+, macOS 15+, tvOS 18+, visionOS 2+, and Swift 6.2+ (Xcode 26), or Linux and Windows (x64 or arm64, Swift 6.2+). In Xcode, open File > Add Package Dependencies, enter `https://github.com/Desert-Ant-Labs/desert-ant-core.git`, and add the `Emo` product to your target. In `Package.swift`:

```swift
.package(url: "https://github.com/Desert-Ant-Labs/desert-ant-core.git", from: "7.1.0")
```

**Kotlin**

Requires Android API 24+ and Kotlin 2.3+. Packages publish to Maven Central under `ai.desertant`. Add the BOM and model dependency to `app/build.gradle.kts`:

```kotlin
dependencies {
    implementation(platform("ai.desertant:bom:7.1.0"))
    implementation("ai.desertant:emo")
}
```

**Web**

Runs in the browser on Ant Kernels in WebAssembly with no extra runtime peer dependency:

```bash
npm i @desert-ant-labs/emo@7.1.0
```

**Node**

Includes prebuilt native binaries for `linux-x64`, `linux-arm64`, and `darwin-arm64`:

```bash
npm i @desert-ant-labs/emo@7.1.0
```

## Run your first model

Create one model instance and reuse it across calls. On first use, the SDK downloads the weights from Hugging Face and caches them on device.

**Swift**

```swift
import Emo

let emo = Emo()
let suggestions = try await emo.suggestions(for: "Pay my bills")
// [EmoSuggestion(emoji: "💰", confidence: ...), ...]
```

**Kotlin**

`suggestions` is a suspending function. Use `use { }` to release native resources when finished.

```kotlin
import ai.desertant.emo.Emo

Emo(context).use { emo ->
    val suggestions = emo.suggestions("Pay my bills")
    // List<EmoSuggestion>
}
```

**Web**

```ts
import { Emo } from "@desert-ant-labs/emo";

const emo = await Emo.load();
const suggestions = await emo.suggestions("Pay my bills");
// [{ emoji: "💰", confidence: ... }, ...]
emo.dispose();
```

**Node**

Import from the `/native` subpath on a server or in a Node script. Voz runs only in the browser and has no `/native` build. Tongue has no `/native` build either: import it as `@desert-ant-labs/tongue`.

```ts
import { Emo } from "@desert-ant-labs/emo/native";

const emo = await Emo.load();
const suggestions = await emo.suggestions("Pay my bills");
// [{ emoji: "💰", confidence: ... }, ...]
emo.dispose();
```

## Model downloads and offline use

Models download their weights once from Hugging Face on first call and reuse the cached files after that. Only [Tongue](models/tongue.md) bundles its 2MB weights inside the package with no download.

To download weights ahead of time (for example during app onboarding), call `download` with a progress callback. To run a model offline, download its files from Hugging Face and point the SDK at the folder:

```swift
let emo = Emo()
if !emo.isDownloaded() {
    try await emo.download { fraction in
        print("\(Int(fraction * 100))%")
    }
}

let offline = Emo(directory: myModelDirectory)
```

Each model's docs page lists its exact files, formats, and sizes. For cache paths and bundling options across platforms, see [model downloads and caching](../README.md#model-downloads-and-caching) and the [offline guide](notes/offline.md).

## Pick a model for your task

Every model uses the same install and call pattern:

- **Audio:** [Clear](models/clear.md) (speech enhancement), [Voz](models/voz.md) (transcription), [Uhm](models/uhm.md) (filler detection), [Clips](models/clips.md) (highlight selection), [Who](models/who.md) (speaker labeling), [Ear](models/ear.md) (spoken language), [Align](models/align.md) (word timing), [Groove](models/groove.md) (music beats, bars, and tempo).
- **Text:** [Redact](models/redact.md) (PII redaction), [Emo](models/emo.md) (emoji suggestion), [Gist](models/gist.md) (content categorization), [Tongue](models/tongue.md) (text language), [Toxic](models/toxic.md) (hate and abuse detection), [Title](models/title.md) (titles and descriptions).
- **Vision:** [Eye](models/eye.md) (photo tagging), [Face](models/face.md) (face matching), [Moderator](models/moderator.md) (NSFW detection), [Shapes](models/shapes.md) (hand-drawn shape recognition).
- **Language models:** [Open-weight LLMs](llm.md) (eight autoregressive models including Qwen4, Muse Glimmer 1.5, Gemma 4, Qwen3.5, Inkling, and Ministral) and [DiffusionGemma](diffusion.md) (block-diffusion text generation).

To run models from the terminal or with a coding agent, install the [Desert Ant CLI](https://github.com/Desert-Ant-Labs/desert-ant-cli) and run `da init` to see which models fit your hardware, chat, benchmark, or copy SDK snippets. Run `desertant skills` to wire the CLI into coding agents such as Claude Code and Codex.

## Shipping to production

You can build, test, and prototype with no account and no API key. Every model is free for up to 100,000 monthly active devices across models, with unlimited inference.

Before you release an app to production:

1. Create a free API key at [platform.desertant.com](https://platform.desertant.com).
2. Call `DesertAnt.configure` at startup using the platform steps in [API keys and SDK setup](setup.md).
3. Add attribution as described in the [attribution guide](https://license.desertant.com/attribution). Full terms are at [license.desertant.com](https://license.desertant.com/).
