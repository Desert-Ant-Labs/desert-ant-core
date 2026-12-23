<img src="docs/banner.png" width="1280" alt="Desert Ant Core: Little brains in every product. Clear, Uhm, Redact, Voz, Clips, and Moderator, with SDKs for Swift, Kotlin, and JavaScript.">

# Desert Ant Core

![Swift](https://img.shields.io/badge/Swift-iOS%20%7C%20macOS%20%7C%20Linux%20%7C%20Windows-F05138?logo=swift&logoColor=white)
![Kotlin](https://img.shields.io/badge/Kotlin-Android-7F52FF?logo=kotlin&logoColor=white)
![TypeScript](https://img.shields.io/badge/TypeScript-Node%20%7C%20Browser%20%7C%20WASM-3178C6?logo=typescript&logoColor=white)

Add on-device speech recognition, audio cleanup, PII redaction, emoji suggestion, and more to your app, with SDKs for Swift, Kotlin, and JavaScript. The models run on the device, so text, audio, and images never leave it.

```swift
import Emo
import Redact

let suggestions = try await Emo().suggestions(for: "Pay my bills")   // 💰 💳 🧾
let clean = try await Redact().redaction(of: "Email Anna at anna@example.hu.")
// Email [GIVEN_NAME_1] at [EMAIL_1].
```

- [Get started](docs/getting-started.md)
- [Models](#models)
- [Swift](#swift)
- [Android](#android)
- [JavaScript and TypeScript](#javascript-and-typescript)
- [Command line](#command-line)
- [Model downloads and caching](#model-downloads-and-caching)
- [API key](#api-key)
- [Other notes](#other-notes)
- [License](#license)

## Models

<!-- models:start -->
| Model | What it does | Platform | Docs |
| --- | --- | --- | --- |
| **Align** | Word-timestamp refinement for any transcript, on device. | Apple · Android · Linux · Windows · Web · Node | [SDK](https://github.com/Desert-Ant-Labs/desert-ant-core/blob/main/docs/models/align.md) [Model](https://huggingface.co/desert-ant-labs/align) |
| **Clear** | On-device speech enhancement: denoise, dereverb, and loudness-normalize. | Apple · Android · Linux · Windows · Web · Node | [SDK](https://github.com/Desert-Ant-Labs/desert-ant-core/blob/main/docs/models/clear.md) [Model](https://huggingface.co/desert-ant-labs/clear) |
| **Clips** | Short clips and highlights from talking video and audio: podcasts, interviews, meetings. On-device. | Apple · Android · Linux · Windows | [SDK](https://github.com/Desert-Ant-Labs/desert-ant-core/blob/main/docs/models/clips.md) [Model](https://huggingface.co/desert-ant-labs/clips) |
| **Ear** | On-device spoken language identification across 102 languages. | Apple · Android · Linux · Windows · Web · Node | [SDK](https://github.com/Desert-Ant-Labs/desert-ant-core/blob/main/docs/models/ear.md) [Model](https://huggingface.co/desert-ant-labs/ear) |
| **Emo** | Multilingual on-device emoji suggestion. | Apple · Android · Linux · Windows · Web · Node | [SDK](https://github.com/Desert-Ant-Labs/desert-ant-core/blob/main/docs/models/emo.md) [Model](https://huggingface.co/desert-ant-labs/emo) |
| **Eye** | On-device photo understanding: scenes, quality, faces, people, pets, crops and sharpness. | Apple · Android · Linux · Windows · Web · Node | [SDK](https://github.com/Desert-Ant-Labs/desert-ant-core/blob/main/docs/models/eye.md) [Model](https://huggingface.co/desert-ant-labs/eye) |
| **Face** | On-device face matching across a photo library or through a video. | Apple · Android · Linux · Windows · Web · Node | [SDK](https://github.com/Desert-Ant-Labs/desert-ant-core/blob/main/docs/models/face.md) [Model](https://huggingface.co/desert-ant-labs/face) |
| **Gist** | Multilingual on-device content topic tagging across a 36-topic taxonomy. | Apple · Android · Linux · Windows · Web · Node | [SDK](https://github.com/Desert-Ant-Labs/desert-ant-core/blob/main/docs/models/gist.md) [Model](https://huggingface.co/desert-ant-labs/gist) |
| **Groove** | On-device music analysis: beats, bars, tempo, drum hits, sections and energy. | Apple · Android · Linux · Windows · Web · Node | [SDK](https://github.com/Desert-Ant-Labs/desert-ant-core/blob/main/docs/models/groove.md) [Model](https://huggingface.co/desert-ant-labs/groove) |
| **Moderator** | On-device NSFW image detection, trained only on licensed and synthetic data. | Apple · Android · Linux · Windows · Web · Node | [SDK](https://github.com/Desert-Ant-Labs/desert-ant-core/blob/main/docs/models/moderator.md) [Model](https://huggingface.co/desert-ant-labs/moderator) |
| **Redact** | Multilingual on-device PII detection and redaction. | Apple · Android · Linux · Windows · Web · Node | [SDK](https://github.com/Desert-Ant-Labs/desert-ant-core/blob/main/docs/models/redact.md) [Model](https://huggingface.co/desert-ant-labs/redact) |
| **Shapes** | On-device shape recognition for pen, touch and mouse input. | Apple · Android · Linux · Windows · Web · Node | [SDK](https://github.com/Desert-Ant-Labs/desert-ant-core/blob/main/docs/models/shapes.md) [Model](https://huggingface.co/desert-ant-labs/shapes) |
| **Title** | On-device titles and descriptions: a short factual title and a one- to two-sentence description for any passage of text. | Apple · Android · Linux · Windows | [SDK](https://github.com/Desert-Ant-Labs/desert-ant-core/blob/main/docs/models/title.md) [Model](https://huggingface.co/desert-ant-labs/title) |
| **Tongue** | On-device language identification for short text across 84 languages. | Apple · Android · Linux · Windows · Web · Node | [SDK](https://github.com/Desert-Ant-Labs/desert-ant-core/blob/main/docs/models/tongue.md) [Model](https://huggingface.co/desert-ant-labs/tongue) |
| **Toxic** | On-device hate-speech triage in 35 languages. | Apple · Android · Linux · Windows · Web · Node | [SDK](https://github.com/Desert-Ant-Labs/desert-ant-core/blob/main/docs/models/toxic.md) [Model](https://huggingface.co/desert-ant-labs/toxic) |
| **Uhm** | On-device filler-word detection: frame-precise "uh"/"um"/"hmm" spans. | Apple · Android · Linux · Windows · Web · Node | [SDK](https://github.com/Desert-Ant-Labs/desert-ant-core/blob/main/docs/models/uhm.md) [Model](https://huggingface.co/desert-ant-labs/uhm) |
| **Voz** | On-device speech recognition: transcripts with word-level timestamps, 25 languages. | Apple · Android · Linux · Windows · Web | [SDK](https://github.com/Desert-Ant-Labs/desert-ant-core/blob/main/docs/models/voz.md) [Model](https://huggingface.co/desert-ant-labs/voz) |
| **Who** | On-device speaker labeling: per-person turns with timestamps. | Apple · Android · Linux · Windows · Web · Node | [SDK](https://github.com/Desert-Ant-Labs/desert-ant-core/blob/main/docs/models/who.md) [Model](https://huggingface.co/desert-ant-labs/who) |

### In closed beta

Weights exist and the models work, but no SDK ships them yet, so there is
nothing to install today. Ask us if you want early access.

| Model | What it does | Docs |
| --- | --- | --- |
| **Schemer** | On-device structured extraction into a caller-supplied JSON schema. | [Model](https://huggingface.co/desert-ant-labs/schemer) |
<!-- models:end -->

The weights for every model are on [Hugging Face](https://huggingface.co/desert-ant-labs).

### Open-weight LLMs and diffusion models

Desert Ant runs eight open-weight autoregressive LLMs (Muse Glimmer 1.5, Qwen4-35B-A3B, Inkling-2-Mini, Qwen3.5-9B, Qwen3.5-4B, Gemma 4 E4B, Gemma 4 E2B, Ministral 3 3B) and Google's block-diffusion model (`DiffusionGemma-26B-A4B-it`) through the `LLM` Swift product, the `ai.desertant:llm` Kotlin SDK on Android and the CUDA C ABI, with built-in tokenization, chat templates, and on-demand `ModelStore` downloads. See [docs/llm.md](docs/llm.md) and [docs/diffusion.md](docs/diffusion.md).

## Swift

On Apple platforms, the Swift package requires iOS 18+, macOS 15+, tvOS 18+, visionOS 2+, and Swift 6.2+ (Xcode 26). An older OS can't load the Core ML models. On Windows, the Swift package requires x64 and Swift 6.2+.

Add the package with Swift Package Manager:

```swift
.package(url: "https://github.com/Desert-Ant-Labs/desert-ant-core.git", from: "7.1.1")
```

Then add a product for each model you use, such as `Emo`. Your app includes only the models you add.

## Android

The Android SDK requires API 24+ and Kotlin 2.3+, and runs on arm64-v8a and x86_64.

```kotlin
// settings.gradle.kts
dependencyResolutionManagement {
    repositories {
        google()
        mavenCentral()
    }
}

// build.gradle.kts
dependencies {
    implementation(platform("ai.desertant:bom:7.1.1"))
    implementation("ai.desertant:emo")
    implementation("ai.desertant:redact")
    implementation("ai.desertant:clear")
    implementation("ai.desertant:tongue")
}
```

Change the BOM version to upgrade all SDKs together. Gradle builds that resolve
from Gradle Module Metadata (`.module` files) also get the BOM transitively from
each BOM-enabled SDK. This can align older model versions requested explicitly.
If your Gradle build resolves from Maven POMs only, import the BOM explicitly
with `implementation(platform(...))` as shown above.

For Maven, import `ai.desertant:bom` with `<type>pom</type>` and
`<scope>import</scope>` in `dependencyManagement`. Declare the model dependencies
without versions and give each Android library `<type>aar</type>`.

If model construction reports a Desert Ant SDK version mismatch, align every
`ai.desertant` dependency with the BOM and rebuild the app. The error identifies
the conflicting components. A forced older core can instead fail with
`NoClassDefFoundError`, and a native library from an older release with
`UnsatisfiedLinkError`. Models released before the BOM don't run
with a newer core. Check for forced dependency versions and locally copied AARs
or native libraries if the versions in your build file already agree.

Models run on the Ant Kernels (CPU, and GPU where a device class has passed its gate). On an emulator they run on the CPU.

Two optional calls help with debugging, and nothing needs them to run a model. `DesertAnt.recentRuns()` lists the last 256 model calls in the process, in memory only, with the processors each one ran on. `DesertAnt.checkHealth(context)` returns a message for each setup problem it finds, or an empty list, and logs each one. It checks native library packaging, API key configuration, the INTERNET permission, and, on an x86_64 emulator, whether its virtual CPU has the AVX2 the models need.

### R8 and ProGuard

You do not need keep rules of your own. `ai.desertant:core`, which every model
brings, ships consumer rules that R8 and ProGuard apply on their own. They keep
the host callbacks in `ai.desertant.DesertAntNative` and the model JNI bridge
classes that native code resolves by name. The rest of the SDKs is shrunk,
optimized and renamed like any other dependency. Our CI builds a
minified app against the SDKs, with R8 in full mode, resource shrinking and no
rules beyond these, and runs it on an emulator.

## JavaScript and TypeScript

Each model is its own package, so install the ones you use:

```bash
# Browser (Ant Kernels) and server-side Node (prebuilt native core):
npm i @desert-ant-labs/emo

# Tongue has no native core, and needs no model download:
npm i @desert-ant-labs/tongue
```

The default import is the browser build. The browser build has no native dependencies, so Next.js, Remix, SvelteKit, and Nuxt can bundle it for every target, including the server-side rendering pass. For inference in plain Node, import the `/native` subpath. `/native` ships prebuilt for linux-x64, linux-arm64, and darwin-arm64. In plain Node, `load()` from the default import throws an error that tells you to import `/native` instead.

Voz runs only in the browser and has no `/native` subpath. To transcribe on a server, use the Swift SDK.

## Command line

Chat with open-weight LLMs, benchmark your hardware, transcribe a recording, cut clips, clean up audio, or redact text from the terminal. The [Desert Ant CLI](https://github.com/Desert-Ant-Labs/desert-ant-cli) runs on macOS (Apple silicon), Linux, and Windows:

```bash
curl -fsSL https://desertant.com/install.sh | sh
```

You can also install the CLI with `brew install desert-ant-labs/tap/desertant` or with mise. Start with guided setup to see which models fit your machine, chat, benchmark, or copy SDK snippets:

```
$ da init
```

Or call any model directly:

```
$ da redact "Email Anna at anna@example.hu or call 555-0100"
Email [GIVEN_NAME_1] at [EMAIL_1] or call [PHONE_1]
```

Commands pass JSON to each other, so you can transcribe a video once and cut clips from that transcript.

`desertant skills` writes a skill so coding agents on your machine, such as Claude Code and Codex, can use the CLI.

## Model downloads and caching

The SDK downloads each model from [Hugging Face](https://huggingface.co/desert-ant-labs) on first use. The models are public, so the download needs no Hugging Face account or token. Each SDK version pins one model revision, so your app gets the same model until you update the SDK. The SDK verifies every download before using it. Tongue's 2MB model ships inside each package, so Tongue never downloads anything.

- By default, the SDK keeps the files in the platform cache directory and reuses them across launches. On Windows, the folder is `%USERPROFILE%\.cache\desert-ant-models`, which the Swift and Node SDKs share. In a browser, the SDK keeps them in the site's private storage (the origin private file system) and reuses them across visits. A browser can clear that storage, and a private window has none, so the model then downloads again.
- Once the SDK has downloaded and verified a replacement, it removes superseded files from the managed cache. It leaves model directories you supply alone.
- Pass `directory` to keep the model in your own folder. If the model files are already in the folder, the SDK uses them and downloads nothing. Otherwise the SDK downloads the model into the folder.
- On the web, you can serve the files yourself and pass `modelBaseUrl`.

`isDownloaded()` tells you whether a model works with no network. `download()` fetches the model ahead of time and reports progress. In a browser, `isDownloaded()` returns `false` even when the model is stored, because browser storage can't answer a synchronous call.

`HF_TOKEN` is optional. When the environment sets `HF_TOKEN`, the SDK sends the token to Hugging Face, and Hugging Face allows more downloads per hour. Leave `HF_TOKEN` unset unless downloads hit Hugging Face's rate limit.

### Core ML on Apple platforms

For models that run on Core ML, the Swift SDK downloads Ant Kernels weights (`.antk`) and any supporting files the model needs. The SDK builds the Core ML programs on the device. The first load can take a minute. The SDK caches the programs in `.antcompiled` inside the model folder and reuses them until the weights or the SDK's compiler change.

For [offline use](docs/notes/offline.md), put the weights and supporting files in a writable folder so the SDK can save the programs there.

### Faster downloads on Apple platforms (the `Xet` trait)

Our Hugging Face repos use [Xet](https://huggingface.co/docs/hub/en/xet/index) storage, which splits each file into deduplicated chunks that download in parallel instead of as one stream. On Apple platforms, the Swift package can download through Xet when you turn on a package trait:

```swift
.package(url: "https://github.com/Desert-Ant-Labs/desert-ant-core.git", from: "7.1.1",
        traits: ["Xet"])
```

With the trait on, the same files land in the same cache, and the SDK verifies them the same way. If a file isn't on Xet, or the Xet download fails, the SDK falls back to the ordinary HTTPS download. The trait adds [swift-xet](https://github.com/huggingface/swift-xet) and SwiftNIO to your dependencies. Every other platform and SDK downloads over plain HTTPS.

## API key

An app in production needs an API key. Keys are free, from [platform.desertant.com](https://platform.desertant.com). Set the key once, before the first model loads:

```swift
DesertAnt.configure(apiKey: "dal_...")
```

```kotlin
DesertAnt.configure(apiKey = "dal_...")
```

```js
import { DesertAnt } from "@desert-ant-labs/emo"; // or any model package

DesertAnt.configure({ apiKey: "dal_..." });
```

You can build and test without a key. To get a key and read it from your project's secrets on each platform, follow [SDK setup](docs/setup.md). For a server that runs models for many devices, see [Run on a server](docs/notes/server.md).

## Other notes

- [Run on a server](docs/notes/server.md)
- [Offline](docs/notes/offline.md)
- [Core ML compute units](docs/notes/core-ml-compute-units.md)
- [AWS Lambda on arm64](docs/notes/aws-lambda-arm64.md)

## License

[Desert Ant Labs Source-Available License](https://license.desertant.com/). Most apps can use the SDK for free. At scale, you need a commercial license. The link has the full terms. For licensing, email <licensing@desertant.com>. [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) lists the third-party components.
