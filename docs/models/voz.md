<!-- model:start -->
# Voz

Transcribe 10 minutes in 2 seconds.

On-device speech recognition: transcripts with word-level timestamps, 25 languages.

| | |
| --- | --- |
| **Platforms** | iOS, macOS, tvOS, visionOS, Android, Linux, Windows, Browser |
| **Languages** | 25 |
| **Weights** | [v0.7.0](https://huggingface.co/desert-ant-labs/voz/tree/v0.7.0) |
<!-- model:end -->

Voz transcribes speech on device, in 25 languages, with word-level timestamps. It runs on iPhone, iPad, Mac, Android, Linux, Windows and in the browser, so your audio never leaves the device. On Apple platforms Voz transcribes 10 minutes of audio in about a second, with the encoder on the Neural Engine and the decoder on the CPU.

<!-- model-install:start -->
## Install

**Swift** ([requirements](../../README.md#swift))

```swift
.package(url: "https://github.com/Desert-Ant-Labs/desert-ant-core.git", from: "7.1.0")
```

Then add the `Voz` product to your target.

**Kotlin** ([requirements](../../README.md#android))

```kotlin
implementation(platform("ai.desertant:bom:7.1.0"))
implementation("ai.desertant:voz")
```

**JavaScript** ([requirements](../../README.md#javascript-and-typescript))

```bash
npm i @desert-ant-labs/voz
```
<!-- model-install:end -->

## Usage

Create one `Voz` instance and reuse it. The SDK downloads the model the first time you use it and keeps it on the device.

### Swift

```swift
import Voz

let voz = try await Voz()
let result = try await voz.transcribe(url)

result.text                     // the transcript
result.words.first?.start       // in seconds, 80ms resolution
result.realtimeFactor           // how many times faster than realtime
```

You can also pass raw samples, mono at `voz.sampleRate`:

```swift
let result = try await voz.transcribe(samples: samples)
```

### Kotlin

```kotlin
val voz = Voz(context)                       // downloads on first use
val t = voz.transcribe(samples, 16_000.0)

t.text                    // the transcript
t.words.first().start     // 80 ms resolution
voz.close()
```

On Android, Voz runs on the CPU through the Ant Kernels, our own kernels for the mel spectrogram, the int8 encoder and the decoder. Nothing stands in for the Ant Kernels there: on a device they can't run on, Voz reports it as unsupported. Expect real-time factors far below the Neural Engine's. Transcribe off the main thread, and keep the recognizer around instead of recreating it.

To stop a transcription, cancel the coroutine that called `transcribe`. Voz stops within a window of audio, and `transcribe` throws `CancellationException` right away. `close()` cancels a transcription in progress and returns without waiting for it.

Every failure is a `VozException`. Four subclasses name a cause you can act on: `VozModelFolderException` for a model folder that's missing or holds other files, `VozAudioException` for audio with no samples or a sample that isn't a finite number, `VozModelUnavailableException` when the model version this SDK uses isn't available to download, and `VozDownloadException` when the download fails for lack of a network or a server error. The message says what failed.

### Names and jargon

Pass names and terms the audio is likely to contain, cased as they should be written:

```swift
let result = try await voz.transcribe(url, vocabulary: ["SoFi", "Timex", "Patek Philippe"])
```

Voz prefers these spellings where it was close to choosing them anyway ("SoFi" over "Sophie"). It never adds words that weren't spoken. Keep the list relevant to the recording, such as meeting participants or a video's title and description: a long generic list makes transcripts worse. Live sessions take the same list in `LiveConfiguration.vocabulary`. Not available in JavaScript yet.

### Downloading ahead of time

On Apple platforms, `Voz.download()` builds and caches the Core ML programs. The first transcription can still take tens of seconds longer while Core ML prepares the encoder for the Neural Engine. Download and load Voz during onboarding to cover both steps.

```swift
if !Voz.isDownloaded() {
    try await Voz.download { progress in
        show(progress.fraction)
    }
}
```

```kotlin
if (!voz.isDownloaded()) voz.download()
```

### Picking a language first

Voz supports 25 languages. Voz doesn't detect the language of the audio. When the audio could be in any language, check it with [Ear](ear.md) first:

```swift
let detection = try await Ear().identify(contentsOf: url)
guard detection.isReliable, Voz.supportedLanguages.contains(detection.language ?? "") else {
    return try await yourFallbackRecognizer(url)   // unreliable detection, or a language Voz doesn't support
}
let result = try await Voz().transcribe(url)
```

### Windows

On Windows the Swift SDK runs Voz on the Ant Kernels: on the GPU of an Intel Arc 140V or an AMD Radeon 820M, and on the CPU on every other machine. The API is the same as on Apple platforms.

Voz downloads the files of the runtime it runs on your device, and no others: 399MB for the Ant Kernels. Nothing stands in for the Ant Kernels: if their file doesn't load, or they can't run on the device, Voz reports it as unsupported rather than downloading another runtime.

### JavaScript

In the browser, Voz runs on the Ant Kernels in WebAssembly, the same kernels the Swift SDK runs on Android, Linux and Windows. Voz runs only in the browser and has no `/native` subpath. To transcribe on a server, use the Swift SDK.

```js
import { Voz } from "@desert-ant-labs/voz";

const voz = await Voz.load();
const result = await voz.transcribe(file);   // File, Blob, ArrayBuffer, or samples

result.text;
result.words[0];        // { text: "chapter", start: 0.08, end: 0.24 }
result.realtimeFactor;
```

Where the browser has WebGPU, Voz times one window on the GPU against the CPU kernels when it loads, and runs the encoder on whichever is faster. `Voz.load({ gpu: false })` keeps the CPU kernels. Serve the page cross-origin isolated to run the kernels on several threads.

Voz reads a `File` in pieces, so a five-hour recording needs no more memory than a five-minute one.

The SDK streams WAV directly and decodes other formats with WebCodecs. For load options, self-hosting and browser requirements, see the [JavaScript package docs](../../packages/voz-node/README.md).

## Files

| Files | Used on |
|---|---|
| `ant/encoder.antk`, `meta.json`, `vocab.json`, `embedding.f16` | Apple platforms, Android, Linux and Windows |
| `ant/encoder.antk`, `meta.web.json`, `vocab.json`, `embedding.f16` | The browser: the same Ant Kernels file, in WebAssembly, with the encoder on WebGPU where that is faster |

On Apple platforms the SDK builds the Core ML encoder and decoder from `ant/encoder.antk` and creates a third program for the mel spectrogram. Android, Linux and Windows run the Ant Kernels directly.

## How it works

Voz is NVIDIA's Parakeet TDT 0.6B v3, converted and compressed to run on phones, laptops and in the browser. Voz works through a recording window by window and joins the windows where neighbors agree on the words, so a five-hour file needs no more memory than a five-minute one. On Apple devices the encoder runs on the Neural Engine and the decoder on the CPU. On Android, Linux and Windows, the Ant Kernels run the whole pipeline, mel spectrogram included, on the CPU or on a GPU that passed the accuracy bar.

You can pass audio at any sample rate, mono or stereo. The SDK handles the conversion.

## Performance

On Apple platforms, Voz leaves your app the GPU: the encoder runs on the Neural Engine and the decoder on the CPU. On Android, Linux and Windows, Voz runs on the CPU, or on a GPU that passed the accuracy bar.

Desert Ant SDK 7.0.3, with the model already open. Core ML on iPhone, encoder on the Neural Engine (median of 9 runs over 3 launches, carried forward unchanged from SDK 7.0.1); Ant Kernels on Android (median of 3 benchmark rounds), Linux CPUs, boards, and Vulkan GPU (median of 15 runs in 3 processes).

| Device | Audio | Time | Realtime factor |
| --- | --- | ---: | ---: |
| NVIDIA RTX 5090 (Vulkan, Linux) | 5 minutes | 0.33s | **914x** |
| iPhone 18 Pro (Neural Engine) | 10 minutes | 0.83s | **727x** |
| iPhone 17 Pro (Neural Engine) | 10 minutes | 1.35s | **445x** |
| AMD Ryzen 9 9950X3D (Linux CPU) | 5 minutes | 0.70s | **427x** |
| AMD Ryzen 9 8945HS (Linux CPU) | 5 minutes | 1.60s | **188x** |
| Nothing Phone (4a) Pro, Snapdragon 7 Gen 4 | 5 minutes | 6.96s | **43.1x** |
| Nothing Phone (3a), Snapdragon 7s Gen 3 | 5 minutes | 8.14s | **36.9x** |
| Arduino VENTUNO Q, Qualcomm QCS8275, Linux | 5 minutes | 10.75s | **27.9x** |
| Raspberry Pi 5, 8GB | 5 minutes | 13.7s | **21.9x** |
| Raspberry Pi 4 | 5 minutes | 76.1s | **3.94x** |

## Accuracy

| | |
|---|---|
| Word error rate | 6.43% across six Open ASR Leaderboard datasets. Whisper large-v3-turbo scores 7.00%. |
| On long audio | 2.48% on 5.4 hours of whole audiobook chapters. |
| Word timestamps | Starts are off by 80ms and ends by 77ms on average, compared with a forced aligner. |
| Size | 388MB for `ant/encoder.antk`. Whisper large-v3-turbo is 1.6GB. |

Voz scores 6.43% WER at 388MB against Whisper large-v3-turbo's 7.00% WER at 1.6GB. Voz scores four points better on meetings, closely matches on podcasts and earnings calls, and scores worse on prepared financial speech.

Clean audiobook recordings score around 2%. Meetings, earnings calls and podcasts score 8-11%. Most real recordings sound more like those. On a podcast, plan to check one word in ten.

## Languages

Bulgarian, Croatian, Czech, Danish, Dutch, English, Estonian, Finnish, French, German, Greek, Hungarian, Italian, Latvian, Lithuanian, Maltese, Polish, Portuguese, Romanian, Russian, Slovak, Slovenian, Spanish, Swedish, and Ukrainian.

## Limitations

- Speed varies widely across chips and backends. Measure on your target device before you promise real-time factors.
- In the browser, Voz downloads 399MB and uses 1.1GB of memory in Chrome on a five-minute file. `Voz.load()` throws when the browser can't give Voz 1.2GB. Voz needs WebAssembly SIMD128 and module workers: Chrome and Edge 91+, Firefox 114+, Safari 16.4+.
- Voz doesn't run in Node. To transcribe on a server, use the Swift SDK.
- Voz doesn't detect the language. Audio in a language Voz doesn't support comes back as fluent text that's wrong. Voz doesn't raise an error. Use [Ear](ear.md) to check first.
- Accuracy depends on the language. Italian scores 5.05% and Greek 36.60% on the FLEURS test set. Test your languages before you promise them to your users.
- Word ends are less precise than word starts. Voz marks where each word starts. The SDK estimates where each word ends from the audio. Timestamps land on 80ms frames, so no timestamp is more precise than 80ms.
- The Swift SDK downloads 399MB. Download the model during onboarding.

## Built on

- [Parakeet TDT 0.6B v3](https://huggingface.co/nvidia/parakeet-tdt-0.6b-v3) by NVIDIA (CC BY 4.0). We converted and compressed Parakeet for Voz and left the weights otherwise unchanged.
- [FLEURS](https://huggingface.co/datasets/google/fleurs) (CC BY 4.0), the audio behind the per-language figures. We don't redistribute FLEURS.

<!-- model-footer:start -->
## License

[Desert Ant Labs Source-Available License](https://license.desertant.com/). Free for most
apps, and a commercial license is required at scale. Full terms are at the link.
Licensing: <licensing@desertant.com>.

Third-party notices for the weights: [`THIRD_PARTY_NOTICES.md`](https://huggingface.co/desert-ant-labs/voz/blob/main/THIRD_PARTY_NOTICES.md).

## Citation

```bibtex
@software{voz_2026,
  title  = {Voz: On-device speech recognition: transcripts with word-level timestamps, 25 languages},
  author = {Desert Ant Labs},
  year   = {2026},
  url    = {https://huggingface.co/desert-ant-labs/voz},
}
```

---

© 2026 Desert Ant Labs · <https://desertant.com>
<!-- model-footer:end -->
