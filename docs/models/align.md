<!-- model:start -->
# Align

Accurate word timestamps for any transcript.

Word-timestamp refinement for any transcript, on device.

| | |
| --- | --- |
| **Platforms** | iOS, macOS, tvOS, visionOS, Android, Linux, Windows, Browser, Node |
| **Languages** | 9 |
| **Weights** | [v1.2.0](https://huggingface.co/desert-ant-labs/align/tree/v1.2.0) |
<!-- model:end -->

Align corrects the word timestamps of any transcript against its audio, so captions, highlights and cuts land on the word. Pass it the words a speech recognizer gave you, from Apple's `SpeechAnalyzer`, Whisper or anything else, and the audio they came from. You get the same words back with tighter start and end times.

> Before: `"world"` 2.61-3.04s  ➜  Align: `"world"` 2.57-2.98s

Both stages fit in a 970KB download and refine a typical result in a few milliseconds on device. On Apple platforms, Align also attaches to `SpeechAnalyzer` (iOS 26 and later) through `StreamingRefiner`.

<!-- model-install:start -->
## Install

**Swift** ([requirements](../../README.md#swift))

```swift
.package(url: "https://github.com/Desert-Ant-Labs/desert-ant-core.git", from: "7.1.0")
```

Then add the `Align` product to your target.

**Kotlin** ([requirements](../../README.md#android))

```kotlin
implementation(platform("ai.desertant:bom:7.1.0"))
implementation("ai.desertant:align")
```

**JavaScript** ([requirements](../../README.md#javascript-and-typescript))

```bash
npm i @desert-ant-labs/align
```
<!-- model-install:end -->

## Usage

### Swift

```swift
import Align

let align = Align()
guard try await align.isSupported(languageCode: "en") else { return words }
let fixed = try await align.refine(words, audio: samples, sampleRate: 16_000, languageCode: "en")
```

### SpeechAnalyzer (Apple)

Add `StreamingRefiner` to Apple's SpeechAnalyzer pipeline. The refiner records the audio you pass to SpeechAnalyzer and corrects the word timestamps in the results:

```swift
import Align

let refiner = StreamingRefiner(locale: locale)

try await analyzer.start(inputSequence: inputs.recordingAudio(for: refiner))

for try await result in transcriber.results.refiningTimestamps(with: refiner) {
    result.text     // corrected word-level audioTimeRange attributes
    result.words    // [WordTiming]: text, start, end, refined
}
```

The refiner corrects only finalized results. Volatile results come through unchanged.

If your audio arrives in callbacks, call `analyzerInput` on each buffer. `analyzerInput` records the buffer for the refiner and returns the `AnalyzerInput` to pass to SpeechAnalyzer:

```swift
let input = try await refiner.analyzerInput(buffer)   // buffers the audio, returns Apple's input
```

If SpeechAnalyzer reads from a file, create the refiner with the same `AVAudioFile`. The refiner reads the file through its own handle, so SpeechAnalyzer's read position doesn't change:

```swift
let refiner = try await StreamingRefiner(locale: locale, audioFile: file)
```

### Kotlin

```kotlin
val align = Align(context)
val fixed = align.refine(samples, 16_000.0, words, language = "en")

for (w in fixed) println("${w.text} ${w.start} ${w.end} ${w.refined}")
align.close()
```

### JavaScript

The default import is the browser build, which runs on the Ant Kernels in WebAssembly. For inference in Node, import the `/native` subpath, which ships prebuilt for linux-x64, linux-arm64 and darwin-arm64.

```ts
import { Align } from "@desert-ant-labs/align";         // browser
// import { Align } from "@desert-ant-labs/align/native"; // server-side Node

const align = await Align.load();
const fixed = await align.refine(samples, 16000, words, { language: "en" });
align.dispose();
```

### Unsupported locales

Align supports the nine [languages](#languages) below. Check the language before you build the pipeline. For an unsupported language, `refine` returns the words unchanged and doesn't throw:

```swift
guard try await align.isSupported(languageCode: "sv") else { /* use the original timestamps as-is */ }
```

To check the language a `StreamingRefiner` was created with, call `try await refiner.isSupported()`. In Kotlin and JavaScript, `Align.isSupported(language)` is a synchronous check with the same meaning.

`refine` also keeps the original timestamp for a word whose correction lands at the edge of the window Align searches, or whose corrected range would end before it starts. When streaming, `refine` does the same for a word whose forward context isn't buffered yet. These fallbacks check structure and don't check accuracy. A correction that looks plausible but is wrong still lands. If a model fails to run, `refine` throws an error and doesn't fall back. See [Limitations](#limitations).

Align checks the input before doing any work, whatever the language. Every `start` and `end` must be finite and from -1 to 10,000,000 seconds. The sample rate must be finite and positive. The audio must not be empty. Audio at a rate other than 16kHz must be shorter than 37 hours. Swift throws `AlignError.invalidInput`, naming the word. Kotlin throws an `IllegalArgumentException`. JavaScript rejects with a `RangeError`. A word more than 1.2s past the end of the audio has nothing to refine against, so the word keeps its input times with `refined` false.

### Loading the model

The SDK downloads the weights from Hugging Face on first use and caches them. To download them earlier, for example during onboarding, or to ship them yourself, see [model downloads and caching](../../README.md#model-downloads-and-caching).

```swift
let align = Align()
if !align.isDownloaded() {
    try await align.download { fraction in print("\(Int(fraction * 100))%") }
}

let offline = Align(directory: myModelDirectory)   // uses the files as they are, downloads nothing
```

## Files

| File | Format | Size | Contents |
|---|---|---:|---|
| `ant/align.antk` | Ant Kernels (FP32) | 0.97MB | Both stages |
| `mel_filters.bin` | Float32 filter bank | 40KB | Log-mel filter bank the runtime frontend needs |
| `calibrator.bin` | Gradient-boosted trees | 70KB | Correction calibrator |
| `refiner_config.json` | JSON | tiny | Runtime config |

The SDK downloads `ant/align.antk`, `mel_filters.bin`, `calibrator.bin` and `refiner_config.json`. On Apple platforms the Swift SDK builds both Core ML stages from `ant/align.antk`. On Android, Linux, Windows and in the browser, the SDK runs both stages on the Ant Kernels. In Node, the native core runs Core ML on macOS and the Ant Kernels on Linux.

## Inputs and outputs

- You pass mono audio and the words of any transcript, with their proposed start and end times.
- You get the same words back with corrected start and end times. A word keeps its original time when a correction isn't structurally safe.

## Accuracy

On clean audio, averaged over the nine languages, Align cuts the timing error of the input timestamps by two-thirds. Per language, the cut ranges from a third to over three quarters. The cut is smaller on noisy audio.

We score Align on `gold-en-us`, a set of 258 boundaries corrected by hand against the waveform. On Apple platforms, the Core ML runtime's mean boundary error on that set is 44.8ms. The training-time reference scores 45.0ms. The input timestamps, before Align, score 100.8ms. These are averages over one English set, and a single boundary can be further off.

The clean, noisy, and per-language figures come from the training-time reference, not from an on-device runtime.

### All nine languages

| Condition | Raw error | Align error | Reduction |
|---|---:|---:|---:|
| Clean | 124.2ms | 43.9ms | 65% |
| Noisy | 88.3ms | 33.4ms | 62% |

Raw is the error of the input timestamps before refinement, macro-averaged over the nine languages, so a language with more test data cannot carry the figure on its own.

### Against hand-corrected boundaries

258 word boundaries across 10 recordings, corrected by hand against the waveform rather than by
another aligner. The only figure here not measured against machine references.

| System | Error | Within 50ms |
|---|---:|---|
| Raw Whisper | 100.8ms | 43% |
| WhisperX | 53.5ms | 67% |
| Align | 45.0ms | 76% |

## Languages

English, Spanish, French, Italian, Portuguese, German, Japanese, Korean, and Chinese. Align passes a locale outside this set through unchanged.

## Performance

Desert Ant SDK 7.0.3, with the model already open. Core ML on iPhone (median of 5 calls after a warm-up, carried forward unchanged from SDK 7.0.1), Ant Kernels CPU on Android (median of 3 benchmark rounds) and the Linux board (median of 15 calls).

| Device | Input | Time |
| --- | --- | ---: |
| iPhone 18 Pro | 60s of speech, 174 words | 52.6ms |
| iPhone 17 Pro | 60s of speech, 174 words | 51.1ms |
| Nothing Phone (4a) Pro, Snapdragon 7 Gen 4 | 5 minutes of speech, 910 words | 5.05s |
| Nothing Phone (3a), Snapdragon 7s Gen 3 | 5 minutes of speech, 910 words | 5.47s |
| Arduino VENTUNO Q, Qualcomm QCS8275, Linux | 60s of speech, 174 words | 1.31s |

## Limitations

- The averaged figures compare against a forced aligner, not against boundaries marked by hand. The figures show that Align cuts the timing error of the input timestamps. They don't show how close Align gets to the true boundary.
- Align doesn't improve every boundary. The structural fallback keeps the original timestamp when a correction looks unsafe. The fallback can't catch every plausible-looking error.
- Japanese, Korean, and Chinese are the weakest languages. Align improves their input timestamps by 33%, 55%, and 51%.
- Numbers are the weakest case. On a small sample, refinement moved digit boundaries further from the reference than leaving them alone. Treat spoken numbers as unimproved until a larger sample settles the question.
- The Core ML and Ant Kernels runtimes don't return identical times for the same audio. We test both runtimes against Core ML's recorded output on synthetic audio, Core ML on the CPU within 25ms and the Ant Kernels within 15ms. Don't expect the two runtimes to agree to below a millisecond.

<!-- model-footer:start -->
## License

[Desert Ant Labs Source-Available License](https://license.desertant.com/). Free for most
apps, and a commercial license is required at scale. Full terms are at the link.
Licensing: <licensing@desertant.com>.

Third-party notices for the weights: [`THIRD_PARTY_NOTICES.md`](https://huggingface.co/desert-ant-labs/align/blob/main/THIRD_PARTY_NOTICES.md).

## Citation

```bibtex
@software{align_2026,
  title  = {Align: Word-timestamp refinement for any transcript, on device},
  author = {Desert Ant Labs},
  year   = {2026},
  url    = {https://huggingface.co/desert-ant-labs/align},
}
```

---

© 2026 Desert Ant Labs · <https://desertant.com>
<!-- model-footer:end -->
