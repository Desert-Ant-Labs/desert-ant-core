<!-- model:start -->
# Clear

Studio sound, no cloud bill.

On-device speech enhancement: denoise, dereverb, and loudness-normalize.

| | |
| --- | --- |
| **Platforms** | iOS, macOS, tvOS, visionOS, Android, Linux, Windows, Browser, Node |
| **Weights** | [v0.4.1](https://huggingface.co/desert-ant-labs/clear/tree/v0.4.1) |
| **Demo** | https://desertant.com/models/clear/ |
<!-- model:end -->

Record in a coffee shop and get studio sound, for podcasters, video creators and voice apps.

Clear reduces noise, removes room echo and normalizes volume on noisy speech, and outputs 48kHz audio. It works on meeting recorders, Bluetooth microphones, built-in phone mics, a laptop in a coffee shop. It runs on Apple devices through Core ML, and on the Ant Kernels on Android, Linux, Windows, and the browser.

<!-- model-install:start -->
## Install

**Swift** ([requirements](../../README.md#swift))

```swift
.package(url: "https://github.com/Desert-Ant-Labs/desert-ant-core.git", from: "7.1.1")
```

Then add the `Clear` product to your target.

**Kotlin** ([requirements](../../README.md#android))

```kotlin
implementation(platform("ai.desertant:bom:7.1.1"))
implementation("ai.desertant:clear")
```

**JavaScript** ([requirements](../../README.md#javascript-and-typescript))

```bash
npm i @desert-ant-labs/clear
```
<!-- model-install:end -->

## Usage

### Swift

```swift
import Clear

let clear = Clear()
let result = try await clear.enhance(path: "in.wav", to: "out.wav")
print(result.realtimeFactor, result.measuredLUFS ?? 0)
```

Without a filesystem, enhance in memory and get WAV bytes back:

```swift
let (result, wav) = try await clear.enhance(bytes: recording)
```

Clear returns mono audio by default, whatever the input. The model processes one channel at a time. Keeping a stereo pair costs an inference pass per channel, which we measured at 1.8x a mono run. Stereo output is opt-in:

```swift
let stereo = try await clear.enhance(channels: [left, right], sampleRate: 48_000,
                                     options: .init(channelMode: .preserve))
stereo.channels.count                       // 2
stereo.measuredTruePeakDBFS                 // what the master actually peaks at
stereo.phaseTimings.modelPredictSec         // where the time went
```

The SDK masters the channels jointly, with one gain and one limiter envelope across all channels. Mastering keeps the stereo image as recorded. If the two sides were recorded at different levels, set `Mastering.balanceChannelsLUFS` to bring each channel to the same loudness before mastering.

### Kotlin

```kotlin
import ai.desertant.clear.Clear
import ai.desertant.clear.LoudnessPreset
import ai.desertant.clear.Mastering
import ai.desertant.clear.Options

Clear(context).use { clear ->
    val result = clear.enhance(samples, 48_000.0)            // 48kHz output
    result.measuredTruePeakDbfs                              // what the master actually peaks at

    val forSpotify = Options(mastering = Mastering.of(LoudnessPreset.SPOTIFY))
    val louder = clear.enhance(samples, 48_000.0, forSpotify)

    // Mono by default. Keeping the pair costs an inference pass per channel.
    val stereo = clear.enhance(listOf(left, right), 48_000.0,
                               Options(channelMode = ChannelMode.PRESERVE))
    stereo.channelCount                                      // 2
}
```

### JavaScript

The default import is the browser build, which runs on the Ant Kernels in WebAssembly. For inference in Node, import the `/native` subpath, which ships prebuilt for linux-x64, linux-arm64 and darwin-arm64.

```ts
import { Clear } from "@desert-ant-labs/clear";         // browser
// import { Clear } from "@desert-ant-labs/clear/native"; // server-side Node

const clear = await Clear.load();
const result = await clear.enhance(samples, 48_000);   // samples is a Float32Array, output is 48kHz
result.measuredTruePeakDBFS;                           // what the master actually peaks at
await clear.enhance(samples, 48_000, { targetLUFS: "spotify" });

// One entry per channel. Mono is the default, so ask to keep the channels.
const stereo = await clear.enhance([left, right], 48_000, { channelMode: "preserve" });
stereo.channelCount;                                   // 2
clear.dispose();
```

### Loading the model

The SDK downloads the weights from Hugging Face on first use and caches them. See [model downloads and caching](../../README.md#model-downloads-and-caching).

## Sound

Clear delivers a rich, present, close-miked podcast sound.

- Clear pulls down HVAC, keyboard clicks, mouse rustle, mic bumps, room hum, laptop fans and coffee shop background, without chewing consonants.
- Clear removes the reverb of untreated bedrooms, offices and hotel rooms, so they sound closer to a treated studio. Clear doesn't add reverberation of its own.
- Clear brings the low-mids forward, so the voice sits comfortably in a mix and doesn't sound thin or distant.
- Clear introduces no harsh peaks when it cleans up S, T and F consonants.
- Clear adds no pumping or musical-noise artifacts. Breaths, plosives and vocal texture stay intact.

## Two models

Clear is two models, each with its own sound profile: `clear-studio` and `clear-natural`. Both are the same size and run at the same speed, so pick one by the sound you want. The SDK downloads only the model you pick. Both models have files for every runtime. Only the Swift SDK can choose between them: `Clear(variant: .clearNatural)`.

On Apple platforms, the Swift SDK builds the Core ML program from `ant/clear-studio.antk` or `ant/clear-natural.antk` for the model you chose.

### clear-studio

`clear-studio` is the default. `clear-studio` has a quiet, studio-like character. Silences sit close to true zero.

Use `clear-studio` for solo podcasts, tutorials, voiceover, video demos, screen recordings, and anything that needs a clean broadcast sound.

| File | Purpose | Size |
|---|---|---:|
| `ant/clear-studio.antk` | Ant Kernels (fp16) | 24MB |

### clear-natural

`clear-natural` preserves room tone, breath, and lip texture.

Use `clear-natural` for treated podcast studios, intentional voiceover, interviews where the room is part of the take, and remote guest recordings where absolute silence would sound wrong.

| File | Purpose | Size |
|---|---|---:|
| `ant/clear-natural.antk` | Ant Kernels (fp16) | 24MB |

## Performance

On Apple platforms, the first model load takes longer while Core ML compiles the model for the device. Warm the model in the background so your users don't wait on the first load.

Desert Ant SDK 7.0.3, with the model already open. Core ML on iPhone (median of 5 calls after a warm-up, carried forward unchanged from SDK 7.0.1), Ant Kernels CPU on Android (median of 3 benchmark rounds) and the Linux board (median of 15 calls).

| Device | Input | Time |
| --- | --- | ---: |
| iPhone 18 Pro | 60s of speech | 88.5ms |
| iPhone 17 Pro | 60s of speech | 148ms |
| Nothing Phone (4a) Pro, Snapdragon 7 Gen 4 | 5 minutes of speech | 9.80s |
| Nothing Phone (3a), Snapdragon 7s Gen 3 | 5 minutes of speech | 10.80s |
| Arduino VENTUNO Q, Qualcomm QCS8275, Linux | 60s of speech | 2.22s |

## Deployment target

- **Swift SDK**: iOS 18+, macOS 15+, tvOS 18+, visionOS 2+.
- **Android**: API 24+ (arm64-v8a, x86_64), on the Ant Kernels.
- **Linux and Windows**: arm64 and x86_64, on the Ant Kernels.
- **Browser**: WebAssembly on the Ant Kernels (`@desert-ant-labs/ant-web`).

## What Clear is good for

- Meeting recordings from Zoom, Teams, Meet and Detail exports, with one speaker or several.
- Bluetooth microphones: AirPods, Sony, headset mics.
- Recordings on iPhone and Android built-in microphones: voice notes and field recordings.
- Laptop built-in microphones on MacBooks and PCs.
- Untreated rooms: bedrooms, hotel rooms, kitchens, coffee shops.

Whenever the pitch is *messy recording in, clean audio out*.

## What Clear doesn't do

- Clear cleans up speech only. Clear treats music, sound effects, and other non-speech sound as noise and pulls it down.
- Clear doesn't separate sources. Overlapping speakers stay overlapping.
- Clear doesn't change or clone voices. Clear doesn't transcribe speech.

## Keywords

speech enhancement · noise suppression · dereverberation · speech denoising · reduce noise · clean up audio · normalize volume · turn a recording into studio sound · messy recording in clean audio out · podcast audio · voice cleanup · meeting recorder cleanup · bluetooth microphone cleanup · mobile device audio · built-in microphone · on-device audio · edge ML · Core ML · Ant Kernels · iOS speech enhancement · Android speech enhancement · real-time speech enhancement · studio sound · podcast sound · voiceover · interview audio · room tone · Apple Neural Engine · ANE

<!-- model-footer:start -->
## License

[Desert Ant Labs Source-Available License](https://license.desertant.com/). Free for most
apps, and a commercial license is required at scale. Full terms are at the link.
Licensing: <licensing@desertant.com>.

Third-party notices for the weights: [`THIRD_PARTY_NOTICES.md`](https://huggingface.co/desert-ant-labs/clear/blob/main/THIRD_PARTY_NOTICES.md).

## Citation

```bibtex
@software{clear_2026,
  title  = {Clear: On-device speech enhancement: denoise, dereverb, and loudness-normalize},
  author = {Desert Ant Labs},
  year   = {2026},
  url    = {https://huggingface.co/desert-ant-labs/clear},
}
```

---

© 2026 Desert Ant Labs · <https://desertant.com>
<!-- model-footer:end -->
