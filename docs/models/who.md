<!-- model:start -->
# Who

Label who said what in audio and video.

On-device speaker labeling: per-person turns with timestamps.

| | |
| --- | --- |
| **Platforms** | iOS, macOS, tvOS, visionOS, Android, Linux, Windows, Browser, Node |
| **Weights** | [v0.3.5](https://huggingface.co/desert-ant-labs/who/tree/v0.3.5) |
| **Demo** | https://desertant.com/models/who/ |
| **Status** | Beta |
<!-- model:end -->

Label the speakers in a recording and see exactly when each person starts and stops talking. A minute of audio takes 19ms on an iPhone 18 Pro, entirely on the device.

Use the timestamps to label a transcript by speaker, jump to the next time a guest talks, or cut every time the speaker changes. Who is a speaker diarization model made for podcasts, interviews, calls and meetings, and handles recordings of any length.

Who numbers the speakers in the order they first speak, and when two people talk at once, Who marks both of them. Who processes each five-minute section in one pass and matches voices across sections. Who runs on the Neural Engine on Apple platforms, and on the Ant Kernels on Android, Linux, Windows and in the browser. In Node, Who runs Core ML on macOS and the Ant Kernels on Linux. The SDK downloads 32MB of 8-bit weights and supporting files. On Apple platforms, the Swift SDK builds five Core ML programs on the device.

<!-- model-install:start -->
## Install

**Swift** ([requirements](../../README.md#swift))

```swift
.package(url: "https://github.com/Desert-Ant-Labs/desert-ant-core.git", from: "7.1.1")
```

Then add the `Who` product to your target.

**Kotlin** ([requirements](../../README.md#android))

```kotlin
implementation(platform("ai.desertant:bom:7.1.1"))
implementation("ai.desertant:who")
```

**JavaScript** ([requirements](../../README.md#javascript-and-typescript))

```bash
npm i @desert-ant-labs/who
```
<!-- model-install:end -->

## Usage

### Swift

```swift
import Who

let who = Who()                                        // downloads on first use
let result = try await who.diarize(contentsOf: url)

result.speakerCount        // 3
for turn in result.turns {
    turn.speaker           // 0, 1, 2: numbered in order of first appearance
    turn.start             // 12.4, seconds from the start
    turn.end               // 15.9
}
```

Create one `Who` instance and reuse it. Creating the instance does no work and starts no download. The SDK loads the model on the first call to `diarize` or `download(progress:)`, off your calling thread.

You can also pass decoded mono samples at any sample rate:

```swift
let result = try await who.diarize(samples: samples, sampleRate: 48000)
```

### Kotlin

```kotlin
val who = Who(context)                       // downloads on first use
val result = who.diarize(samples, 16_000.0)

result.speakerCount                          // 3
for (turn in result.turns) {
    turn.speaker                             // 0, 1, 2: numbered in order of first appearance
    turn.start                               // 12.4, seconds from the start
    turn.end                                 // 15.9
}
who.close()
```

On Android the graphs run on the Ant Kernels on the CPU, a 32MB download. Create one `Who` and reuse it; `diarize` suspends on a background dispatcher. `result.keepingSpeakers(minimumShare = 0.05)` drops the speakers under a share of the recording, a laugh or a jingle that got a number of its own, as the Swift SDK's `keepingSpeakers(minimumShare:)` does.

### JavaScript

The default import is the browser build, which runs on the Ant Kernels in WebAssembly. For inference in Node, import the `/native` subpath, which ships prebuilt for linux-x64, linux-arm64 and darwin-arm64.

```ts
import { Who } from "@desert-ant-labs/who";           // browser
// import { Who } from "@desert-ant-labs/who/native"; // server-side Node

const who = await Who.load();                          // downloads on first use
const result = await who.diarize(file);                // a File or Blob, the bytes of an audio file, or samples

result.speakerCount;                                   // 3
for (const turn of result.turns) {
  turn.speaker;                                        // 0, 1, 2: numbered in order of first appearance
  turn.start;                                          // 12.4, seconds from the start
  turn.end;                                            // 15.9
}
who.dispose();
```

`diarize` takes the bytes of an audio file (`File`, `Blob`, `ArrayBuffer`, `Uint8Array`), mono `Float32Array` samples at 16 kHz, or `{ samples, sampleRate }` at any rate. In the browser a file is decoded with Web Audio, so any format the browser plays works; in Node the portable decoder reads WAV, so decode other formats first. The browser build runs the graphs on the CPU through WebAssembly; pass `accelerator: "auto"` to `Who.load` to try WebGPU. `result.keepingSpeakers({ minimumShare: 0.05 })` drops the speakers under a share of the recording, as on the other platforms. Create one `Who` and reuse it; `Who.load` downloads the 8-bit build, 32 MB, on first use.

### Long recordings

A recording of up to five minutes is read in one pass, because the part of the model that decides who the speakers are sees it whole. A longer recording is cut into five-minute pieces, each read in one pass, and the speakers are joined across the pieces by voice: a speaker-verification network gives each lane a voice from the moments it speaks alone, and the lanes of the whole recording are clustered at once, so the numbering holds from the first minute to the last. There is no length limit, and a recording that fits one pass is the model at its most accurate.

### Call audio

The far end of a call, recorded on its own (the system audio of a Teams, Meet or Zoom call), needs different settings. It is silent much of the time, which skews the levels Who reads across the whole recording, and the call's codec makes every voice sound alike to the speaker-verification network, so the default join puts everyone on the line together. On Swift, pass `options: .callAudio`: each five-minute piece is then read against its own levels, and two speakers that Who tells apart inside one piece stay apart if each speaks alone for at least three seconds. Use it only on call audio. On a close-miked recording of one person, it can split off a few short stretches as extra speakers.

```swift
let result = try await who.diarize(samples: farEnd, sampleRate: 16_000, options: .callAudio)
```

### Linux and Windows

The same package and the same calls. Add the package as on Apple platforms, add the `Who` product, and write the code above unchanged:

```swift
import Who

let who = Who()                                        // downloads the 8-bit build on first use
let result = try await who.diarize(contentsOf: url)    // or diarize(samples:sampleRate:)
```

Linux and Windows run the same 8-bit weights on the Ant Kernels.

### Downloading ahead of time

```swift
let who = Who()
if !who.isDownloaded() {
    try await who.download { fraction in print("\(Int(fraction * 100))%") }
}
```

`Who(directory:)` points the SDK at a directory you manage. If it already holds the model files the SDK uses them offline; otherwise it downloads them there.

### What comes back

`Diarization.turns` is sorted by start time. Turns of different speakers can overlap, because people do; a turn is one stretch of one speaker's speech, split where that speaker pauses for longer than a frame. `speakerCount` is the number of distinct speakers heard. Speakers are numbered from zero in the order they are first heard, so the labels mean the same thing from one run to the next on the same recording, and nothing else: the model does not know who the people are.

## Files

`Who()` uses `.int8` on every platform. If your app specifies `.fp16`, switch to `Who()`. Loading `.fp16` throws `WhoError.invalidModel`.

| File | Contents |
|---|---|
| `ant/who.antk` | An encoder and a speaker query graph for each window length, 60s and 300s |
| `ant/voice.antk` | The voice graph that matches speakers across sections |
| `who_meta.json` | The front end's geometry, each graph's input and output names, the decision thresholds |
| `who_mel_banks.f32` | The mel filterbank the encoders read, 80 by 257, little-endian |
| `who_voice_banks.f32` | The mel filterbank the voice graph reads |
| `who_embed.f16` | The voice graph's last layer, as a table |

## Inputs and outputs

- **In:** 16kHz mono audio of any length, from a few seconds up. The SDK converts other sample rates for you.
- **Out:** each speaker, numbered in the order they first speak, and when they start and stop talking. Times are in seconds, to the nearest 10ms. When two people talk at once, both are marked. Who labels up to four speakers in each five-minute section, and more across a whole recording.

## Languages

Who works from the sound of each voice and has no language setting. Every score on this page was measured on English recordings.

## Results

Measured through the SDK on whole recordings.

| Corpus | Samples | Diarization error rate | Missed speech | False alarm | Speaker confusion |
|---|---:|---:|---:|---:|---:|
| AMI meetings, headset mix | 16 | 0.126 | 0.079 | 0.026 | 0.021 |
| VoxConverse, up to 4 speakers | 86 | 0.084 | 0.027 | 0.040 | 0.017 |
| VoxConverse, 2-21 speakers | 232 | 0.175 | 0.026 | 0.073 | 0.076 |
| NOTSOFAR-1 meetings, far-field, up to 4 speakers | 65 | 0.162 | 0.060 | 0.052 | 0.050 |
| NOTSOFAR-1 meetings, far-field, 3-8 speakers | 129 | 0.243 | 0.087 | 0.057 | 0.098 |
| Earnings-21 calls, 2-20 speakers | 44 | 0.277 | 0.059 | 0.055 | 0.163 |
| DiPCo dinner parties, far-field | 10 | 0.411 | 0.207 | 0.064 | 0.140 |
| CHiME-6 dinner parties, far-field | 2 | 0.399 | 0.190 | 0.081 | 0.128 |

On VoxConverse, the error rate rises with the number of speakers in a recording.

| Speakers | Samples | Diarization error rate |
|---|---:|---:|
| 1 to 2 | 46 | 0.077 |
| 3 | 18 | 0.116 |
| 4 | 22 | 0.078 |
| 5 to 8 | 85 | 0.170 |
| 9 or more | 61 | 0.247 |

## Performance

Desert Ant SDK 7.0.3, with the model already open. Core ML on iPhone (median of 5 calls after a warm-up, carried forward unchanged from SDK 7.0.1), Ant Kernels CPU on Android (median of 3 benchmark rounds) and the Linux board (median of 15 calls).

| Device | Input | Time |
| --- | --- | ---: |
| iPhone 18 Pro | 60s of speech | 19.0ms |
| iPhone 17 Pro | 60s of speech | 21.3ms |
| Nothing Phone (4a) Pro, Snapdragon 7 Gen 4 | 5 minutes of a meeting | 5.81s |
| Nothing Phone (3a), Snapdragon 7s Gen 3 | 5 minutes of a meeting | 7.11s |
| Arduino VENTUNO Q, Qualcomm QCS8275, Linux | 60s of speech | 335ms |

## Limitations

- **More than four speakers in five minutes.** Who splits a recording into five-minute sections and can label up to four speakers per section. Who matches voices across sections, so it can identify more than four speakers in a longer recording. On VoxConverse, the error rate is 8% with one or two speakers, versus 17% with five to eight and 25% with nine or more.
- **Far-field recordings.** Who misses more speech when the speakers are far away from the microphone. In group conversations recorded across the room, Who misses 19-21% of the speech, versus 8% in meetings where everyone wears a headset. Who does best on close-miked audio, such as podcasts, interviews and calls. On room recordings, expect stretches of speech with no speaker label.
- **Overlapping speech.** Who misses the most speech when two people talk at once. On AMI meetings, Who misses 8% of all speech, and about 65% of that is overlapping talk. Expect more misses in lively discussions with lots of interruptions.
- **Short stretches of speech.** Who mixes up speakers more often when many people each speak for only a few seconds. On Earnings-21 calls, with up to 20 speakers, Who assigns 16% of the speech to the wrong speaker. Expect more mix-ups on calls with lots of short remarks.
- **Laughter, applause and jingles.** Who can give a laugh, applause or a jingle its own speaker number. To hide these, set the SDK to drop any speaker with less than a chosen share of the recording's speech.
- Who labels speakers as 1, 2, 3 and so on, not by name, and doesn't transcribe. For a transcript labeled by speaker, pair Who with Voz.

## Built on

Open models and tools this work builds on, with their licenses:

- [pyannote-community/speaker-diarization-community-1](https://huggingface.co/pyannote-community/speaker-diarization-community-1), CC BY 4.0

Dataset attributions are in the weights' third-party notices, linked under License.

<!-- model-footer:start -->
## License

[Desert Ant Labs Source-Available License](https://license.desertant.com/). Free for most
apps, and a commercial license is required at scale. Full terms are at the link.
Licensing: <licensing@desertant.com>.

Third-party notices for the weights: [`THIRD_PARTY_NOTICES.md`](https://huggingface.co/desert-ant-labs/who/blob/main/THIRD_PARTY_NOTICES.md).

## Citation

```bibtex
@software{who_2026,
  title  = {Who: On-device speaker labeling: per-person turns with timestamps},
  author = {Desert Ant Labs},
  year   = {2026},
  url    = {https://huggingface.co/desert-ant-labs/who},
}
```

---

© 2026 Desert Ant Labs · <https://desertant.com>
<!-- model-footer:end -->
