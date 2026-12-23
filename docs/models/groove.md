<!-- model:start -->
# Groove

Find the beats, bars and drum hits of any song.

On-device music analysis: beats, bars, tempo, drum hits, sections and energy.

| | |
| --- | --- |
| **Platforms** | iOS, macOS, tvOS, visionOS, Android, Linux, Windows, Browser, Node |
| **Weights** | [v1.1.0](https://huggingface.co/desert-ant-labs/groove/tree/v1.1.0) |
<!-- model:end -->

Find the beats, bars, tempo, drum hits and sections of a song, on device. Use Groove in a video editor that cuts on the beat, a light show that pulses with the kick, a rhythm game paced to the bars, a DJ tool that lines up two tracks, or a music library that tags tempo.

<!-- model-install:start -->
## Install

**Swift** ([requirements](../../README.md#swift))

```swift
.package(url: "https://github.com/Desert-Ant-Labs/desert-ant-core.git", from: "7.1.0")
```

Then add the `Groove` product to your target.

**Kotlin** ([requirements](../../README.md#android))

```kotlin
implementation(platform("ai.desertant:bom:7.1.0"))
implementation("ai.desertant:groove")
```

**JavaScript** ([requirements](../../README.md#javascript-and-typescript))

```bash
npm i @desert-ant-labs/groove
```
<!-- model-install:end -->

## Usage

### Swift

```swift
import Groove

let groove = Groove()                                // downloads on first use
let song = try await groove.analyze(path: "song.mp3")

song.tempo                        // 120.4
song.beatsPerBar                  // 4
song.beats.filter(\.isDownbeat)   // bar starts
song.hits                         // kick, snare and hi-hat, with strength
song.sections                     // start, end, index, group, strength, energy
song.energy.value(at: 12.5, band: .low)   // 0...1
song.position(at: 12.5)           // bar, beat, phase 0..<1 through the beat
```

Create one `Groove` instance and reuse it. Creating the instance does no work and starts no download. The SDK loads the model on the first call to `analyze` or `download(progress:)`, off your calling thread.

You can also pass decoded samples at any sample rate, or a file's bytes:

```swift
let song = try await groove.analyze(samples: samples, sampleRate: 44100)
let song = try await groove.analyze(bytes: data)
```

If you already know the tempo or the meter, pass them:

```swift
let song = try await groove.analyze(path: "waltz.m4a", options: .init(tempo: 90, beatsPerBar: 3))
```

### Kotlin

```kotlin
val groove = Groove(context)                   // downloads on first use
val song = groove.analyze(samples, 44_100.0)

song.beats.filter { it.isDownbeat }
song.position(12.5).phase
groove.close()
```

### JavaScript

The default import is the browser build, which runs on the Ant Kernels in WebAssembly. For inference in Node, import the `/native` subpath, which ships prebuilt for linux-x64, linux-arm64 and darwin-arm64.

```js
import { Groove } from "@desert-ant-labs/groove";           // browser
// import { Groove } from "@desert-ant-labs/groove/native"; // server-side Node

const groove = await Groove.load();
const song = await groove.analyze(samples, 44100);

song.position(12.5).phase;
groove.dispose();
```

Every SDK returns the same fields, with times in seconds.

### Beat position

`position(at:)` returns the beat a moment falls in and how far through that beat the moment is, from 0 to 1. Use it to drive anything that runs while the song plays, such as an animation, lights or haptics, without searching the beat list every frame:

```swift
let p = song.position(at: player.currentTime)
let pulse = 1 - p.phase                                  // 1 on the beat, falling to 0
let accent = p.beat == 1 ? 1.5 : 1.0                     // bigger on the downbeat
let size = song.energy.value(at: player.currentTime)     // louder parts move more
```

### Sections

Each section has an index and a group. Sections that sound like the same part of the song share a group, so the second chorus has the first chorus's group. Each section starts on a bar line.

`strength` is how much the music changes at the start of a section, from 0 to 1. To keep only the biggest changes, for example to switch scenes in a video, filter on `strength`:

```swift
let bigMoments = song.sections.filter { $0.strength > 0.7 }
```

## Files

| File | Platforms | Size |
| --- | --- | ---: |
| `ant/groove.antk` | Apple, Android, Linux, Windows, browser and Node | 3.7MB |
| `groove_meta.json` | all | 3KB |
| `mel_filters.f32` | all | 263KB |

On Apple platforms the SDK builds the Core ML program from `ant/groove.antk`. The SDK decodes the audio, mixes it to mono at 22,050Hz and computes the log-mel spectrogram. The SDK then runs the network on 30s windows that overlap by 6s, joins the windows and builds the timeline.

## Results

Every number is a mir_eval F-measure in percent, at the standard tolerance: 70ms for beats and bars, 50ms for drum hits.

### Beats and bars on GTZAN

GTZAN has 999 songs. Bars are scored on the downbeats.

| Model | Beats | Bars |
| --- | ---: | ---: |
| Groove, Core ML on the Apple Neural Engine | 89.9 | 80.4 |

### Drum hits on real recordings

| Set | Songs | Kick | Snare | Hi-hat |
| --- | ---: | ---: | ---: | ---: |
| MDB Drums | 23 | 85.4 | 82.5 | 76.3 |
| ENST-Drums | 64 | 86.4 | 78.6 | 80.4 |

### Section starts

Section starts against annotated section boundaries:

| Set | Songs | Within 0.5s | Within 3s |
| --- | ---: | ---: | ---: |
| Harmonix | 116 | 41.9 | 61.0 |
| SALAMI | 86 | 37.0 | 44.0 |

## Performance

Desert Ant SDK 7.0.3, with the model already open. Core ML on iPhone (median of 5 calls after a warm-up, carried forward unchanged from SDK 7.0.1), Ant Kernels CPU on Android (median of 3 benchmark rounds) and the Linux board (median of 15 calls).

| Device | Input | Time |
| --- | --- | ---: |
| iPhone 18 Pro | A 30s drum loop | 18.7ms |
| iPhone 17 Pro | A 30s drum loop | 19.9ms |
| Nothing Phone (4a) Pro, Snapdragon 7 Gen 4 | 60s of music | 518ms |
| Nothing Phone (3a), Snapdragon 7s Gen 3 | 60s of music | 572ms |
| Arduino VENTUNO Q, Qualcomm QCS8275, Linux | A 30s drum loop | 387ms |

## Limitations

- Bars are less accurate when the tempo drifts. Downbeat F-measure is 73 on JAAH (jazz) and 87 on the Beatles.
- On fast songs, Groove sometimes counts twice as many beats as a listener would and reports double the tempo. If you know the tempo, pass it in `Options`.
- Section starts are cues for a change in the music. On Harmonix, section starts reach F-measure 42 within 0.5s.
- Groove decodes bars of 3 or 4 beats. For another meter, pass `beatsPerBar`.
- About 2 in 100 bars are shorter or longer than the meter, even with `beatsPerBar` set. Groove realigns the bars there after a missed or extra beat.

<!-- model-footer:start -->
## License

[Desert Ant Labs Source-Available License](https://license.desertant.com/). Free for most
apps, and a commercial license is required at scale. Full terms are at the link.
Licensing: <licensing@desertant.com>.

## Citation

```bibtex
@software{groove_2026,
  title  = {Groove: On-device music analysis: beats, bars, tempo, drum hits, sections and energy},
  author = {Desert Ant Labs},
  year   = {2026},
  url    = {https://huggingface.co/desert-ant-labs/groove},
}
```

---

© 2026 Desert Ant Labs · <https://desertant.com>
<!-- model-footer:end -->
