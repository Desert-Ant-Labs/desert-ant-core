<!-- model:start -->
# Clips

Create short videos and highlight clips.

Short clips and highlights from talking video and audio: podcasts, interviews, meetings. On-device.

| | |
| --- | --- |
| **Platforms** | iOS, macOS, tvOS, visionOS, Android, Linux, Windows |
| **Weights** | [v0.2.1](https://huggingface.co/desert-ant-labs/clips/tree/v0.2.1) |
<!-- model:end -->

Pass Clips a transcript and get the moments worth cutting into short videos, ranked best first and never overlapping. Clips works on podcasts, interviews and meetings, and nothing is uploaded, so clipping a back catalog costs the same as clipping one video.

Clips stores both functions in one 297MB Ant Kernels file. On Apple platforms the Swift SDK builds a Core ML package from that file.

Clips carry no title. To write one for each clip, pair Clips with [Title](title.md).

<!-- model-install:start -->
## Install

**Swift** ([requirements](../../README.md#swift))

```swift
.package(url: "https://github.com/Desert-Ant-Labs/desert-ant-core.git", from: "7.1.1")
```

Then add the `Clips` product to your target.

**Kotlin** ([requirements](../../README.md#android))

```kotlin
implementation(platform("ai.desertant:bom:7.1.1"))
implementation("ai.desertant:clips")
```
<!-- model-install:end -->

## Usage

Pass a transcript as one sentence per element, in spoken order. Clips returns the best moments that don't overlap, ranked, so you can cut them into short videos.

### Swift

```swift
import Clips

let clips = Clips()
let moments = try await clips.clips(in: sentences)      // [Clip], best first

for clip in moments {
    print(clip.text, clip.score)
    print(clip.sentenceIDs)                             // which sentences the clip spans
    print(clip.estimatedDurationSec, clip.percentile)
}
```

For a transcript under three sentences, Clips returns `[]`.

`limit` sets the most clips Clips returns, and also how much work Clips does. Clips builds candidate clips around the `4 × limit` most salient sentences, so a smaller limit means fewer scorer passes. Scorer passes take 60-85% of the runtime:

```swift
let ten = try await clips.clips(in: sentences, limit: 10)   // default is 10
let auto = try await clips.clips(in: sentences, limit: nil) // Clips sets the limit from the duration
```

The result at `limit: 10` is generally not the first ten of the result at `limit: 14`. Clips returns the non-overlapping set of clips with the highest total score, and the best set of ten isn't the best set of fourteen with four removed.

### Kotlin

Call Clips from a coroutine and reuse the instance for multiple transcripts. Close it when you're done. The default limit is 10. Pass `ClipLimit.Fixed(3)` to set a different cap or `ClipLimit.Automatic` to use the estimated transcript duration.

```kotlin
import ai.desertant.clips.ClipLimit
import ai.desertant.clips.Clips

Clips(context).use { clips ->
    clips.clips(sentences, ClipLimit.Fixed(3)).forEach { println(it.text) }
}
```

Loading and selection failures throw `ClipsException`. Use its `kind` to distinguish cases such as unavailable weights and unsupported devices.

### Playback ranges

To play clips from the recording, pass the original timed sentences to each result. Select from those sentences' text in the same order. If your recognizer returns words, group them with `Sentence.sentences(from:)` in Swift or `TimedSentence.fromWords(words)` in Kotlin. Keep the recognizer's original spacing on each word.

```swift
import Transcript

let moments = try await clips.clips(in: timedSentences.map(\.text))
for clip in moments {
    print(clip.ranges(in: timedSentences).map { ($0.start, $0.end) })
}
```

```kotlin
Clips(context).use { clips ->
    for (clip in clips.clips(timedSentences.map { it.text })) {
        println(clip.playbackRanges(timedSentences).map { it.startSeconds to it.endSeconds })
    }
}
```

Playback ranges use up to 150ms of padding at each edge and merge when they touch or overlap. Use `duration(in:)` in Swift or `playbackDuration(timedSentences)` in Kotlin to sum the playable spans.

### Writing titles for the clips

To give each clip a title, pass the clips to [Title](title.md):

```swift
let cards = try await titles.cards(for: moments)   // index-aligned with moments
```

### Loading the model

The SDK downloads the weights from Hugging Face on first use and caches them. See [model downloads and caching](../../README.md#model-downloads-and-caching).

## Maximum video length

Clips has no limit on transcript length. The selector reads sentences in batches of 16, and the scorer scores each candidate clip on its own, so a longer video only takes longer. The longest transcript we've run is an 835-sentence podcast.

## Files

| File | Format | Size | Contents |
|---|---|---:|---|
| `ant/clips.antk` | Ant Kernels, int8 | 297MB | Both functions with shared weights for Apple platforms, Android, Linux and x86_64 Windows |
| `clip_tokenizer.bin` | Unigram tokenizer | 4MB | Tokenizer pieces and scores, in the compact binary the runtimes read |

On Apple platforms, the SDK builds one Core ML program with two functions that share weights. The `select` function takes `ids`, `mask` and `disc` and returns `saliency`, `start_p` and `end_p`. The `score` function takes `ids` and `mask` and returns `score`.

The selector graph is 128 tokens wide, the scorer 256, both at a fixed batch of 16 sentences. A
sentence longer than 64 tokens is truncated before it reaches the selector.

## Thresholds

`Clip.score` runs 1 to 5 and is not calibrated between videos. Threshold on `percentile` instead.
An absolute cut at 0.65 returns nothing on 21% of videos, and at 0.75 on half of them. Per-video
95th percentiles range from 0.33 to 0.95.

| percentile cut | clips per video | share of the video covered | use |
|---|---:|---:|---|
| 0.8 | 5.0 | 17% | highlights |
| 0.3 | 32.1 | 74% | auto edit |

## Performance

Desert Ant SDK 7.0.3, with the model already open. Core ML on iPhone (median of 5 calls after a warm-up, carried forward unchanged from SDK 7.0.1), Ant Kernels CPU on the Linux board (median of 15 calls).

| Device | Input | Time |
| --- | --- | ---: |
| iPhone 18 Pro | 12 sentences from 60s of speech | 355ms |
| iPhone 17 Pro | 12 sentences from 60s of speech | 420ms |
| Arduino VENTUNO Q, Qualcomm QCS8275, Linux | 12 sentences from 60s of speech | 4.34s |

On a Galaxy S25 running Android API 37, Clips selected up to 10 clips from 120 sentences. Each row is one run in a fresh test app process. Peak RSS covers model preparation and selection.

| Model files at startup | Prepare model | Select clips | Peak process RSS |
| --- | ---: | ---: | ---: |
| Downloaded on first use | 56s | 48s | 394MiB |
| Cached on disk | 86ms | 51s | 388MiB |

## Limitations

- **Clip edges are the weak spot.** A clip can open on a pronoun whose referent was in the
  sentence before it, fuse two topics into one, cut before the payoff lands, or swallow a sponsor
  read.
- **Short videos return few clips.** A two minute transcript comes back with fewer clips than a
  server-side editor would cut, and a transcript under three sentences returns none.
- **The clip limit is a cap, not a quota.** Asking for 10 doesn't mean receiving 10.
- **Selection is sensitive to small score changes.** Candidate spans around one moment score very
  close together, so a different runtime, compute unit or quantization returns a different but
  comparable set.
- **Non-Latin scripts are under-tested.** Our evaluation corpus is overwhelmingly Latin script.
- **Duration is a soft prior.** A clip can come back shorter or longer than a typical Short.
- **Memory depends on the workload.** A lower clip limit reduces the number of candidate spans scored.

## Requirements

On Apple platforms, the Core ML package is specification version 9, so it requires iOS 18, macOS 15, tvOS 18, visionOS 2 or watchOS 11. On Linux and x86_64 Windows, Clips runs on the Ant Kernels and reports `ClipError.unsupported` when the runtime can't run on the device. Clips doesn't run on arm64 Windows.

On Android, Clips runs on the CPU through the Ant Kernels on arm64-v8a and x86_64.

<!-- model-footer:start -->
## License

[Desert Ant Labs Source-Available License](https://license.desertant.com/). Free for most
apps, and a commercial license is required at scale. Full terms are at the link.
Licensing: <licensing@desertant.com>.

Third-party notices for the weights: [`THIRD_PARTY_NOTICES.md`](https://huggingface.co/desert-ant-labs/clips/blob/main/THIRD_PARTY_NOTICES.md).

## Citation

```bibtex
@software{clips_2026,
  title  = {Clips: Short clips and highlights from talking video and audio: podcasts, interviews, meetings. On-device},
  author = {Desert Ant Labs},
  year   = {2026},
  url    = {https://huggingface.co/desert-ant-labs/clips},
}
```

---

© 2026 Desert Ant Labs · <https://desertant.com>
<!-- model-footer:end -->
