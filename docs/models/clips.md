<!-- model:start -->
# Clips

Create short videos and highlight clips.

Short clips and highlights from talking video and audio: podcasts, interviews, meetings. On-device.

| | |
| --- | --- |
| **Platforms** | iOS, macOS, tvOS, visionOS, Linux, Windows |
| **Weights** | [v0.2.1](https://huggingface.co/desert-ant-labs/clips/tree/v0.2.1) |
<!-- model:end -->

Pass Clips a transcript and get the moments worth cutting into short videos, ranked best first and never overlapping. Clips works on podcasts, interviews and meetings, and nothing is uploaded, so clipping a back catalog costs the same as clipping one video.

Clips stores both functions in one 297MB Ant Kernels file. On Apple platforms the Swift SDK builds a Core ML package from that file.

Clips carry no title. To write one for each clip, pair Clips with [Title](title.md).

<!-- model-install:start -->
## Install

**Swift** ([requirements](../../README.md#swift))

```swift
.package(url: "https://github.com/Desert-Ant-Labs/desert-ant-core.git", from: "7.0.3")
```

Then add the `Clips` product to your target.
<!-- model-install:end -->

## Usage

Pass a transcript as one sentence per element, in spoken order. Clips returns the best moments that don't overlap, ranked, so you can cut them into short videos.

### Swift

```swift
import Clips

let clips = Clips()
let moments = try await clips.clips(in: sentences)      // [Clip], best first

for clip in moments {
    print(clip.text, clip.start, clip.end, clip.score)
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
| `ant/clips.antk` | Ant Kernels, int8 | 297MB | Both functions with shared weights for Apple platforms, Linux and x86_64 Windows |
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

Measured December 2026 on SDK 7.0.1, with the model already open. Core ML on iPhone (median of 5 calls after a warm-up), CPU kernels v0.1.2 on the board (median of 15 calls).

| Device | Input | Time |
| --- | --- | ---: |
| iPhone 18 Pro | 12 sentences from 60s of speech | 355ms |
| iPhone 17 Pro | 12 sentences from 60s of speech | 420ms |
| Arduino VENTUNO Q, Qualcomm QCS8275, Linux | 12 sentences from 60s of speech | 4.34s |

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
- **Android needs headroom.** The shipped int8 weight-only build peaks at 2136MB resident,
  measured on 6,395 real candidate spans. That fits a high-end phone and not a mid-range one,
  which is why there is no Android SDK yet rather than any limit in the artifact.

## Requirements

On Apple platforms, the Core ML package is specification version 9, so it requires iOS 18, macOS 15, tvOS 18, visionOS 2 or watchOS 11. On Linux and x86_64 Windows, the SDK runs the Ant Kernels file, with nothing standing in for it: a device the Ant Kernels can't run on gets `ClipError.unsupported`. Clips doesn't run on arm64 Windows. There is no Android SDK yet: see Limitations.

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
