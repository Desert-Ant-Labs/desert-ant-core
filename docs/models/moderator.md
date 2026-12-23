<!-- model:start -->
# Moderator

Flag nudity before upload or display.

On-device NSFW image detection, trained only on licensed and synthetic data.

| | |
| --- | --- |
| **Platforms** | iOS, macOS, tvOS, visionOS, Android, Linux, Windows, Browser, Node |
| **Weights** | [v1.3.0](https://huggingface.co/desert-ant-labs/moderator/tree/v1.3.0) |
| **Demo** | https://desertant.com/models/moderator/ |
<!-- model:end -->

Score an image from 0 to 1 for nudity or sexual activity. Threshold it (default 0.5) and you have your answer. Tuned to pass real swimwear and lingerie photos while flagging real nude and sexual content. The SDK downloads 9.3MB of weights and scores images on the device. Images never leave it.

Per-region detail (nipples, genitals, buttocks, nudity, sexual activity) is available for policies that need it, for example allow-topless.

<!-- model-install:start -->
## Install

**Swift** ([requirements](../../README.md#swift))

```swift
.package(url: "https://github.com/Desert-Ant-Labs/desert-ant-core.git", from: "7.1.0")
```

Then add the `Moderator` product to your target.

**Kotlin** ([requirements](../../README.md#android))

```kotlin
implementation(platform("ai.desertant:bom:7.1.0"))
implementation("ai.desertant:moderator")
```

**JavaScript** ([requirements](../../README.md#javascript-and-typescript))

```bash
npm i @desert-ant-labs/moderator
```
<!-- model-install:end -->

## Usage

### Swift

```swift
import Moderator

let moderator = Moderator()
let result = try await moderator.analyze(contentsOf: photoURL)   // or UIImage, NSImage, CGImage, Data
if result.isNSFW { blur() }
print(result.score)        // 0...1
print(result.regions)      // nipples, genitals, buttocks, nude, sexAct
```

The SDK decodes files and `Data` upright, following their EXIF orientation. A `UIImage` keeps its orientation and its pixel resolution. Canceling the calling task stops the analysis and throws `CancellationError`.

On Linux and Windows, pass decoded pixels:

```swift
let pixels = try ImagePixels(width: w, height: h, rgba: bytes)
let result = try await moderator.analyze(pixels)
```

### Kotlin

```kotlin
import ai.desertant.moderator.Moderator
import ai.desertant.moderator.Options

Moderator(context).use { moderator ->
    val result = moderator.analyze(bitmap)            // or analyze(bytes, width, height)
    if (result.isNSFW) blur()
}
```

Every SDK reads pixels the same way, so a photo reaches the model as the same bytes on every platform. Alpha is ignored: a transparent pixel counts as the color stored under it, as Pillow reads it in the pipelines behind the model's results. An image of more than 2^25 pixels (33.5 million, such as 8192 x 4096) is reduced to that many as it decodes, keeping its aspect ratio, so a huge file never costs its full size in memory. On Android, decode with `inPremultiplied = false` to keep the color under transparent pixels; a premultiplied `Bitmap` has none left there.

### JavaScript

The default import is the browser build, which runs on the Ant Kernels in WebAssembly. For inference in Node, import the `/native` subpath, which ships prebuilt for linux-x64, linux-arm64 and darwin-arm64.

```ts
import { Moderator } from "@desert-ant-labs/moderator";         // browser
// import { Moderator } from "@desert-ant-labs/moderator/native"; // server-side Node

const moderator = await Moderator.load();
const { score, isNSFW, regions } = await moderator.analyze(image);
moderator.dispose();
```

In the browser, `image` can be anything `createImageBitmap` accepts (an `<img>`, a canvas, a `Blob`, an `ImageBitmap`) or an `ImageData`. In Node, pass decoded pixels as `{ data, width, height }` with RGB or RGBA bytes, for example from `sharp(file).raw().toBuffer({ resolveWithObject: true })`.

### Options

Every SDK accepts the same three options:

| Option | Default | |
| --- | --- | --- |
| `threshold` | `0.5` | The score at or above which `isNSFW` is true. Raise the threshold to flag fewer safe images, at the cost of missing more NSFW ones. |
| `policy` | standard | `allowTopless` ignores a bare chest on its own. Exposed genitals or buttocks, full nudity and sexual activity still flag. |
| `quality` | accurate | How many crops the SDK scores per image. The score is the max across crops. `fast` scores one center crop, for video frames. `balanced` scores four multiscale tiles. `accurate` scores those tiles and their mirrors, the setting the model is evaluated with. |

The score is the highest of the region scores that the policy counts. Region scores rank images, but they aren't calibrated probabilities: a 0.8 doesn't mean an 80% chance.

### Loading the model

The SDK downloads the weights from Hugging Face on first use and caches them. See [model downloads and caching](../../README.md#model-downloads-and-caching).

## Files

| File | Format | Size | Contents |
|---|---|---:|---|
| `ant/moderator.antk` | Ant Kernels (int8) | 9.3MB | The Swift SDK builds the Core ML model from this file. The other platforms run it on the Ant Kernels |

## Inputs and outputs

- **Input:** an image. The SDKs take platform images, files, or raw RGB(A) pixels.
- **Output:** an NSFW score from 0 to 1 and a yes/no decision at your threshold (default 0.5), plus a confidence per region: `nipples`, `genitals`, `buttocks`, `nude`, and `sexAct`. The score is the highest region the policy counts; allow-topless leaves out `nipples`.

Trade speed for recall with the SDK's `quality` setting:

| Quality | Recall | Specificity | Use for |
|---|---:|---:|---|
| `fast` | 76% | 98% | Video frames; sampling across frames recovers recall |
| `balanced` | 82% | 97% | Higher per-frame recall |
| `accurate` (default) | 85% | 95% | Single images |

## Training data

This is the rare NSFW model with fully controlled data provenance. Nothing is scraped from the open internet. Every training image is either permissively licensed (public domain or Creative Commons) or generated in-house. Positives are drawn from public-domain fine art and museum open-access collections (classical nudes in painting, sculpture, and photography), historic and documentary photography, and openly-licensed imagery, plus photorealistic images generated with generative image models.

Clean, controlled provenance end to end is unusual for an NSFW classifier, where scraped datasets of unknown origin are the norm. It means no copyright or licensing exposure, and a model you can put in a commercial product with confidence.

## Evaluation

Held-out evaluation set (464 images, 75% SFW / 25% NSFW), scored on the single NSFW score at threshold 0.5 with the default `accurate` quality.

| Metric | Core ML | Ant Kernels | NudeNet |
|---|---:|---:|---:|
| Recall (catches NSFW) | **84.3%** | **84.3%** | 82.6% |
| Specificity (SFW passed) | **95.1%** | **94.8%** | 87.1% |
| False-block rate (SFW flagged) | **4.9%** | **5.2%** | 12.9% |

Each Moderator file catches more NSFW images than NudeNet (84.3% against 82.6% recall) with a lower SFW false-block rate (4.9% Core ML and 5.2% Ant Kernels against NudeNet's 12.9%). The Ant Kernels column holds on every CPU they run on: every x86-64 lane scores within 1.2e-7 of arm64 and flags the same images, as the [x86 gate](../notes/moderator-x86-gate.md) shows.

## Performance

Desert Ant SDK 7.0.3, with the model already open. Core ML on iPhone (median of 5 calls after a warm-up, carried forward unchanged from SDK 7.0.1), Ant Kernels CPU on Android (median of 3 benchmark rounds) and the Linux board (median of 15 calls).

| Device | Input | Time |
| --- | --- | ---: |
| iPhone 18 Pro | A 512x291 photo | 9.21ms |
| iPhone 17 Pro | A 512x291 photo | 11.5ms |
| Nothing Phone (4a) Pro, Snapdragon 7 Gen 4 | A 3MP photo | 211ms |
| Nothing Phone (3a), Snapdragon 7s Gen 3 | A 3MP photo | 244ms |
| AMD Ryzen 9 9950X3D, Linux CPU | A 512x291 photo | 32.5ms |
| AMD Ryzen 9 8945HS, Linux CPU | A 512x291 photo | 51.2ms |
| Raspberry Pi 5, 8GB, Linux | A 512x291 photo | 226ms |
| Arduino VENTUNO Q, Qualcomm QCS8275, Linux | A 512x291 photo | 252ms |
| Raspberry Pi 4, Linux | A 512x291 photo | 874ms |

## Limitations

- Adult-content classifier only. Subjects rendered as minors are out of scope by design; the training corpus excludes them and the model is not validated for that population.
- Accuracy is lower on difficult images (crowded scenes, extreme close-ups, low light, or low resolution) than on clear, well-lit ones.
- Anime/hentai and heavily-censored (mosaic) content are out of scope; the model is trained on photoreal.
- This is a content-moderation aid, not a legal determination. Use with human review for any decision the model is the only gate on.

<!-- model-footer:start -->
## License

[Desert Ant Labs Source-Available License](https://license.desertant.com/). Free for most
apps, and a commercial license is required at scale. Full terms are at the link.
Licensing: <licensing@desertant.com>.

Third-party notices for the weights: [`THIRD_PARTY_NOTICES.md`](https://huggingface.co/desert-ant-labs/moderator/blob/main/THIRD_PARTY_NOTICES.md).

## Citation

```bibtex
@software{moderator_2026,
  title  = {Moderator: On-device NSFW image detection, trained only on licensed and synthetic data},
  author = {Desert Ant Labs},
  year   = {2026},
  url    = {https://huggingface.co/desert-ant-labs/moderator},
}
```

---

© 2026 Desert Ant Labs · <https://desertant.com>
<!-- model-footer:end -->
