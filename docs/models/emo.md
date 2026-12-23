<!-- model:start -->
# Emo

Suggest emoji faster than you can type.

Multilingual on-device emoji suggestion.

| | |
| --- | --- |
| **Platforms** | iOS, macOS, tvOS, visionOS, Android, Linux, Windows, Browser, Node |
| **Languages** | 22 |
| **Weights** | [v0.8.0](https://huggingface.co/desert-ant-labs/emo/tree/v0.8.0) |
| **Demo** | https://desertant.com/models/emo/ |
<!-- model:end -->

Type a word or a sentence and get the emoji that fits. Emo is tuned for to-dos, calendar entries, notes, and message drafts across **22 languages** (including CJK, Arabic, Thai, Hindi, and more). The model and tokenizer together take about **11MB** to download.
 > `"Dentist appointment"` → 🦷 · `"réserver un vol pour Tokyo"` → ✈️ · `"犬の散歩"` → 🐕 · `"จองโรงแรม"` → 🏨

<!-- model-install:start -->
## Install

**Swift** ([requirements](../../README.md#swift))

```swift
.package(url: "https://github.com/Desert-Ant-Labs/desert-ant-core.git", from: "7.1.0")
```

Then add the `Emo` product to your target.

**Kotlin** ([requirements](../../README.md#android))

```kotlin
implementation(platform("ai.desertant:bom:7.1.0"))
implementation("ai.desertant:emo")
```

**JavaScript** ([requirements](../../README.md#javascript-and-typescript))

```bash
npm i @desert-ant-labs/emo
```
<!-- model-install:end -->

## Usage

Create one `Emo` instance and reuse it. Creating the instance is cheap and doesn't block. The SDK loads the model on first use, or earlier if you call `download`.

### Swift

```swift
import Emo

let emo = Emo()
let suggestions = try await emo.suggestions(for: "Pay my bills")
// [EmoSuggestion(emoji: "💰", confidence: ...), ...]

let toned = try await emo.suggestions(for: "go for a run", limit: 1, skinTone: .medium)
// 🏃🏽
```

### Kotlin

`suggestions` and `download` are suspending functions. An `Emo` holds native resources, so close it when you're done, or let `use { }` close it.

```kotlin
import ai.desertant.emo.Emo
import ai.desertant.emo.EmojiSkinTone

Emo(context).use { emo ->
    val suggestions = emo.suggestions("Pay my bills")               // List<EmoSuggestion>
    val toned = emo.suggestions("go for a run", limit = 1, skinTone = EmojiSkinTone.MEDIUM)
}
```

### JavaScript

The default import is the browser build, which runs on the Ant Kernels in WebAssembly. For inference in Node, import the `/native` subpath, which ships prebuilt for linux-x64, linux-arm64 and darwin-arm64.

```ts
import { Emo } from "@desert-ant-labs/emo";           // browser
// import { Emo } from "@desert-ant-labs/emo/native"; // server-side Node

const emo = await Emo.load();                                // downloads and caches on first use
const suggestions = await emo.suggestions("Pay my bills");   // [{ emoji, confidence }, ...]
emo.dispose();
```

### Loading the model

The SDK downloads the weights from Hugging Face on first use and caches them. To download the weights earlier, for example during onboarding, or to ship them yourself, see [model downloads and caching](../../README.md#model-downloads-and-caching).

```swift
let emo = Emo()
if !emo.isDownloaded() {
    try await emo.download { fraction in print("\(Int(fraction * 100))%") }
}

let offline = Emo(directory: myModelDirectory)   // uses the files as they are, downloads nothing
```

## Files

| File | Format | Size | Contents |
|---|---|---:|---|
| `ant/emo.antk` | Ant Kernels (int8) | 10.3MB | The Swift SDK builds the Core ML model from this file. Android, Linux, Windows and native Node run it on the Ant Kernels |
| `emo_tokenizer.bin` | Unigram tokenizer | 0.75MB | Tokenizer the runtime needs |
| `emo_meta.json` | JSON | tiny | Emoji labels and runtime config |

## Inputs and outputs

Pass a plain text string. Emo works best on short text that states an intent, like "Pay my bills". Emo gives each of the 812 emoji in its vocabulary a probability. Show the top suggestion, or the top few.

## Languages

English, Spanish, Portuguese, French, German, Italian, Dutch, Russian, Polish, Turkish, Arabic, Chinese (Simplified and Traditional), Japanese, Korean, Hindi, Indonesian, Thai, Vietnamese, Ukrainian, Swedish, Danish, Czech.

## Performance

Desert Ant SDK 7.0.3, with the model already open. Core ML on iPhone (median of 5 calls after a warm-up, carried forward unchanged from SDK 7.0.1), Ant Kernels CPU on Android (median of 3 benchmark rounds) and the Linux board (median of 15 calls).

| Device | Input | Time |
| --- | --- | ---: |
| iPhone 18 Pro | A three-word phrase | 0.71ms |
| iPhone 17 Pro | A three-word phrase | 0.46ms |
| Nothing Phone (4a) Pro, Snapdragon 7 Gen 4 | A sample text | 6.71ms |
| Nothing Phone (3a), Snapdragon 7s Gen 3 | A sample text | 7.17ms |
| Arduino VENTUNO Q, Qualcomm QCS8275, Linux | A three-word phrase | 1.53ms |

## Limitations

- Emo is tuned for short text that states an intent. Longer text gets noisier suggestions.
- Emoji meanings are imprecise. Expect near-ties between the top suggestions.
- Quality varies by language. Emo is somewhat weaker on the lower-resource languages in the set.

<!-- model-footer:start -->
## License

[Desert Ant Labs Source-Available License](https://license.desertant.com/). Free for most
apps, and a commercial license is required at scale. Full terms are at the link.
Licensing: <licensing@desertant.com>.

Third-party notices for the weights: [`THIRD_PARTY_NOTICES.md`](https://huggingface.co/desert-ant-labs/emo/blob/main/THIRD_PARTY_NOTICES.md).

## Citation

```bibtex
@software{emo_2026,
  title  = {Emo: Multilingual on-device emoji suggestion},
  author = {Desert Ant Labs},
  year   = {2026},
  url    = {https://huggingface.co/desert-ant-labs/emo},
}
```

---

© 2026 Desert Ant Labs · <https://desertant.com>
<!-- model-footer:end -->
