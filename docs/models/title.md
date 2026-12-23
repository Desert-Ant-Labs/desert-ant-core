<!-- model:start -->
# Title

Suggest a title and description for any text.

On-device titles and descriptions: a short factual title and a one- to two-sentence description for any passage of text.

| | |
| --- | --- |
| **Platforms** | iOS, macOS, tvOS, visionOS, Android, Linux, Windows |
| **Weights** | [v0.4.0](https://huggingface.co/desert-ant-labs/title/tree/v0.4.0) |
<!-- model:end -->

Get a title and a one or two sentence description for any passage of text, on device.

Title is fine-tuned on transcript clips, but it works on any prose. The register is deliberately plain, with no emoji, no hashtags and no clickbait, and a description identifies *this* passage rather than its topic.

<!-- model-install:start -->
## Install

**Swift** ([requirements](../../README.md#swift))

```swift
.package(url: "https://github.com/Desert-Ant-Labs/desert-ant-core.git", from: "7.1.1")
```

Then add the `Title` product to your target.

**Kotlin** ([requirements](../../README.md#android))

```kotlin
implementation(platform("ai.desertant:bom:7.1.1"))
implementation("ai.desertant:title")
```
<!-- model-install:end -->

## Usage

Title runs on the Ant Kernels on every platform. On Apple platforms, Title writes on the GPU through Metal on M1, A14 and later chips from macOS 15 and iOS 18, and on the CPU everywhere else, the simulator included. On Android, Linux and Windows (x86_64), Title runs on the CPU, with nothing standing in for the Ant Kernels: a device they can't run on, such as an x86_64 CPU without AVX2, gets `TitleError.unsupported`. Create one `Titles` and reuse it to keep the model loaded. Title reads 2,048 tokens, the prompt and its reply together, and cuts a longer passage to fit.

### Kotlin

The first call downloads the model to your app's cache. Call `download()` to fetch and load it ahead of time. To use files you supply, pass a `directory` that contains `ant/title.antk`.

```kotlin
import ai.desertant.title.Titles

Titles(context).use { titles ->
    val card = titles.describe(text)
    println(card.title)
    println(card.description)
}
```

`describe()` runs off the main thread. Each call starts with a fresh generation session. Android limits each reply to 96 tokens and shortens long passages to fit the 2,048-token context.

### Swift

Download `ant/title.antk` from Hugging Face and pass the folder that holds `ant/` to the initializer. Apple platforms, Linux and Windows use the same file.

```swift
import Title

let titles = try await Titles(directory: modelFolder)
let card = try await titles.describe(text)

card.title          // "Filming a two-person podcast on iPhone"
card.description    // one or two sentences
card.isEmpty        // true when the model returned neither
```

On unusual input, Title can keep generating without end. `maxTokens` caps each run, at 96 tokens by default:

```swift
let titles = try await Titles(directory: modelFolder, maxTokens: 96)
```

On iOS, call `suspend()` before your app enters the background and `resume()` when it returns. iOS refuses GPU work in the background, so Title writes cards on the CPU between the two calls.

### In the browser

`@desert-ant-labs/ant-web` runs Title in a Web Worker on the same Ant Kernels, built for WebAssembly. The first load downloads `ant/title.antk` (247MB), checks its sha256 and keeps it in the browser's private storage. Later loads read the file from there.

```js
import { Titles } from "@desert-ant-labs/ant-web/title";

const titles = await Titles.load({ modelBaseUrl: "/models/title/" });
const card = await titles.describe(text);
card.title         // "Filming a two-person podcast on iPhone"
card.description   // one or two sentences
titles.dispose();
```

Serve the page with `Cross-Origin-Opener-Policy: same-origin` and `Cross-Origin-Embedder-Policy: require-corp`. With both headers, the kernels run on up to 16 threads on a desktop and 4 on a phone. Without them, Title runs on one thread. Browsers with relaxed SIMD, such as current Chrome and Safari, get the fast build. Other browsers fall back to plain SIMD, writing the same cards in a median 6.09s against 0.54s per card over 19 public passages on an M3 Ultra. For the same passage, Title in the browser writes the same tokens as the native CPU kernels, with the same 2,048-token context.

### With Clips

To give each clip a title and a description, pass the clips to Title. `cards(for:)` returns the cards in the same order as the clips.

```swift
let cards = try await titles.cards(for: moments)   // index-aligned with moments
let card = try await titles.card(for: moments[0])
```

`cards(for:)` writes one card at a time. One generation already keeps the GPU or every CPU core busy, so parallel generations aren't faster. On a phone, parallel generations also add heat, and the phone throttles partway through a long video.

### Other kinds of text

We fine-tuned Title on transcript clips. Title also writes accurate cards for news paragraphs, product descriptions and emails. Title can still get details wrong on general prose.

## Files

Every platform uses `ant/title.antk`, which contains the 4-bit model, tokenizer, and stop token. The Ant Kernels map the file and run it on the CPU. On Apple platforms, Metal runs the same file on the GPU.

## The prompt

The SDK asks Title for a factual title and description in the language of the passage and parses the reply for you. The expected reply has two labeled lines:

```
TITLE: <3-8 words, no final punctuation>
DESC: <1-2 sentences>
```

The model sometimes drifts off this format, so parse the reply tolerantly. When the reply has no labels, the SDK takes the first line as the title. When the SDK finds neither a title nor a description, `card.isEmpty` is true.

## Performance

Desert Ant SDK 7.0.3, with the model already open. Ant Kernels CPU on Android (median of 3 benchmark rounds) and Linux machines (median of 15 calls).

| Device | Input | Time |
| --- | --- | ---: |
| AMD Ryzen 9 9950X3D, Linux CPU | A 1,034-character transcript | 246ms |
| AMD Ryzen 9 8945HS, Linux CPU | A 1,034-character transcript | 378ms |
| Nothing Phone (4a) Pro, Snapdragon 7 Gen 4 | A passage of a talk transcript | 659ms |
| Nothing Phone (3a), Snapdragon 7s Gen 3 | A passage of a talk transcript | 1.04s |
| Arduino VENTUNO Q, Qualcomm QCS8275, Linux | A 1,034-character transcript | 1.49s |
| Raspberry Pi 5, 8GB, Linux | A 1,034-character transcript | 2.34s |
| Raspberry Pi 4, Linux | A 1,034-character transcript | 7.58s |

## Limitations

- Title sometimes opens a description with a stock phrase that its instruction forbids. Read each card before it reaches a user.
- Title can get details wrong on general prose. It's most accurate on transcript clips, news paragraphs, product descriptions and emails.
- On unusual input, Title can keep generating until it hits the reply token cap. Swift apps can set that cap with `maxTokens`.
- Title is built and checked for Latin-script text. On validation passages, with the SDK's prompt, 98.9% of 276 Latin-script cards had both fields and stopped within the token cap, all 170 passages of 1,200 characters or fewer among them, and none came back empty or in another script. Only 7.3% of 193 non-Latin-script cards did: non-Latin replies often run to the cap.

## Built on

- [`ibm-granite/granite-4.0-350m`](https://huggingface.co/ibm-granite/granite-4.0-350m): the base model we fine-tuned Title from.

<!-- model-footer:start -->
## License

[Desert Ant Labs Source-Available License](https://license.desertant.com/). Free for most
apps, and a commercial license is required at scale. Full terms are at the link.
Licensing: <licensing@desertant.com>.

Third-party notices for the weights: [`THIRD_PARTY_NOTICES.md`](https://huggingface.co/desert-ant-labs/title/blob/main/THIRD_PARTY_NOTICES.md).

## Citation

```bibtex
@software{title_2026,
  title  = {Title: On-device titles and descriptions: a short factual title and a one- to two-sentence description for any passage of text},
  author = {Desert Ant Labs},
  year   = {2026},
  url    = {https://huggingface.co/desert-ant-labs/title},
}
```

---

© 2026 Desert Ant Labs · <https://desertant.com>
<!-- model-footer:end -->
