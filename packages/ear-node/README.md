# @desert-ant-labs/ear

On-device spoken language identification for JavaScript. Takes a recording and
names the language it is in, so an app can pick the right recognizer before it
starts transcribing. Everything runs locally, so the audio never leaves the
device or browser.

The package has two entries with the same `Ear` API:

- `@desert-ant-labs/ear`, the default entry, runs Ear in the browser on the Ant Kernels (`@desert-ant-labs/ant-web`). The entry has no native dependencies, so you can import it in code that Next.js, Remix, SvelteKit and Nuxt also render on the server. In plain Node, `Ear.load()` throws an error that points to `/native`.
- `@desert-ant-labs/ear/native` runs Ear in Node on a prebuilt native core: Core ML on macOS and the Ant Kernels on Linux. Import it only from server code, such as an API route, a server action or a script.

```bash
npm i @desert-ant-labs/ear
```

## Use

```js
import { Ear } from "@desert-ant-labs/ear";          // browser
// import { Ear } from "@desert-ant-labs/ear/native"; // Node

const ear = await Ear.load();                        // downloads once, then cached
const detection = await ear.identify(samples, 16000);

detection.language      // "pt"
detection.confidence    // 0.98
detection.isReliable    // true

ear.dispose();
```

`samples` is mono `Float32Array` at any rate; audio is resampled, and 16 kHz
avoids the conversion.

## Branch on `isReliable`, not on `confidence`

```js
if (detection.isReliable) {
  transcribeWith(detection.language);
} else {
  askTheUser();            // or fall back to a general recognizer
}
```

`isReliable` is false when the top two candidates are too close to separate, and
false for the Nordic languages, which the model confuses with each other
confidently rather than uncertainly - so their probability does not reveal the
problem and a threshold on `confidence` cannot catch it. The flag is decided in
the model and crosses the boundary as a number, so every SDK reads the same
verdict.

The threshold behind it was set by sweeping it against 162 recordings: of the
answers above it, 98.5% route correctly, and on files in a language the primary
recognizer supports, 100% do.

## What it listens to

A file handed to a transcriber is not speech end to end, so `Ear` does not
listen to it end to end either. It ranks candidate windows by how much of their
loudness varies at syllable rate - speech rises and falls three to six times a
second and has gaps between words, music sustains, silence does not vary at all
- and listens to the three most speech-like.

Pass `windows` to change how many:

```js
await ear.identify(samples, 16000, { windows: 5 });
```

## Limits

- **Speech mixed under louder music** is read correctly about 60% of the time.
  Choosing better windows does not help; the model cannot read it.
- **Nordic languages** are not distinguished reliably, and `isReliable` is false
  for all of them rather than reporting one confidently.
- **Recordings shorter than thirty seconds** get a single window, so there is
  nothing to average and the answer is less certain than the number suggests.
- Multilingual recordings are reported as whichever language the chosen windows
  contain, not as a mixture.

<!-- license:start -->
## License

[Desert Ant Labs Source-Available License](https://license.desertant.com/). Free for most
apps, and a commercial license is required at scale. Full terms are at the link.
Licensing: <licensing@desertant.com>.

Third-party notices for the SDK: [`THIRD_PARTY_NOTICES.md`](https://github.com/Desert-Ant-Labs/desert-ant-core/blob/main/THIRD_PARTY_NOTICES.md).

Third-party notices for the weights: [`THIRD_PARTY_NOTICES.md`](https://huggingface.co/desert-ant-labs/ear/blob/main/THIRD_PARTY_NOTICES.md).
<!-- license:end -->
