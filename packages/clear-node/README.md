# @desert-ant-labs/clear

On-device speech enhancement for JavaScript, in the browser and in Node. Clear removes noise and room echo from a mono recording (a laptop mic, an untreated room, traffic) with a fine-tuned [DeepFilterNet 3][dfn], then normalizes the loudness to a delivery target, at 48kHz. The audio never leaves the device.

[dfn]: https://github.com/Rikorose/DeepFilterNet

The package has two entries with the same `Clear` API:

- `@desert-ant-labs/clear`, the default entry, runs Clear in the browser on the Ant Kernels (`@desert-ant-labs/ant-web`). The entry has no native dependencies, so you can import it in code that Next.js, Remix, SvelteKit and Nuxt also render on the server. In plain Node, `Clear.load()` throws an error that points to `/native`.
- `@desert-ant-labs/clear/native` runs Clear in Node on a prebuilt native core: Core ML on macOS and the Ant Kernels on Linux. Import it only from server code, such as an API route, a server action or a script.

```bash
npm i @desert-ant-labs/clear
```

## Usage

```ts
import { Clear } from "@desert-ant-labs/clear"; // or "@desert-ant-labs/clear/native" on a server

const clear = await Clear.load();          // downloads and caches on first use
const result = await clear.enhance(samples, 48_000);

result.samples;                // Float32Array, 48 kHz mono, whatever went in
result.measuredLUFS;           // integrated loudness of the input
result.measuredTruePeakDBFS;   // true peak of the output, after limiting
result.realtimeFactor;         // above 1 is faster than real time

clear.dispose();
```

Input can be a `Float32Array` or a plain array of numbers, at any sample rate.

## Channels

The output is **mono by default**, whatever goes in - the model is mono, so
keeping a stereo pair costs an inference pass per channel (about 1.8x a mono
run). Pass one entry per channel *and* ask to keep them:

```ts
const stereo = await clear.enhance([left, right], 48_000, { channelMode: "preserve" });
stereo.channelCount;   // 2
stereo.channels;       // [Float32Array, Float32Array]
stereo.samples;        // the first channel
```

Leaving `channelMode` alone (or setting it to `"mono"`) downmixes before
enhancement, so the model runs once:

```ts
await clear.enhance([left, right], 48_000);   // one channel out, one inference pass
```

Mastering is joint: one loudness gain and one limiter envelope across the
channels, so it never moves the stereo image. `balanceChannelsLUFS` is the
deliberate exception, for a pair whose sides were recorded at different levels:

```ts
await clear.enhance([left, right], 48_000,
                    { channelMode: "preserve", balanceChannelsLUFS: -20 });
```

## Mastering

By default the output is normalized to the Apple Podcasts target (-19 LUFS) with
a -1.5 dBTP ceiling, held by a look-ahead limiter rather than by turning the
whole file down to fit its loudest transient.

```ts
await clear.enhance(samples, 48_000, { targetLUFS: "spotify" });   // -14 LUFS
await clear.enhance(samples, 48_000, { targetLUFS: -23 });         // an explicit target
await clear.enhance(samples, 48_000, { targetLUFS: null });        // skip mastering
```

`LOUDNESS_PRESETS` carries the published platform targets (`applePodcasts`,
`spotify`, `youtube`, `broadcast`). Two more knobs are available:
`peakCeilingDBFS` (default -1.5) and `maxGainDB` (default 9), which bounds how
far a very quiet input is lifted so the model's noise floor does not come up
with it.

`strength` blends the enhanced signal against the original, for when full
denoising sounds too processed:

```ts
await clear.enhance(samples, 48_000, { strength: 0.7 });
```

`outputSampleRate` sets the delivery rate. The model always runs at 48 kHz and
the result is resampled on the way out, so the meter and the limiter still see
the rate their constants are derived for:

```ts
await clear.enhance(samples, 48_000, { outputSampleRate: 44_100 });
```

## Self-hosting and progress

```ts
const clear = await Clear.load({
  directory: "/var/cache/clear",      // Node: adopt or download here
  // modelBaseUrl: "/assets/clear/",   // browser: serve the files yourself
  onProgress: (fraction) => console.log(fraction),
});
```

The model repo and revision are pinned to this SDK version, so an install is
reproducible. Weights live on [Hugging
Face](https://huggingface.co/desert-ant-labs/clear).

<!-- license:start -->
## License

[Desert Ant Labs Source-Available License](https://license.desertant.com/). Free for most
apps, and a commercial license is required at scale. Full terms are at the link.
Licensing: <licensing@desertant.com>.

Third-party notices for the SDK: [`THIRD_PARTY_NOTICES.md`](https://github.com/Desert-Ant-Labs/desert-ant-core/blob/main/THIRD_PARTY_NOTICES.md).

Third-party notices for the weights: [`THIRD_PARTY_NOTICES.md`](https://huggingface.co/desert-ant-labs/clear/blob/main/THIRD_PARTY_NOTICES.md).
<!-- license:end -->
