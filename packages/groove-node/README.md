# @desert-ant-labs/groove

Find the beats, bars, tempo, drum hits, sections and energy of a song, in the browser or in Node. Use Groove to cut video on the beat, pulse lights with the kick, or pace a game to the bars. The audio never leaves the device.

Groove has two entries with the same `Groove` API:

- `@desert-ant-labs/groove` runs in the browser, on WebAssembly and [LiteRT.js](https://www.npmjs.com/package/@litertjs/core). The CPU path uses XNNPACK, and WebGPU is optional. You can import this entry in code that frameworks such as Next.js, Remix, SvelteKit and Nuxt also render on the server. `Groove.load()` throws in plain Node and names the `/native` entry.
- `@desert-ant-labs/groove/native` runs in Node, on a prebuilt native core: LiteRT on Linux and Core ML on macOS. Import it only from server code, such as API routes, server actions and Node scripts.

## Install

For the browser:

```bash
npm i @desert-ant-labs/groove @litertjs/core
```

For Node:

```bash
npm i @desert-ant-labs/groove
```

## Usage

```js
import { Groove } from "@desert-ant-labs/groove";          // browser
// import { Groove } from "@desert-ant-labs/groove/native"; // Node

const groove = await Groove.load();                        // downloads once, then cached
const song = await groove.analyze(samples, 44100);

song.tempo                               // 120.4
song.beatsPerBar                         // 4
song.beats.filter((b) => b.isDownbeat)   // bar starts
song.hits.filter((h) => h.kind === "snare")
song.sections                            // [{ start, end, index, group, strength, energy }]
song.energy.value(12.5, "low")           // 0...1
song.position(12.5)                      // { bar, beat, phase }: phase 0...1 through the beat

groove.dispose();
```

`samples` is a mono `Float32Array` at any sample rate. Groove resamples to 22,050Hz. In the browser, decode a file with `AudioContext.decodeAudioData` and average its channels.

If you know the tempo or the meter, pass them:

```js
const song = await groove.analyze(samples, 44100, { tempo: 120, beatsPerBar: 3 });
```

## Sections

Sections that sound like the same part of the song share a `group`, so the second chorus has the first chorus's group. `strength` is how much the music changes at the start of a section, from 0 to 1. To keep only the biggest changes, filter on `strength`.

<!-- license:start -->
## License

[Desert Ant Labs Source-Available License](https://license.desertant.com/). Free for most
apps, and a commercial license is required at scale. Full terms are at the link.
Licensing: <licensing@desertant.com>.

Third-party notices for the SDK: [`THIRD_PARTY_NOTICES.md`](https://github.com/Desert-Ant-Labs/desert-ant-core/blob/main/THIRD_PARTY_NOTICES.md).
<!-- license:end -->
