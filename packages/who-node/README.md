# @desert-ant-labs/who

On-device speaker diarization for JavaScript, in the browser and in Node: who spoke when, as per-speaker turns with timestamps, in one pass over the audio. Speakers are numbered in the order they first speak, overlapping speech is marked for both, and recordings of any length are read in five-minute sections joined by voice. Audio stays local.

The package has two entries with the same `Who` API:

- `@desert-ant-labs/who`, the default entry, runs Who in the browser on the Ant Kernels (`@desert-ant-labs/ant-web`). The entry has no native dependencies, so you can import it in code that Next.js, Remix, SvelteKit and Nuxt also render on the server. In plain Node, `Who.load()` throws an error that points to `/native`.
- `@desert-ant-labs/who/native` runs Who in Node on a prebuilt native core: Core ML on macOS and the Ant Kernels on Linux. Import it only from server code, such as an API route, a server action or a script.

```bash
npm i @desert-ant-labs/who
```

```js
import { Who } from "@desert-ant-labs/who";

const who = await Who.load();                   // downloads the 32 MB model on first use
const result = await who.diarize(file);         // a File or Blob, the bytes of an audio file, or samples

result.speakerCount;                            // 3
for (const turn of result.turns) {
  turn.speaker;                                 // 0, 1, 2: numbered in order of first appearance
  turn.start;                                   // 12.4, seconds from the start
  turn.end;                                     // 15.9
}
result.keepingSpeakers({ minimumShare: 0.05 }); // without the speakers under 5% of the recording
who.dispose();
```

`diarize` takes the bytes of an audio file (`File`, `Blob`, `ArrayBuffer`, `Uint8Array`), mono `Float32Array` samples at 16kHz, or `{ samples, sampleRate }` at any rate. In the browser, Who decodes a file with Web Audio, so any format the browser plays works. In Node, Who reads WAV, so decode other formats first:

```js
import { Who } from "@desert-ant-labs/who/native";
import fs from "node:fs/promises";

const who = await Who.load();
const result = await who.diarize(await fs.readFile("call.wav"));
```

`JSON.stringify(result)` stores a diarization and `Diarization.fromJSON` restores it. Create one `Who` and reuse it; `dispose()` releases the model.

The full guide is in the [Who docs](https://github.com/Desert-Ant-Labs/desert-ant-core/blob/main/docs/models/who.md).

<!-- license:start -->
## License

[Desert Ant Labs Source-Available License](https://license.desertant.com/). Free for most
apps, and a commercial license is required at scale. Full terms are at the link.
Licensing: <licensing@desertant.com>.

Third-party notices for the SDK: [`THIRD_PARTY_NOTICES.md`](https://github.com/Desert-Ant-Labs/desert-ant-core/blob/main/THIRD_PARTY_NOTICES.md).

Third-party notices for the weights: [`THIRD_PARTY_NOTICES.md`](https://huggingface.co/desert-ant-labs/who/blob/main/THIRD_PARTY_NOTICES.md).
<!-- license:end -->
