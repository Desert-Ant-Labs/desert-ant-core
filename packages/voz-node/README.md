# @desert-ant-labs/voz

On-device speech recognition in the browser. Voz transcribes audio with a start and an end on every word, across 25 languages, and the audio never leaves the device.

Voz runs on the Ant Kernels, the same kernels the SDK runs on Android, Linux and Windows, compiled to WebAssembly in a Web Worker through `@desert-ant-labs/ant-web`, which installs with this package. Voz runs only in the browser: in Node, `Voz.load()` rejects with an `AntError` whose `code` is `unsupported`. To transcribe on a server, use the Swift SDK.

```bash
npm i @desert-ant-labs/voz
```

```js
import { Voz } from "@desert-ant-labs/voz";

const voz = await Voz.load();
const result = await voz.transcribe(file);   // a File, Blob, ArrayBuffer, or samples

result.text;            // "the transcript, as one string"
result.words[0];        // { text: "the", start: 0.08, end: 0.24 }
result.realtimeFactor;  // seconds of audio per second of wall clock
```

Voz reads a `File` in pieces as the model works through it, so a five-minute recording and a five-hour one need the same memory.

The model files download from Hugging Face on first use and stay in the origin's private storage, so a reload doesn't fetch them again. Nothing model-sized ships in the npm package.

## Word timestamps

Every word carries `start` and `end` in seconds from the beginning of the audio,
which is what subtitles, transcript highlighting and clip-finding need:

```js
const { words } = await voz.transcribe(file);

for (const { text, start, end } of words) {
  console.log(`${start.toFixed(2)} -> ${end.toFixed(2)}  ${text}`);
}
```

Times come from the frame that emitted each word rather than from a second
alignment pass, so they cost nothing extra. Their resolution is one encoder
frame, 80 ms.

## What you can pass to transcribe

| Input | What happens |
| --- | --- |
| `File`, `Blob` | Streamed: read in pieces, any container the browser can decode |
| `ArrayBuffer`, `Uint8Array` | Decoded whole, since the bytes are already in memory |
| `Float32Array` | Taken as mono 16kHz samples |
| `{ samples, sampleRate }` | Resampled to 16kHz |

For example, a file from an `<input type="file">`:

```js
input.addEventListener("change", async () => {
  const result = await voz.transcribe(input.files[0], {
    onProgress: (fraction) => console.log(`${Math.round(fraction * 100)}%`),
  });
  console.log(result.text);
});
```

If a decoder returns less audio than the container says it holds, Voz reports an error instead of a transcript that stops early. In a video file, where the audio track can be shorter than the picture, Voz logs a warning instead.

## Where it runs

Voz needs WebAssembly SIMD128 and module workers: Chrome and Edge 91+, Firefox 114+, Safari 16.4+. A browser without them gets an `AntError` with the code `unsupported`; no other runtime stands in.

Serve the page cross-origin isolated (`Cross-Origin-Opener-Policy: same-origin`, `Cross-Origin-Embedder-Policy: require-corp`) to run the kernels on several threads. Without isolation Voz runs on one thread, several times slower.

Where the browser has WebGPU, Voz measures one window on the GPU against the CPU kernels at load, once per device, and runs the encoder on the GPU, on the CPU, or on both, whichever is faster. `Voz.load({ gpu: false })` keeps the CPU kernels.

## Loading the model

`Voz.load()` takes:

| Option | Default | |
| --- | --- | --- |
| `modelBaseUrl` | Hugging Face | serve the files yourself; must end in `/` |
| `onProgress` | none | download progress, as a fraction |
| `cache` | `true` | keep the files for the next load |
| `gpu` | `true` | `false` keeps the CPU kernels; `"force"` keeps the GPU |
| `threads` | the device's best | kernel threads, on a cross-origin isolated page |
| `lowMemory` | on for phones | hold the weights once: less memory, a little slower |
| `assetsUrl` | the package's own | where `@desert-ant-labs/ant-web`'s directory is served, if your bundler moves its files |

Every file is checked against the sha256 the package pins, wherever it comes from. One instance holds the model in memory, so load it once and reuse it. Concurrent calls queue instead of interleaving.

<!-- license:start -->
## License

[Desert Ant Labs Source-Available License](https://license.desertant.com/). Free for most
apps, and a commercial license is required at scale. Full terms are at the link.
Licensing: <licensing@desertant.com>.

Third-party notices for the SDK: [`THIRD_PARTY_NOTICES.md`](https://github.com/Desert-Ant-Labs/desert-ant-core/blob/main/THIRD_PARTY_NOTICES.md).

Third-party notices for the weights: [`THIRD_PARTY_NOTICES.md`](https://huggingface.co/desert-ant-labs/voz/blob/main/THIRD_PARTY_NOTICES.md).
<!-- license:end -->
