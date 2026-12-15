# @desert-ant-labs/ant-web

Run Desert Ant Labs models in the browser on the Ant Kernels, the same kernels the SDK runs on Android, Linux and Windows. Every model with a JavaScript package runs on this package in the browser, except Tongue, which runs in a WebAssembly core of its own.

Each model's package installs this package for you: Align, Clear, Ear, Emo, Eye, Face, Gist, Groove, Moderator, Redact, Shapes, Toxic, Uhm, Voz and Who. Import this package yourself to run Clips or Title, which have no package of their own, or to check what a browser supports before you load a model.

```bash
npm i @desert-ant-labs/ant-web
```

## Requirements

- WebAssembly SIMD128 and module workers: Chrome and Edge 91+, Firefox 114+, Safari 16.4+. Browsers with relaxed SIMD (Chrome and Edge 114+) run a faster build of the same kernels.
- For more than one thread, a cross-origin isolated page: serve it with `Cross-Origin-Opener-Policy: same-origin` and `Cross-Origin-Embedder-Policy: require-corp`. Without those headers the models run on one thread.
- WebGPU is optional. Voz runs its encoder there when a window on the GPU comes out the same as on the CPU kernels, bit for bit, and beats them on that device. A page keeps its first load's choice.

A browser without SIMD128 or module workers gets an `AntError` with the code `unsupported` when you load a model. No other runtime stands in.

## Usage

For example, Title on a cross-origin isolated page:

```js
import { Titles } from "@desert-ant-labs/ant-web/title";

const title = await Titles.load();
const { title: text } = await title.describe("We moved the launch to March because the store review took three weeks.");
```

Each model downloads its files from Hugging Face on first load and keeps them in the origin's private storage. Every file is checked against the sha256 this package pins. To serve the files yourself, pass `modelBaseUrl`, ending in `/`.

A download that goes 30s without a byte fails the load with an `AntError` coded `network`, and so do downloads that take over 30 minutes in all. Change them for one load with `stallSeconds` and `fetchSeconds`, or for the page with `DesertAnt.setDownloadLimits` from `@desert-ant-labs/core`.

To check a browser before you load anything:

```js
import { features } from "@desert-ant-labs/ant-web";

const { simd128, relaxedSimd, sharedMemory, webgpu } = features();
```

## Bundlers

The models run in a Web Worker that this package starts from its own `src/worker.js`, and the worker loads the cores from `builds/` next to it. If your bundler moves the package's files, serve the package directory as npm installs it and pass its URL as `assetsUrl`.

<!-- license:start -->
## License

[Desert Ant Labs Source-Available License](https://license.desertant.com/). Free for most
apps, and a commercial license is required at scale. Full terms are at the link.
Licensing: <licensing@desertant.com>.

Third-party notices for the SDK: [`THIRD_PARTY_NOTICES.md`](https://github.com/Desert-Ant-Labs/desert-ant-core/blob/main/THIRD_PARTY_NOTICES.md).
<!-- license:end -->
