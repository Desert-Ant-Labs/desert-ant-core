# @desert-ant-labs/emo

On-device multilingual emoji suggestions for JavaScript that run in the browser and in Node. Give Emo a short task, calendar entry, note, or message and it returns ranked emoji across 23 languages. Text stays local.

The package has two entries with the same `Emo` API:

- `@desert-ant-labs/emo`, the default entry, runs Emo in the browser on the Ant Kernels (`@desert-ant-labs/ant-web`). The entry has no native dependencies, so you can import it in code that Next.js, Remix, SvelteKit and Nuxt also render on the server. In plain Node, `Emo.load()` throws an error that points to `/native`.
- `@desert-ant-labs/emo/native` runs Emo in Node on a prebuilt native core: Core ML on macOS and the Ant Kernels on Linux. Import it only from server code, such as an API route, a server action or a script.

```bash
npm i @desert-ant-labs/emo
```

The model is downloaded from Hugging Face on first use at the SDK's pinned tag, then cached. Nothing model-sized is shipped in the npm tarball.

```js
import { Emo } from "@desert-ant-labs/emo";

const emo = await Emo.load();
const suggestions = await emo.suggestions("Pay my bills", { limit: 3 });
// [{ emoji: "💰", confidence: 0.65 }, ...]

emo.dispose(); // release the model (both builds)
```

Server-only code that wants the native core imports the same API from the
`/native` subpath:

```js
import { Emo } from "@desert-ant-labs/emo/native"; // server only
```

## Loading the model

By default `Emo.load()` downloads the model files from Hugging Face ([`desert-ant-labs/emo`](https://huggingface.co/desert-ant-labs/emo)) at the SDK's pinned tag, verifies them, and caches them. The native build (`/native`) fetches `ant/emo.antk` on Linux and macOS. On macOS, the SDK builds the Core ML program from these weights and saves the program in the model folder.

To self-host or run fully offline, skip the Hugging Face download:

- `directory`: an explicit model directory (native build, or the browser build under Node). Files already there are used offline, otherwise the model is downloaded into it.
- `modelBaseUrl`: a base URL you serve the model files from, for example `"/assets/emo/"` (browser build).

`Emo.load()` also accepts:

- `cacheRoot`: base directory for the managed on-disk cache, default `~/.cache` (native build, or the browser build under Node).
- `onProgress`: load or download progress callback, fraction in `[0, 1]`.
- `skinTone`: one of `"default"`, `"light"`, `"mediumLight"`, `"medium"`, `"mediumDark"`, or `"dark"` when calling `suggestions`.

## Bundlers and SSR

The default `@desert-ant-labs/emo` import is safe to use directly in components:
it is pure JavaScript + WebAssembly with no native modules, so bundlers can build
it for the browser and for the Node SSR pass from the same module graph with no
configuration.

The `@desert-ant-labs/emo/native` subpath loads a native addon (via `koffi`) and
is for server-only code. If you import it inside a framework that bundles server
code (for example a Next.js Route Handler or Server Action), mark it external so
the bundler does not try to bundle the native binary. In Next.js:

```js
// next.config.js
module.exports = { serverExternalPackages: ["@desert-ant-labs/emo"] };
```

## Platforms

The native server build (`/native`) ships for linux-x64, linux-arm64, and darwin-arm64. Other Node platforms throw a clear error at `load()`; use the default WebAssembly build, the Swift package, or a browser for those.

<!-- license:start -->
## License

[Desert Ant Labs Source-Available License](https://license.desertant.com/). Free for most
apps, and a commercial license is required at scale. Full terms are at the link.
Licensing: <licensing@desertant.com>.

Third-party notices for the SDK: [`THIRD_PARTY_NOTICES.md`](https://github.com/Desert-Ant-Labs/desert-ant-core/blob/main/THIRD_PARTY_NOTICES.md).

Third-party notices for the weights: [`THIRD_PARTY_NOTICES.md`](https://huggingface.co/desert-ant-labs/emo/blob/main/THIRD_PARTY_NOTICES.md).
<!-- license:end -->
