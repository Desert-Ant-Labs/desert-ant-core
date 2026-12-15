# @desert-ant-labs/gist

On-device content topic tagging for JavaScript that runs in the browser and in Node. Give Gist a title (or a title plus description) and it returns multi-label topics from a fixed 36-topic taxonomy across 101 languages. Text stays local.

The package has two entries with the same `Gist` API:

- `@desert-ant-labs/gist`, the default entry, runs Gist in the browser on the Ant Kernels (`@desert-ant-labs/ant-web`). The entry has no native dependencies, so you can import it in code that Next.js, Remix, SvelteKit and Nuxt also render on the server. In plain Node, `Gist.load()` throws an error that points to `/native`. `channelTopics` works in either entry.
- `@desert-ant-labs/gist/native` runs Gist in Node on a prebuilt native core: Core ML on macOS and the Ant Kernels on Linux. Import it only from server code, such as an API route, a server action or a script.

```bash
npm i @desert-ant-labs/gist
```

The model is downloaded from Hugging Face on first use at the SDK's pinned tag, then cached. Nothing model-sized is shipped in the npm tarball.

```js
import { Gist } from "@desert-ant-labs/gist";

const gist = await Gist.load();
const topics = await gist.classify("How to start a podcast with just your iPhone");
// [{ slug: "technology", name: "Technology & Software", score: 0.93 }, ...]

gist.dispose(); // release the model (both builds)
```

Server-only code that wants the native core imports the same API from the
`/native` subpath:

```js
import { Gist } from "@desert-ant-labs/gist/native"; // server only
```

## Scores and channel roll-up

`classify()` ranks and thresholds for you. `scores()` returns the whole
distribution instead, which is what you feed to the channel roll-up, a pure,
deterministic function with no model in it:

```js
import { Gist, channelTopics } from "@desert-ant-labs/gist";

const gist = await Gist.load();
const posts = [];
for (const title of titles) {
  posts.push({ topics: await gist.scores(title), timestampMillis: Date.now() });
}

channelTopics(posts, { topN: 5 });
// [{ slug: "technology", share: 0.41, postCount: 12 }, ...]
```

`channelTopics` takes `topN`, `floor`, `minPosts`, `halfLifeDays`, `touch`, and
`nowMillis`. Recency decay is off until you pass **both** `halfLifeDays` and
`nowMillis`, matching the Swift SDK.

## Loading the model

By default `Gist.load()` downloads the model files from Hugging Face ([`desert-ant-labs/gist`](https://huggingface.co/desert-ant-labs/gist)) at the SDK's pinned tag, verifies them, and caches them. The native build (`/native`) fetches `ant/gist.antk` on Linux and macOS. On macOS, the SDK builds the Core ML program from these weights and saves the program in the model folder.

To self-host or run fully offline, skip the Hugging Face download:

- `directory`: an explicit model directory (native build, or the browser build under Node). Files already there are used offline, otherwise the model is downloaded into it.
- `modelBaseUrl`: a base URL you serve the model files from, for example `"/assets/gist/"` (browser build).

`Gist.load()` also accepts:

- `cacheRoot`: base directory for the managed on-disk cache, default `~/.cache` (native build, or the browser build under Node).
- `onProgress`: load or download progress callback, fraction in `[0, 1]`.

`classify()` accepts `topK` (default 3) and `threshold` (defaults to the model's tuned one).

The English-only build (~15 MB, English/Latin text only) is currently selectable from the Swift SDK only.

## Bundlers and SSR

The default `@desert-ant-labs/gist` import is safe to use directly in components:
it is pure JavaScript + WebAssembly with no native modules, so bundlers can build
it for the browser and for the Node SSR pass from the same module graph with no
configuration.

The `@desert-ant-labs/gist/native` subpath loads a native addon (via `koffi`) and
is for server-only code. If you import it inside a framework that bundles server
code (for example a Next.js Route Handler or Server Action), mark it external so
the bundler does not try to bundle the native binary. In Next.js:

```js
// next.config.js
module.exports = { serverExternalPackages: ["@desert-ant-labs/gist"] };
```

## Platforms

The native server build (`/native`) ships for linux-x64, linux-arm64, and darwin-arm64. Other Node platforms throw a clear error at `load()`; use the default WebAssembly build, the Swift package, or a browser for those.

<!-- license:start -->
## License

[Desert Ant Labs Source-Available License](https://license.desertant.com/). Free for most
apps, and a commercial license is required at scale. Full terms are at the link.
Licensing: <licensing@desertant.com>.

Third-party notices for the SDK: [`THIRD_PARTY_NOTICES.md`](https://github.com/Desert-Ant-Labs/desert-ant-core/blob/main/THIRD_PARTY_NOTICES.md).

Third-party notices for the weights: [`THIRD_PARTY_NOTICES.md`](https://huggingface.co/desert-ant-labs/gist/blob/main/THIRD_PARTY_NOTICES.md).
<!-- license:end -->
