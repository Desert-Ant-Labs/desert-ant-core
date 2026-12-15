# @desert-ant-labs/moderator

On-device NSFW image detection for JavaScript that runs in the browser and in Node. Moderator scores an image from 0 to 1 for nudity or sexual activity, tuned to pass swimwear and lingerie while flagging nude and sexual content. Images stay local.

The package has two entries with the same `Moderator` API:

- `@desert-ant-labs/moderator`, the default entry, runs Moderator in the browser on the Ant Kernels (`@desert-ant-labs/ant-web`). The entry has no native dependencies, so you can import it in code that Next.js, Remix, SvelteKit and Nuxt also render on the server. In plain Node, `Moderator.load()` throws an error that points to `/native`.
- `@desert-ant-labs/moderator/native` runs Moderator in Node on a prebuilt native core: Core ML on macOS and the Ant Kernels on Linux. Import it only from server code, such as an API route, a server action or a script.

```bash
npm i @desert-ant-labs/moderator
```

Moderator needs WebAssembly SIMD128 and module workers: Chrome and Edge 91+, Firefox 114+, Safari 16.4+. In a browser without them, `Moderator.load()` throws an `AntError` with the code `unsupported`.

```js
import { Moderator } from "@desert-ant-labs/moderator";

const moderator = await Moderator.load();
const { score, isNSFW, regions } = await moderator.analyze(image);
// regions: { nipples, genitals, buttocks, nude, sexAct }, each 0..1

moderator.dispose();
```

In the browser, `image` is anything `createImageBitmap` accepts (an `<img>`, a canvas, a `Blob`, an `ImageBitmap`) or an `ImageData`. In Node, pass decoded pixels as `{ data, width, height }` with RGB or RGBA bytes:

```js
import sharp from "sharp";
import { Moderator } from "@desert-ant-labs/moderator/native";

const { data, info } = await sharp("photo.jpg").rotate().raw().toBuffer({ resolveWithObject: true });
const result = await moderator.analyze({ data, width: info.width, height: info.height });
```

## Options

`analyze(image, { threshold, policy, quality })`:

- `threshold` (default `0.5`): score at or above which `isNSFW` is true.
- `policy`: `"standard"` (default) flags any nudity including a bare chest; `"allowTopless"` ignores a bare chest on its own.
- `quality`: `"fast"` scores one center crop (video frames), `"balanced"` four multiscale tiles, `"accurate"` (default) those tiles and their mirrors.

## Loading the model

`Moderator.load()` downloads the model from Hugging Face ([`desert-ant-labs/moderator`](https://huggingface.co/desert-ant-labs/moderator)) at the SDK's pinned tag, checks it against its pinned sha256, and caches it (in the browser, in the origin's private storage). Pass `directory` (Node) or `modelBaseUrl` (browser) to use files you host yourself, and `onProgress` for download progress.

In the browser, Moderator runs on one thread unless the page is cross-origin isolated (served with `Cross-Origin-Opener-Policy: same-origin` and `Cross-Origin-Embedder-Policy: require-corp`), which gives it the device's measured best thread count. `threads` sets it yourself. If your bundler moves the package's files, serve a copy of `@desert-ant-labs/ant-web`'s directory and pass its URL as `assetsUrl`.

<!-- license:start -->
## License

[Desert Ant Labs Source-Available License](https://license.desertant.com/). Free for most
apps, and a commercial license is required at scale. Full terms are at the link.
Licensing: <licensing@desertant.com>.

Third-party notices for the SDK: [`THIRD_PARTY_NOTICES.md`](https://github.com/Desert-Ant-Labs/desert-ant-core/blob/main/THIRD_PARTY_NOTICES.md).

Third-party notices for the weights: [`THIRD_PARTY_NOTICES.md`](https://huggingface.co/desert-ant-labs/moderator/blob/main/THIRD_PARTY_NOTICES.md).
<!-- license:end -->
