# @desert-ant-labs/eye

On-device photo understanding for JavaScript, in the browser and in Node: find and filter the photos you want. One call tags a photo with what it is (screenshot, receipt, selfie), what is in it (dog, beach, 558 scenes), how it came out (blurry, eyes closed), who is in it (group shot, portrait) and whether it is sensitive. Every tag has a confidence where 0.5 is the recommended cutoff and 0.9 a strict one. Images stay local.

The package has two entries with the same `Eye` API:

- `@desert-ant-labs/eye`, the default entry, runs Eye in the browser on the Ant Kernels (`@desert-ant-labs/ant-web`). The entry has no native dependencies, so you can import it in code that Next.js, Remix, SvelteKit and Nuxt also render on the server. In plain Node, `Eye.load()` throws an error that points to `/native`.
- `@desert-ant-labs/eye/native` runs Eye in Node on a prebuilt native core: Core ML on macOS and the Ant Kernels on Linux. Import it only from server code, such as an API route, a server action or a script.

```bash
npm i @desert-ant-labs/eye
```

```js
import { Eye, Tag } from "@desert-ant-labs/eye";

const eye = await Eye.load();
const photo = await eye.analyze(image);
if (photo.has(Tag.dog) && !photo.has(Tag.blurry)) keep(photo);
photo.tags();               // ["photo", "beach", "people", "smiling", ...]
photo.has(Tag.sensitive, "strict");
photo.bestCrop(1);          // a square thumbnail

const groups = Eye.duplicates(library, { dates });   // near-duplicates, best first
eye.dispose();
```

`JSON.stringify(photo)` stores an analysis and `Analysis.fromJSON` restores it, so a library can be filtered later without the model. `options.parts` picks what to compute (`"photo"`, `"layout"`, `"faces"`, `"sharpness"`; all by default); tags that need a part left out are absent.

In the browser, `analyze` takes anything `createImageBitmap` accepts, or an `ImageData`. In Node, pass decoded pixels as `{ data, width, height }` with RGB or RGBA bytes, upright:

```js
import sharp from "sharp";
import { Eye } from "@desert-ant-labs/eye/native";

const { data, info } = await sharp("photo.jpg").rotate().raw().toBuffer({ resolveWithObject: true });
const photo = await eye.analyze({ data, width: info.width, height: info.height });
```

The full guide is in the [Eye docs](https://github.com/Desert-Ant-Labs/desert-ant-core/blob/main/docs/models/eye.md).

<!-- license:start -->
## License

[Desert Ant Labs Source-Available License](https://license.desertant.com/). Free for most
apps, and a commercial license is required at scale. Full terms are at the link.
Licensing: <licensing@desertant.com>.

Third-party notices for the SDK: [`THIRD_PARTY_NOTICES.md`](https://github.com/Desert-Ant-Labs/desert-ant-core/blob/main/THIRD_PARTY_NOTICES.md).

Third-party notices for the weights: [`THIRD_PARTY_NOTICES.md`](https://huggingface.co/desert-ant-labs/eye/blob/main/THIRD_PARTY_NOTICES.md).
<!-- license:end -->
