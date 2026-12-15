# @desert-ant-labs/shapes

Draw a rough circle and Shapes snaps it to a clean one, in the browser or in Node. The same goes for boxes, diamonds, stars, hearts, clouds, arrows and connectors, drawn in one stroke or several, and for the marks people make on a page: a check, a cross, a plus, a bracket, a zigzag and a scribble. For a drawing that isn't one of these kinds, `recognize` returns `null`, so you can keep that ink. The ink never leaves the device.

A small model reads the drawing and gives the most likely kind with the numbers of its template. The SDK fits the template to the ink, checks that the fit lies on the ink and that a closed outline is drawn, and snaps the shape: lines and edges to the axes, near-circles to circles, near-squares to squares, near-regular polygons to regular ones, and rotations to 15° steps.

The package has two entries with the same `Shapes` API:

- `@desert-ant-labs/shapes`, the default entry, runs Shapes in the browser on the Ant Kernels (`@desert-ant-labs/ant-web`). The entry has no native dependencies, so you can import it in code that Next.js, Remix, SvelteKit and Nuxt also render on the server. In plain Node, `Shapes.load()` throws an error that points to `/native`.
- `@desert-ant-labs/shapes/native` runs Shapes in Node on a prebuilt native core: Core ML on macOS and the Ant Kernels on Linux. Import it only from server code, such as an API route, a server action or a script.

```bash
npm i @desert-ant-labs/shapes
```

The model is downloaded from Hugging Face on first use at the SDK's pinned tag, then cached. Nothing model-sized is shipped in the npm tarball.

```js
import { Shapes } from "@desert-ant-labs/shapes";

const shapes = await Shapes.load();
const shape = await shapes.recognize(points);   // one stroke: [{x, y}, ...] or [x0, y0, ...]
// several strokes, in drawing order: await shapes.recognize([{ points: across }, { points: down }])
// { kind: "ellipse", center: {x, y}, semiMajor, semiMinor, rotation, outline: [...] }

shapes.dispose(); // release the model (both builds)
```

On a server, import from `/native` instead:

```js
import { Shapes } from "@desert-ant-labs/shapes/native";
```

## Shapes

`recognize` returns `null` when the drawing isn't a shape. Otherwise `recognize` returns one of these objects, discriminated by `kind`. Every shape also has `outline`, a polyline you can draw. A closed shape's outline doesn't repeat its first point, and an arrow's outline is its shaft.

- `line` - `from`, `to`
- `curve` - `from`, `control1`, `control2`, `to` (a cubic Bezier)
- `arrow` - `from`, `control1`, `control2`, `to`, `startHead`, `endHead`. `arrowheads(shape, length)` returns the heads as `[barb, tip, barb]` polylines.
- `rectangle` - `corners`, four points around the perimeter
- `ellipse` - `center`, `semiMajor`, `semiMinor`, `rotation` (radians)
- `triangle`, `diamond`, `pentagon`, `hexagon` - `vertices`, around the perimeter
- `star` - `center`, `outerRadius`, `innerRadius`, `rotation` (radians, 0 puts a tip straight up), `pointCount`
- `heart` - `center`, `width`, `height`
- `cloud` - `outline` only
- `check` - `start`, `corner`, `end`: the short arm's end, the corner, the long arm's end
- `cross`, `plus` - `firstFrom`, `firstTo`, `secondFrom`, `secondTo`: its two strokes. The outline is the first stroke, then the second; `paths` gives the two strokes apart.
- `bracket` - `points`, from its top end, through its two corners, to its other end
- `zigzag` - `from`, `to`, `amplitude`, `teeth` (`2 * teeth` straight runs)
- `scribble` - `hull`, the convex hull of the scribble. Delete the content inside the hull.

The kinds and field names are identical in Swift and Kotlin, so a drawing recognized on one platform describes itself the same way on every other.

`recognize(input, options)` takes one stroke, or several strokes as `[{points, times?}, ...]` in drawing order, where `times` holds a time in milliseconds for each point (give times for every stroke or for none). It takes three options:

- `rotation`: `"snapped"` is the default. It rounds a shape's rotation to 15° steps and snaps lines and edges within 5° of horizontal or vertical onto the axis. `"upright"` removes rotation. `"free"` keeps the shape as drawn and skips the snapping to circles, squares, and regular polygons.
- `kinds`: the kinds Shapes recognizes, all of them by default. Leave out `"scribble"` if your app has no erase gesture.
- `minimumConfidence`: the lowest model confidence Shapes accepts, on top of its own checks. The default `0` applies only the checks.

## Loading the model

By default `Shapes.load()` downloads the model files from Hugging Face ([`desert-ant-labs/shapes`](https://huggingface.co/desert-ant-labs/shapes)) at the SDK's pinned tag, verifies them, and caches them. All platforms download `ant/shapes.antk` and `shapes_meta.json`. On macOS, the SDK builds the Core ML program in the model folder. In the browser, the files stay in the origin's private storage. In Node, they go under the OS cache directory.

To self-host or run fully offline, skip the Hugging Face download:

- `modelBaseUrl`: a base URL you serve the model files from, ending in `/` (browser).
- `directory`: an explicit model directory (Node). Files already there are used offline, otherwise the model is downloaded into it.

`Shapes.load()` also accepts:

- `cacheRoot`: base directory for the managed on-disk cache, default `~/.cache`.
- `onProgress`: load or download progress callback, fraction in `[0, 1]`.

## Bundlers and SSR

The default `@desert-ant-labs/shapes` import has no native modules, so bundlers build it for the browser and for the Node SSR pass from the same module graph with no configuration.

The `@desert-ant-labs/shapes/native` subpath loads a native addon (via `koffi`) and
is for server-only code. If you import it inside a framework that bundles server
code (for example a Next.js Route Handler or Server Action), mark it external so
the bundler does not try to bundle the native binary. In Next.js:

```js
// next.config.js
module.exports = { serverExternalPackages: ["@desert-ant-labs/shapes"] };
```

## Platforms

The native server build (`/native`) ships for linux-x64, linux-arm64, and darwin-arm64. Other Node platforms throw a clear error at `load()`; use the Swift package there.

<!-- license:start -->
## License

[Desert Ant Labs Source-Available License](https://license.desertant.com/). Free for most
apps, and a commercial license is required at scale. Full terms are at the link.
Licensing: <licensing@desertant.com>.

Third-party notices for the SDK: [`THIRD_PARTY_NOTICES.md`](https://github.com/Desert-Ant-Labs/desert-ant-core/blob/main/THIRD_PARTY_NOTICES.md).

Third-party notices for the weights: [`THIRD_PARTY_NOTICES.md`](https://huggingface.co/desert-ant-labs/shapes/blob/main/THIRD_PARTY_NOTICES.md).
<!-- license:end -->
