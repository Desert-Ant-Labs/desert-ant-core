# tongue: JavaScript / TypeScript SDK

On-device language identification for short text, across 84 languages. Runs in the
browser and in Node from one import.

```ts
import { Tongue } from "@desert-ant-labs/tongue";

const tongue = await Tongue.load();
tongue.detect("kann ich das haben").language;   // "de"
tongue.detect("안녕하세요").language;             // "ko"
```

**No inference runtime.** A detection is an int8 embedding gather, a sum, one
59×32 matmul and a masked softmax: a few thousand multiply-adds. The model is the
SDK's Swift core, compiled to WebAssembly, the same code the Swift and Kotlin SDKs
run. The core ships in the package (1.3 MB with brotli, 1.8 MB with gzip).
`Tongue.load()` waits for it, and after that `detect` is synchronous. The package
has one entry point for the browser and Node.

## Install

```
npm i @desert-ant-labs/tongue
```

Node ≥18, or any modern browser.

```ts
// Node: reads the bundled weights from the package directory.
const tongue = await Tongue.load();

// Browser: serve tongue_int8.bin and tongue_meta.json and point at them.
const tongue = await Tongue.load({ from: "/models/tongue" });

// Or supply the bytes yourself.
const tongue = await Tongue.fromBytes(metadata, weightBytes);
```

## Saying "I don't know"

Short input is often genuinely undecidable, and the SDK says so rather than
guessing. Reliability is keyed off evidence (input length and how far the top
candidate leads the runner-up), not raw softmax confidence, which is badly
overconfident on two words.

```ts
const detection = tongue.detect("la casa");
detection.isTooCloseToCall;   // true: equally Italian and Spanish
detection.reliability;        // "tentative"
detection.candidates;         // [it 0.31, es 0.29, …]
```

Present both when `isTooCloseToCall` is set. Treat `"tentative"` as "unknown"
rather than as an answer, and ask for more text where the product allows it.

## API

| | |
|---|---|
| `Tongue.load(options?)` | load the model; `options.from` is a directory or base URL |
| `await Tongue.fromBytes(metadata, bytes)` | load from bytes you already have; `metadata` is `tongue_meta.json`, parsed or as text |
| `detect(text, topK?)` | `Detection` |
| `detect(text, { topK?, deviceId? })` | the same, with the end user's device id on a server |
| `DesertAnt.configure({ apiKey, deviceIdSecret? })` | set the API key once, before the first load |
| `flushLicenses()` | wait for license requests still on their way, before a short-lived process exits |
| `dispose()` | release the model |
| `DesertAnt.logLevel`, `DesertAnt.logger` | the least severe level the SDK writes, and where its messages go |
| `Detection.language` | top candidate, or `null` on empty input |
| `Detection.candidates` | `Prediction[]` with probabilities |
| `Detection.reliability` | `"confident"` · `"likely"` · `"tentative"` · `"empty"` |
| `Detection.isTooCloseToCall` | top two ranked within 0.12, whatever `topK` is |
| `Detection.route.verdict` | `"decisive"` (script alone settled it) · `"narrowing"` · `"ambiguous"` |

In Node, Tongue keeps its install id and its license in the file `core.json`, so a new process is the same install and asks for no new license. The file is in the folder that `DAL_STATE_DIR` names. Without `DAL_STATE_DIR`, the folder is `$XDG_CONFIG_HOME/desert-ant`, or `~/.config/desert-ant` when `XDG_CONFIG_HOME` is not set. On Windows it is `%APPDATA%\desert-ant`. If the folder has a `tongue.json` that an earlier version wrote, Tongue keeps the install id in it. The file holds your API key in plain text, as part of a storage key. On macOS and Linux, only the user that owns the process can read it. On Windows, the file has the permissions of its folder, so point `DAL_STATE_DIR` at a folder only that user can read. If Tongue cannot write the file, it keeps both in memory, logs one warning, and the model keeps running. In a browser, both are in `localStorage`.

## CommonJS and TypeScript

The package is ESM-only. `require()` of it works natively on Node 20.19+, so a
CJS server needs no changes at runtime. TypeScript in a CJS project should set
`"moduleResolution": "nodenext"` (TS 5.8+). The older `node16` setting rejects
the import with TS1479 even though the emitted `require()` runs. On Node older
than 20.19, use a dynamic `import()`.

## Serving the model in a browser

On Node the weights load out of the package with no configuration. A bundler does
not serve files from `node_modules`, so in a browser you serve the two model files
yourself and point `load` at them:

```ts
const tongue = await Tongue.load({ from: "/models/tongue" });
```

Both files are exported, so a bundler can fingerprint and hash them rather than
needing a copy step:

```ts
import binUrl from "@desert-ant-labs/tongue/model/tongue_int8.bin?url";   // Vite
import metaUrl from "@desert-ant-labs/tongue/model/tongue_meta.json?url";
```

Or copy `node_modules/@desert-ant-labs/tongue/dist/tongue_{int8.bin,meta.json}`
into your static directory as a build step.

Calling `Tongue.load()` with no `from` in a browser resolves against the page URL,
which on a single-page app hits the history fallback and returns `index.html`. The
error says so explicitly if it happens.

## The core in a browser

The core is `dist/core/TongueWeb.wasm`. The package fetches it from beside its own
JavaScript, with `new URL("TongueWeb.wasm", import.meta.url)`, when the first model
loads. Vite, webpack and Next.js follow that pattern and copy the file into your
build. A bundler that does not (esbuild) leaves it behind: copy the file next to
the bundle it writes. The package also exports it as `@desert-ant-labs/tongue/wasm`.
Without the file, `Tongue.load()` rejects with an error that names it.

Vite's dev server bundles dependencies ahead of time and loses the file there,
though `vite build` does not. Leave the package out of that step:

```ts
// vite.config.ts
export default { optimizeDeps: { exclude: ["@desert-ant-labs/tongue"] } };
```

A page with a Content Security Policy needs `'wasm-unsafe-eval'` in `script-src`
for the core to start.

A bundle with no `import.meta.url` (an IIFE build) cannot find the file. Build
the page as an ES module.

## The core in a bundled Node server

On Node the core reads `TongueWeb.wasm` from the package folder. A server bundled
into one file (esbuild, a serverless build) no longer has that folder, so
`Tongue.load()` rejects. Keep the package out of the bundle, for example with
esbuild's `--external:@desert-ant-labs/tongue`, and deploy it in `node_modules`.

## Upgrading from 6.0

The license is now kept where every model keeps it. The first run after the upgrade keeps its install id and asks for its license once more, in Node and in a browser. The entries 6.0 wrote stay where they are: `tongue.json` in Node, and the `ai.desertant.tongue.license.` entries in `localStorage`. Nothing reads them except the install id in `tongue.json`. The name of an old entry contains your API key if you set one, so delete the old entries if that matters to you.

`Tongue.fromBytes` now returns a promise, and a `Tongue` you no longer need is released with `dispose()`.

## The cross-platform contract

The normalizer, hasher and router are a **frozen specification** shared with the
Python reference. One Swift implementation runs on every platform, and
`test/golden.test.js` replays the reference's vector files through this package:

```
npm test
```

## Model

Weights, benchmarks and limitations: [huggingface.co/desert-ant-labs/tongue](https://huggingface.co/desert-ant-labs/tongue).

Read the model card's failure modes before deploying: one or two words is often
genuinely ambiguous, Malay and Indonesian are not reliably separable at this size,
Mongolian works only in the traditional script, and brand names and version
strings are not language at all.

<!-- license:start -->
## License

[Desert Ant Labs Source-Available License](https://license.desertant.com/). Free for most
apps, and a commercial license is required at scale. Full terms are at the link.
Licensing: <licensing@desertant.com>.

Third-party notices for the SDK: [`THIRD_PARTY_NOTICES.md`](https://github.com/Desert-Ant-Labs/desert-ant-core/blob/main/THIRD_PARTY_NOTICES.md).

Third-party notices for the weights: [`THIRD_PARTY_NOTICES.md`](https://huggingface.co/desert-ant-labs/tongue/blob/main/THIRD_PARTY_NOTICES.md).
<!-- license:end -->
