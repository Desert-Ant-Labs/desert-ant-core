# @desert-ant-labs/core

Shared JavaScript runtime for [Desert Ant Labs](https://desertant.com) on-device
model SDKs. The per-model node packages (`@desert-ant-labs/shapes`,
`@desert-ant-labs/emo`, `@desert-ant-labs/redact`, ...) build their browser and
Node entries on these model-agnostic pieces, so each model ships only its payload
codecs and its public class - both entry points are a couple of lines of wiring.

Not meant to be used directly; it is the common core the model packages depend
on.

## What it provides

Browser-safe entry (`@desert-ant-labs/core`, no `node:*`):

- `createAntSdk({ model, packageName, ant })` - the browser half of a model
  package on the Ant Kernels (`@desert-ant-labs/ant-web`).
- `LoadedModel` / `AntLoadedModel` - a loaded model behind an opaque core
  handle: `run(input, options, { deviceId })` returning an `FfiReader`, plus
  `isDownloaded`, `flushLicenses`, and `dispose`. `flushLicenses` waits for the
  license requests in flight, for every model loaded in the process.
  `withCallGroup` and the `group` call option are still accepted and have no
  effect.
- `FfiReader` / `FfiWriter` - big-endian cursor over the length-prefixed
  FFIBuffer payloads both cores speak (the JS counterpart of Kotlin's
  `FfiReader`).

Node entry (`@desert-ant-labs/core/node`, uses `node:*` + koffi):

- `createNativeSdk({ here, packageName, modelId, coreName })` - the native half
  of a model package: binds the prebuilt core and returns an SDK whose
  `open(options)` yields `LoadedModel`.
- `loadNative({ here, packageName, coreName, modelId })` - the loader under it:
  resolves the prebuilt Swift core under `native/<platform>-<arch>`, binds the
  C ABI with koffi (generic `dal_*` calls plus the model's own
  `<modelId>_create`), and returns `callAsync` + `decodeResult` + cache-path
  helpers.

The shared settings alone (`@desert-ant-labs/core/base`, browser-safe):
`DesertAnt`, `registerCore`, `registerFlush`, `flushCores`, `installLogLevel`
and `log`, the same objects the main entry uses, without the model runtime.
For a package whose model runs in a wasm core of its own.

- `attachCore(exports)` - gives a wasm core the log level, the API key and the
  device id secret, now and at every later change, and adds it to `flushCores`.

The store for a wasm core on Node (`@desert-ant-labs/core/usage-store`, uses
`node:*`):

- `nodeUsageStore` - keeps what a wasm core stores (the install id and the
  licenses) in a file under `DAL_STATE_DIR` or the user's config folder, so a
  restarted process is the same install. `@desert-ant-labs/tongue` calls it
  before its core starts. It leaves a `globalThis.__dalUsageStore` the host set
  alone.

Audio models use the separate `@desert-ant-labs/core/audio` browser entry or
`@desert-ant-labs/core/audio/node` on Node. Text-model imports never traverse
the audio host or WAV codec.

`koffi` is an optional peer dependency: the native Node path needs it, and it is
not required to import the browser entry.

## Tests

```bash
mise run test:js        # unit tests + the SSR module-graph guard (no network)
mise run test:bundles   # the bundle matrix: real bundlers, real tarballs
```

The packages are isomorphic, so most of what can break lives in a bundler rather
than in a function. Two layers cover it:

- `test/ssr-graph.test.mjs` walks the static import graph the way a bundler does
  and fails if the browser or SSR seam reaches koffi or a `node:` builtin. Fast,
  offline, runs on every change.
- `test/bundle/` packs the core and every model package and builds them with
  esbuild, vite, webpack, and Next (Turbopack + webpack), plus plain Node imports
  of both entries. It reproduces consumer build failures exactly; see
  [js/test/bundle/README.md](test/bundle/README.md).

<!-- license:start -->
## License

[Desert Ant Labs Source-Available License](https://license.desertant.com/). Free for most
apps, and a commercial license is required at scale. Full terms are at the link.
Licensing: <licensing@desertant.com>.

Third-party notices for the SDK: [`THIRD_PARTY_NOTICES.md`](https://github.com/Desert-Ant-Labs/desert-ant-core/blob/main/THIRD_PARTY_NOTICES.md).
<!-- license:end -->
