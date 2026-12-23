# @desert-ant-labs/redact

On-device multilingual PII redaction for JavaScript, in the browser and in Node. Redact finds names, addresses, emails, phone numbers, cards, IBANs, national IDs and more across 27 languages. Text stays local. [Full language list](https://huggingface.co/desert-ant-labs/redact#languages).

The package has two entries with the same `Redact` API:

- `@desert-ant-labs/redact`, the default entry, runs Redact in the browser on the Ant Kernels (`@desert-ant-labs/ant-web`). The entry has no native dependencies, so you can import it in code that Next.js, Remix, SvelteKit and Nuxt also render on the server. In plain Node, `Redact.load()` throws an error that points to `/native`.
- `@desert-ant-labs/redact/native` runs Redact in Node on a prebuilt native core: Core ML on macOS and the Ant Kernels on Linux. Import it only from server code, such as an API route, a server action or a script.

```bash
npm i @desert-ant-labs/redact
```

```js
import { Redact } from "@desert-ant-labs/redact";

const redact = await Redact.load();            // downloads the model from HF at the pinned tag, cached
const r = await redact.redaction("Email Anna at anna@example.com.");

r.redactedText;      // "Email [GIVEN_NAME_1] at [EMAIL_1]."
r.items;             // detections: label, original, placeholder, confidence, offsets
const reply = await llm(r.redactedText);       // the LLM sees only placeholders
r.restore(reply);    // originals filled back in

redact.dispose();    // release the model
```

On a server, import from `/native` instead:

```js
import { Redact } from "@desert-ant-labs/redact/native";
```

`Redact.load()` accepts:

- `modelBaseUrl`: a base URL you serve the model files from, ending in `/` (browser).
- `directory`: an explicit model directory to self-host or run offline (Node). Files already there are used without a download, otherwise the model is downloaded into it. Omit for the managed cache (`~/.cache/desert-ant-models/...`).
- `cacheRoot`: base directory for the managed on-disk cache (default `~/.cache`).
- `onProgress`: download progress callback, fraction in `[0, 1]`.

By default the model is **downloaded from Hugging Face on first use** (at
the revision pinned to this package version), SHA-256 verified, and cached for
later runs, so nothing model-sized ships in the npm tarball. In the browser, the files stay in the origin's private storage. In Node, the cache is the OS cache directory.

## Choosing what gets redacted

`redaction(text, options)` accepts:

- `minimumConfidence`: minimum score for neural detections (default `0.6`).
  Structured recognizers (email, cards, IBANs, …) always apply.
- `labels`: the categories to redact. An empty list redacts nothing. Omit for `DEFAULT_LABELS`.

`ORG` (company / organisation name) is detected but **not redacted by default**,
because a company is not a natural person. It exists so that names like
`Silverfin` or `Odoo` are recognised as organisations rather than mislabelled as
a `SURNAME`. Opt in when you do want companies masked:

```js
import { Redact, DEFAULT_LABELS, ALL_LABELS } from "@desert-ant-labs/redact";

await redact.redaction(text, { labels: [...DEFAULT_LABELS, "ORG"] });
await redact.redaction(text, { labels: ["EMAIL", "PHONE"] });  // only these
```

`DEFAULT_LABELS` and `ALL_LABELS` are frozen arrays exported from both entries.

## Bundlers and SSR

The default `@desert-ant-labs/redact` import is JavaScript and WebAssembly with no native modules, so bundlers build it for the browser and for the Node SSR pass with no configuration.

The `@desert-ant-labs/redact/native` subpath loads a native addon (via `koffi`)
and is for server-only code. If you import it inside a framework that bundles
server code (for example a Next.js Route Handler or Server Action), mark it
external so the bundler does not try to bundle the native binary. In Next.js:

```js
// next.config.js
module.exports = { serverExternalPackages: ["@desert-ant-labs/redact"] };
```

The native server build ships for linux-x64, linux-arm64 (the Ant Kernels), and
darwin-arm64 (Core ML). Other platforms fall back to a clear error at `load()`;
use the Swift package or the Android AAR for those.

The same model ships as a Swift package (iOS/macOS) and an Android AAR from the
same repository: https://github.com/Desert-Ant-Labs/desert-ant-core

<!-- license:start -->
## License

[Desert Ant Labs Source-Available License](https://license.desertant.com/). Free for most
apps, and a commercial license is required at scale. Full terms are at the link.
Licensing: <licensing@desertant.com>.

Third-party notices for the SDK: [`THIRD_PARTY_NOTICES.md`](https://github.com/Desert-Ant-Labs/desert-ant-core/blob/main/THIRD_PARTY_NOTICES.md).

Third-party notices for the weights: [`THIRD_PARTY_NOTICES.md`](https://huggingface.co/desert-ant-labs/redact/blob/main/THIRD_PARTY_NOTICES.md).
<!-- license:end -->
