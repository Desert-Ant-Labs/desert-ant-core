/**
 * Browser half of the platform split.
 *
 * A browser build must not contain `node:fs` and friends: bundlers resolve a
 * dynamic `import("node:fs/promises")` statically whether or not the branch can
 * run, and esbuild and webpack fail the build ("Could not resolve node:fs").
 *
 * The `browser` condition in package.json picks this file, so those specifiers
 * are not present in a browser build at all, while `import { Tongue } from
 * "@desert-ant-labs/tongue"` stays the single entry point on both platforms.
 */
import type { Metadata, ModelCore } from "./index.js";

/**
 * Fetch the model relative to `from`.
 *
 * `from` is effectively required here. Without it the base is `.`, which
 * resolves against the *page* URL; on a single-page app that hits the history
 * fallback and returns index.html, which would fail inside `JSON.parse` with
 * `Unexpected token '<'`, naming neither the model nor the option that fixes
 * it. The error below says both.
 */
export async function readModel(
  from: string | undefined,
): Promise<{ metadata: Metadata; bytes: Uint8Array }> {
  const base = (from ?? ".").replace(/\/$/, "");
  const metadataURL = `${base}/tongue_meta.json`;
  const weightsURL = `${base}/tongue_int8.bin`;

  const [metadataResponse, weightsResponse] = await Promise.all([
    fetch(metadataURL),
    fetch(weightsURL),
  ]);
  for (const [url, response] of [
    [metadataURL, metadataResponse],
    [weightsURL, weightsResponse],
  ] as const) {
    if (!response.ok) {
      throw new Error(
        `tongue: could not load the model from ${url} (HTTP ${response.status}). ` +
          `In a browser the weights are served by your app, not bundled: copy ` +
          `tongue_int8.bin and tongue_meta.json somewhere public and pass ` +
          `Tongue.load({ from: "/that/path" }).`,
      );
    }
  }

  const text = await metadataResponse.text();
  let metadata: Metadata;
  try {
    metadata = JSON.parse(text) as Metadata;
  } catch {
    // Almost always the SPA history fallback returning index.html.
    const looksLikeHTML = text.trimStart().startsWith("<");
    throw new Error(
      `tongue: ${metadataURL} did not return JSON` +
        (looksLikeHTML
          ? ": it returned HTML, which usually means the path does not exist and your" +
            " server fell back to index.html."
          : ".") +
        ` Pass Tongue.load({ from: "/path/where/tongue_meta.json/lives" }).`,
    );
  }

  return { metadata, bytes: new Uint8Array(await weightsResponse.arrayBuffer()) };
}

/** Start the core in a browser: the generated entry fetches `TongueWeb.wasm` from beside itself. */
export async function startCore(): Promise<ModelCore> {
  // @ts-expect-error The generated glue exists only in dist/core, so tsc has nothing to resolve here.
  const { init } = await import("./core/index.js");
  return (await init({ getImports: () => ({}) })).exports as ModelCore;
}
