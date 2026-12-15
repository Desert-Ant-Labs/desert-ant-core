// Proves the default entry (browser.js, the browser WebAssembly build) fails
// loudly and helpfully when someone calls Shapes.load() in plain Node. The Ant
// Kernels' browser build runs only in a browser or Web Worker, so server-side
// inference must go through the native build. We import the default entry in a child Node
// process (no DOM), call Shapes.load, and assert it rejects with guidance pointing
// at `@desert-ant-labs/shapes/native`. This is the Node-observable contract.
import { test } from "node:test";
import assert from "node:assert/strict";
import { spawnSync } from "node:child_process";
import path from "node:path";
import { fileURLToPath } from "node:url";

const here = path.dirname(fileURLToPath(import.meta.url));
const pkgDir = path.resolve(here, "..");
const browserUrl = new URL("../browser.js", import.meta.url).href;

const child = `
const { Shapes } = await import(${JSON.stringify(browserUrl)});
try {
  await Shapes.load({});
  console.log("NO_ERROR");
} catch (e) {
  console.log("ERR:" + e.name + ":" + e.code + ":" + e.message);
}`;

test("default entry redirects to /native when Shapes.load() runs in Node", () => {
  const res = spawnSync(process.execPath, ["--input-type=module", "-e", child],
    { cwd: pkgDir, encoding: "utf8", timeout: 120000 });
  const out = (res.stdout || "") + (res.stderr || "");
  assert.ok(out.includes("ERR:"), `expected a thrown error, got:\n${out}`);
  assert.ok(/@desert-ant-labs\/shapes\/native/.test(out),
    `expected a redirect to the native build, got:\n${out}`);
  assert.ok(out.includes("ERR:UnsupportedError:unsupported:"), `expected a typed UnsupportedError, got:\n${out}`);
});

test("default entry imports cleanly in Node (SSR-safe)", () => {
  const res = spawnSync(process.execPath,
    ["--input-type=module", "-e", `await import(${JSON.stringify(browserUrl)}); console.log("IMPORTED_OK");`],
    { cwd: pkgDir, encoding: "utf8", timeout: 120000 });
  const out = (res.stdout || "") + (res.stderr || "");
  assert.ok(out.includes("IMPORTED_OK"), `expected a clean import, got:\n${out}`);
});
