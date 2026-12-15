// The web cores stay on FoundationEssentials: a core that imports Foundation on WASI links FoundationInternationalization
// and ICU's data, about 9MB more after brotli. voz.wasm also stays under its brotli budget. Checks what builds/ holds
// (Tools/web-gpu/build-web.sh runs this after every build).
import { test } from "node:test";
import assert from "node:assert/strict";
import { existsSync, readdirSync, readFileSync } from "node:fs";
import { brotliCompressSync, constants } from "node:zlib";

const VOZ_BROTLI_BUDGET = 3.5e6;
const builds = new URL("../builds/", import.meta.url);
const cores = existsSync(builds)
  ? readdirSync(builds, { withFileTypes: true }).filter((d) => d.isDirectory()).flatMap(({ name: b }) => readdirSync(new URL(`${b}/`, builds))
    .filter((f) => f.endsWith(".wasm") && f !== "antpar.wasm").map((f) => `${b}/${f}`))
  : [];
const skip = cores.length ? false : "no builds/ (Tools/web-gpu/build-web.sh makes them)";

test("no web core links ICU", { skip }, () => {
  for (const c of cores) {
    const w = readFileSync(new URL(c, builds));
    assert.equal(w.includes("icudt"), false, `${c} carries ICU's data`);
    assert.equal(w.includes("FoundationInternationalization"), false, `${c} links FoundationInternationalization`);
  }
});

test("voz.wasm stays within its brotli budget", { skip }, () => {
  for (const c of cores.filter((c) => c.endsWith("/voz.wasm"))) {
    const w = readFileSync(new URL(c, builds));
    const size = brotliCompressSync(w, { params: { [constants.BROTLI_PARAM_QUALITY]: 11, [constants.BROTLI_PARAM_SIZE_HINT]: w.length } }).length;
    assert.ok(size <= VOZ_BROTLI_BUDGET, `${c} is ${(size / 1e6).toFixed(2)}MB brotli, over the ${VOZ_BROTLI_BUDGET / 1e6}MB budget`);
  }
});

test("cores.js lists the cores each build holds", { skip }, async () => {
  const list = (await import(new URL("cores.js", builds).href)).default;
  const held = {};
  for (const c of cores) { const [b, f] = c.split("/"); (held[b] ??= []).push(f.replace(".wasm", "")); }
  for (const b of Object.keys(held)) assert.deepEqual([...list[b]].sort(), held[b].sort(), b);
});
