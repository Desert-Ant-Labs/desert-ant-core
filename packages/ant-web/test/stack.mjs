// node --stack-size=100 test/stack.mjs <model dir> <sentences.json> [threads] [build] [native.jsonl]: Clips' core from builds/<build>
// (relaxed by default) called twice in one instance, under a 100KB stack, as small as a worker's in Safari on iOS.
// Each of a call's model runs has to start on an empty stack: before AntSession.run suspended on WASI, every awaited
// run resumed its caller one frame deeper, and the second call overflowed the worker's stack on an iPhone. Both calls
// have to finish and give the same moments, and native's ids and scores when [native.jsonl] (its first line) is given. <model dir> holds clip_tokenizer.bin and ant/clips.antk.
import { readFileSync } from "node:fs";
import { Worker } from "node:worker_threads";
import { antparHost } from "../src/antpar.js";
import { FfiWriter, FfiReader } from "../src/ffi.js";
import { WASI, File, OpenFile, ConsoleStdout, PreopenDirectory } from "../src/vendor/browser_wasi_shim/index.js";

for (const ev of ["unhandledRejection", "uncaughtException"]) process.on(ev, (e) => { console.error("FAILED", e?.stack ?? e); process.exit(1); });
const [modelDir, sentencesPath, threadsArg, build = "relaxed", nativePath] = process.argv.slice(2);
if (!sentencesPath) { console.error("usage: node --stack-size=100 test/stack.mjs <model dir> <sentences.json> [threads] [build] [native.jsonl]"); process.exit(2); }
// The bug needs a small stack and a long transcript: refuse to pass without either.
const stackKB = +(process.execArgv.join(" ").match(/--stack-size=(\d+)/)?.[1] ?? 0);
if (!stackKB || stackKB > 100) { console.error("FAILED: run under node --stack-size=100 (or smaller), or the test proves nothing"); process.exit(2); }
const threads = +(threadsArg ?? 4);
const dir = new URL(`../builds/${build}/`, import.meta.url);
const { instantiate } = await import(new URL("clips.js", dir).href);

// The memory shared (max 4GB) when kernel threads run, as worker.js makes it.
function setShared(b) {
  const leb = (n) => { const o = []; do { let x = n & 0x7f; n >>>= 7; if (n) x |= 0x80; o.push(x); } while (n); return o; };
  let p = 8; const u = () => { let r = 0, s = 0, x; do { x = b[p++]; r |= (x & 0x7f) << s; s += 7; } while (x & 0x80); return r >>> 0; };
  while (p < b.length) {
    const start = p, id = b[p++], len = u(), end = p + len;
    if (id === 5) {
      u(); const flags = b[p++], min = u();
      if (flags & 2) return b;
      const sec = [1, 3, ...leb(min), ...leb(65535)], head = [5, ...leb(sec.length), ...sec];
      const out = new Uint8Array(start + head.length + (b.length - end));
      out.set(b.subarray(0, start)); out.set(head, start); out.set(b.subarray(end), start + head.length); return out;
    }
    p = end;
  }
  throw new Error("no memory section");
}

const bytes = new Uint8Array(readFileSync(new URL("clips.wasm", dir)));
const module = await WebAssembly.compile(threads > 1 ? setShared(bytes) : bytes);
const wasi = new WASI(["ant"], [], [new OpenFile(new File([])), ConsoleStdout.lineBuffered(console.error), ConsoleStdout.lineBuffered(console.error), new PreopenDirectory("/", new Map())], { debug: false });
wasi.setInstance = (i) => { wasi.inst = i; };
const par = antparHost(threads);
const inst = await instantiate({ module, wasi, getImports: () => ({}), addToCoreImports: (o) => {
  o.antpar = par.imports; for (const k of Object.keys(o.JSHost ?? {})) o.JSHost[k] = () => { throw new Error("no JS host here"); };
} });
const memory = inst.instance.exports.memory, ex = inst.exports;
if (threads > 1) {
  await par.start(memory, await WebAssembly.compile(readFileSync(new URL("antpar.wasm", dir))),
    () => new Worker(new URL("../../../Tools/web-gpu/antpar-worker-node.mjs", import.meta.url)));
  if (par.warning) throw new Error(par.warning);
}
const antk = readFileSync(`${modelDir}/ant/clips.antk`);
const at = ex.antAlloc(antk.length);
new Uint8Array(memory.buffer, at, antk.length).set(antk);
ex.antRegister("ant/clips.antk", at, antk.length);
const handle = ex.createSelfHosted({ "clip_tokenizer.bin": new Uint8Array(readFileSync(`${modelDir}/clip_tokenizer.bin`)) });
ex.antPackNow?.();

const sentences = JSON.parse(readFileSync(sentencesPath, "utf8"));
// 64 sentences (the public transcript) overflowed a 100KB stack before the fix; fewer may not.
if (sentences.length < 64) { console.error(`FAILED: ${sentences.length} sentences; the test needs at least 64 to run enough batches`); process.exit(2); }
// A call that never settles fails here rather than hanging on the kernel threads.
setTimeout(() => { console.error("FAILED: a call did not settle within 15 minutes"); process.exit(1); }, 15 * 60e3).unref();
const input = new FfiWriter().strings(sentences).done(), options = new FfiWriter().u32(0).done();
const calls = [];
for (let c = 0; c < 2; c++) {
  const t = performance.now();
  const rd = new FfiReader(await ex.run(handle, input, options, null, null)), moments = [];
  for (let i = 0, n = rd.u32(); i < n; i++) {
    const ids = []; for (let j = 0, k = rd.u32(); j < k; j++) ids.push(rd.u32());
    moments.push({ ids, text: rd.str(), score: rd.f64(), percentile: rd.f64(), dur: rd.f64() });
  }
  calls.push(JSON.stringify(moments));
  console.log(`call ${c + 1}: ${moments.length} moments in ${((performance.now() - t) / 1000).toFixed(1)}s`);
}
par.stop();
if (calls[0] === "[]") { console.error("FAILED: no moments"); process.exit(1); }
if (calls[0] !== calls[1]) { console.error("FAILED: the second call's moments differ from the first's"); process.exit(1); }
if (nativePath) {
  const ref = JSON.parse(readFileSync(nativePath, "utf8").split("\n")[0]).moments, got = JSON.parse(calls[0]);
  const same = got.length === ref.length && got.every((m, i) => JSON.stringify(m.ids) === JSON.stringify(ref[i].ids) && m.score === ref[i].score);
  if (!same) { console.error("FAILED: the moments differ from native's ids or scores"); process.exit(1); }
  console.log("same ids and scores as native");
}
console.log(`${threads} threads, two calls under --stack-size=${stackKB}: passed`);
process.exit(0);
