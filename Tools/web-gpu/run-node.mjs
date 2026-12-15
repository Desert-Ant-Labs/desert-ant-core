// WEB PROTOTYPE: Voz on the Ant Kernels' wasm core in Node, the page's run without a browser.
//
//   node run-node.mjs --core <dir> --model <dir> --kernel <antpar.wasm> [--threads n] [--batch windows] [--lanes windows] [--runs n] [--out dir] clip.wav...
//
// --core: a built core (cores/relaxed), patched by patch-core.mjs when threads > 1 (VozWeb-shared.wasm); --model: the
// browser sidecars (meta.web.json, vocab.json, embedding.f16) and ant/encoder.antk. Writes <out>/<clip>.json with
// the timings and transcript, and <out>/<clip>.window/ with the first window's features and projections.
import { readFileSync, writeFileSync, mkdirSync } from "node:fs";
import { basename, join } from "node:path";
import { Worker } from "node:worker_threads";
import { antparHost } from "./antpar.js";
import { readWav } from "./wav.mjs";

const args = process.argv.slice(2), opt = {}, clips = [];
for (let i = 0; i < args.length; i++) args[i].startsWith("--") ? (opt[args[i].slice(2)] = args[++i]) : clips.push(args[i]);
const threads = +(opt.threads ?? 1), runs = +(opt.runs ?? 1), out = opt.out ?? "results", batch = +(opt.batch ?? 1), lanes = +(opt.lanes ?? 1);
const { instantiate } = await import(join(opt.core, "instantiate.js"));
const { WASI, File, OpenFile, ConsoleStdout, PreopenDirectory } = await import(opt.shim ?? "@bjorn3/browser_wasi_shim");
const wasi = new WASI(["VozWeb.wasm"], [], [new OpenFile(new File([])), ConsoleStdout.lineBuffered(console.log),
  ConsoleStdout.lineBuffered(console.error), new PreopenDirectory("/", new Map())], { debug: false });
wasi.setInstance = (i) => { wasi.inst = i; };
const par = antparHost(threads);
const shared = threads > 1;
const module = await WebAssembly.compile(readFileSync(join(opt.core, shared ? "VozWeb-shared.wasm" : "VozWeb.wasm")));
const fail = () => { throw new Error("dalModelHost is not used"); };
const { exports, instance } = await instantiate({
  module, wasi,
  getImports: () => ({}),
  addToCoreImports: (o) => {
    o.antpar = par.imports;
    for (const k of Object.keys(o.JSHost ?? {})) o.JSHost[k] = fail;
  },
});
if (shared) {
  const kernel = await WebAssembly.compile(readFileSync(opt.kernel));
  await par.start(instance.exports.memory, kernel, () => new Worker(new URL("./antpar-worker-node.mjs", import.meta.url)));
}
const t0 = performance.now();
const f = (n) => new Uint8Array(readFileSync(join(opt.model, n)));
const enc = readFileSync(join(opt.model, "ant/encoder.antk"));
const at = exports.antAlloc(enc.length);
new Uint8Array(instance.exports.memory.buffer, at, enc.length).set(enc);
exports.loadAnt(f("meta.web.json"), f("vocab.json"), f("embedding.f16"), at, enc.length, batch, lanes);
const load = (performance.now() - t0) / 1000;
console.log("load", load.toFixed(2), "s, threads", threads);
mkdirSync(out, { recursive: true });
let dumped = false;
for (const clip of clips) {
  const samples = readWav(readFileSync(clip));
  const times = [], ant = [];
  let text = "", words = [], trace = "";
  for (let i = 0; i < runs; i++) {
    exports.antTrace?.();
    const before = exports.antTimes().split(" ").map(Number);
    const t = performance.now();
    const r = await exports.transcribe(samples, () => {}, null);
    times.push((performance.now() - t) / 1000);
    const after = exports.antTimes().split(" ").map(Number);
    ant.push(after.map((v, k) => v - before[k]));
    text = r.text; words = r.words.map((w) => [w.text, w.start, w.end]);
    trace = exports.antTrace?.() ?? "";
  }
  const id = basename(clip, ".wav"), duration = samples.length / 16000;
  const res = { id, threads, runtime: "node " + process.version, load, duration, times, speed: times.map((t) => duration / t), ant, text, words, trace };
  writeFileSync(join(out, id + ".json"), JSON.stringify(res));
  writeFileSync(join(out, id + ".hyp"), text + "\n");
  console.log(id, times.map((t) => t.toFixed(2)).join(" "), "s,", (duration / Math.min(...times)).toFixed(1) + "x");
  if (!dumped) {
    // The first window's features and projections, for AntEncRun's check on the native kernels.
    const [fa, n, keys, oa, frames] = exports.antFirstWindow().split(" ").map(Number);
    const mem = instance.exports.memory.buffer, dir = join(out, id + ".window");
    mkdirSync(dir, { recursive: true });
    writeFileSync(join(dir, "feats.f32"), new Uint8Array(mem.slice(fa, fa + n * 128 * 4)));
    writeFileSync(join(dir, "out.f32"), new Uint8Array(mem.slice(oa, oa + frames * 640 * 4)));
    writeFileSync(join(dir, "window.json"), JSON.stringify({ n, keys, frames }));
    dumped = true;
  }
}
par.stop();
process.exit(0);
