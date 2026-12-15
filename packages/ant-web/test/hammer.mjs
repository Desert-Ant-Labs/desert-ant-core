// node test/hammer.mjs <antpar.wasm> [jobs=2000000] [threads=24]: short jobs of alternating sizes on the kernel
// threads, back to back, the pattern under which a worker still draining one job raced the main thread publishing the
// next. A small job leaves its claim word at a small piece count; the next, larger job's count then let a late worker
// take a chunk under the old tag and add it to `done` after the reset, so `done` passed the job's pieces and the main
// thread spun forever. The run happens in a child process with a time limit: a spin is a hang, which only a parent can
// report. Every 1,000th job's bytes are checked against one thread's.
import { readFileSync } from "node:fs";
import { spawnSync } from "node:child_process";
import { fileURLToPath } from "node:url";
import { Worker } from "node:worker_threads";
import { antparHost } from "../src/antpar.js";

const [kernelPath, jobsArg, threadsArg, child] = process.argv.slice(2);
if (!kernelPath) { console.error("usage: node test/hammer.mjs <antpar.wasm> [jobs] [threads]"); process.exit(2); }
const jobs = +(jobsArg ?? 2000000), threads = +(threadsArg ?? 24), limit = 120;

if (child !== "--child") {
  const r = spawnSync(process.execPath, [fileURLToPath(import.meta.url), kernelPath, String(jobs), String(threads), "--child"],
    { stdio: "inherit", timeout: limit * 1000 });
  if (r.error?.code === "ETIMEDOUT" || r.signal) { console.log(`FAILED: no answer within ${limit}s (a job never finished)`); process.exit(1); }
  process.exit(r.status ?? 1);
}

const kernel = await WebAssembly.compile(readFileSync(kernelPath));
const spawn = () => new Worker(new URL("../../../Tools/web-gpu/antpar-worker-node.mjs", import.meta.url));
// Block-scaled quantize of rows of K floats at 64MB, past the kernel module's [1KB, 40MB): the smallest real job.
const K = 32, KB = 32, OP_I8B_QUANT = 25, SIZES = [3, 97, 5, 203, 2, 61];
const N = Math.max(...SIZES), X = 64 << 20, OUT = X + N * K * 4 + 4096, XS = OUT + (N + 8) * K + 4096, CTX = XS + (N + 8) * 4 + 4096;
const pages = Math.ceil((CTX + 4096) / 65536);

function fill(memory) {
  const f = new Float32Array(memory.buffer, X, N * K);
  let s = 12345;
  for (let i = 0; i < f.length; i++) { s = (s * 1103515245 + 12345) >>> 0; f[i] = ((s >>> 8) / (1 << 24) - 0.5) * (1 + (i % 97)); }
}
const bytes = (memory, n) => new Uint8Array(memory.buffer.slice(OUT, OUT + n * K));
const ctx = (memory, n) => new Int32Array(memory.buffer, CTX, 7).set([X, n, K, KB, 4, OUT, XS]);

const soloMemory = new WebAssembly.Memory({ initial: pages, maximum: pages, shared: true });
const solo = await WebAssembly.instantiate(kernel, { env: { memory: soloMemory } });
solo.exports.__stack_pointer.value = (1 << 20) + (1536 << 10);
solo.exports.ant_par_init();
fill(soloMemory);
const want = SIZES.map((n) => { ctx(soloMemory, n); solo.exports.ant_par_main(OP_I8B_QUANT, CTX, 0, n, 1, 1); return bytes(soloMemory, n); });

const memory = new WebAssembly.Memory({ initial: pages, maximum: pages, shared: true });
fill(memory);
const par = antparHost(threads);
await par.start(memory, kernel, spawn, { timeout: 20000 });
if (par.warning) { console.log(`FAILED: ${par.warning}`); process.exit(1); }
let wrong = 0;
const t0 = performance.now();
for (let j = 0; j < jobs; j++) {
  const k = j % SIZES.length, n = SIZES[k];
  ctx(memory, n);
  par.imports.run(OP_I8B_QUANT, CTX, 0, n, 1);
  // A full check every 1,000 jobs: the bytes are the same every time, and a check per job would hide the race.
  if (j % 1000 < SIZES.length) { const got = bytes(memory, n); if (!got.every((v, i) => v === want[k][i])) wrong++; }
}
par.stop();
console.log(`${jobs} jobs on ${threads} threads in ${((performance.now() - t0) / 1000).toFixed(1)}s, ${wrong ? `${wrong} with wrong bytes, FAILED` : "every checked job one thread's bytes"}`);
process.exit(wrong ? 1 : 0);
