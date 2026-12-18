// node test/threads.mjs <antpar.wasm> [reps]: the kernel threads at every count from 2 to MAX_THREADS, started and
// stopped `reps` times each. Every start has to finish without the one-thread fallback, and a real job (block-scaled
// quantize of random rows) has to give one thread's bytes. Then a thread that fails to start, and one that never
// answers, each have to leave one thread, a warning and every worker stopped. Not under --cpu-prof: Node's sampler deadlocks new worker
// threads in their bootstrap there (the fallback's warning then shows it).
import { readFileSync } from "node:fs";
import { Worker } from "node:worker_threads";
import { antparHost, MAX_THREADS } from "../src/antpar.js";

const [kernelPath, repsArg] = process.argv.slice(2);
if (!kernelPath) { console.error("usage: node test/threads.mjs <antpar.wasm> [reps]"); process.exit(2); }
const reps = +(repsArg ?? 3);
const kernel = await WebAssembly.compile(readFileSync(kernelPath));
const spawn = () => new Worker(new URL("../../../Tools/web-gpu/antpar-worker-node.mjs", import.meta.url));

// Rows of K floats at 64MB, past the kernel module's [1KB, 40MB); outputs after them.
const n = 203, K = 768, KB = 32, OP_I8B_QUANT = 25;
const X = 64 << 20, OUT = X + n * K * 4 + 4096, XS = OUT + (n + 8) * K + 4096, CTX = XS + (n + 8) * (K / KB) * 4 + 4096;
const pages = Math.ceil((CTX + 4096) / 65536);

function job(par, memory) {
  const f = new Float32Array(memory.buffer, X, n * K);
  let s = 12345;
  for (let i = 0; i < f.length; i++) { s = (s * 1103515245 + 12345) >>> 0; f[i] = ((s >>> 8) / (1 << 24) - 0.5) * (1 + (i % 97)); }
  new Uint8Array(memory.buffer, OUT, XS - OUT).fill(0xaa);
  new Int32Array(memory.buffer, CTX, 7).set([X, n, K, KB, 4, OUT, XS]);
  par.imports.run(OP_I8B_QUANT, CTX, 0, n, 1);
  return new Uint8Array(memory.buffer.slice(OUT, CTX));
}

let failed = 0;
// One thread: the kernel module's own instance runs the job, no workers.
const soloMemory = new WebAssembly.Memory({ initial: pages, maximum: pages, shared: true });
const solo = await WebAssembly.instantiate(kernel, { env: { memory: soloMemory } });
solo.exports.__stack_pointer.value = (1 << 20) + (1536 << 10);
solo.exports.ant_par_init();
const want = job({ imports: { run: (op, ctx, a, b, align) => solo.exports.ant_par_main(op, ctx, a, b, align, 1) } }, soloMemory);

for (let r = 0; r < reps; r++)
  for (let t = 2; t <= MAX_THREADS; t++) {
    const memory = new WebAssembly.Memory({ initial: pages, maximum: pages, shared: true });
    const par = antparHost(t);
    const t0 = performance.now();
    await par.start(memory, kernel, spawn, { timeout: 20000 });
    const started = performance.now() - t0;
    const got = par.warning ? null : job(par, memory);
    const same = got != null && got.length === want.length && got.every((v, i) => v === want[i]);
    par.stop();
    if (!same) failed++;
    console.log(`threads ${t} rep ${r + 1}: ${par.warning ?? `started in ${started.toFixed(0)}ms`}, ${same ? "same bytes as one thread" : "FAILED"}`);
  }
// Regression for iOS Safari Moderator stack overflow (K=48, KB=24 -> i8b_quantize_rows with small block size).
{
  const mN = 64, mK = 48, mKB = 24;
  const mX = 64 << 20, mOUT = mX + mN * mK * 4 + 4096, mXS = mOUT + (mN + 8) * mK + 4096, mCTX = mXS + (mN + 8) * (mK / mKB) * 4 + 4096;
  const mPages = Math.ceil((mCTX + 4096) / 65536);
  const runSmall = (par, memory) => {
    const f = new Float32Array(memory.buffer, mX, mN * mK);
    let s = 54321;
    for (let i = 0; i < f.length; i++) { s = (s * 1103515245 + 12345) >>> 0; f[i] = ((s >>> 8) / (1 << 24) - 0.5) * 4; }
    new Uint8Array(memory.buffer, mOUT, mXS - mOUT).fill(0xaa);
    new Int32Array(memory.buffer, mCTX, 7).set([mX, mN, mK, mKB, 4, mOUT, mXS]);
    par.imports.run(OP_I8B_QUANT, mCTX, 0, mN, 1);
    return new Uint8Array(memory.buffer.slice(mOUT, mCTX));
  };
  const sMem = new WebAssembly.Memory({ initial: mPages, maximum: mPages, shared: true });
  const sInst = await WebAssembly.instantiate(kernel, { env: { memory: sMem } });
  sInst.exports.__stack_pointer.value = (1 << 20) + (1536 << 10);
  sInst.exports.ant_par_init();
  const sWant = runSmall({ imports: { run: (op, ctx, a, b, align) => sInst.exports.ant_par_main(op, ctx, a, b, align, 1) } }, sMem);
  const pMem = new WebAssembly.Memory({ initial: mPages, maximum: mPages, shared: true });
  const par = antparHost(4);
  await par.start(pMem, kernel, spawn, { timeout: 20000 });
  const pGot = par.warning ? null : runSmall(par, pMem);
  const ok = pGot != null && pGot.length === sWant.length && pGot.every((v, i) => v === sWant[i]);
  par.stop();
  if (!ok) failed++;
  console.log(`moderator K=48 KB=24 (4 threads): ${par.warning ?? (ok ? "same bytes as one thread" : "FAILED")}`);
}
// A thread that fails to start (its worker reports an error, or never answers) falls back to one thread, with a warning,
// and every worker the start made is stopped: the core then runs every kernel itself (imports.threads() is 1).
for (const [what, answer] of [["fails", (post) => post({ error: "test: refused" })], ["never answers", () => {}]]) {
  const memory = new WebAssembly.Memory({ initial: pages, maximum: pages, shared: true });
  const par = antparHost(4), made = [];
  let n = 0;
  await par.start(memory, kernel, () => {
    let w;
    if (n++ < 2) { w = spawn(); const stop = w.terminate.bind(w); w.terminate = () => { w.stopped = true; return stop(); }; }
    else { const ev = {}; w = { on: (k, f) => { ev[k] = f; }, postMessage: () => setTimeout(() => answer((d) => ev.message?.(d))), terminate: () => { w.stopped = true; } }; }
    made.push(w); return w;
  }, { timeout: 3000 });
  const ok = par.threads === 1 && par.imports.threads() === 1 && !!par.warning && par.workers.length === 0 && made.length === 3 && made.every((w) => w.stopped);
  if (!ok) failed++;
  console.log(`a thread that ${what}: ${par.warning ?? "no warning"}, ${ok ? "one thread, every worker stopped" : "FAILED"}`);
}
console.log(failed ? `${failed} failed` : "all passed");
process.exit(failed ? 1 : 0);
