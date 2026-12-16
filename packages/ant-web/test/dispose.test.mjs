// The end of a runtime: its kernel threads stop before its worker is terminated, and the page never holds the core's
// memory unasked. Safari on iOS gives a page about three such memories and frees neither a held one nor one whose
// threads were terminated asleep, so a page that loads one model after another ran out at the third.
import { test, after } from "node:test";
import assert from "node:assert/strict";
import { rmSync } from "node:fs";
import { fixture, antk, BASE } from "./support/worker-fixture.mjs";

const fx = fixture({ models: { good: { family: "text", files: { "ant/good.antk": antk({ family: 3 }) } } }, cores: { simd128: ["good"] } });
after(() => rmSync(fx.dir, { recursive: true, force: true }));

/// A runtime worker that answers init, and records what the page does to it.
class PageWorker {
  static last;
  log = []; inits = [];
  constructor() { PageWorker.last = this; }
  postMessage(m) {
    this.log.push(m.stop ? "stop" : m.op);
    if (m.op === "init") { this.inits.push(m.args); queueMicrotask(() => this.onmessage({ data: { id: m.id, result: {} } })); }
  }
  terminate() { this.log.push("terminate"); }
}

test("dispose terminates the worker once its kernel threads have stopped", async () => {
  globalThis.Worker = PageWorker;
  const { AntRuntime } = await import("../index.js");
  const rt = await AntRuntime.load(), w = PageWorker.last;
  const waiting = rt.call("run", {});
  rt.dispose();
  await assert.rejects(waiting, { code: "disposed" });
  await assert.rejects(rt.call("run", {}), { code: "disposed" });
  assert.deepEqual(w.log, ["init", "run", "stop"]);
  w.onmessage({ data: { stopped: true } });
  assert.deepEqual(w.log, ["init", "run", "stop", "terminate"]);
});

test("dispose terminates a worker that doesn't answer", async (t) => {
  globalThis.Worker = PageWorker;
  const { AntRuntime } = await import("../index.js");
  const rt = await AntRuntime.load(), w = PageWorker.last;
  t.mock.timers.enable({ apis: ["setTimeout"] });
  rt.dispose();
  assert.equal(w.log.at(-1), "stop");
  t.mock.timers.tick(1000);
  assert.equal(w.log.at(-1), "terminate");
});

test("a page asks for the kernel threads' memory with __antDiagnose", async () => {
  globalThis.Worker = PageWorker;
  const { AntRuntime } = await import("../index.js");
  await AntRuntime.load();
  assert.equal(PageWorker.last.inits[0].diagnose, false);
  globalThis.__antDiagnose = true;
  try { await AntRuntime.load(); } finally { delete globalThis.__antDiagnose; }
  assert.equal(PageWorker.last.inits[0].diagnose, true);
});

/// A stand-in for antpar.wasm: the globals and functions antpar.js uses, each function returning 0.
function kernelModule() {
  const text = (t) => [t.length, ...new TextEncoder().encode(t)], section = (id, b) => [id, b.length, ...b];
  const funcs = ["ant_par_init", "ant_par_main", "ant_par_job", "ant_par_where", "ant_par_stop"], globals = ["__data_end", "__stack_pointer"];
  return new Uint8Array([0, 97, 115, 109, 1, 0, 0, 0,
    ...section(1, [1, 0x60, 0, 1, 0x7f]),
    ...section(3, [funcs.length, ...funcs.map(() => 0)]),
    ...section(6, [2, 0x7f, 0, 0x41, 0, 0x0b, 0x7f, 1, 0x41, 0, 0x0b]),
    ...section(7, [funcs.length + 2, ...funcs.flatMap((f, n) => [...text(f), 0, n]), ...globals.flatMap((g, n) => [...text(g), 3, n])]),
    ...section(10, [funcs.length, ...funcs.flatMap(() => [4, 0, 0x41, 0, 0x0b])])]);
}

/// A kernel thread that starts at once.
class KernelThread {
  static all = [];
  terminated = false;
  constructor() { KernelThread.all.push(this); }
  postMessage() { queueMicrotask(() => this.onmessage({ data: "ready" })); }
  terminate() { this.terminated = true; }
}

/// A worker with the model loaded on three threads, as a cross-origin isolated page gets them.
async function threaded(t, options) {
  const before = { Worker: globalThis.Worker, crossOriginIsolated: globalThis.crossOriginIsolated };
  t.after(() => Object.assign(globalThis, before));
  Object.assign(globalThis, { Worker: KernelThread, crossOriginIsolated: true });
  KernelThread.all = [];
  const w = await fx.worker({ wasm: { antpar: kernelModule() } });
  assert.equal((await w.call("init", { build: "simd128", threads: 3, ...options })).result.threads, 3);
  const r = await w.call("loadModel", { name: "good", baseUrl: `${BASE}good/`, cache: false });
  assert.equal(r.result?.threads, 3, r.error?.message);
  assert.equal(KernelThread.all.length, 2);
  return w;
}

test("a threaded worker stops its kernel threads and drops its core on stop", async (t) => {
  const w = await threaded(t);
  w.stop();
  assert.ok(KernelThread.all.every((k) => k.terminated));
  assert.deepEqual(w.posted.at(-1), { stopped: true });
  assert.equal((await w.call("run", { input: new Uint8Array(1) })).error.code, "state");
});

test("a threaded worker posts its memory only when the page asks", async (t) => {
  assert.ok((await threaded(t)).posted.every((m) => !m.diag));
  const asked = (await threaded(t, { diagnose: true })).posted.filter((m) => m.diag);
  assert.equal(asked.length, 1);
  assert.ok(asked[0].diag.buffer.byteLength > 0);
});
