// worker.js's GPU paths for Voz on a stubbed core and a stubbed GPU encoder (support/worker-fixture.mjs): what the
// runtime holds when the GPU fails at load, and the CPU helper beside it.
import { test, after, afterEach } from "node:test";
import assert from "node:assert/strict";
import { rmSync } from "node:fs";
import { fixture, antk, BASE } from "./support/worker-fixture.mjs";

const fx = fixture({
  models: {
    voz: { kind: "voz", family: "conformer", files: { "meta.web.json": new TextEncoder().encode("{}"),
      "vocab.json": new TextEncoder().encode("[]"), "embedding.f16": new Uint8Array(16), "ant/encoder.antk": antk() } },
  },
  cores: { simd128: ["voz"] },
});
after(() => rmSync(fx.dir, { recursive: true, force: true }));
afterEach(() => { for (const k of ["__antGpu", "__antCpu", "__antGpuLost", "__antSplit", "__antYield", "__antGpuSlots"]) delete globalThis[k]; });

const load = { name: "voz", baseUrl: `${BASE}voz/`, cache: false };
const packs = (w) => w.test.calls.filter(([c]) => c === "antPackNow" || c === "antPackTransient");

/// A GPU encoder whose encodeMel is `encodeMel`, and what was done to its device.
function gpu(encodeMel) {
  const device = { destroyed: 0, destroy() { this.destroyed++; } };
  return { device, startGpu: async () => ({ encoder: { sub: true, adapter: "test", product: "qmmf", exact: "qmmf", device, encodeMel, layers: async () => {} } }) };
}

for (const lowMemory of [false, true]) {
  test(`a GPU that fails its probe leaves the CPU kernels encoding, its device destroyed (lowMemory ${lowMemory})`, async () => {
    const g = gpu(async () => { throw new Error("device lost"); });
    const w = await fx.worker({ startGpu: g.startGpu });
    assert.equal((await w.call("init", { build: "simd128", threads: 1, gpu: true, lowMemory })).error, undefined);
    const r = await w.call("loadModel", load);
    assert.equal(r.error, undefined, r.error?.message);
    assert.equal(r.result.gpu, false);
    assert.match(r.result.gpuReason, /the GPU encoder did not start: device lost/);
    assert.equal(g.device.destroyed, 1);
    assert.equal(globalThis.__antGpu, undefined);
    // The CPU's int8 copies made now, or one matrix at a time under lowMemory: never left transient by the GPU.
    assert.deepEqual(packs(w).at(-1), lowMemory ? ["antPackTransient", true] : ["antPackNow"]);
  });
}

/// The CPU helper's worker: answers init and loadModel (or fails them with `fail`), never a window.
class Helper {
  static all = [];
  constructor() { this.terminated = false; Helper.all.push(this); }
  postMessage(m) {
    if (m.op !== "init" && m.op !== "loadModel") return;
    queueMicrotask(() => this.onmessage({ data: m.op === Helper.fail ? { id: m.id, error: { code: "memory", message: "no room" } } : { id: m.id, result: {} } }));
  }
  terminate() { this.terminated = true; }
}
const settles = (p, ms = 200) => Promise.race([p.then(() => "resolved", (e) => e), new Promise((r) => setTimeout(() => r("pending"), ms))]);
const split = { build: "simd128", threads: 1, gpu: "force", split: 3, cpuThreads: 2 };

test("a CPU helper that dies rejects what waits on it and every later call, and leaves the runtime", async (t) => {
  t.after(() => { delete globalThis.Worker; delete globalThis.__antCpuLost; Helper.all = []; });
  globalThis.Worker = Helper;
  const w = await fx.worker({ startGpu: gpu(async () => [1]).startGpu });
  await w.call("init", split);
  const r = await w.call("loadModel", load);
  assert.equal(r.error, undefined, r.error?.message);
  assert.equal(r.result.cpuHelper, 2);
  const cpu = globalThis.__antCpu, helper = Helper.all[0];
  const waiting = cpu.encode(0, 1, 1, 0);
  helper.onerror({ message: "out of memory" });
  assert.match(String(await settles(waiting)), /the CPU helper stopped: out of memory/);
  assert.equal(helper.terminated, true);
  assert.equal(globalThis.__antCpu, undefined, "the core encodes on its own thread from here");
  assert.match(String(await settles(cpu.encode(0, 1, 1, 0))), /the CPU helper stopped/, "a later call rejects at once");
  const tr = await w.call("transcribe", { samples: new Float32Array(16) });
  assert.match(tr.result.cpuHelperLost, /out of memory/);
});

test("a CPU helper that fails to load is stopped, and the runtime runs without it", async (t) => {
  t.after(() => { delete globalThis.Worker; delete Helper.fail; Helper.all = []; });
  globalThis.Worker = Helper;
  Helper.fail = "loadModel";
  const w = await fx.worker({ startGpu: gpu(async () => [1]).startGpu });
  await w.call("init", split);
  const r = await w.call("loadModel", load);
  assert.equal(r.error, undefined, r.error?.message);
  assert.match(r.result.cpuHelper, /no helper: no room/);
  assert.equal(Helper.all[0].terminated, true);
  assert.equal(globalThis.__antCpu, undefined);
});

/// OPFS's root as the probe cache uses it, in memory (no model file cache: getDirectoryHandle refuses).
function opfs() {
  const files = new Map();
  const handle = (n) => ({ getFile: async () => ({ text: async () => files.get(n) }),
    createWritable: async () => ({ write: async (s) => files.set(n, s), close: async () => {} }) });
  const root = { getFileHandle: async (n, o) => { if (!files.has(n) && !o?.create) throw new Error("NotFoundError"); return handle(n); },
    getDirectoryHandle: async () => { throw new Error("no model cache here"); } };
  return { files, storage: { getDirectory: async () => root } };
}

test("a GPU lost mid-run keeps a device on the CPU kernels for a day, then the probe runs again", async (t) => {
  const nav = Object.getOwnPropertyDescriptor(globalThis, "navigator");
  t.after(() => Object.defineProperty(globalThis, "navigator", nav));
  const fs = opfs();
  Object.defineProperty(globalThis, "navigator", { value: { storage: fs.storage, userAgent: "test" }, configurable: true, writable: true });
  let probes = 0;
  const g = gpu(async () => { probes++; return [1]; });
  const start = async () => {
    delete globalThis.__antGpuLost;
    const w = await fx.worker({ startGpu: g.startGpu });
    await w.call("init", { build: "simd128", threads: 1, gpu: true });
    const r = await w.call("loadModel", load);
    assert.equal(r.error, undefined, r.error?.message);
    return { w, r: r.result };
  };

  let { w, r } = await start();
  assert.equal(r.gpu, true);
  assert.equal(probes, 2, "the probe ran");
  globalThis.__antGpuLost = "device lost";
  assert.equal((await w.call("transcribe", { samples: new Float32Array(16) })).result.gpuLost, "device lost");

  ({ r } = await start());
  assert.equal(r.gpu, false, "the loss is remembered");
  assert.equal(r.gpuProbe.cached, true);
  assert.equal(probes, 2);

  const cache = JSON.parse(fs.files.get("ant-gpu-probe.json"));
  for (const k of Object.keys(cache)) { assert.ok(cache[k].lost); cache[k].at -= 25 * 3600e3; }
  fs.files.set("ant-gpu-probe.json", JSON.stringify(cache));
  ({ r } = await start());
  assert.equal(probes, 4, "a day on, the probe runs again");
  assert.equal(r.gpu, true);
});

/// A GPU encoder whose windows come out as `window` (640 values a frame, one frame) in the core's memory.
function writing(window) {
  const device = { destroyed: 0, destroy() { this.destroyed++; } };
  let windows = 0;
  const startGpu = async (exports, memory) => ({ encoder: { sub: { outW: 640 }, adapter: "test", product: "qmmf", exact: "qmmf", device, layers: async () => {},
    encodeMel: async (ptrs, ns, keys, out) => { windows++; new Float32Array(memory.buffer, out, 640).set(window); return [1]; } } });
  return { device, startGpu, windows: () => windows };
}
const cpuOut = new Float32Array(640).map((_, i) => i / 7);
const offByOne = cpuOut.map((v, i) => (i === 3 ? v + 1e-6 : v));

test("a GPU whose window isn't the CPU kernels' bit for bit leaves the CPU kernels encoding, and says why", async () => {
  const g = writing(offByOne);
  const w = await fx.worker({ startGpu: g.startGpu, cpuOut });
  await w.call("init", { build: "simd128", threads: 1, gpu: true });
  const r = (await w.call("loadModel", load)).result;
  assert.equal(r.gpu, false);
  assert.equal(r.gpuMode, "cpu");
  assert.equal(r.gpuProbe.exact, false);
  assert.match(r.gpuReason, /differs from the CPU kernels' on this device \(1 of 640 values in a window\)/);
  assert.equal(g.device.destroyed, 1);
  assert.equal(globalThis.__antGpu, undefined);
  assert.deepEqual(packs(w).at(-1), ["antPackNow"]);
});

test("a GPU whose window is the CPU kernels' bit for bit encodes, and says why", async () => {
  const g = writing(cpuOut);
  const w = await fx.worker({ startGpu: g.startGpu, cpuOut, cpuMs: 50 });
  await w.call("init", { build: "simd128", threads: 1, gpu: true });
  const r = (await w.call("loadModel", load)).result;
  assert.equal(r.gpu, true);
  assert.equal(r.gpuProbe.exact, true);
  assert.notEqual(r.gpuMode, "cpu");
  assert.match(r.gpuReason, /with the same output bit for bit/);
});

test("gpu: \"force\" keeps a GPU whose output differs, without the probe", async () => {
  const g = writing(offByOne);
  const w = await fx.worker({ startGpu: g.startGpu, cpuOut });
  await w.call("init", { build: "simd128", threads: 1, gpu: "force" });
  const r = (await w.call("loadModel", load)).result;
  assert.equal(r.gpu, true);
  assert.equal(r.gpuProbe, undefined);
  assert.equal(g.windows(), 0);
  assert.match(r.gpuReason, /force/);
});

test("a page's later loads keep its first load's choice: the CPU kernels without asking for an adapter", async () => {
  let asked = 0;
  const w = await fx.worker({ startGpu: async () => { asked++; return { reason: "no WebGPU adapter" }; } });
  await w.call("init", { build: "simd128", threads: 1, gpu: true });
  const r = (await w.call("loadModel", { ...load, gpuChoice: { useGpu: false, reason: "the CPU kernels are faster on this device" } })).result;
  assert.equal(asked, 0);
  assert.equal(r.gpu, false);
  assert.equal(r.gpuMode, "cpu");
  assert.match(r.gpuReason, /faster on this device \(this page's first Voz load chose the CPU kernels\)/);
});

test("a page's later loads keep its first load's GPU without probing again, and say so when its adapter is gone", async () => {
  const probe = { gpuMs: 10, cpuMs: 40, mode: "gpu", useGpu: true, exact: true };
  const g = writing(offByOne);
  let w = await fx.worker({ startGpu: g.startGpu, cpuOut });
  await w.call("init", { build: "simd128", threads: 1, gpu: true });
  let r = (await w.call("loadModel", { ...load, gpuChoice: { useGpu: true, reason: "", adapter: "test", probe } })).result;
  assert.equal(r.gpu, true);
  assert.equal(g.windows(), 0, "no probe ran");
  assert.equal(r.gpuProbe.pinned, true);
  assert.match(r.gpuReason, /this page's first Voz load chose it/);

  w = await fx.worker({ startGpu: async () => ({ reason: "no WebGPU adapter" }) });
  await w.call("init", { build: "simd128", threads: 1, gpu: true });
  r = (await w.call("loadModel", { ...load, gpuChoice: { useGpu: true, reason: "", adapter: "test", probe } })).result;
  assert.equal(r.gpu, false);
  assert.match(r.gpuReason, /the GPU this page's first Voz load chose is gone \(no WebGPU adapter\)/);
});
