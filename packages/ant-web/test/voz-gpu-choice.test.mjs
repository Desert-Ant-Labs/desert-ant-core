// Voz's page side: the GPU or CPU choice of a page's first load with gpu: true goes to every later load on that page.
import { test } from "node:test";
import assert from "node:assert/strict";

/// A runtime worker that answers init and loadModel, the GPU's outcome from `outcomes` in turn.
const seen = [], outcomes = [];
globalThis.Worker = class {
  postMessage({ id, op, args }) {
    let result = {};
    if (op === "init") result = { build: "simd128", threads: 1, gpu: false, gpuAsked: args.gpu, timing: {} };
    if (op === "loadModel") { seen.push(args.gpuChoice ?? null); result = { timing: {}, ...outcomes.shift() }; }
    queueMicrotask(() => this.onmessage({ data: { id, result } }));
  }
  terminate() {}
};
const { Voz } = await import("../voz.js");
const opts = { modelBaseUrl: "https://example.test/voz/", cache: false };

test("a page's first gpu: true load chooses, and its later loads are handed that choice", async () => {
  outcomes.push({ gpu: false }, { gpu: false, gpuMode: "cpu", gpuReason: "no WebGPU adapter" }, { gpu: false, gpuMode: "cpu", gpuReason: "kept" });
  await Voz.load({ ...opts, gpu: false });
  assert.equal(seen.at(-1), null, "gpu: false hands nothing on");
  await Voz.load({ ...opts, gpu: true });
  assert.equal(seen.at(-1), null, "the first gpu: true load chooses");
  const second = await Voz.load({ ...opts, gpu: true });
  assert.deepEqual(seen.at(-1), { useGpu: false, reason: "no WebGPU adapter", adapter: undefined, probe: undefined });
  assert.equal(second.info.gpuReason, "kept");
});
