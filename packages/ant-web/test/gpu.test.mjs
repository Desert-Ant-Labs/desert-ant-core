// The GPU encoder on a fake WebGPU device: buffers past the device's limits refuse the encoder, and an error the GPU
// reports for a call's work rejects that call instead of handing back what the buffers held.
import { test } from "node:test";
import assert from "node:assert/strict";

globalThis.GPUBufferUsage ??= { MAP_READ: 1, COPY_SRC: 4, COPY_DST: 8, UNIFORM: 64, STORAGE: 128 };
globalThis.GPUMapMode ??= { READ: 1 };
const { GpuEncoder, startGpu, softwareAdapter } = await import("../src/gpu.js");

const plan = { width: 1024, ff: 4096, heads: 8, maxFrames: 188, kernel: 9, layers: 1 };

/// A device that runs nothing: readbacks hold zeros, and each pair of popped scopes reports `errors.shift()`.
function fakeDevice(limits = {}) {
  const d = {
    limits: { maxBufferSize: 2 ** 31, maxStorageBufferBindingSize: 2 ** 31, maxComputeWorkgroupsPerDimension: 65535, ...limits },
    depth: 0, errors: [], listeners: {},
    createBuffer({ size }) {
      const data = new ArrayBuffer(size);
      return { size, mapAsync: async () => {}, getMappedRange: (o = 0, n = size) => data.slice(o, o + n), unmap() {}, destroy() {} };
    },
    queue: { writeBuffer() {}, submit() {}, onSubmittedWorkDone: async () => {} },
    createCommandEncoder: () => ({ beginComputePass: () => ({ setPipeline() {}, setBindGroup() {}, dispatchWorkgroups() {}, end() {} }),
      copyBufferToBuffer() {}, finish: () => ({}) }),
    pushErrorScope() { d.depth++; },
    popErrorScope() { d.depth--; return Promise.resolve(d.depth % 2 ? null : d.errors.shift() ?? null); },
    addEventListener(type, f) { d.listeners[type] = f; },
  };
  return d;
}

function encoder(device, memory) {
  const e = new GpuEncoder(device, {}, memory, plan, { f16: false, batchFrames: 188, windows: 1 });
  e.L = [];
  return e;
}

test("a buffer past the device's limits refuses the encoder", () => {
  for (const limit of ["maxBufferSize", "maxStorageBufferBindingSize"]) {
    assert.throws(() => encoder(fakeDevice({ [limit]: 1 << 20 }), new WebAssembly.Memory({ initial: 1 })),
      /buffer is past this GPU's limits/, limit);
  }
});

test("a validation error rejects the call and leaves the core's memory as it was", async () => {
  const device = fakeDevice(), memory = new WebAssembly.Memory({ initial: 16 });
  const e = encoder(device, memory);
  const x = new Float32Array(memory.buffer, 0, 188 * 1024).fill(7);
  device.errors.push({ message: "binding size past the limit" });
  await assert.rejects(e.layers(0, 188, [188], [188]), /the GPU refused the work: binding size past the limit/);
  assert.ok(x.every((v) => v === 7), "nothing written back");
  assert.equal(device.depth, 0, "every scope pushed was popped");
  // The device's state is not trusted after that: later calls refuse too.
  await assert.rejects(e.layers(0, 188, [188], [188]), /reported an error earlier/);
});

test("calls without errors write their results, in flight together", async () => {
  const device = fakeDevice(), memory = new WebAssembly.Memory({ initial: 16 });
  const e = encoder(device, memory);
  const x = new Float32Array(memory.buffer, 0, 188 * 1024).fill(7);
  await Promise.all([e.layers(0, 188, [188], [188]), e.layers(0, 188, [188], [188])]);
  assert.ok(x.every((v) => v === 0), "the readback's zeros");
  assert.equal(device.depth, 0);
});

test("an error outside any call's scope refuses the calls after it", async () => {
  const device = fakeDevice(), memory = new WebAssembly.Memory({ initial: 16 });
  const e = encoder(device, memory);
  device.listeners.uncapturederror({ error: { message: "lost a pipeline" } });
  await assert.rejects(e.layers(0, 188, [188], [188]), /reported an error earlier: lost a pipeline/);
});

test("a software adapter is known by its fallback flag or its name, a hardware one isn't", () => {
  for (const info of [{ isFallbackAdapter: true }, { vendor: "google", architecture: "swiftshader" },
    { description: "SwiftShader Device (Subzero)" }, { description: "llvmpipe (LLVM 17.0.6, 256 bits)" }, { device: "lavapipe" }])
    assert.equal(softwareAdapter({ info }), true, JSON.stringify(info));
  assert.equal(softwareAdapter({ isFallbackAdapter: true, info: {} }), true, "the older flag on the adapter");
  for (const info of [{ vendor: "amd", architecture: "rdna-3" }, { vendor: "apple", architecture: "metal-3" },
    { vendor: "intel", architecture: "xe-lpg", description: "Intel(R) Graphics" }, {}])
    assert.equal(softwareAdapter({ info }), false, JSON.stringify(info));
});

test("startGpu leaves a software adapter alone unless asked: no device, no weights on it", async () => {
  const plan = { width: 1024, heads: 8 };
  let devices = 0;
  const adapter = { info: { vendor: "google", architecture: "swiftshader" }, features: new Set(), limits: {},
    requestDevice: async () => { devices++; throw new Error("stop here: the device is all this test checks"); } };
  const gpu = Object.getOwnPropertyDescriptor(globalThis, "navigator");
  Object.defineProperty(globalThis, "navigator", { value: { gpu: { requestAdapter: async () => adapter } }, configurable: true });
  try {
    const exports = { antGpuPlan: () => JSON.stringify(plan) };
    const r = await startGpu(exports, null);
    assert.match(r.reason, /software one, which the CPU kernels outrun/);
    assert.equal(devices, 0);
    await assert.rejects(startGpu(exports, null, { software: true }), /stop here/);
    assert.equal(devices, 1, "gpu: \"force\" still takes it");
  } finally {
    if (gpu) Object.defineProperty(globalThis, "navigator", gpu); else delete globalThis.navigator;
  }
});

