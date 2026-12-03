import { test } from "node:test";
import assert from "node:assert/strict";
import {
  compileModel,
  makeLiteRtHost,
  makeModelHostSeam,
  loadLiteRt,
  assertBrowserRuntime,
  fetchSelfHostedModel,
} from "../src/litert.js";

// A fake LiteRT.js: records compiled models and tensor lifecycle so we can
// assert the host marshals I/O and frees every tensor (LiteRT.js is manual).
function fakeLiteRt() {
  const deleted = [];
  class Tensor {
    constructor(data, dims) { this.data = data; this.dims = dims; this.deleted = false; }
    delete() { this.deleted = true; deleted.push(this); }
  }
  function makeOutput(name, floats) {
    const arr = Float32Array.from(floats);
    return {
      deleted: false,
      toTypedArray: () => arr,
      type: { dtype: "float32", layout: { dimensions: [floats.length] } },
      moveTo: async () => makeOutput(name, floats),
      delete() { this.deleted = true; deleted.push(this); },
    };
  }
  const loadAndCompile = async (bytes) => ({
    bytes,
    run: async (feeds) => {
      // echo: return one output "probs" = [sum of first input's data length]
      const first = Object.values(feeds)[0];
      return { probs: makeOutput("probs", [first.data.length]) };
    },
  });
  return { Tensor, loadAndCompile, deleted, loadLiteRt: async () => {} };
}

test("makeLiteRtHost reports the last dimension a compiled model declares for an input", async () => {
  const lrt = fakeLiteRt();
  const tiled = { name: "audio", shape: [30, 1, 1, 16080] };
  const { host } = makeLiteRtHost({
    accelerator: "wasm",
    loadAndCompile: async () => ({ getInputDetails: () => [tiled] }),
    Tensor: lrt.Tensor,
    readModelSource: async (s) => s,
  });
  await host.createSessionFromBytes(new Uint8Array([1]), "uhm.tflite");
  assert.equal(host.inputWidth("audio", "uhm.tflite"), 16080);
  assert.equal(host.inputWidth("missing", "uhm.tflite"), 0, "an input the model does not declare");
  tiled.shape = [1, -1];
  assert.equal(host.inputWidth("audio", "uhm.tflite"), 0, "a dynamic dimension is not a width");
});

test("makeLiteRtHost creates a session and marshals + frees tensors", async () => {
  const lrt = fakeLiteRt();
  const { host } = makeLiteRtHost({
    accelerator: "wasm",
    loadAndCompile: lrt.loadAndCompile,
    Tensor: lrt.Tensor,
    readModelSource: async (s) => s, // bytes already
  });
  await host.createSessionFromBytes(new Uint8Array([1, 2, 3]));

  const input = { features: { data: new Uint8Array(new Float32Array([1, 2]).buffer), dims: [1, 2], type: "float32" } };
  const out = await host.run(input);

  assert.ok(out.probs, "returns named output");
  assert.equal(out.probs.type, "float32");
  assert.deepEqual(out.probs.dims, [1]);
  // Every tensor made (input) and produced (output) must be deleted.
  assert.ok(lrt.deleted.length >= 2, `all tensors freed (got ${lrt.deleted.length})`);
  assert.ok(lrt.deleted.every((t) => t.deleted), "each freed tensor marked deleted");
});

test("makeLiteRtHost runs a named signature of one compiled model", async () => {
  const lrt = fakeLiteRt();
  const ran = [];
  let compiled = 0;
  const { host } = makeLiteRtHost({
    loadAndCompile: async () => {
      compiled += 1;
      return {
        run: async (signature, feeds) => {
          ran.push(signature);
          return { out: { ...lrt.Tensor.prototype, toTypedArray: () => Float32Array.of(1), type: { dtype: "float32", layout: { dimensions: [1] } }, delete() {} } };
        },
      };
    },
    Tensor: lrt.Tensor,
    readModelSource: async (s) => s,
  });
  await host.createSessionFromBytes(new Uint8Array([1]));
  const x = { image: { data: new Uint8Array(new Float32Array([1]).buffer), dims: [1], type: "float32" } };
  await host.runSignature("photo", x);
  await host.runSignature("spatial", x);
  assert.deepEqual(ran, ["photo", "spatial"]);
  assert.equal(compiled, 1, "one compile serves every signature");
});

test("makeLiteRtHost setModel lets the modelBaseUrl path share run()", async () => {
  const lrt = fakeLiteRt();
  const { host, setModel } = makeLiteRtHost({
    loadAndCompile: lrt.loadAndCompile,
    Tensor: lrt.Tensor,
    readModelSource: async (s) => s,
  });
  setModel(await lrt.loadAndCompile(new Uint8Array([9])));
  const out = await host.run({
    x: { data: new Uint8Array(new Float32Array([1]).buffer), dims: [1], type: "float32" },
  });
  assert.ok(out.probs);
});

test("the host seam is late-bound, so a core can instantiate before LiteRT exists", async () => {
  const { imports, install } = makeModelHostSeam();
  await assert.rejects(
    () => imports.dalModelHost.run({}), /not installed yet/,
    "calling before install fails loudly rather than silently doing nothing");
  const lrt = fakeLiteRt();
  const { host } = makeLiteRtHost({
    loadAndCompile: lrt.loadAndCompile, Tensor: lrt.Tensor, readModelSource: async (s) => s,
  });
  install(host);
  await imports.dalModelHost.createSessionFromBytes(new Uint8Array([1]));
  const out = await imports.dalModelHost.run({
    x: { data: new Uint8Array(new Float32Array([1]).buffer), dims: [1], type: "float32" },
  });
  assert.ok(out.probs, "and forwards to the installed host afterwards");
});

test("loadLiteRt uses the injected module and initializes the runtime once", async () => {
  let loads = 0;
  const lrt = { loadAndCompile: async () => {}, Tensor: class {}, loadLiteRt: async () => { loads++; } };
  const mod = await loadLiteRt({ litert: lrt, defaultWasmDir: async () => "wasm/", packageName: "@x/y" });
  assert.equal(mod, lrt);
  await loadLiteRt({ litert: lrt, defaultWasmDir: async () => "wasm/", packageName: "@x/y" });
  assert.equal(loads, 1, "runtime load is memoized across calls");
});

test("separate core module copies still initialize one LiteRT runtime", async () => {
  const key = Symbol.for("ai.desertant.litert.state");
  delete globalThis[key];
  const first = await import("../src/litert.js?copy=first");
  const second = await import("../src/litert.js?copy=second");
  let loads = 0;
  const lrt = { loadLiteRt: async () => { loads++; } };
  const options = { litert: lrt, defaultWasmDir: async () => "wasm/", packageName: "@x/y" };
  await first.loadLiteRt(options);
  await second.loadLiteRt(options);
  assert.equal(loads, 1);
});

test("assertBrowserRuntime throws in plain Node, passes with injected litert", () => {
  assert.throws(() => assertBrowserRuntime({ packageName: "@desert-ant-labs/shapes" }), /native build/);
  assert.doesNotThrow(() => assertBrowserRuntime({ packageName: "@x/y", litert: {} }));
});

test("fetchSelfHostedModel fetches the catalog file names and normalizes the base", async () => {
  const seen = [];
  const orig = globalThis.fetch;
  globalThis.fetch = async (url) => {
    seen.push(url);
    const byte = url.endsWith(".tflite") ? 9 : 1;
    return { arrayBuffer: async () => new Uint8Array([byte, byte, byte]).buffer };
  };
  try {
    const { sidecars, modelBytes } = await fetchSelfHostedModel("/assets/shapes", {
      model: "shapes.tflite",
      sidecars: ["shapes_meta.json", "shapes_tokenizer.bin"],
    });
    assert.deepEqual(Array.from(modelBytes), [9, 9, 9]);
    // Sidecars come back keyed by catalog name, as bytes: the core decodes the
    // text ones itself, so the caller needs no per-file handling.
    assert.deepEqual(Object.keys(sidecars).sort(), ["shapes_meta.json", "shapes_tokenizer.bin"]);
    assert.ok(sidecars["shapes_meta.json"] instanceof Uint8Array);
    assert.deepEqual(seen.sort(), [
      "/assets/shapes/shapes.tflite",
      "/assets/shapes/shapes_meta.json",
      "/assets/shapes/shapes_tokenizer.bin",
    ]);
  } finally {
    globalThis.fetch = orig;
  }
});

test("compileModel: auto takes WebGPU when there is an adapter, wasm otherwise or when WebGPU fails", async () => {
  const asked = [];
  const ok = async (_, { accelerator }) => (asked.push(accelerator), { accelerator });
  const failsOnGpu = async (_, { accelerator }) => {
    asked.push(accelerator);
    if (accelerator === "webgpu") throw new Error("unsupported op");
    return { accelerator };
  };
  const saved = Object.getOwnPropertyDescriptor(globalThis, "navigator");
  const setGpu = (adapter) =>
    Object.defineProperty(globalThis, "navigator", { value: { gpu: { requestAdapter: async () => adapter } }, configurable: true });
  try {
    setGpu({});
    assert.equal((await compileModel(ok, "m", "auto")).accelerator, "webgpu");
    assert.equal((await compileModel(failsOnGpu, "m", "auto")).accelerator, "wasm");
    setGpu(null);
    assert.equal((await compileModel(ok, "m", "auto")).accelerator, "wasm");
    assert.equal((await compileModel(ok, "m", "webgpu")).accelerator, "webgpu");
    assert.deepEqual(asked, ["webgpu", "webgpu", "wasm", "wasm", "webgpu"]);
  } finally {
    if (saved) Object.defineProperty(globalThis, "navigator", saved);
    else delete globalThis.navigator;
  }
});

test("makeLiteRtHost keeps one compiled model per name", async () => {
  const lrt = fakeLiteRt();
  const { host, setModel } = makeLiteRtHost({
    loadAndCompile: lrt.loadAndCompile,
    Tensor: lrt.Tensor,
    readModelSource: async (s) => s,
  });
  const x = (n) => ({ x: { data: new Uint8Array(new Float32Array(n).buffer), dims: [n], type: "float32" } });
  const size = async (name) => {
    const out = await host.run(x(1), name);
    return new Float32Array(out.probs.data.buffer)[0];
  };
  await host.createSessionFromBytes(new Uint8Array([1]), "face_detect.tflite");
  assert.equal(await size(), 1, "a core that names no model runs its only one");
  await host.createSessionFromBytes(new Uint8Array([2]), "face.tflite");
  assert.equal(await size("face.tflite"), 1);
  await assert.rejects(() => host.run(x(1), "missing.tflite"), /no compiled model/);
  setModel(await lrt.loadAndCompile(new Uint8Array([9])));
  assert.ok((await host.run(x(1), "")).probs, "the page's own model is the unnamed one");
});

test("makeLiteRtHost compiles each instance's models for that instance's accelerator", async () => {
  const lrt = fakeLiteRt();
  const asked = [];
  const { host, scope } = makeLiteRtHost({
    accelerator: "wasm",
    loadAndCompile: async (bytes, opts) => { asked.push(opts.accelerator); return lrt.loadAndCompile(bytes); },
    Tensor: lrt.Tensor,
    readModelSource: async (s) => s,
  });
  scope("h2/", "webgpu");
  scope("h2/x", "wasm");
  await host.createSessionFromBytes(new Uint8Array([1]), "h1/a.tflite");
  await host.createSessionFromBytes(new Uint8Array([2]), "h2/b.tflite");
  await host.createSessionFromBytes(new Uint8Array([3]), "h2/x/c.tflite");
  await host.createSessionFromBytes(new Uint8Array([4]), "h20/d.tflite");
  assert.deepEqual(asked, ["wasm", "webgpu", "wasm", "wasm"], "the longest prefix wins; h2/ is not h20/");
});

test("makeLiteRtHost frees an instance's models on release, never another's, and never mid-run", async () => {
  const lrt = fakeLiteRt();
  const freed = [];
  let finish;
  const { host, scope, release } = makeLiteRtHost({
    loadAndCompile: async (bytes, o) => ({
      bytes,
      accelerator: o.accelerator,
      run: async () => {
        if (bytes[0] === 1) await new Promise((r) => { finish = r; });
        return {};
      },
      delete() { freed.push(bytes[0]); },
    }),
    Tensor: lrt.Tensor,
    readModelSource: async (s) => s,
  });
  scope("h1/", "webgpu");
  scope("h2/", "wasm");
  await host.createSessionFromBytes(new Uint8Array([1]), "h1/face_detect.tflite");
  await host.createSessionFromBytes(new Uint8Array([2]), "h2/face_detect.tflite");
  const running = host.run({}, "h1/face_detect.tflite");
  await new Promise((r) => setTimeout(r, 0));
  release("h1/");
  assert.deepEqual(freed, [], "a model in use is freed only once its run ends");
  await assert.rejects(() => host.run({}, "h1/face_detect.tflite"), /no compiled model/);
  finish();
  await running;
  assert.deepEqual(freed, [1]);
  await host.run({}, "h2/face_detect.tflite");
  release("h2/");
  assert.deepEqual(freed, [1, 2]);
});

// LiteRT.js JS next to a runtime from another version fails every model call,
// so the default runtime and every package's @litertjs/core range name one version.
test("the default LiteRT.js runtime is the version every package pins", async () => {
  const { readFileSync, readdirSync } = await import("node:fs");
  const { LITERT_VERSION, browserWasmDir } = await import("../src/litert.js");
  const root = new URL("../../", import.meta.url);
  const manifests = ["js/package.json", ...readdirSync(new URL("packages/", root)).map((d) => `packages/${d}/package.json`)];
  for (const file of manifests) {
    let pkg;
    try { pkg = JSON.parse(readFileSync(new URL(file, root), "utf8")); } catch { continue; }
    for (const field of ["peerDependencies", "devDependencies", "dependencies"]) {
      const range = pkg[field]?.["@litertjs/core"];
      if (range !== undefined) assert.equal(range, LITERT_VERSION, `${file} ${field}`);
    }
  }
  assert.equal(await browserWasmDir(), `https://cdn.jsdelivr.net/npm/@litertjs/core@${LITERT_VERSION}/wasm/`);
});
