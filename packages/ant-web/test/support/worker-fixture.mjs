// worker.js under Node with everything around it stubbed: a copy of src/ with a test catalog of small files, a core
// module that records its calls (builds/<build>/<model>.js), a GPU hook in place of gpu.js, fetch serving the model
// files, and `self` a fake worker scope. Each worker() is a fresh module, so one test's state never reaches the next.
import { cpSync, mkdirSync, mkdtempSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { pathToFileURL } from "node:url";
import { createHash } from "node:crypto";

const src = new URL("../../src/", import.meta.url);
export const BASE = "https://models.test/";
// The smallest module with a memory section, unshared: what setShared reads.
const WASM = new Uint8Array([0, 97, 115, 109, 1, 0, 0, 0, 5, 3, 1, 0, 1]);

/// An Ant Kernels file of `size` bytes: the header and a one-entry table, then zeros.
export function antk({ version = 4, family = 1, magic = 0x4b544e41, size = 4096 } = {}) {
  const b = new Uint8Array(size), dv = new DataView(b.buffer);
  dv.setUint32(0, magic, true); dv.setUint32(4, version, true); dv.setUint32(8, family, true);
  dv.setUint32(12, 64, true); dv.setUint32(16, 1, true);
  dv.setUint16(24, 1, true); b[26] = 0x78; dv.setBigUint64(27, 64n, true); dv.setBigUint64(35, 16n, true);
  return b;
}

const sha = (b) => createHash("sha256").update(b).digest("hex");

/// models: { name: { kind, family, files: { file: bytes }, served?: { file: bytes } } }, the bytes each file is pinned
/// to and, where they differ, the bytes the server sends. cores: { build: [model names] } for builds/cores.js.
export function fixture({ models, cores }) {
  const dir = mkdtempSync(join(tmpdir(), "ant-web-worker-"));
  cpSync(src, join(dir, "src"), { recursive: true });
  const catalog = {}, served = new Map();
  const addPin = (table, file, entry, modelName) => {
    const bytes = entry instanceof Uint8Array ? entry : entry.bytes;
    const pin = { sha256: sha(bytes), size: bytes.length };
    if (!(entry instanceof Uint8Array)) {
      if (entry.family) pin.family = entry.family;
      if (entry.repo) pin.repo = entry.repo;
      if (entry.revision) pin.revision = entry.revision;
    }
    table[file] = pin;
    const url = pin.repo && pin.revision
      ? `https://huggingface.co/${pin.repo}${entry.suffix ?? ""}/resolve/${pin.revision}/${file}`
      : `${BASE}${modelName}/${file}`;
    served.set(url, models[modelName].served?.[file] ?? bytes);
  };
  for (const [name, m] of Object.entries(models)) {
    catalog[name] = { kind: m.kind ?? "binding", core: name, family: m.family, files: {} };
    for (const [file, entry] of Object.entries(m.files)) addPin(catalog[name].files, file, entry, name);
    if (m.variants) {
      catalog[name].variants = {};
      for (const [v, vf] of Object.entries(m.variants)) {
        catalog[name].variants[v] = {};
        for (const [file, entry] of Object.entries(vf)) addPin(catalog[name].variants[v], file, entry, name);
      }
    }
  }
  writeFileSync(join(dir, "src/catalog.js"), `export const MODELS = ${JSON.stringify(catalog)};\n`);
  writeFileSync(join(dir, "src/gpu.js"), "export const startGpu = (...a) => globalThis.__antTest.startGpu(...a);\n");
  mkdirSync(join(dir, "builds"));
  writeFileSync(join(dir, "builds/stubcore.js"), STUB_CORE);
  writeFileSync(join(dir, "builds/cores.js"), `export default ${JSON.stringify(cores)};\n`);
  for (const [b, names] of Object.entries(cores)) {
    mkdirSync(join(dir, "builds", b));
    for (const n of names) writeFileSync(join(dir, "builds", b, `${n}.js`), 'export * from "../stubcore.js";\n');
  }
  let n = 0;
  return {
    dir,
    /// A fresh worker.js: call(op, args) resolves to { result } or { error }. `t` is what the stubs read and record.
    async worker(t = {}) {
      const test = { calls: [], chunk: 0, wasm: {}, ...t };
      globalThis.__antTest = test;
      globalThis.fetch = async (url) => {
        const u = String(url);
        if (u.endsWith(".wasm")) {
          const name = u.split("/").pop().replace(".wasm", "");
          return new Response(test.wasm[name] ?? WASM);
        }
        const body = served.get(u);
        if (!body) return new Response(null, { status: 404 });
        test.calls.push(["fetch", u]);
        const chunk = test.chunk || body.length;
        let at = 0;
        return new Response(new ReadableStream({
          pull(c) { if (at >= body.length) c.close(); else { c.enqueue(body.slice(at, at + chunk)); at += chunk; } },
        }));
      };
      const pending = new Map(), posted = [];
      globalThis.self = {
        postMessage(m) {
          posted.push(m);
          const p = pending.get(m.id);
          if (p && (m.result !== undefined || m.error)) { pending.delete(m.id); p(m); }
        },
        addEventListener() {},
      };
      await import(`${pathToFileURL(join(dir, "src/worker.js")).href}?${++n}`);
      const scope = globalThis.self;
      let id = 0;
      return {
        test, posted,
        /// The page's answer to a pull: samples, or an error message.
        answer(pull, samples, error) { scope.onmessage({ data: { pulled: pull, samples, error } }); },
        /// The page is done with the runtime.
        stop() { scope.onmessage({ data: { stop: true } }); },
        call(op, args) {
          const i = ++id;
          return new Promise((resolve) => { pending.set(i, resolve); scope.onmessage({ data: { id: i, op, args } }); });
        },
      };
    },
  };
}

// A core module: instantiate as the real glue does, exports that record their calls in __antTest.calls.
const STUB_CORE = `
export async function instantiate(o) {
  const t = globalThis.__antTest;
  const memory = new WebAssembly.Memory({ initial: 16, maximum: 8192 });
  o.addToCoreImports?.({});
  let top = 65536;
  const rec = (name, ...a) => t.calls.push([name, ...a]);
  const exports = {
    memory,
    antAlloc(n) {
      rec("antAlloc", n);
      if (t.allocFails) return 0;
      const at = top; top += Math.ceil(n / 16) * 16;
      const need = top - memory.buffer.byteLength;
      if (need > 0) memory.grow(Math.ceil(need / 65536));
      return at;
    },
    loadAnt(...a) { rec("loadAnt"); },
    antRegister(file) { rec("antRegister", file); },
    createSelfHosted() { rec("createSelfHosted"); return 1; },
    createSelfHostedVariant(v) { rec("createSelfHostedVariant", v); return 1; },
    run: async (handle, input, options, group, deviceId) => { rec("run", deviceId); return new Uint8Array([1]); },
    transcribe: async (samples, onProgress, deviceId) => { rec("transcribe", deviceId); return { text: "", words: [] }; },
    transcribeStream: async (seconds, total, pull, onProgress, deviceId) => {
      const got = [];
      for (;;) { const c = await pull(4); if (!c.length) break; got.push(c.length); }
      rec("transcribeStream", seconds, total, got, deviceId);
      return { text: "streamed", words: [] };
    },
    configure(key) { rec("configure", key); },
    configureDeviceIdSecret(secret) { rec("configureDeviceIdSecret", secret); },
    flushLicenses: async () => { rec("flushLicenses"); return t.flushed ?? true; },
    antPackNow() { rec("antPackNow"); },
    antPackTransient(on) { rec("antPackTransient", on); },
    antEncodeWindow(feats, n, keys, out) {
      const end = performance.now() + (t.cpuMs ?? 5); while (performance.now() < end);
      if (t.cpuOut) new Float32Array(memory.buffer, out, 640).set(t.cpuOut);
      return "1 640";
    },
    antGpuRelease() { rec("antGpuRelease"); },
  };
  return { instance: { exports: { memory } }, exports };
}
`;
