// The Ant Kernels in the browser: one runtime that loads a model's .antk file and runs it on the web kernels (relaxed
// SIMD where the browser has it, SIMD128 otherwise, on threads when the page is cross-origin isolated), all in a Web
// Worker. Each model's API sits on top: `Voz` (./voz.js).
import { AntError } from "./src/errors.js";
import { features, deviceDefaults } from "./src/detect.js";
export { AntError, features };

let next = 1, lastDiag = null, lastRuntime = null;
/// What configure() set, for every runtime running now and every later one.
let settings = null;
const live = new Set();

/** Set the API key (and the device id secret, for a server that names its end-user devices) for every model this page
 *  runs, now and later. `@desert-ant-labs/core`'s DesertAnt.configure does this for the SDK's packages. */
export function configure({ apiKey, deviceIdSecret = null } = {}) {
  settings = { apiKey, deviceIdSecret };
  for (const ref of live) { const rt = ref.deref(); if (rt) rt.call("configure", settings).catch(() => {}); else live.delete(ref); }
}

/** @internal Where the last runtime's core is in its current call, answered while the call runs (null: no answer in 2s,
 *  so the worker's thread is busy rather than waiting). */
export function coreWhere() {
  return Promise.race([lastRuntime?.call("where").catch(() => null) ?? null, new Promise((r) => setTimeout(() => r(null), 2000))]);
}

/** @internal Where the last runtime's kernel threads are: for a page that has to tell a stalled call from slow work. Null
 *  unless the page set globalThis.__antDiagnose before the load: it holds the core's memory, which the page then keeps
 *  until its own garbage collection, and Safari on iOS gives a page about three such memories. */
export function diagnose() {
  const d = lastDiag;
  if (!d) return null;
  const m = new Int32Array(d.buffer), j = d.job >> 2, w = d.where >> 2, c = new Int32Array(d.calls);
  const names = ["gen", "sleepers", "done", "stop", "failed", "spin", "op", "a", "b", "align", "pieces", "chunk"];
  const job = Object.fromEntries(names.map((k, i) => [k, Atomics.load(m, j + i)]));
  job.claimGen = Atomics.load(m, j + 19); job.claimNext = Atomics.load(m, j + 18);
  return { job, where: Array.from({ length: d.threads }, (_, i) => Atomics.load(m, w + i)), calls: Atomics.load(c, 0), lastOp: Atomics.load(c, 1) };
}

/// A page global the SDK's packages read (a string, or a function returning one), or undefined.
function hostValue(name) {
  try { const v = globalThis[name], s = typeof v === "function" ? v() : v; return typeof s === "string" && s ? s : undefined; }
  catch { return undefined; }
}
/// Where the page keeps the SDK's device id and licenses: a store the host injected, or localStorage.
function usageStore() {
  try { return globalThis.__dalUsageStore ?? globalThis.localStorage ?? null; } catch { return null; }
}
const USAGE_KEYS = "ai.desertant.", DEVICE_ID = "ai.desertant.usage.deviceId";
/// What the worker's core needs from the page to license as the SDK's other packages do: the app id, the license
/// endpoint, and the device id and licenses kept so far: every key from localStorage; from an injected store, which
/// can't be listed, the device id.
function hostIdentity() {
  const store = {}, s = usageStore();
  try {
    if (s && s === globalThis.localStorage) for (let i = 0; i < s.length; i++) {
      const k = s.key(i);
      if (k?.startsWith(USAGE_KEYS)) store[k] = s.getItem(k);
    }
    else if (s) { const id = s.getItem(DEVICE_ID); if (typeof id === "string") store[DEVICE_ID] = id; }
  } catch {}
  return { appId: hostValue("__dalAppId"), licenseEndpoint: hostValue("__dalLicenseEndpoint"), store };
}
/// A write of the worker's core, kept in the page's store. A full origin's store drops it, as the core's own would.
function keep(key, value) {
  if (typeof key !== "string" || !key.startsWith(USAGE_KEYS)) return;
  try { usageStore()?.setItem(key, value); } catch {}
}

/// How long a disposed runtime's worker has to stop its kernel threads before it is terminated with them running.
const STOP_MS = 1000;

export class AntRuntime {
  #worker; #pending = new Map(); #broken = null;
  /** Which build, how many threads, and why the GPU isn't used, as init settled them. */
  info = null;

  constructor(worker) {
    this.#worker = worker;
    worker.onmessage = (e) => {
      if (e.data.store) { keep(...e.data.store); return; }
      if (e.data.stopped) { worker.terminate(); return; }
      if (e.data.diag) { lastDiag = e.data.diag; return; }
      if (e.data.fatal) { this.#fail(new AntError("worker", `the runtime failed: ${e.data.fatal}`)); return; }
      const { id, result, error, progress, pull } = e.data, p = this.#pending.get(id);
      if (!p) return;
      if (progress) return p.onProgress?.(progress);
      if (pull) return this.#answer(pull, p.onPull, e.data.count);
      this.#pending.delete(id);
      error ? p.reject(new AntError(error.code, error.message)) : p.resolve(result);
    };
    worker.onerror = (e) => this.#fail(new AntError("worker", `the runtime's worker stopped: ${e.message ?? "unknown error"}`));
  }

  /** Answer a core's pull for up to `count` more samples (an empty array: the audio is over). */
  async #answer(pull, onPull, count) {
    let samples;
    try { samples = onPull ? await onPull(count) : new Float32Array(0); }
    catch (e) { this.#worker.postMessage({ pulled: pull, error: `reading the audio failed: ${e?.message ?? e}` }); return; }
    // A copy the worker can take: the caller's own array stays theirs.
    samples = samples instanceof Float32Array ? samples.slice() : new Float32Array(samples ?? 0);
    this.#worker.postMessage({ pulled: pull, samples }, [samples.buffer]);
  }

  /** The core can't finish a call: every waiting call and every later one rejects with `err`, and the worker and its
   *  kernel threads stop rather than spin on a phone's battery. */
  #fail(err) {
    console.error(`ant-web: ${err.message}`);
    this.#stop(err);
  }

  /** Reject every call with `err`, and end the worker once its kernel threads have stopped: Safari keeps the
   *  shared memory of a worker terminated while its threads wait in it. A worker busy in a call doesn't answer, and is
   *  terminated after STOP_MS. */
  #stop(err) {
    this.#broken ??= err;
    this.#worker.postMessage({ stop: true });
    setTimeout(() => this.#worker.terminate(), STOP_MS);
    for (const p of this.#pending.values()) p.reject(err);
    this.#pending.clear();
  }

  /** Start the runtime: pick the build, start its threads. `threads` defaults to the device's measured best when the
   *  page is cross-origin isolated (COOP and COEP headers), and is 1 otherwise. `lowMemory` defaults to on for phones
   *  and off for desktops (deviceDefaults); pass true or false to choose. `model` picks a phone's thread default. */
  static async load({ build = "auto", threads, gpu = false, mel, split, gpuSlots, cpuThreads, gpuSub, fma, lowMemory, memoryMB = 0, model, assetsUrl } = {}) {
    if (typeof Worker === "undefined") throw new AntError("unsupported", "the Ant Kernels run in a Web Worker, and this environment has none");
    const f = features(), d = deviceDefaults(f, globalThis.navigator, model);
    if (!f.wasm || !f.simd128) throw new AntError("unsupported", "this browser has no WebAssembly SIMD, which the Ant Kernels need (Chrome 91, Safari 16.4, Firefox 114 or later)");
    // A bundler that moves this package's files: assetsUrl is where a copy of the package directory is served, its
    // src/ and builds/ side by side, as npm installs them.
    let worker, assets;
    try {
      assets = assetsUrl ? new URL(assetsUrl, globalThis.location?.href).href : undefined;
      if (assets && !assets.endsWith("/")) throw new AntError("options", `assetsUrl must end in "/": ${assetsUrl}`);
    } catch (e) { throw e instanceof AntError ? e : new AntError("options", `assetsUrl is not a URL: ${assetsUrl}`); }
    try {
      // The URL is built apart from the Worker: Metro bundles a `new Worker(new URL("<literal>", base))` itself, and
      // this one has to load the file the page serves.
      const served = assets && new URL("src/worker.js", assets);
      worker = served ? new Worker(served, { type: "module" })
        : new Worker(new URL("./src/worker.js", import.meta.url), { type: "module" });
    } catch (e) { throw new AntError("unsupported", `this browser would not start the runtime's module worker: ${e?.message ?? e}`); }
    const rt = new AntRuntime(worker);
    lastRuntime = rt;
    try {
      rt.info = await rt.call("init", { build, threads: threads ?? d.threads, gpu, mel, split, gpuSlots, cpuThreads, gpuSub, fma, lowMemory: lowMemory ?? d.lowMemory, memoryMB, assetsUrl: assets, diagnose: !!globalThis.__antDiagnose, host: hostIdentity() });
      if (settings) await rt.call("configure", settings);
    } catch (e) { worker.terminate(); throw e; }
    live.add(new WeakRef(rt));
    return rt;
  }

  /** Wait for the license requests in flight, and send the device licenses that wait for their batch. */
  flushLicenses() { return this.call("flushLicenses"); }

  /** @internal */
  call(op, args, onProgress, transfer = [], onPull) {
    const id = next++;
    if (this.#broken) return Promise.reject(this.#broken);
    return new Promise((resolve, reject) => {
      this.#pending.set(id, { resolve, reject, onProgress, onPull });
      this.#worker.postMessage({ id, op, args }, transfer);
    });
  }

  /** Stop the worker and its threads, and free the model. */
  dispose() { this.#stop(new AntError("disposed", "the runtime was disposed")); }
}

