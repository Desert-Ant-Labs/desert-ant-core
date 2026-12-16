// The runtime's worker: the Ant Kernels core (one build, picked at load) and its kernel threads, model files from the
// network or OPFS, and every call, so the page's main thread never runs a kernel. Messages are { id, op, ...args };
// each gets { id, result } or { id, error: { code, message } }, and { id, progress } on the way.
import { WASI, File, OpenFile, ConsoleStdout, PreopenDirectory } from "./vendor/browser_wasi_shim/index.js";
import { antparHost } from "./antpar.js";
import { features } from "./detect.js";
import { fetchVerified, finishInstall, Stop, STALL_SECONDS, FETCH_SECONDS } from "./cache.js";
import { readHeader, VERSIONS } from "./container.js";
import { MODELS } from "./catalog.js";
import { AntError } from "./errors.js";
import { startGpu } from "./gpu.js";

let core = null;    // { exports, memory, par, build, threads }
let model = null;   // the loaded model's name
const log = [];

/// The core's wasm with its one memory shared (threads) or not: it ships shared, with a maximum of 65535 pages.
function setShared(bytes, shared) {
  const b = bytes, leb = (n) => { const o = []; do { let x = n & 0x7f; n >>>= 7; if (n) x |= 0x80; o.push(x); } while (n); return o; };
  let p = 8;
  const u = () => { let r = 0, s = 0, x; do { x = b[p++]; r |= (x & 0x7f) << s; s += 7; } while (x & 0x80); return r >>> 0; };
  while (p < b.length) {
    const start = p, id = b[p++], len = u(), end = p + len;
    if (id === 5) {
      u(); const flags = b[p++], min = u();
      if (((flags & 2) !== 0) === shared) return b;
      const sec = shared ? [1, 3, ...leb(min), ...leb(65535)] : [1, 0, ...leb(min)];
      const head = [5, ...leb(sec.length), ...sec];
      const out = new Uint8Array(start + head.length + (b.length - end));
      out.set(b.subarray(0, start)); out.set(head, start); out.set(b.subarray(end), start + head.length);
      return out;
    }
    p = end;
  }
  throw new AntError("internal", "the core has no memory section");
}

async function fetchBytes(url, { stop = new Stop(), stallSeconds = STALL_SECONDS } = {}) {
  if (stop.reason) throw stop.reason;
  let at = 0, idle = null, why = null, fail;
  const ac = new AbortController();
  const halted = new Promise((_, no) => { fail = no; });
  halted.catch(() => {});
  const halt = (e) => { if (why) return; why = e; ac.abort(); fail(e); };
  const off = stop.on(halt);
  if (stop.reason) halt(stop.reason);
  const quiet = () => {
    clearTimeout(idle);
    if (!Number.isFinite(stallSeconds)) return;
    idle = setTimeout(() => halt(new AntError("network", `fetching ${url} stalled at ${at} bytes for ${stallSeconds}s`)),
      stallSeconds * 1000);
  };
  const until = (p) => Promise.race([p, halted]);
  let reader = null;
  try {
    quiet();
    let r;
    try { r = await until(fetch(url, { signal: ac.signal })); } catch (e) {
      throw why ?? new AntError("network", `fetching ${url} failed: ${e.message ?? e}`);
    }
    if (!r.ok) throw new AntError("network", `fetching ${url}: HTTP ${r.status}`);
    if (!r.body) return new Uint8Array(await until(r.arrayBuffer()));
    const chunks = [];
    reader = r.body.getReader();
    for (;;) {
      const { done, value } = await until(reader.read());
      if (why) throw why;
      if (done) break;
      quiet();
      chunks.push(value);
      at += value.length;
    }
    reader = null;
    const out = new Uint8Array(at);
    let offset = 0;
    for (const c of chunks) { out.set(c, offset); offset += c.length; }
    return out;
  } catch (e) {
    throw why ?? e;
  } finally {
    clearTimeout(idle); off();
    if (reader) { try { await reader.cancel(); } catch {} }
  }
}

let config = null;   // { build, threads, features }
/// What DesertAnt.configure set on the page (the API key and the device id secret): given to each core as it starts.
let settings = null;

function applySettings() {
  if (!core || !settings) return;
  if (typeof settings.apiKey === "string") core.exports.configure?.(settings.apiKey);
  core.exports.configureDeviceIdSecret?.(settings.deviceIdSecret ?? null);
}

async function configure({ apiKey, deviceIdSecret }) {
  settings = { apiKey, deviceIdSecret };
  applySettings();
  return true;
}

/// Wait for the core's license requests in flight, and send the device licenses that wait for their batch.
async function flushLicenses() {
  return core ? (await core.exports.flushLicenses?.()) ?? true : true;
}

async function init({ build = "auto", threads = 0, gpu = false, mel, split, gpuSlots, cpuThreads, gpuSub, fma, lowMemory, memoryMB = 0, assetsUrl, diagnose, host }) {
  if (assetsUrl) builds = new URL("builds/", assetsUrl);
  if (host) hostIdentity(host);
  // WEB PROTOTYPE: mel: "swift" keeps Voz's Swift mel (AntWebMel) for comparison; the Ant Kernels' C mel (mel.c) otherwise.
  if (mel) globalThis.__antMel = mel;
  // WEB PROTOTYPE: split: a third encode slot on the CPU kernels beside the GPU's two (exact: the same bits).
  if (gpuSlots) globalThis.__antGpuSlots = gpuSlots;
  // With the GPU asked for, the encoder's int8 copies wait for the CPU's first many-row product (most never come).
  globalThis.__antDeferPack = (!!gpu || !!lowMemory) && !split;
  // What the core does with the CPU's int8 copies once the GPU is lost mid-run (Voz.gpuFailed): all of them now, or
  // one matrix at a time under lowMemory.
  globalThis.__antLowMemory = !!lowMemory;
  if (split) { globalThis.__antSplit = +split || 3; globalThis.__antYield = () => new Promise((r) => setTimeout(r, 0)); }
  const f = features();
  if (!f.wasm || !f.simd128) throw new AntError("unsupported", "this browser has no WebAssembly SIMD, which the Ant Kernels need (Chrome 91, Safari 16.4, Firefox 114 or later)");
  if (build === "auto") build = f.relaxedSimd ? "relaxed" : "simd128";
  if (build === "relaxed" && !f.relaxedSimd) throw new AntError("unsupported", "this browser has no relaxed SIMD; use build \"simd128\" or \"auto\"");
  if (!f.sharedMemory) threads = 1;
  const t = Math.max(1, Math.min(24, threads | 0 || 1));
  checkMemory(f, memoryMB);
  config = { build, threads: t, features: f, gpu, mel, split, gpuSlots, cpuThreads, gpuSub, fma, lowMemory, diagnose, host };
  return { build, threads: t, lowMemory: !!lowMemory, gpu: false, gpuAsked: gpu, gpuReason: gpu ? "the WebGPU encoder starts once Voz loads" : null, features: f };
}

/// The page's app id and license endpoint (globalThis.__dalAppId and __dalLicenseEndpoint, which a worker doesn't see),
/// and its stored device id and licenses: the core reads them here as it would on the page. A worker has no
/// localStorage, so the core's writes go back to the page's store, and a later load finds the license kept.
function hostIdentity({ appId, licenseEndpoint, store }) {
  if (appId) globalThis.__dalAppId = appId;
  if (licenseEndpoint) globalThis.__dalLicenseEndpoint = licenseEndpoint;
  const kept = new Map(Object.entries(store ?? {}));
  globalThis.__dalUsageStore = {
    getItem: (k) => kept.get(k) ?? null,
    setItem: (k, v) => { kept.set(k, String(v)); self.postMessage({ store: [k, String(v)] }); },
  };
}

/// Refuse up front, before any download, where the memory clearly isn't there: a page that runs out mid-call loses the
/// worker. Chrome reports the device's memory (rounded, at most 8GB); elsewhere a probe allocation has to do.
function checkMemory(f, memoryMB) {
  if (!(memoryMB > 0)) return;
  if (f.deviceMemoryGB != null && f.deviceMemoryGB * 1024 < memoryMB * 2)
    throw new AntError("memory", `this model needs ${memoryMB}MB and the device has ${f.deviceMemoryGB}GB; use a device with more memory`);
  try { new WebAssembly.Memory({ initial: Math.ceil(memoryMB * 16), maximum: Math.ceil(memoryMB * 16) }); } catch {
    throw new AntError("memory", `this browser would not give the runtime ${memoryMB}MB of memory; close other tabs, or use a device with more memory`);
  }
}

// Where the package's builds/ is served: beside this file's src/, unless the page said otherwise (assetsUrl). The
// URLs are made at run time and the imports carry the bundlers' ignore comments: a bundler that copies this worker
// leaves the cores alone, and the page points assetsUrl at the package's directory.
const HERE = import.meta.url;
let builds = new URL(/* webpackIgnore: true */ /* turbopackIgnore: true */ "../builds/", HERE);
const load = (url) => import(/* webpackIgnore: true */ /* @vite-ignore */ /* turbopackIgnore: true */ url);

async function raceStop(promise, url, { stop = new Stop(), stallSeconds = STALL_SECONDS } = {}) {
  if (stop.reason) throw stop.reason;
  let idle = null, why = null, fail;
  const halted = new Promise((_, no) => { fail = no; });
  halted.catch(() => {});
  const halt = (e) => { if (why) return; why = e; fail(e); };
  const off = stop.on(halt);
  if (stop.reason) halt(stop.reason);
  if (Number.isFinite(stallSeconds)) {
    idle = setTimeout(() => halt(new AntError("network", `fetching ${url} stalled for ${stallSeconds}s`)), stallSeconds * 1000);
  }
  try { return await Promise.race([promise, halted]); }
  catch (e) { throw why ?? e; }
  finally { clearTimeout(idle); off(); }
}

/// The models each build holds a core for (builds/cores.js, which scripts/builds.mjs writes beside the cores).
async function coreList(fetchOpts) {
  const url = new URL("cores.js", builds).href;
  try { return (await raceStop(load(url), url, fetchOpts)).default; }
  catch (e) {
    if (e instanceof AntError) throw e;
    throw new AntError("network", `ant-web's cores aren't served at ${builds.href}; if a bundler moved this package's files, serve the package's directory and pass its URL as assetsUrl`);
  }
}

/// The model's core (one per model: each is its own module), compiled for the runtime's build, and its kernel threads.
/// A build without the model's core is refused before anything is fetched.
async function startCore(name, fetchOpts) {
  const { build, threads: t } = config;
  const cores = await coreList(fetchOpts);
  if (!cores[build]?.includes(name)) {
    const others = Object.keys(cores).filter((b) => b !== build && cores[b].includes(name));
    throw new AntError("unsupported", `this package's ${build} build has no ${name} core` +
      (others.length ? `; the ${others.join(" and ")} build has one, for browsers that run it` : ""));
  }
  const dir = new URL(`${build}/`, builds);
  const t0 = performance.now();
  const jsUrl = new URL(`${name}.js`, dir).href;
  const [{ instantiate }, wasm] = await Promise.all([raceStop(load(jsUrl), jsUrl, fetchOpts), fetchBytes(new URL(`${name}.wasm`, dir), fetchOpts)]);
  const tFetch = performance.now();
  let module;
  try { module = await WebAssembly.compile(setShared(wasm, t > 1)); } catch (e) { throw new AntError("unsupported", `the ${build} core does not compile here: ${e.message}`); }
  const tCompile = performance.now();
  const wasi = new WASI(["ant"], [], [new OpenFile(new File([])), ConsoleStdout.lineBuffered((l) => log.push(l)),
    ConsoleStdout.lineBuffered((l) => log.push(l)), new PreopenDirectory("/", new Map())], { debug: false });
  wasi.setInstance = (i) => { wasi.inst = i; };
  const par = antparHost(t);
  const host = () => { throw new AntError("internal", "the core asked for a JS model host"); };
  let inst;
  try {
    inst = await instantiate({ module, wasi, getImports: () => ({}),
      addToCoreImports: (o) => { o.antpar = par.imports; for (const k of Object.keys(o.JSHost ?? {})) o.JSHost[k] = host; } });
  } catch (e) { throw new AntError("memory", `the core could not start: ${e.message}`); }
  const memory = inst.instance.exports.memory;
  if (t > 1) {
    try {
      const kernel = await WebAssembly.compile(await fetchBytes(new URL("antpar.wasm", dir), fetchOpts));
      await par.start(memory, kernel, () => new Worker(new URL("./antpar-worker.js", import.meta.url)));
    } catch (e) { par.stop(); throw e; }
  }
  if (par.warning) { log.push(par.warning); config.threads = 1; config.warning = par.warning; }
  if (par.kernel && config.diagnose) {
    // What the page reads when a call stalls (diagnose() in index.js): the kernel module's job and threads.
    self.postMessage({ id: 0, diag: { buffer: memory.buffer, job: par.kernel.exports.ant_par_job(), where: par.kernel.exports.ant_par_where(),
      calls: par.calls.buffer, threads: t } });
  }
  core = { exports: inst.exports, memory, par, name };
  applySettings();
  return { fetch: (tFetch - t0) / 1000, compile: (tCompile - tFetch) / 1000, start: (performance.now() - tCompile) / 1000 };
}

async function loadModel(args, progress) {
  if (!config) throw new AntError("state", "init the runtime first");
  if (core) throw new AntError("state", `this runtime holds ${model} already; load each model into its own runtime`);
  try { return await loadInto(args, progress); }
  catch (e) { dropCore(); throw e; }
}

/// A load that failed leaves no core behind: its kernel threads stopped and the runtime free for another load.
function dropCore() {
  core?.par.stop();
  core = null; model = null;
  delete globalThis.__antGpu; delete globalThis.__antCpu;
}

/// Windows the encoder takes in one pass, and the decode step's lanes: the core's buffers and the GPU's grow with them.
const MAX_BATCH = 8;

async function loadInto({ name, baseUrl, customBase = false, variant = null, batch = 1, lanes = 1, cache = true, memoryMB = 0, hfToken, hfRepoSuffix, gpuChoice,
  stallSeconds = STALL_SECONDS, fetchSeconds = FETCH_SECONDS }, progress) {
  for (const [k, v] of [["batch", batch], ["lanes", lanes]])
    if (!Number.isInteger(v) || v < 1 || v > MAX_BATCH) throw new AntError("options", `${k} takes 1-${MAX_BATCH} windows, not ${v}`);
  for (const [k, v] of [["stallSeconds", stallSeconds], ["fetchSeconds", fetchSeconds]])
    if (typeof v !== "number" || !(v > 0) || (v !== Infinity && v * 1000 > 2 ** 31 - 1))
      throw new AntError("options", `${k} takes seconds above 0 (Infinity for no limit), not ${v}`);
  const m = MODELS[name];
  if (!m) throw new AntError("unknown-model", `no model "${name}" in this runtime (it knows ${Object.keys(MODELS).join(", ")})`);
  const fileTable = variant ? m.variants?.[variant] : m.files;
  if (!fileTable) throw new AntError("options", `${name} has no variant "${variant}"`);
  checkMemory(config.features, memoryMB);
  const files = Object.entries(fileTable), total = files.reduce((s, [, f]) => s + f.size, 0);
  const done = new Map(), sources = {};
  const report = (k, n) => { done.set(k, n); progress({ kind: "download", loaded: [...done.values()].reduce((a, b) => a + b, 0), total }); };
  // One deadline for all the load's downloads (core + model files), and the first file to fail stops the rest: each
  // releases its partial file in OPFS before the load rejects.
  const stop = new Stop();
  const deadline = fetchSeconds === Infinity ? null : setTimeout(() => stop.stop(new AntError("network",
    `fetching ${name}'s files took over ${fetchSeconds}s (${[...done.values()].reduce((a, b) => a + b, 0)} of ${total} bytes)`)),
  fetchSeconds * 1000);
  const small = {};
  const ants = [];
  let coreTiming, t0, fetched;
  try {
    coreTiming = await startCore(m.core, { stop, stallSeconds });
    t0 = performance.now();
    const fetchOptions = { cache, hfToken, stop, stallSeconds };
    fetched = await Promise.allSettled(files.map(async ([file, pin]) => {
      try { await fetchOne(file, pin, fetchOptions); } catch (e) { stop.stop(e); throw e; }
    }));
  } finally {
    clearTimeout(deadline);
  }
  const failed = fetched.find((r) => r.status === "rejected");
  if (failed) throw stop.reason ?? failed.reason;
  async function fetchOne(file, pin, fetchOptions) {
    const suffix = typeof hfRepoSuffix === "string" ? hfRepoSuffix : (typeof globalThis.__dalHfRepoSuffix === "string" ? globalThis.__dalHfRepoSuffix : "");
    const fileBase = !customBase && pin.repo && pin.revision
      ? `https://huggingface.co/${pin.repo}${suffix}/resolve/${pin.revision}/`
      : baseUrl;
    const url = new URL(file, fileBase).href;
    if (file.endsWith(".antk")) {
      // Straight into the core's memory as it streams: the file is never held twice.
      let at = 0;
      try { at = core.exports.antAlloc(pin.size); } catch {}
      if (!at) throw new AntError("memory", `no room for ${file} (${pin.size >> 20}MB) in the runtime's memory`);
      sources[file] = await fetchVerified(url, pin, (b, o) => new Uint8Array(core.memory.buffer, at + o, b.length).set(b),
        (n) => report(file, n), fetchOptions);
      // The header from the file as it landed, whichever chunks the network or the cache delivered it in.
      const h = readHeader(new Uint8Array(core.memory.buffer, at, Math.min(pin.size, 65536)).slice());
      if (!h) throw new AntError("format", `${file} is not an Ant Kernels file`);
      const expectedFamily = pin.family ?? m.family;
      if (h.familyName !== expectedFamily) throw new AntError("format", `${file} holds a ${h.familyName ?? "family " + h.family} model, not ${expectedFamily}`);
      if (!VERSIONS.includes(h.version)) {
        const reads = `this runtime reads versions ${VERSIONS[0]}-${VERSIONS.at(-1)}`;
        if (h.version > VERSIONS.at(-1)) throw new AntError("newer", `${file} is version ${h.version}; ${reads}. Update the package.`);
        throw new AntError("format", `${file} is version ${h.version}; ${reads}. Serve the model files this package pins.`);
      }
      ants.push({ file, at, size: pin.size, header: h });
    } else {
      const buf = new Uint8Array(pin.size);
      sources[file] = await fetchVerified(url, pin, (b, o) => buf.set(b, o), (n) => report(file, n), fetchOptions);
      small[file] = buf;
    }
  }
  const tFiles = performance.now();
  try {
    if (m.kind === "voz") {
      const ant = ants[0];
      core.exports.loadAnt(small["meta.web.json"], small["vocab.json"], small["embedding.f16"], ant.at, ant.size, batch, lanes);
    } else {
      for (const a of ants) core.exports.antRegister(a.file, a.at, a.size);
      core.handle = variant
        ? core.exports.createSelfHostedVariant(variant, small)
        : core.exports.createSelfHosted(small);
      if (!core.handle) throw new Error("the core made no model");
    }
  } catch (e) {
    if (e instanceof RangeError || /memory/i.test(String(e?.message))) throw new AntError("memory", `the device ran out of memory loading ${name}: ${e.message ?? e}`);
    throw new AntError("format", `the model did not load: ${e.message ?? e}`);
  }
  model = name;
  // WEB PROTOTYPE: Voz's conformer layers on WebGPU when the page asked for it (gpu: true) and the device has it, on the
  // exact f32 product (qmmx, qmmf's bits); gpu: "f16" (or a mix) takes the f16 product, off by default. The CPU kernels otherwise.
  // gpuReason says why, either way. A page's later loads take its first load's choice (gpuChoice), so an adapter that
  // comes and goes doesn't move a page between paths.
  let gpu = { gpu: false, gpuReason: config.gpu ? null : undefined };
  const pinned = config.gpu === true && gpuChoice ? gpuChoice : null;
  if (pinned && !pinned.useGpu) {
    gpu = { gpu: false, gpuReason: `${pinned.reason} (this page's first Voz load chose the CPU kernels)`, gpuMode: "cpu",
      ...(pinned.adapter ? { gpuAdapter: pinned.adapter } : {}), ...(pinned.probe ? { gpuProbe: { ...pinned.probe, pinned: true } } : {}) };
  } else if (config.gpu && m.kind === "voz") {
    let started = null;
    try {
      const g = await startGpu(core.exports, core.memory, { maxFrames: Math.max(1, batch) * 188, windows: Math.max(1, batch), product: config.gpu === "f16" || config.gpu?.mix ? undefined : "qmmf", mix: config.gpu?.mix, exact: config.gpu?.exact, fma: config.fma, software: config.gpu === "force" });
      if (g.encoder) {
        const e = started = g.encoder;
        globalThis.__antGpu = { layers: (ptr, frames, counts, keys) => e.layers(ptr, frames, [...counts], [...keys]) };
        // The subsampler and the projections on the GPU too (exact), unless the page asked for gpuSub: false.
        if (e.sub && config.gpuSub !== false) globalThis.__antGpu.encodeMel = (ptrs, ns, keys, out) => e.encodeMel([...ptrs], [...ns], [...keys], out).then((c) => c.length);
        const kernel = e.product === "qmmh" ? "qmmh" : e.exact === "qmmf" ? "qmmf" : e.exact === "qmm" ? "qmm" : "qmmx";
        gpu = { gpu: true, gpuReason: null, gpuAdapter: e.adapter, gpuProduct: kernel, gpuExactTimes: e.exactTimes, gpuF16: e.f16Refused ? `refused, cosine ${e.f16Cosine?.toFixed(4)}` : e.f16Cosine, gpuSub: !!globalThis.__antGpu.encodeMel, softFma: e.softFma };
        // Keep the GPU only where it beats this device's CPU kernels (gpu: "force" keeps it regardless).
        // Beside the GPU, the CPU's int8 copies are made one matrix at a time and freed (the probe's CPU window too), so
        // the runtime holds the file's weights once.
        core.exports.antPackTransient?.(true);
        gpu.gpuMode = "gpu";
        gpu.gpuReason = config.gpu === "force" ? "gpu: \"force\" keeps the GPU" : null;
        if (config.gpu !== "force" && !e.sub) throw new Error("the GPU encoder can't run the subsampler, so the probe can't check its output");
        if (config.gpu !== "force") {
          const probe = pinned?.probe ? { ...pinned.probe, pinned: true } : await gpuOrCpu(e, Math.max(1, batch));
          gpu.gpuProbe = probe;
          gpu.gpuMode = probe.mode;
          gpu.gpuReason = probe.useGpu ? `${probe.mode === "split" ? "the GPU and the CPU kernels both encode" : "the GPU encodes"}: a window took ${probe.gpuMs}ms on the GPU and ${probe.cpuMs}ms on the CPU kernels${probe.exact ? ", with the same output bit for bit" : ", on the f16 product"}${probe.pinned ? " (this page's first Voz load chose it)" : ""}` : null;
          if (probe.mode === "split" && !config.split) {
            // Close: the GPU's slots and a CPU slot beside them, both encoding (Engine.cpuSlotsFrom).
            // One GPU slot unless the page chose (820M: 20-21x with one, 18-20x with two).
            globalThis.__antSplit = 3; globalThis.__antYield = () => new Promise((r) => setTimeout(r, 0));
            if (!config.gpuSlots) globalThis.__antGpuSlots = 1;
            gpu.split = true;
          }
          if (!probe.useGpu) {
            delete globalThis.__antGpu;
            e.device.destroy?.();
            gpu = { gpu: false, gpuMode: "cpu", gpuReason: probe.lost ? `the GPU was lost during a run on this device (${probe.lost}); it is tried again a day later`
              : probe.exact === false ? `the GPU's encoder output differs from the CPU kernels' on this device (${probe.differ} of ${probe.values} values in a window); gpu: "force" runs it anyway`
              : `the CPU kernels are faster on this device (a window: GPU ${probe.gpuMs}ms, CPU ${probe.cpuMs}ms)`, gpuAdapter: e.adapter, gpuProbe: probe };
          }
        }
      } else gpu = { gpu: false, gpuMode: "cpu", gpuReason: pinned ? `the GPU this page's first Voz load chose is gone (${g.reason})` : g.reason };
    } catch (e) {
      // Whatever the GPU got to (a probe that failed, a device lost while it ran): the CPU kernels encode, as with no
      // GPU, and the repacks below run for them.
      delete globalThis.__antGpu;
      started?.device.destroy?.();
      core.exports.antGpuRelease?.();
      gpu = { gpu: false, gpuMode: "cpu", gpuReason: `the GPU encoder did not start: ${e.message ?? e}`, ...(started ? { gpuAdapter: started.adapter } : {}) };
    }
  }
  // The CPU encodes every window after all: its repacks now, not in the first window.
  // lowMemory: the CPU's int8 copies one matrix at a time even when the CPU encodes everything (about half the
  // memory, slower by the repacks).
  if (!gpu.gpu) { if (config.lowMemory) core.exports.antPackTransient?.(true); else core.exports.antPackNow?.(); }
  // WEB PROTOTYPE: split with cpuThreads: the CPU slot's windows go to a helper runtime (this worker's code in a second
  // worker, its own core and cpuThreads kernel threads), so this thread only feeds the GPU, mels, subsamples and decodes.
  if (gpu.gpu && config.split && config.cpuThreads > 0) {
    try { await startHelper({ name, baseUrl, cache, hfToken, stallSeconds, fetchSeconds }); gpu.cpuHelper = config.cpuThreads; }
    catch (e) { gpu.cpuHelper = `no helper: ${e.message ?? e}`; delete globalThis.__antCpu; }
  }
  if (cache && !customBase) await finishInstall(MODELS, name, variant, fileTable);
  return { ...gpu, build: config.build, threads: config.threads, ...(config.warning ? { warning: config.warning } : {}), lowMemory: !!config.lowMemory, sources, family: ants[0].header.familyName, version: ants[0].header.version,
    timing: { ...coreTiming, files: (tFiles - t0) / 1000, load: (performance.now() - tFiles) / 1000 }, memoryMB: core.memory.buffer.byteLength / 1048576 };
}

/// Which encodes here: the GPU, the CPU kernels, or both (mode "gpu", "cpu" or "split"), from one window's time on each
/// (the GPU's from a batch of `batch` full windows after a first call that warms its pipelines, the CPU's from its second
/// window). Synthetic features: the times don't depend on the values. The GPU's first window must match the CPU kernels'
/// bit for bit on an exact product, or the CPU kernels encode: the GPU path's accuracy is the CPU path's only where its
/// output is the same (AMD's Vulkan driver on Linux, December 2026, is not). The answer is cached in OPFS per adapter, browser,
/// build, thread count and batch, so the probe runs once a device. A GPU lost mid-run is remembered for a day (LOST_FOR),
/// then the probe runs again: a lost device is often a passing state (a watchdog, a GPU process restarted).
let probeKey = null, probeKeyLost = false;
const probeCache = "ant-gpu-probe.json";
const LOST_FOR = 24 * 3600e3;
async function probeRead() {
  try { const dir = await navigator.storage.getDirectory(); return JSON.parse(await (await (await dir.getFileHandle(probeCache)).getFile()).text()); } catch { return {}; }
}
async function probeRemember(answer) {
  if (!probeKey) return;
  try {
    const cached = await probeRead();
    cached[probeKey] = answer;
    const dir = await navigator.storage.getDirectory();
    const w = await (await dir.getFileHandle(probeCache, { create: true })).createWritable();
    await w.write(JSON.stringify(cached)); await w.close();
  } catch {}
}
async function gpuOrCpu(e, batch) {
  const key = probeKey = ["v3", e.adapter, navigator.userAgent, config.build, config.threads, batch, config.fma ?? ""].join("|");
  const cached = await probeRead();
  const c = cached[key];
  if (c?.mode && !(c.lost && !(Date.now() - c.at < LOST_FOR))) return { ...c, cached: true };
  const n = 1500, mels = 128, keys = 188;
  if (!core.probeIn) { core.probeIn = core.exports.antAlloc(n * mels * 4); core.probeOut = core.exports.antAlloc(batch * keys * 640 * 4 * 2); }
  const f = new Float32Array(core.memory.buffer, core.probeIn, n * mels);
  let st = 12345;
  for (let i = 0; i < f.length; i++) { st = (st * 1103515245 + 12345) >>> 0; f[i] = (st / 4294967296) * 2 - 1; }
  const ptrs = Array(batch).fill(core.probeIn), ns = Array(batch).fill(n), ks = Array(batch).fill(keys);
  await e.encodeMel(ptrs, ns, ks, core.probeOut);
  let t = performance.now();
  const counts = await e.encodeMel(ptrs, ns, ks, core.probeOut);
  const gpuMs = Math.round((performance.now() - t) / batch);
  // The GPU's first window, kept before the CPU kernels write theirs over it.
  const words = (frames, width) => new Uint32Array(core.memory.buffer, core.probeOut, frames * width).slice();
  const outW = e.sub?.outW ?? 640, gpuOut = words(counts?.[0] ?? 0, outW);
  core.exports.antEncodeWindow(core.probeIn, n, keys, core.probeOut);
  t = performance.now();
  const [frames, width] = String(core.exports.antEncodeWindow(core.probeIn, n, keys, core.probeOut)).split(" ").map(Number);
  const cpuMs = Math.round(performance.now() - t);
  // Exact products only: the f16 product (asked for by the page) is within tolerance, never the same bits.
  let exact = null, differ = 0, values = 0;
  if (e.product !== "qmmh") {
    const cpuOut = words(frames, width);
    values = cpuOut.length;
    if (width !== outW || gpuOut.length !== cpuOut.length) differ = values;
    else for (let i = 0; i < values; i++) if (gpuOut[i] !== cpuOut[i]) differ++;
    exact = differ === 0;
  }
  // Well ahead (under half the CPU's time): the GPU alone, the CPU free for decoding. Within 3x either way: both
  // encode (820M: 14x alone, 19x together, 16x on the CPU). Slower than that, or not the CPU's output: the CPU alone.
  const mode = exact === false ? "cpu" : gpuMs < cpuMs * 0.5 ? "gpu" : gpuMs < cpuMs * 3 ? "split" : "cpu";
  const probe = { gpuMs, cpuMs, mode, useGpu: mode !== "cpu", exact, ...(exact === false ? { differ, values } : {}) };
  await probeRemember(probe);
  return probe;
}

async function startHelper({ name, baseUrl, cache, hfToken, stallSeconds, fetchSeconds }) {
  const helper = new Worker(new URL(HERE), { type: "module" });
  const pending = new Map();
  let next = 0, dead = null;
  const mels = 128;
  const cpu = {
    encode: async (ptr, n, keys, out) => {
      const feats = new Float32Array(core.memory.buffer, ptr, n * mels).slice();
      const r = await call("encodeWindow", { feats, n, keys }, [feats.buffer]);
      new Float32Array(core.memory.buffer, out, r.data.length).set(r.data);
      return r.frames;
    },
  };
  // A helper that fails is gone for good, as a lost GPU is: it stops, everything waiting on it and every later call
  // rejects at once, and the core encodes the CPU slot's windows on its own thread (Engine+AntWeb.swift), so a
  // transcription can't hang on it. __antCpuLost says why.
  const failAll = (msg) => {
    if (dead) return;
    dead = new Error(msg);
    helper.terminate();
    if (globalThis.__antCpu === cpu) delete globalThis.__antCpu;
    globalThis.__antCpuLost = msg;
    for (const p of pending.values()) p.reject(dead);
    pending.clear();
  };
  helper.onerror = (e) => failAll(`the CPU helper stopped: ${e.message ?? "unknown error"}`);
  helper.onmessage = (e) => {
    if (e.data?.fatal) return failAll(`the CPU helper failed: ${e.data.fatal}`);
    const { id, result, error } = e.data ?? {};
    const p = pending.get(id);
    if (!p || (result === undefined && !error)) return;
    pending.delete(id);
    if (error) p.reject(new Error(error.message)); else p.resolve(result);
  };
  const call = (op, args, transfer = []) => dead ? Promise.reject(dead)
    : new Promise((resolve, reject) => { const id = ++next; pending.set(id, { resolve, reject }); helper.postMessage({ id, op, args }, transfer); });
  try {
    await call("init", { build: config.build, threads: config.cpuThreads, host: config.host });
    await call("loadModel", { name, baseUrl, batch: 1, lanes: 1, cache, hfToken, stallSeconds, fetchSeconds });
  } catch (e) {
    failAll(`the CPU helper did not start: ${e.message ?? e}`);
    delete globalThis.__antCpuLost;
    throw e;
  }
  globalThis.__antCpu = cpu;
}

/// The helper's side: one window from its features, on this runtime's CPU kernels.
async function encodeWindow({ feats, n, keys }) {
  if (!core) throw new AntError("state", "load a model first");
  if (!core.encIn) { core.encIn = core.exports.antAlloc(1504 * 128 * 4); core.encOut = core.exports.antAlloc(188 * 640 * 4); }
  new Float32Array(core.memory.buffer, core.encIn, feats.length).set(feats);
  const r = core.exports.antEncodeWindow(core.encIn, n, keys, core.encOut);
  if (!r) throw new AntError("internal", `the helper refused a window of ${n} mel frames`);
  const [frames, width] = r.split(" ").map(Number);
  if (frames * width > 188 * 640) throw new AntError("internal", `the helper made ${frames}x${width}, past its buffer`);
  return { frames, data: new Float32Array(core.memory.buffer, core.encOut, frames * width).slice() };
}

/// A model's run over its binding payloads (the native SDK's FFI payloads): bytes in, bytes out.
async function run({ input, options, deviceId = null }) {
  if (!core?.handle) throw new AntError("state", "load a model first");
  const t0 = performance.now();
  let out;
  try { out = await core.exports.run(core.handle, input, options ?? null, null, deviceId); }
  catch (e) { throw new AntError("internal", `${model} failed: ${e.message ?? e}`); }
  return { bytes: out, seconds: (performance.now() - t0) / 1000, memoryMB: core.memory.buffer.byteLength / 1048576 };
}

/// Transcribe `samples`, or (stream: { seconds, totalSamples }) audio the page reads in pieces: the core asks for the
/// next samples when it wants them, and the page answers each pull, so neither side holds the recording.
async function transcribe({ samples, stream, deviceId = null }, progress) {
  if (model !== "voz") throw new AntError("state", "load Voz first");
  const t0 = performance.now(), before = core.exports.antTimes?.().split(" ").map(Number);
  const onProgress = (f) => progress({ kind: "transcribe", fraction: f });
  let r, length = samples?.length ?? 0;
  try {
    if (stream) {
      r = await core.exports.transcribeStream(stream.seconds, stream.totalSamples ?? 0, (count) => {
        const chunk = progress({ kind: "pull", count });
        return chunk.then((c) => { length += c.length; return c; });
      }, onProgress, deviceId);
    } else r = await core.exports.transcribe(samples, onProgress, deviceId);
  } catch (e) { throw new AntError("internal", `transcription failed: ${e.message ?? e}`); }
  const processingTime = (performance.now() - t0) / 1000;
  // The GPU was lost during this or an earlier run (the CPU finished the windows): this device's probe answer becomes
  // the CPU for a day, so the next loads don't try it again meanwhile.
  const gpuLost = globalThis.__antGpuLost, cpuHelperLost = globalThis.__antCpuLost;
  if (gpuLost && !probeKeyLost) { probeKeyLost = true; await probeRemember({ mode: "cpu", useGpu: false, lost: gpuLost, at: Date.now() }); }
  return { gpuLost, ...(cpuHelperLost ? { cpuHelperLost } : {}), text: r.text, words: r.words.map((w) => ({ text: w.text, start: w.start, end: w.end })), duration: length / 16000,
    processingTime, memoryMB: core.memory.buffer.byteLength / 1048576, trace: core.exports.antTrace?.(),
    // Seconds in the mel frontend, the encoder (the GPU's layers included), the decode step and the GPU's layers.
    stages: before && (() => { const a = core.exports.antTimes().split(" ").map(Number); return { mel: a[0] - before[0], encoder: a[1] - before[1], decode: a[2] - before[2], gpu: a[5] - before[5], windows: a[3] - before[3], cpuWindows: (a[6] ?? 0) - (before[6] ?? 0) }; })() };
}

const ops = { init, configure, flushLicenses, loadModel, transcribe, run, encodeWindow, features: async () => features(), log: async () => log.splice(0) };
// A rejection nothing handles, as a Swift job that traps on the event loop: nothing ties it to the call that waits on the
// core, so the page hears of it here (AntRuntime rejects that call and every later one) rather than waiting forever.
self.addEventListener("unhandledrejection", (e) => {
  const r = e.reason;
  self.postMessage({ id: 0, fatal: `${r?.name ?? "Error"}: ${r?.message ?? r}${r?.stack ? `\n${r.stack}` : ""}` });
});

let queue = Promise.resolve();
let pulls = 0;
const waiting = new Map();
self.onmessage = (e) => {
  // The page is done with this runtime, out of the queue: it terminates this worker on the answer.
  if (e.data.stop) { dropCore(); self.postMessage({ stopped: true }); return; }
  // The page's answer to a pull, out of the queue: the call that asked is waiting on it.
  if (e.data.pulled) {
    const w = waiting.get(e.data.pulled);
    waiting.delete(e.data.pulled);
    if (e.data.error) w?.reject(new AntError("input", e.data.error)); else w?.resolve(e.data.samples ?? new Float32Array(0));
    return;
  }
  const { id, op, args } = e.data;
  // Out of the queue: where the core is while a call is running (a page finding a stall).
  if (op === "where") { self.postMessage({ id, result: { core: core?.exports.antWhere?.() ?? null, log: log.slice(-20) } }); return; }
  queue = queue.then(async () => {
    try {
      if (!ops[op]) throw new AntError("internal", `no op ${op}`);
      const result = await ops[op](args ?? {}, (p) => {
        if (p.kind !== "pull") { self.postMessage({ id, progress: p }); return undefined; }
        // A pull: the page answers with { pulled: id, samples } (AntRuntime.call's onPull).
        const pull = ++pulls;
        return new Promise((resolve, reject) => { waiting.set(pull, { resolve, reject }); self.postMessage({ id, pull, count: p.count }); });
      });
      self.postMessage({ id, result });
    } catch (err) {
      const a = AntError.from(err);
      self.postMessage({ id, error: { code: a.code, message: a.message } });
    }
  });
};
