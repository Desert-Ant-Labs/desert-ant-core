// WEB PROTOTYPE: Voz's conformer layers on WebGPU, for the Voz core's GPU hook (globalThis.__antGpu,
// Engine+AntWeb.swift). The core runs the mel frontend and the subsampler, hands the residual stream of a batch of
// windows to layers(), and projects what comes back; the decode step stays on the CPU kernels.
//
// The kernels are antgpu-wgsl.js's, with the int8 products exact in f32 by default
// (qmmx, qmmf's bits) and on the f16 register-tiled qmmh (within tolerance) when the page asks for f16.
import * as K from "./antgpu-wgsl.js";

const f32bits = (f) => new Uint32Array(new Float32Array([f]).buffer)[0];

/// A software adapter (SwiftShader, or any the browser marks as its fallback) runs WebGPU on the CPU: the CPU kernels
/// outrun it, and its buffers live in the browser's own memory, beside the core's copy of the weights.
export function softwareAdapter(adapter) {
  const info = adapter?.info ?? {};
  if (info.isFallbackAdapter || adapter?.isFallbackAdapter) return true;
  return /swiftshader|llvmpipe|lavapipe|softpipe|microsoft basic render/i.test(
    [info.vendor, info.architecture, info.device, info.description].filter(Boolean).join(" "));
}

/// The GPU encoder for the loaded Voz core, or null with the reason: no WebGPU, no adapter or only a software one, or the encoder's shape
/// isn't the one the kernels are written for (width 1024, head width 128).
/// `mix` (development): which products go to f16, "step=S;layers=a-b;mats=name,name" (all of them by default).
export async function startGpu(exports, memory, { maxFrames: batchFrames = 1504, windows = 8, powerPreference = "high-performance", product, mix, exact, fma, software = false } = {}) {
  if (!globalThis.navigator?.gpu) return { reason: "this browser has no WebGPU" };
  const plan = JSON.parse(exports.antGpuPlan() || "null");
  if (!plan) return { reason: "no Voz model loaded" };
  if (plan.width !== 1024 || plan.width / plan.heads !== 128) return { reason: `the kernels take width 1024 and head width 128, not ${plan.width}/${plan.heads}` };
  let adapter = null;
  for (let i = 0; i < 10 && !adapter; i++) {
    adapter = await navigator.gpu.requestAdapter({ powerPreference });
    if (!adapter) await new Promise((r) => setTimeout(r, 300));
  }
  if (!adapter) return { reason: "no WebGPU adapter" };
  // gpu: "force" still takes one: it is how the GPU kernels get tested on a machine with no GPU.
  if (softwareAdapter(adapter) && !software) return { reason: "the only WebGPU adapter is a software one, which the CPU kernels outrun" };
  const f16 = adapter.features.has("shader-f16");
  const lim = adapter.limits;
  const device = await adapter.requestDevice({ requiredFeatures: f16 ? ["shader-f16"] : [], requiredLimits: {
    maxStorageBufferBindingSize: lim.maxStorageBufferBindingSize, maxBufferSize: lim.maxBufferSize,
    maxComputeWorkgroupStorageSize: lim.maxComputeWorkgroupStorageSize, maxStorageBuffersPerShaderStage: lim.maxStorageBuffersPerShaderStage } });
  let lost = null;
  device.lost.then((i) => { lost = i.message || i.reason || "device lost"; });
  let enc;
  try {
    enc = new GpuEncoder(device, exports, memory, plan, { f16, batchFrames, windows });
    if (product === "qmmf") enc.product = "qmmf";
    enc.exact = exact; enc.fmaMode = fma;
    if (mix) for (const kv of mix.split(";")) {
      const [k, v] = kv.split("=");
      if (k === "step") enc.step = +v;
      if (k === "layers") { const [a, b] = v.split("-").map(Number); enc.hLayers = [a, b ?? a]; }
      if (k === "mats") enc.hMats = new Set(v.split(","));
    }
    await enc.build();
    if (enc.failed) throw new Error(`the GPU reported an error while the encoder was set up: ${enc.failed}`);
  } catch (e) { device.destroy(); throw e; }
  enc.adapter = adapter.info?.description || `${adapter.info?.vendor ?? ""} ${adapter.info?.architecture ?? ""}`.trim();
  enc.lost = () => lost;
  return { encoder: enc };
}

export class GpuEncoder {
  /// Throws when a buffer the encoder needs is past this device's limits: the caller reports it as the GPU's reason
  /// and the CPU kernels encode.
  constructor(device, exports, memory, plan, { f16, batchFrames, windows }) {
    Object.assign(this, { device, exports, memory, plan, f16, product: f16 ? "qmmh" : "qmmf" });
    const W = plan.width, FF = plan.ff, H = plan.heads, F = plan.maxFrames;
    this.W = W; this.FF = FF; this.H = H; this.F = F; this.KS = plan.kernel;
    this.cap = Math.ceil(batchFrames / 64) * 64;   // rows of every activation buffer
    // Attention's int8 rows, every window of a batch side by side (one attq and one attn dispatch a layer).
    const KPmax = Math.ceil(F / 16) * 16;
    this.KPmax = KPmax; this.maxWindows = Math.max(1, windows);
    const S = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC;
    // Every one of these is bound as storage: past either limit, createBuffer or the bind group fails validation,
    // and the work would run on nothing.
    const { maxBufferSize, maxStorageBufferBindingSize } = device.limits;
    const buf = (bytes) => {
      const size = Math.max(16, Math.ceil(bytes / 16) * 16);
      if (size > maxBufferSize || size > maxStorageBufferBindingSize)
        throw new Error(`a ${Math.ceil(size / 1048576)}MB buffer is past this GPU's limits (maxBufferSize ${maxBufferSize}, maxStorageBufferBindingSize ${maxStorageBufferBindingSize})`);
      return device.createBuffer({ size, usage: S });
    };
    const M = this.cap;
    this.x = buf(M * W * 4); this.h = buf(M * W * 4); this.big = buf(M * Math.max(FF, 3 * W) * 4); this.att = buf(M * W * 4);
    this.q8 = buf(M * FF); this.qs = buf(M * 4); this.c8 = buf(this.maxWindows * H * 5 * KPmax * 128); this.cs = buf(this.maxWindows * H * 5 * KPmax * 16);
    this.zero = buf(16);
    // An error outside the calls' scopes (guarded below) means the device's state can't be trusted: later calls refuse.
    this.failed = null;
    device.addEventListener?.("uncapturederror", (e) => { this.failed ??= e.error?.message ?? "a WebGPU error"; });
    // Readback buffers, one a call in flight (the core keeps two: one batch's layers here while it subsamples the next).
    this.reads = [];
    this.readBytes = M * W * 4;
    this.buf = buf;
  }

  async build() {
    const { device } = this;
    // SOFT_FMA where this device's fma isn't fused (antgpu-wgsl.js).
    const code = `@group(0) @binding(0) var<storage, read_write> o: array<f32>;
@compute @workgroup_size(1) fn main() { let a = o[1] + bitcast<f32>(0x3f800001u); o[0] = fma(a, a, -(a * a)); }`;
    const pp = device.createComputePipeline({ layout: "auto", compute: { module: device.createShaderModule({ code }), entryPoint: "main" } });
    const b = this.buf(16), rb = device.createBuffer({ size: 16, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
    const e = device.createCommandEncoder(), ps = e.beginComputePass();
    ps.setPipeline(pp); ps.setBindGroup(0, device.createBindGroup({ layout: pp.getBindGroupLayout(0), entries: [{ binding: 0, resource: { buffer: b } }] }));
    ps.dispatchWorkgroups(1); ps.end(); e.copyBufferToBuffer(b, 0, rb, 0, 16); device.queue.submit([e.finish()]);
    await rb.mapAsync(GPUMapMode.READ); this.softFma = new Float32Array(rb.getMappedRange())[0] === 0; rb.unmap();
    // fma: "hw" (WEB PROTOTYPE, for the accuracy check): the device's own fma even where it isn't fused, so the
    // non-product kernels round within tolerance of the CPU's instead of to its bits.
    if (this.fmaMode === "hw") this.softFma = false;
    this.pipes = {};
    for (const name of ["quant", "qmm", "qmmh", "ln", "attq", "attn", "glu", "conv"]) {
      if (name === "qmmh" && this.product !== "qmmh") continue;
      const isH = name === "qmmh";
      // The exact product: qmmx (qmmf's bits, register-tiled; the codes as f16 in workgroup memory where the adapter
      // has shader-f16), or qmmf itself with exact: "qmmf".
      const exact = this.exact === "qmmf" ? K.qmmf : K.qmmx(64, 64, 4, 8, this.f16, 32);
      const module = device.createShaderModule({ code: isH ? K.qmmh(64, 64, 8, 4, this.step ?? 16) : name === "qmm" ? exact : K[name] });
      const errs = (await module.getCompilationInfo()).messages.filter((m) => m.type === "error");
      if (errs.length) throw new Error(`${name}: ${errs.map((m) => `${m.lineNum}:${m.linePos} ${m.message}`).join("; ")}`);
      this.pipes[name] = await device.createComputePipelineAsync({ layout: "auto",
        compute: { module, entryPoint: "main", constants: isH ? {} : { SOFT_FMA: this.softFma ? 1 : 0 } } });
    }
    // Weights, layer by layer through the core (antGpuLayer copies them out of the file, one scale a row).
    const { W, KS, F } = this;
    this.L = [];
    for (let l = 0; l < this.plan.layers; l++) {
      const items = JSON.parse(this.exports.antGpuLayer(l));
      const t = Object.fromEntries(items.map((it) => [it.name, it]));
      const up = (it) => { const g = this.buf(it.bytes); device.queue.writeBuffer(g, 0, this.memory.buffer, it.ptr, Math.ceil(it.bytes / 4) * 4); return g; };
      const w = {};
      for (const n of ["ff1Up", "ff1Down", "qkv", "o", "pw1", "pw2", "ff2Up", "ff2Down"]) {
        const [, rows, cols] = t[n + ".w8"].type.split(" ").map(Number);
        w[n] = { name: n, w: up(t[n + ".w8"]), s: up(t[n + ".s"]), rows, cols };
      }
      w.norms = {};
      for (const n of ["nFF1", "nAtt", "nConv", "nFF2", "nOut"]) {
        const g = this.buf(2 * W * 4);
        device.queue.writeBuffer(g, 0, this.memory.buffer, t[n + ".w"].ptr, W * 4);
        device.queue.writeBuffer(g, W * 4, this.memory.buffer, t[n + ".b"].ptr, W * 4);
        w.norms[n] = g;
      }
      w.u = up(t.u); w.v = up(t.v); w.rel = up(t.rel); w.dw = up(t["dw.w"]); w.db = up(t["dw.b"]);
      if (t.rel.bytes !== (2 * F - 1) * W * 4 || t["dw.w"].bytes !== KS * W * 4) throw new Error("unexpected layer tensor sizes");
      this.exports.antGpuRelease();
      this.L.push(w);
    }
    // The exact product this device runs fastest: qmmx (f32 sums, register-tiled) or qmm (dot4I8Packed's integer sums,
    // fastest where the GPU has the int8 dot product, as RDNA). Both give qmmf's bits, so the choice is speed alone.
    // The f16 product only where it agrees with the exact one (Adreno's qmmh: cosine 0.26 to the CPU's layer).
    if (this.product === "qmmh" && !(await this.halfAgrees())) { this.product = "qmmf"; this.f16Refused = true; }
    // It also measures a layer's time, which sizes the submissions (submit).
    await this.pickExact();
    // The subsampler and the output projection, when the core exports them (antGpuSub): encodeMel then takes the
    // windows' features and hands back their projections.
    if (this.exports.antGpuSub && this.plan.channels) await this.buildSub();
    await device.queue.onSubmittedWorkDone();
  }

  /// qmmh against the exact product on one 64 x 256 x 1024 product of random codes: false when their cosine is under
  /// 0.9999 (f16 sums stay well within that) or either fails.
  async halfAgrees() {
    const { device } = this, M = 64, N = 256, KD = 1024;
    try {
      let st = 7;
      const rnd = () => { st = (st * 1103515245 + 12345) >>> 0; return st >>> 24; };
      const a8 = new Uint8Array(M * KD).map(rnd), w8 = new Uint8Array(N * KD).map(rnd);
      const a = this.buf(M * KD), w = this.buf(N * KD), sa = this.buf(M * 4), sw = this.buf(N * 4);
      device.queue.writeBuffer(a, 0, a8); device.queue.writeBuffer(w, 0, w8);
      device.queue.writeBuffer(sa, 0, new Float32Array(M).fill(1 / 127)); device.queue.writeBuffer(sw, 0, new Float32Array(N).fill(1 / 127));
      const u = this.uni([M, N, KD, N, 0, 0, 0]);
      const run = async (pipe) => {
        const y = this.buf(M * N * 4), rb = device.createBuffer({ size: M * N * 4, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
        const g = device.createBindGroup({ layout: pipe.getBindGroupLayout(0), entries: [a, w, sa, sw, this.zero, y, u].map((b, i) => ({ binding: i, resource: { buffer: b } })) });
        const e = device.createCommandEncoder(), ps = e.beginComputePass();
        ps.setPipeline(pipe); ps.setBindGroup(0, g); ps.dispatchWorkgroups(M / 64, N / 64, 1); ps.end();
        e.copyBufferToBuffer(y, 0, rb, 0, M * N * 4); device.queue.submit([e.finish()]);
        await rb.mapAsync(GPUMapMode.READ); const v = new Float32Array(rb.getMappedRange()).slice(); rb.unmap(); rb.destroy(); y.destroy();
        return v;
      };
      const h = await run(this.pipes.qmmh), x = await run(this.pipes.qmm);
      for (const b of [a, w, sa, sw, u]) b.destroy();
      let d = 0, nh = 0, nx = 0;
      for (let i = 0; i < h.length; i++) { d += h[i] * x[i]; nh += h[i] * h[i]; nx += x[i] * x[i]; }
      this.f16Cosine = d / Math.sqrt(nh * nx);
      return this.f16Cosine > 0.9999;
    } catch { return false; }
  }

  /// Times a whole layer (layer 0's weights, a batch of full windows, all its dispatches as the encoder records them)
  /// with qmmx and with qmm, and keeps the faster as pipes.qmm. A lone product's time misleads (Apple's M-series: qmm
  /// faster alone, a third slower in the layer).
  /// With the product fixed (f16, or exact: given), only the layer's time.
  async pickExact() {
    const { device } = this;
    let dot = null;
    if (this.product !== "qmmh" && !this.exact) try {
      const module = device.createShaderModule({ code: K.qmm });
      if (!(await module.getCompilationInfo()).messages.some((m) => m.type === "error"))
        dot = await device.createComputePipelineAsync({ layout: "auto", compute: { module, entryPoint: "main", constants: { SOFT_FMA: this.softFma ? 1 : 0 } } });
    } catch { dot = null; }
    const n = Math.max(1, Math.min(this.maxWindows, Math.floor(this.cap / 188), 4));
    const counts = Array(n).fill(188), keys = counts;
    const time = async (pipe) => {
      if (pipe) this.pipes.qmm = pipe;
      const ops = this.record(this.L[0], counts, keys, 0);
      // One submission a layer, so a slow GPU's watchdog never sees a long one.
      const run = async (reps) => {
        for (let r = 0; r < reps; r++) {
          const e = device.createCommandEncoder(), ps = e.beginComputePass();
          for (const [pp, g, d] of ops) { ps.setPipeline(pp); ps.setBindGroup(0, g); ps.dispatchWorkgroups(...d); }
          ps.end(); device.queue.submit([e.finish()]);
        }
        await device.queue.onSubmittedWorkDone();
      };
      await run(1);
      const t = performance.now(); await run(4);
      return (performance.now() - t) / 4;
    };
    const x = this.pipes.qmm;
    if (!dot) { this.layerMs = await time(null); this.layerWindows = n; return; }
    const tx = await time(x), td = await time(dot), tx2 = await time(x);
    const bx = Math.min(tx, tx2);
    this.exactTimes = { qmmx: +bx.toFixed(2), qmm: +td.toFixed(2) };
    this.layerMs = Math.min(bx, td); this.layerWindows = n;
    this.pipes.qmm = td < bx * 0.9 ? dot : x;
    if (td < bx * 0.9) this.exact = "qmm";
  }

  async buildSub() {
    const { device, plan } = this;
    const C = plan.channels, mels = plan.mels, W = this.W;
    if (C % 256 || C > 1024 || mels % 8) return;
    for (const name of ["sub0", "subdw", "subflat", "quantS"]) {
      const module = device.createShaderModule({ code: K[name] });
      const errs = (await module.getCompilationInfo()).messages.filter((m) => m.type === "error");
      if (errs.length) throw new Error(`${name}: ${errs.map((m) => `${m.lineNum}:${m.linePos} ${m.message}`).join("; ")}`);
      this.pipes[name] = await device.createComputePipelineAsync({ layout: "auto",
        compute: { module, entryPoint: "main", constants: name === "subflat" ? {} : { SOFT_FMA: this.softFma ? 1 : 0 } } });
    }
    const items = JSON.parse(this.exports.antGpuSub());
    const t = Object.fromEntries(items.map((it) => [it.name, it]));
    const up = (it) => { const g = this.buf(it.bytes); device.queue.writeBuffer(g, 0, this.memory.buffer, it.ptr, Math.ceil(it.bytes / 4) * 4); return g; };
    const S = {};
    for (const n of ["pw1", "pw2", "linear", "out"]) {
      if (!t[n + ".w8"]) { this.exports.antGpuRelease(); return; }
      const [, rows, cols] = t[n + ".w8"].type.split(" ").map(Number);
      S[n] = { name: n, w: up(t[n + ".w8"]), s: up(t[n + ".s"]), b: up(t[n + ".b"]), rows, cols };
    }
    for (const n of ["conv0.w", "conv0.b", "dw1.w", "dw1.b", "dw2.w", "dw2.b"]) S[n] = up(t[n]);
    this.exports.antGpuRelease();
    // The mel bins after each stride-2 convolution; the linear takes C x m3 inputs a frame.
    const half = (n) => ((n - 1) >> 1) + 1, m1 = half(mels), m2 = half(m1), m3 = half(m2);
    if (S.linear.cols !== C * m3 || S.pw1.cols !== C || S.linear.rows !== W || S.out.cols !== W || C * m3 > 4096 || (C * m3) % 1024 || W % 1024) return;
    // The largest window: maxFrames encoder frames from 8 x that many mel frames at most.
    const nMax = this.F * 8, n1 = (nMax - 1 >> 1) + 1, n2 = (n1 - 1 >> 1) + 1;
    const rows2 = this.maxWindows * n2 * m2;
    this.sub = { C, mels, m1, m2, m3, nMax, S, outW: S.out.rows };
    this.mel = this.buf(this.maxWindows * nMax * mels * 4);
    this.sA = this.buf(Math.ceil(rows2 / 64) * 64 * C * 4);
    this.sB = this.buf(Math.ceil(rows2 / 64) * 64 * C * 4);
    this.sq8 = this.buf(Math.ceil(rows2 / 64) * 64 * C); this.sqs = this.buf(Math.ceil(rows2 / 64) * 64 * 4);
    this.proj = this.buf(this.cap * this.sub.outW * 4);
    this.readBytes = Math.max(this.readBytes, this.cap * this.sub.outW * 4);
  }

  /// The subsampler's dispatches for windows of `ns` mel frames (window i's features at row i * nMax of this.mel), its
  /// output stacked from row 0 of this.x; then, after the layers, the projections into this.proj.
  recordSub(ns) {
    const { device, pipes, W } = this, { C, mels, m1, m2, m3, nMax, S } = this.sub;
    const bg = (pipe, entries) => device.createBindGroup({ layout: pipe.getBindGroupLayout(0),
      entries: entries.map((e, i) => ({ binding: i, resource: e.buffer ? e : { buffer: e } })) });
    const half = (n) => (((n - 1) >> 1) + 1);
    const pre = [], post = [];
    const g = ns.map((n) => { const n1 = half(n), n2 = half(n1), n3 = half(n2); return { n, n1, n2, n3 }; });
    let r2 = 0, r3 = 0, fr = 0;
    for (const w of g) { w.r2 = r2; w.r3 = r3; w.fr = fr; r2 += w.n2 * m2; r3 += w.n3 * m3; fr += w.n3; }
    const T = fr;
    const lin = (ops, a8, as, m, y, rows, act) => ops.push([pipes.qmm, bg(pipes.qmm, [a8, m.w, as, m.s, m.b, y, this.uni([rows, m.rows, m.cols, m.rows, act, 1, 0])]), [Math.ceil(rows / 64), m.rows / 64, 1]]);
    g.forEach((w, i) => pre.push([pipes.sub0, bg(pipes.sub0, [this.mel, S["conv0.w"], S["conv0.b"], S["dw1.w"], S["dw1.b"], this.sA,
      this.uni([w.n, mels, C, i * nMax * mels, w.r2, m2, m1, w.n1, 0])]), [w.n2 * m2, C / 64, 1]]));
    const rowsOf = (n) => [Math.min(n, 65535), Math.ceil(n / 65535), 1];
    pre.push([pipes.quantS, bg(pipes.quantS, [this.sA, this.sq8, this.sqs, this.uni([C, C, 0, 0, 0, r2])]), rowsOf(r2)]);
    lin(pre, this.sq8, this.sqs, S.pw1, this.sB, r2, 1);
    g.forEach((w) => pre.push([pipes.subdw, bg(pipes.subdw, [this.sB, S["dw2.w"], S["dw2.b"], this.sA, this.uni([w.n2, m2, C, w.r2, w.r3, m3, 0])]), [w.n3 * m3, C / 64, 1]]));
    pre.push([pipes.quantS, bg(pipes.quantS, [this.sA, this.sq8, this.sqs, this.uni([C, C, 0, 0, 0, r3])]), rowsOf(r3)]);
    lin(pre, this.sq8, this.sqs, S.pw2, this.sB, r3, 1);
    g.forEach((w) => pre.push([pipes.subflat, bg(pipes.subflat, [this.sB, this.sA, this.uni([C, m3, w.r3, w.fr, 0])]), [w.n3, C * m3 / 64, 1]]));
    pre.push([pipes.quant, bg(pipes.quant, [this.sA, this.q8, this.qs, this.uni([C * m3, C * m3, 0, 0, 0])]), [T, 1, 1]]);
    lin(pre, this.q8, this.qs, S.linear, this.x, T, 0);
    post.push([pipes.quant, bg(pipes.quant, [this.x, this.q8, this.qs, this.uni([W, W, 0, 0, 0])]), [T, 1, 1]]);
    lin(post, this.q8, this.qs, S.out, this.proj, T, 0);
    // A dispatch past the device's limit is dropped without an error: refuse the batch instead.
    const lim = this.device.limits.maxComputeWorkgroupsPerDimension;
    for (const [, , n] of [...pre, ...post]) if (n.some((d) => d > lim)) throw new Error(`a dispatch of ${n} workgroups is past this device's ${lim}`);
    return { pre, post, counts: g.map((w) => w.n3) };
  }

  /// Windows' features ([n][mels] floats at ptrs[i] in the core's memory) through the subsampler, every layer and the
  /// output projection; the projections [frames][outWidth] into the core's memory at `out`. Resolves to the counts.
  async encodeMel(ptrs, ns, keys, out) {
    const { device } = this, { mels, nMax, outW } = this.sub;
    if (this.failed) throw new Error(`the GPU reported an error earlier: ${this.failed}`);
    if (ns.length > this.maxWindows || ns.some((n) => n < 1 || n > nMax)) throw new Error(`windows of ${ns} mel frames don't fit the GPU buffers`);
    let read, frames, counts;
    const scope = this.guard(() => {
      for (let i = 0; i < ns.length; i++) device.queue.writeBuffer(this.mel, i * nMax * mels * 4, this.memory.buffer, ptrs[i], ns[i] * mels * 4);
      const skey = ns.join(",");
      if (this.subKey !== skey) { this.subOps = this.recordSub(ns); this.subKey = skey; }
      const { pre, post } = this.subOps;
      counts = this.subOps.counts;
      frames = counts.reduce((a, b) => a + b, 0);
      if (frames > this.cap) throw new Error(`a batch of ${frames} frames is past the GPU buffers' ${this.cap}`);
      const kk = keys.map((k, i) => Math.min(Math.max(k, 1), counts[i]));
      const key = counts.join(",") + "/" + kk.join(",");
      if (this.cacheKey !== key) { this.cached = this.L.map((w, l) => this.record(w, counts, kk, l)); this.cacheKey = key; }
      read = this.reads.pop() ?? device.createBuffer({ size: this.readBytes, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
      this.submit([pre, ...this.cached, post], counts.length, (enc) => enc.copyBufferToBuffer(this.proj, 0, read, 0, frames * outW * 4));
    });
    scope.catch(() => {});   // awaited below; handled here too, so a failed map doesn't leave it unhandled
    const bytes = frames * outW * 4;
    try {
      await read.mapAsync(GPUMapMode.READ, 0, bytes);
      await scope;
      new Float32Array(this.memory.buffer, out, frames * outW).set(new Float32Array(read.getMappedRange(0, bytes)));
      read.unmap();
      this.reads.push(read);
    } catch (e) { read.destroy(); throw e; }
    return counts;
  }

  /// Runs `work` (the writes, recording and submits of one call, all synchronous) inside validation and out-of-memory
  /// error scopes. Throws what `work` throws; otherwise returns a promise that rejects with the first error the GPU
  /// reported for that work, so a call never hands back what an invalid submission left in its buffers. The scopes
  /// open and close with no await between, so calls in flight together never pop each other's.
  guard(work) {
    const { device } = this;
    device.pushErrorScope("validation"); device.pushErrorScope("out-of-memory");
    let threw = null;
    try { work(); } catch (e) { threw = e; }
    const scopes = Promise.all([device.popErrorScope(), device.popErrorScope()]);
    if (threw) { scopes.catch(() => {}); throw threw; }
    return scopes.then((errs) => {
      const e = errs.find(Boolean);
      if (e) { this.failed ??= e.message; throw new Error(`the GPU refused the work: ${e.message}`); }
    });
  }

  /// Records `groups` (a layer's dispatches each) into command buffers of about 200ms of GPU work each, from the layer
  /// time pickExact measured, and submits them: a phone's GPU watchdog ends a command buffer that runs for seconds
  /// (Adreno: the device lost). `last` adds the readback copy to the final one. One pass, one buffer where the work is short.
  submit(groups, windows, last) {
    const { device } = this;
    const per = this.layerMs && this.layerWindows ? this.layerMs * windows / this.layerWindows : 0;
    const take = per > 0 ? Math.max(1, Math.floor(200 / per)) : groups.length;
    for (let i = 0; i < groups.length; i += take) {
      const enc = device.createCommandEncoder(), pass = enc.beginComputePass();
      for (const ops of groups.slice(i, i + take)) for (const [pipe, g, n] of ops) { pass.setPipeline(pipe); pass.setBindGroup(0, g); pass.dispatchWorkgroups(...n); }
      pass.end();
      if (i + take >= groups.length) last(enc);
      device.queue.submit([enc.finish()]);
    }
  }

  uni(words) {
    const b = this.device.createBuffer({ size: Math.ceil(Math.max(words.length, 4) * 4 / 16) * 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    this.device.queue.writeBuffer(b, 0, new Uint32Array(words));
    return b;
  }

  /// One layer's dispatches for windows of `counts` frames stacked from row 0, attending to `keys` frames each.
  record(w, counts, keys, layer) {
    const { device, pipes, W, FF, H, F, KS } = this;
    const T = counts.reduce((a, b) => a + b, 0), M = Math.ceil(T / 64) * 64;
    const ops = [];
    const bg = (pipe, entries) => device.createBindGroup({ layout: pipe.getBindGroupLayout(0),
      entries: entries.map((e, i) => ({ binding: i, resource: e.buffer ? e : { buffer: e } })) });
    const quant = (src, Kd, silu) => ops.push([pipes.quant, bg(pipes.quant, [src, this.q8, this.qs, this.uni([Kd, Kd, silu, 0, 0])]), [T, 1, 1]]);
    const half = (n) => this.product === "qmmh" && (!this.hLayers || (layer >= this.hLayers[0] && layer <= this.hLayers[1])) && (!this.hMats || this.hMats.has(n));
    const lin = (m, y) => ops.push([half(m.name) ? pipes.qmmh : pipes.qmm, bg(half(m.name) ? pipes.qmmh : pipes.qmm, [this.q8, m.w, this.qs, m.s, this.zero, y, this.uni([T, m.rows, m.cols, m.rows, 0, 0, 0])]), [M / 64, m.rows / 64, 1]]);
    const lnorm = (a, mode, n) => ops.push([pipes.ln, bg(pipes.ln, [this.x, this.h, n, this.q8, this.qs, n, this.uni([f32bits(a), mode, 0, W, 0, W, 0])]), [Math.ceil(T / 4), 1, 1]]);
    const at = (b, row, width) => ({ buffer: b, offset: row * width * 4 });
    lnorm(0, 0, w.norms.nFF1);
    lin(w.ff1Up, this.big); quant(this.big, FF, 1); lin(w.ff1Down, this.h);
    lnorm(0.5, 0, w.norms.nAtt);
    lin(w.qkv, this.big);
    if (counts.length > this.maxWindows) throw new Error(`${counts.length} windows in a batch, past ${this.maxWindows}`);
    const table = new Uint32Array(counts.length * 4);
    let r0 = 0;
    for (let i = 0; i < counts.length; i++) { table.set([r0, counts[i], keys[i], Math.ceil(counts[i] / 16) * 16], i * 4); r0 += counts[i]; }
    const wins = device.createBuffer({ size: table.byteLength, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
    device.queue.writeBuffer(wins, 0, table);
    const KPb = Math.max(...counts.map((t) => Math.ceil(t / 16) * 16)), Tb = Math.max(...counts);
    ops.push([pipes.attq, bg(pipes.attq, [this.big, w.u, w.v, w.rel, this.c8, this.cs, this.uni([F, 0, this.KPmax, H, 0, 0, 0]), wins]), [5 * KPb, H, counts.length]]);
    ops.push([pipes.attn, bg(pipes.attn, [this.big, this.c8, this.cs, this.att, this.uni([0, f32bits(1 / Math.fround(Math.sqrt(W / H))), this.KPmax, H, 0, 0, 0]), wins]), [Math.ceil(Tb / 16), H, counts.length]]);
    quant(this.att, W, 0); lin(w.o, this.h);
    lnorm(1, 0, w.norms.nConv);
    lin(w.pw1, this.big);
    ops.push([pipes.glu, bg(pipes.glu, [this.big, this.h, this.uni([W, T * W, 0])]), [Math.ceil(T * W / 256), 1, 1]]);
    ops.push([pipes.conv, bg(pipes.conv, [this.h, w.dw, w.db, this.q8, this.qs, this.uni([0, KS, 0, 0]), wins]), [Tb, counts.length, 1]]);
    lin(w.pw2, this.h);
    lnorm(1, 0, w.norms.nFF2);
    lin(w.ff2Up, this.big); quant(this.big, FF, 1); lin(w.ff2Down, this.h);
    lnorm(0.5, 2, w.norms.nOut);
    return ops;
  }

  /// Every layer on the residual stream at `ptr` (frames x width floats in the core's memory), in place.
  async layers(ptr, frames, counts, keys) {
    const { device, W } = this;
    if (this.failed) throw new Error(`the GPU reported an error earlier: ${this.failed}`);
    if (frames > this.cap) throw new Error(`a batch of ${frames} frames is past the GPU buffers' ${this.cap}`);
    const bytes = frames * W * 4;
    let read;
    const scope = this.guard(() => {
      device.queue.writeBuffer(this.x, 0, this.memory.buffer, ptr, bytes);
      const key = counts.join(",") + "/" + keys.join(",");
      if (this.cacheKey !== key) { this.cached = this.L.map((w, l) => this.record(w, counts, keys, l)); this.cacheKey = key; }
      read = this.reads.pop() ?? device.createBuffer({ size: this.readBytes, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
      this.submit(this.cached, counts.length, (enc) => enc.copyBufferToBuffer(this.x, 0, read, 0, bytes));
    });
    scope.catch(() => {});
    try {
      await read.mapAsync(GPUMapMode.READ, 0, bytes);
      await scope;
      // The core's memory can have grown (a new buffer) while this call waited.
      new Float32Array(this.memory.buffer, ptr, frames * W).set(new Float32Array(read.getMappedRange(0, bytes)));
      read.unmap();
      this.reads.push(read);
    } catch (e) { read.destroy(); throw e; }
  }
}
