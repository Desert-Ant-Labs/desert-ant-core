// What this browser runs: relaxed SIMD, SIMD128, shared memory for threads, OPFS, WebGPU.
const v = (bytes) => { try { return WebAssembly.validate(new Uint8Array(bytes)); } catch { return false; } };
// A function of type () -> v128 whose body is `v128.const 0 ... ; <op>`: validates only where the op is supported.
function simdModule(body) {
  const code = [1, body.length, ...body];
  return [0, 97, 115, 109, 1, 0, 0, 0, 1, 5, 1, 0x60, 0, 1, 0x7b, 3, 2, 1, 0, 10, code.length, ...code];
}
const c0 = [0xfd, 0x0c, ...new Array(16).fill(0)];

export function features() {
  const g = globalThis;
  return {
    wasm: typeof WebAssembly === "object",
    simd128: v(simdModule([0, ...c0, 0x0b])),
    // i32x4.relaxed_dot_i8x16_i7x16_add_s
    relaxedSimd: v(simdModule([0, ...c0, ...c0, ...c0, 0xfd, 0x93, 0x02, 0x0b])),
    crossOriginIsolated: g.crossOriginIsolated === true,
    sharedMemory: typeof SharedArrayBuffer === "function" && g.crossOriginIsolated === true,
    opfs: typeof g.navigator?.storage?.getDirectory === "function",
    webgpu: !!g.navigator?.gpu,
    cores: g.navigator?.hardwareConcurrency ?? 1,
    deviceMemoryGB: g.navigator?.deviceMemory ?? null,
  };
}

/// Threads by default: the measured knee on each device class, never more than the cores but one.
export function defaultThreads(cores) {
  return Math.max(1, Math.min(16, cores - 1));
}

/// A phone or tablet: the browser's own answer where it gives one (Chromium's userAgentData), the user agent otherwise.
export function isPhone(nav = globalThis.navigator) {
  return nav?.userAgentData?.mobile ?? /Android|iPhone|iPad/.test(nav?.userAgent ?? "");
}

/// Kernel threads a phone gets by default, per model: the count fastest across both phones measured, cool and in their
/// default low-memory mode (Chrome, December 2026). Clips per call, 4 threads against 7: Galaxy S26 117.2s and 70.2s,
/// Nothing Phone (4a) Pro 103.0s and 77.7s. Voz transcribing 5 minutes: S26 33.7s and 26.7s, 4a Pro 36.3s and 39.1s,
/// so Voz gives up 8% on the 4a Pro for 21% on the S26. Models not measured keep 4.
export const PHONE_THREADS = { clips: 7, voz: 7 };

/// The load options a page leaves out, per device class and model. Phones: PHONE_THREADS, never more than the cores
/// but one, and lowMemory, the CPU's int8 copies one matrix at a time (4a Pro CPU-only: 641-659MB at 9.0-9.5x,
/// against 1,197-1,215MB at 10.0-10.5x). Desktops: up to 16 threads, where the M3 Ultra still gains, and the
/// permanent copies.
export function deviceDefaults(f, nav = globalThis.navigator, model) {
  const phone = isPhone(nav);
  return {
    threads: f.sharedMemory ? Math.max(1, Math.min(phone ? PHONE_THREADS[model] ?? 4 : 16, f.cores - 1)) : 1,
    lowMemory: phone,
  };
}
