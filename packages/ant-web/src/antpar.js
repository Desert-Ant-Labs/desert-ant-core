// WEB PROTOTYPE: the kernel module (antpar.c) across workers on the Voz core's shared memory, for a
// page or for Node.
//
//   const par = antparHost(threads)                  // before the core: its `antpar` imports
//   instantiate({ ..., addToCoreImports: (o) => { o.antpar = par.imports } })
//   await par.start(memory, kernelModule, spawn)     // after the core, before loadAnt
//
// threads 1 (or no cross-origin isolation): imports that answer one thread, and the core runs every kernel itself.

/// Threads by default: one per core but one, at most 8.
export function defaultThreads(cores = globalThis.navigator?.hardwareConcurrency ?? 4) {
  return Math.max(1, Math.min(8, cores - 1));
}

/// SharedArrayBuffer and shared wasm memory: a page only gets them cross-origin isolated.
export function canShare() {
  return typeof SharedArrayBuffer === "function" && (globalThis.crossOriginIsolated ?? true);
}

// The kernel module owns [1KB, 40MB) of the core's memory (the core links its data from 40MB): its data below 1MB, then
// 1.5MB a thread (a 1MB scratch arena under a 512KB stack), 24 threads at most.
const STACKS = 1 << 20, STACK = 1536 << 10;
export const MAX_THREADS = 24;

export function antparHost(threads) {
  threads = Math.max(1, Math.min(MAX_THREADS, threads | 0));
  let main = null;
  const host = {
    threads,
    workers: [],
    /// Calls into the kernel module so far, and the last one's op: a page reads them to tell a stall from slow work.
    /// Shared where the page can share memory, a plain buffer on a page that isn't cross-origin isolated (one thread).
    calls: new Int32Array(typeof SharedArrayBuffer === "function" ? new SharedArrayBuffer(8) : new ArrayBuffer(8)),
    imports: {
      threads: () => (main ? threads : 1),
      run: (op, ctx, a, b, align) => { Atomics.add(host.calls, 0, 1); host.calls[1] = op; return main(op, ctx, a, b, align, threads); },
    },
    /// memory: the core's shared WebAssembly.Memory; module: the compiled kernel module; spawn(i): a worker that
    /// answers antpar-worker.js's messages. Resolves once every worker sits in ant_par_worker. When one hasn't started
    /// within `timeout` ms the core runs on one thread instead, with a warning (host.warning, and the console): a
    /// thread that never starts can't stall a call. (Seen only under Node's --cpu-prof, whose sampler deadlocks new
    /// worker threads in Node's own bootstrap, before any of this code runs.)
    async start(memory, module, spawn, { spin, timeout = 30000 } = {}) {
      if (threads <= 1) return host;
      const inst = await WebAssembly.instantiate(module, { env: { memory } });
      const dataEnd = inst.exports.__data_end.value;
      if (dataEnd > STACKS) throw new Error(`kernel module data ends at ${dataEnd}, past ${STACKS}`);
      inst.exports.__stack_pointer.value = STACKS + STACK;
      inst.exports.ant_par_init();
      if (spin != null) inst.exports.ant_par_set_spin(spin);
      let ready = 0, timer = null;
      const all = Promise.all(Array.from({ length: threads - 1 }, (_, k) => new Promise((resolve, reject) => {
        const w = spawn(k + 1);
        const on = (m) => { const d = m?.data ?? m; if (d === "ready") { ready++; resolve(); } else if (d?.error) reject(new Error(d.error)); };
        if (w.on) { w.on("message", on); w.on("error", reject); } else { w.onmessage = on; w.onerror = (e) => reject(e.error ?? new Error(e.message)); }
        w.postMessage({ module, memory, sp: STACKS + (k + 2) * STACK });
        host.workers.push(w);
      })));
      const late = new Promise((resolve) => { timer = setTimeout(() => resolve("late"), timeout); });
      // A thread that fails to start falls back as one that never starts does, its siblings stopped either way.
      const got = await Promise.race([all.then(() => undefined, (e) => e instanceof Error ? e : new Error(String(e?.message ?? e))), late]).finally(() => clearTimeout(timer));
      if (got !== undefined) {
        host.warning = got === "late"
          ? `${ready} of ${threads - 1} kernel threads started within ${timeout / 1000}s; running on one thread`
          : `a kernel thread failed to start (${got.message}); running on one thread`;
        console.warn(`ant-web: ${host.warning}`);
        for (const w of host.workers) w.terminate?.();
        host.workers = [];
        host.threads = 1;
        return host;
      }
      host.kernel = inst;
      main = inst.exports.ant_par_main;
      return host;
    },
    stop() {
      host.kernel?.exports.ant_par_stop();
      for (const w of host.workers) w.terminate?.();
    },
  };
  return host;
}
