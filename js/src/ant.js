// The browser half of a model package whose web path is the Ant Kernels (@desert-ant-labs/ant-web): the same `open`
// and `LoadedModel` shape as createWasmSdk's, over a model that runs the native SDK's FFI payloads in ant-web's
// worker. The package passes `ant`, a function that imports ant-web (so this module never depends on it, and a page
// that never loads the model never downloads the runtime).
import { FfiReader } from "./ffi.js";
import { registerCore, flushCores } from "./configure.js";

let configured = null;

/**
 * @param {{ model: string, packageName: string, ant: () => Promise<{ AntModel: any, configure: Function }> }} o
 */
/// The download limits the caller set, and no key for one it didn't: the runtime's own default applies then.
function setLimits(limits) {
  return Object.fromEntries(Object.entries(limits).filter(([, v]) => v !== undefined));
}

export function createAntSdk({ model, packageName, ant }) {
  return {
    async open({ modelBaseUrl, onProgress, cache, stallSeconds, fetchSeconds, threads, lowMemory, assetsUrl, ...rest } = {}, { variant } = {}) {
      const unknown = Object.keys(rest).filter(k => k !== "cacheRoot");
      if (unknown.length) {
        throw new TypeError(`${packageName}: unsupported browser options (${unknown.join(", ")}). Serve the files yourself with modelBaseUrl.`);
      }
      const runtime = await ant();
      if (!configured) {
        configured = runtime.configure;
        registerCore((settings) => configured(settings));
      }
      const loaded = await runtime.AntModel.load(model, { modelBaseUrl, ...(variant ? { variant } : {}), onProgress, cache, ...setLimits({ stallSeconds, fetchSeconds }), threads, lowMemory, assetsUrl });
      onProgress?.(1);
      return new AntLoadedModel(loaded, packageName);
    },
  };
}

/** A model loaded into ant-web: `run` returns an `FfiReader` over the result payload, as `LoadedModel.run` does. */
export class AntLoadedModel {
  #model; #packageName; #disposed = false;

  constructor(model, packageName) { this.#model = model; this.#packageName = packageName; }

  async run(input, options, call = {}) {
    if (this.#disposed) throw new Error(`${this.#packageName}: model disposed`);
    const deviceId = typeof call.deviceId === "function" ? call.deviceId() : call.deviceId;
    if (deviceId != null && typeof deviceId !== "string") {
      throw new TypeError(`${this.#packageName}: deviceId must be a string, or a function that returns one`);
    }
    return new FfiReader(await this.#model.run(input, options, { deviceId }));
  }

  /** The model is in memory, with its files checked: usable with no network. */
  isDownloaded() { return !this.#disposed; }

  /** @deprecated Has no effect: runs `body` with a group id that nothing reads. */
  withCallGroup(body) { return body(crypto.randomUUID?.() ?? String(Math.random())); }

  /** Wait for the license requests in flight, for this model and every core loaded in the page. */
  flushLicenses() { return flushCores(() => this.#model.flushLicenses()); }

  /** Where the model runs: the build and the threads. */
  get info() { return this.#model.info; }

  dispose() {
    if (this.#disposed) return;
    this.#disposed = true;
    this.#model.dispose();
  }
}
