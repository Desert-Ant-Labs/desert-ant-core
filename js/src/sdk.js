// The shared model-SDK runtime: one implementation of "load a model, run it,
// dispose it" for the native core.
import { flushCores } from "./configure.js";

/**
 * A loaded model behind an opaque core handle: the object a package's public
 * class delegates to. `core` is a normalized core (see `createNativeSdk`), so
 * this class never knows which runtime it is on.
 */
export class LoadedModel {
  #core;
  #packageName;
  #handle;

  #onDispose;
  // Calls started and not yet settled, and whether `dispose()` was called: the handle and its models outlive
  // `dispose()` until the calls already in flight finish.
  #pending = 0;
  #disposed = false;

  constructor({ core, packageName, handle, onDispose }) {
    this.#core = core;
    this.#packageName = packageName;
    this.#handle = handle;
    this.#onDispose = onDispose;
  }

  /**
   * Run the model over its own input payload with its own options payload,
   * returning an `FfiReader` over its result payload for the caller's decoder.
   *
   * Both payloads are the model's: text, audio samples, video frames - the shape
   * is the model's codec's business and nothing about it reaches this layer.
   *
   * @param {Uint8Array} input the model's encoded input
   * @param {Uint8Array} options the model's encoded options
   * @param {{ group?: string, deviceId?: string | (() => string) }} [call] `group` has no effect
   */
  async run(input, options, call = {}) {
    if (this.#disposed || this.#handle == null) throw new Error(`${this.#packageName}: model disposed`);
    const deviceId = typeof call.deviceId === "function" ? call.deviceId() : call.deviceId;
    if (deviceId != null && typeof deviceId !== "string") {
      throw new TypeError(`${this.#packageName}: deviceId must be a string, or a function that returns one`);
    }
    this.#pending += 1;
    try {
      return await this.#core.run(
        this.#handle, input, options, null, deviceId ?? null);
    } finally {
      this.#pending -= 1;
      if (this.#disposed && this.#pending === 0) this.#release();
    }
  }

  /** Whether the model is usable with no network. */
  isDownloaded() {
    return !this.#disposed && this.#handle != null && this.#core.isDownloaded(this.#handle);
  }

  /** @deprecated Has no effect: runs `body` with a group id that nothing reads. */
  withCallGroup(body) {
    return this.#core.withCallGroup(body);
  }

  /**
   * Wait for the license requests in flight, so a process that ends right
   * after loading a model does not exit before they finish. Every core loaded
   * in the process is flushed, not only this model's.
   */
  flushLicenses() {
    // A core without the hook, e.g. a host supplying its own binary, is left out.
    return flushCores(this.#core.flushLicenses);
  }

  /** Release the model. Calls afterwards throw; calls already started finish first. */
  dispose() {
    if (this.#disposed) return;
    this.#disposed = true;
    if (this.#pending === 0) this.#release();
  }

  #release() {
    if (this.#handle == null) return;
    this.#core.destroy(this.#handle);
    this.#handle = null;
    this.#onDispose?.();
  }
}

/**
 * Turn a fresh handle into a ready `LoadedModel`: download and load the model
 * now (a no-op when it is already available), so the first call is instant and
 * `load()` surfaces a download failure instead of the first inference doing so.
 */
export async function readyModel({ core, packageName, handle, onProgress, onDispose }) {
  if (!handle) {
    onDispose?.();
    throw new Error(`${packageName}: failed to create the model`);
  }
  const model = new LoadedModel({ core, packageName, handle, onDispose });
  try {
    await core.download(handle, onProgress);
  } catch (cause) {
    model.dispose();
    throw new Error(`${packageName}: model download failed: ${cause}`, { cause });
  }
  onProgress?.(1);
  return model;
}

/** The error a model with no path here gives, as a native `.unsupported` failure does: `code` is "unsupported". */
export function unsupported(message) {
  return Object.assign(new Error(message), { code: "unsupported" });
}
