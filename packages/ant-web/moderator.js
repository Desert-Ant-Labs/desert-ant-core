// Moderator on the Ant Kernels runtime: how likely an image is to show nudity, overall and per region, the native SDK's
// shape.
import { FfiWriter } from "./src/ffi.js";
import { loadBound, runBound } from "./src/bound.js";
import { AntError } from "./index.js";

// The runtime's memory once Moderator is loaded and has scored an accurate image (measured in Chrome): refused up front
// below it.
const MEMORY_MB = 200;
const QUALITIES = ["fast", "balanced", "accurate"], POLICIES = ["standard", "allowTopless"];
const REGIONS = ["nipples", "genitals", "buttocks", "nude", "sexAct"];

export class Moderator {
  #rt; #info;
  constructor(rt, info) { this.#rt = rt; this.#info = info; }

  /** Fetch Moderator's file from `modelBaseUrl`, or from Hugging Face at the pinned revision (once: later loads read
   *  it from the browser's private storage), check it against its sha256, and load the model. */
  static async load(options = {}) {
    const { rt, info } = await loadBound("moderator", options.memoryMB ?? MEMORY_MB, options);
    return new Moderator(rt, info);
  }

  get info() { return this.#info; }

  /** Score `image`: an ImageData, or { width, height, data } with data RGBA (4 bytes a pixel) or RGB (3). */
  /** `deviceId`: on a server, the end-user device this call serves (a string, or a function that returns one). */
  async analyze(image, { threshold = 0.5, policy = "standard", quality = "accurate", deviceId } = {}) {
    const width = image?.width, height = image?.height, data = image?.data;
    if (!Number.isInteger(width) || !Number.isInteger(height) || width < 1 || height < 1 || !data?.length)
      throw new AntError("input", "pass an ImageData, or { width, height, data } with RGBA or RGB bytes");
    const channels = data.length / (width * height);
    if (channels !== 3 && channels !== 4) throw new AntError("input", `data holds ${data.length} bytes, not ${width}x${height} RGBA or RGB`);
    const q = QUALITIES.indexOf(quality), p = POLICIES.indexOf(policy);
    if (q < 0) throw new AntError("input", `quality is one of ${QUALITIES.join(", ")}`);
    if (p < 0) throw new AntError("input", `policy is one of ${POLICIES.join(", ")}`);
    const bytes = new Uint8Array(data.buffer, data.byteOffset, data.byteLength);
    const input = new FfiWriter().u32(width).u32(height).u32(channels).blob(bytes).done();
    const { reader: r, seconds, memoryMB } = await runBound(this.#rt, input, new FfiWriter().f64(threshold).u32(p).u32(q).done(), deviceId);
    const score = r.f64(), isNSFW = r.u32() === 1, regions = Object.fromEntries(REGIONS.map((k) => [k, r.f64()]));
    return { score, isNSFW, regions, processingTime: seconds, memoryMB };
  }

  /** Wait for the license requests in flight, and send the device licenses that wait for their batch. */
  flushLicenses() { return this.#rt.flushLicenses(); }

  dispose() { this.#rt.dispose(); }
}
