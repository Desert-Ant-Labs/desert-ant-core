// Clips on the Ant Kernels runtime: the moments in a transcript worth cutting out, the native SDK's shape.
import { FfiWriter } from "./src/ffi.js";
import { loadBound, runBound } from "./src/bound.js";
import { AntError } from "./index.js";

// The runtime's memory once Clips is loaded and has run (measured in Chrome): refused up front below it.
const MEMORY_MB = 1000;

export class Clips {
  #rt; #info;
  constructor(rt, info) { this.#rt = rt; this.#info = info; }

  /** Fetch Clips's files from `modelBaseUrl`, or from Hugging Face at the pinned revision (once: later loads read them from the browser's private storage), check each against its
   *  sha256, and load the model. */
  static async load(options = {}) {
    const { rt, info } = await loadBound("clips", options.memoryMB ?? MEMORY_MB, options);
    return new Clips(rt, info);
  }

  get info() { return this.#info; }

  /** The moments in `transcript`, its sentences in spoken order: each with its sentence indices, text, score,
   *  percentile and estimated duration. `limit` caps how many (default: the model decides from the length). `deviceId`:
   *  on a server, the end-user device this call serves. */
  async clips(transcript, { limit = 0, deviceId } = {}) {
    if (!Array.isArray(transcript) || transcript.length === 0) throw new AntError("input", "pass the transcript's sentences, in spoken order");
    const { reader: r, seconds, memoryMB } = await runBound(this.#rt, new FfiWriter().strings(transcript).done(), new FfiWriter().u32(limit).done(), deviceId);
    const moments = [];
    for (let i = 0, n = r.u32(); i < n; i++) {
      const ids = []; for (let j = 0, c = r.u32(); j < c; j++) ids.push(r.u32());
      moments.push({ sentenceIDs: ids, text: r.str(), score: r.f64(), percentile: r.f64(), estimatedDurationSec: r.f64() });
    }
    return Object.assign(moments, { processingTime: seconds, memoryMB });
  }

  /** Wait for the license requests in flight, and send the device licenses that wait for their batch. */
  flushLicenses() { return this.#rt.flushLicenses(); }

  dispose() { this.#rt.dispose(); }
}
