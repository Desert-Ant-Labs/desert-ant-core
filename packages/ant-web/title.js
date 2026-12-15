// Title on the Ant Kernels runtime: a title and a one-line description for a passage, the native SDK's shape.
import { FfiWriter } from "./src/ffi.js";
import { loadBound, runBound } from "./src/bound.js";
import { AntError } from "./index.js";

// The runtime's memory once Title is loaded and has written a card (measured in Chrome): refused up front below it.
const MEMORY_MB = 900;

export class Titles {
  #rt; #info;
  constructor(rt, info) { this.#rt = rt; this.#info = info; }

  /** Fetch Title's file from `modelBaseUrl`, or from Hugging Face at the pinned revision (once: later loads read it from the browser's private storage), check it against its sha256,
   *  and load the model. */
  static async load(options = {}) {
    const { rt, info } = await loadBound("title", options.memoryMB ?? MEMORY_MB, options);
    return new Titles(rt, info);
  }

  get info() { return this.#info; }

  /** A title and a description for `text`. `deviceId`: on a server, the end-user device this call serves. */
  async describe(text, { deviceId } = {}) {
    if (typeof text !== "string" || !text.trim()) throw new AntError("input", "pass the text to title");
    const { reader: r, seconds, memoryMB } = await runBound(this.#rt, new FfiWriter().str(text).done(), new Uint8Array(0), deviceId);
    return { title: r.str(), description: r.str(), processingTime: seconds, memoryMB };
  }

  /** @internal A card with what it came from: the reply's text, the prompt's ids and the reply's tokens, for checks
   *  against another runtime. */
  async trace(text) {
    if (typeof text !== "string" || !text.trim()) throw new AntError("input", "pass the text to title");
    const { reader: r, seconds, memoryMB } = await runBound(this.#rt, new FfiWriter().str(text).done(), new FfiWriter().u32(1).done());
    const title = r.str(), description = r.str(), raw = r.str();
    const ids = () => Array.from({ length: r.u32() }, () => r.u32());
    return { title, description, raw, prompt: ids(), tokens: ids(), processingTime: seconds, memoryMB };
  }

  /** Wait for the license requests in flight, and send the device licenses that wait for their batch. */
  flushLicenses() { return this.#rt.flushLicenses(); }

  dispose() { this.#rt.dispose(); }
}
