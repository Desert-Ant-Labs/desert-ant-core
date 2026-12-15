// A model that runs over its core's binding payloads (the native SDK's FFI payloads), for a package that encodes and
// decodes them itself: the SDK's `@desert-ant-labs/<model>` packages, whose codecs serve their native core too.
import { loadBound, checkDeviceId } from "./src/bound.js";
import { MODELS } from "./src/catalog.js";
import { AntError } from "./src/errors.js";

// The runtime's memory each model needs once loaded and run (measured in Chrome), as its own class asks for.
const MEMORY_MB = {
  align: 120,
  clear: 250,
  clips: 1000,
  ear: 200,
  emo: 150,
  eye: 500,
  face: 250,
  gist: 350,
  groove: 150,
  moderator: 200,
  redact: 250,
  shapes: 100,
  title: 900,
  toxic: 450,
  uhm: 250,
  who: 300,
};

export class AntModel {
  #rt; #info; #disposed = false;
  constructor(rt, info) { this.#rt = rt; this.#info = info; }

  /** Load `name` (moderator, clips or title): its files from `modelBaseUrl`, or from Hugging Face at the pinned
   *  revision, checked against their sha256, into a runtime of its own. */
  static async load(name, options = {}) {
    if (MODELS[name]?.kind !== "binding") throw new AntError("unknown-model", `no payload model "${name}" in this runtime`);
    const { rt, info } = await loadBound(name, options.memoryMB ?? MEMORY_MB[name], options);
    return new AntModel(rt, info);
  }

  get info() { return this.#info; }

  /** One call: the input and options payloads, the result payload's bytes. */
  async run(input, options, { deviceId } = {}) {
    if (this.#disposed) throw new AntError("disposed", "the model was disposed");
    const r = await this.#rt.call("run", { input, options: options ?? null, deviceId: checkDeviceId(deviceId) });
    return r.bytes;
  }

  /** Wait for the license requests in flight, and send the device licenses that wait for their batch. */
  flushLicenses() { return this.#rt.flushLicenses(); }

  dispose() { this.#disposed = true; this.#rt.dispose(); }
}
