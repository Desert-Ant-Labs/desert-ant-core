// Voz's public JavaScript API, shared by every entry point.
//
// The model runs on the Ant Kernels in the browser, through @desert-ant-labs/ant-web: the same `Pipeline` the Swift SDK
// runs (windowing, the boundary search, the decode and the splice), compiled to WebAssembly with the kernels, in a Web
// Worker, with the encoder on WebGPU where that is faster. What this file adds is the SDK's shape around it: the
// options and results every Desert Ant package takes, licensing through DesertAnt.configure, and the audio conversions
// a caller should not have to do by hand, files read in pieces so memory does not grow with the recording.
//
// `platform` is the `#platform` seam: the runtime, file reads and audio decoding differ between a browser and Node,
// and nothing else here does.
import { registerCore, flushCores } from "@desert-ant-labs/core";
import { SAMPLE_RATE } from "./codec.js";
import { mediaSource, wavSource } from "./stream.js";

/** Resample with linear interpolation, which is what the frontend's own
 *  portable path uses. Only reached when a caller's rate is not 16 kHz. */
/// The download limits the caller set, and no key for one it didn't: the runtime's own default applies then.
function setLimits(limits) {
  return Object.fromEntries(Object.entries(limits).filter(([, v]) => v !== undefined));
}

function resample(samples, from, to) {
  if (from === to) return samples;
  const ratio = from / to;
  const out = new Float32Array(Math.max(1, Math.round(samples.length / ratio)));
  for (let i = 0; i < out.length; i++) {
    const at = i * ratio;
    const low = Math.floor(at);
    const high = Math.min(low + 1, samples.length - 1);
    out[i] = samples[low] + (samples[high] - samples[low]) * (at - low);
  }
  return out;
}

// Each load starts its own core, so a freed core's entries leave the shared configure state. An older core package returns no remover.
const coreFreed = new FinalizationRegistry((removers) => removers.forEach((remove) => remove?.()));

export function makeVoz(platform) {
  let configured = false;

  /**
   * An on-device recogniser. One instance holds the model in a Web Worker,
   * 388 MB of weights and about 1.2 GB in all, so load it once and reuse it; a
   * transcription holds the instance for its whole run and concurrent calls
   * queue.
   */
  return class Voz {
    #model;
    #timings = { calls: {}, millis: {} };

    constructor(model) {
      this.#model = model;
    }

    /**
     * Fetch the model's files, check each against its pinned sha256, and load
     * it. Nothing is required: the files come from Hugging Face at the revision
     * this package pins and are kept in the browser's private storage.
     *
     *     const voz = await Voz.load();
     *
     * @param {object} [o]
     * @param {string} [o.modelBaseUrl] serve the files yourself; ends in "/"
     * @param {(fraction: number) => void} [o.onProgress] download progress
     * @param {boolean} [o.cache] keep the files for the next load (default true)
     * @param {number} [o.stallSeconds] fail a download that goes this long
     *   without a byte (default 30)
     * @param {number} [o.fetchSeconds] fail the downloads past this many
     *   seconds in all (default 1800; Infinity for no limit)
     * @param {boolean | "force"} [o.gpu] the encoder on WebGPU where a window
     *   there matches the CPU kernels bit for bit and beats them, measured once
     *   per device and kept for the page (default true); false keeps the CPU
     *   kernels, "force" the GPU
     * @param {number} [o.threads] kernel threads, on a cross-origin isolated
     *   page (default: the device's measured best)
     * @param {boolean} [o.lowMemory] hold the weights once (default on phones)
     */
    static async load({ modelBaseUrl, onProgress, cache = true, stallSeconds, fetchSeconds, gpu = true, threads, lowMemory, assetsUrl, ...rest } = {}) {
      if ("ort" in rest || "ep" in rest || "webnn" in rest || "wasmDir" in rest) {
        throw new TypeError(
          "voz: ort, ep, webnn and wasmDir are gone: Voz runs on the Ant Kernels, with the encoder on WebGPU where "
          + "that is faster. Pass gpu: false to keep it on the CPU.");
      }
      if (modelBaseUrl != null && (typeof modelBaseUrl !== "string" || !modelBaseUrl.endsWith("/"))) {
        throw new Error(`voz: modelBaseUrl must end in "/", got ${modelBaseUrl}`);
      }
      const ant = await platform.ant();
      if (!configured) {
        configured = true;
        registerCore((settings) => ant.configure(settings));
      }
      const model = await ant.Voz.load({ modelBaseUrl, onProgress, cache, ...setLimits({ stallSeconds, fetchSeconds }), gpu, threads, lowMemory, assetsUrl });
      return new Voz(model);
    }

    /**
     * Transcribe audio, returning the text and a word list with times.
     *
     * Takes whatever a caller has: mono 16 kHz `Float32Array` samples (no
     * conversion), `{ samples, sampleRate }` at any rate, or the bytes of an
     * encoded file (`ArrayBuffer`, `Uint8Array`, `Blob`, `File`). A `Blob` or
     * `File` is read in pieces as the model works through it.
     *
     * On a server, `deviceId` (a string or a zero-arg function returning one)
     * names the end-user device for the call; licensing counts one license a
     * month for each.
     */
    async transcribe(input, { onProgress, sampleRate, deviceId: device } = {}) {
      const deviceId = typeof device === "function" ? device() : device;
      if (deviceId != null && typeof deviceId !== "string") {
        throw new TypeError("voz: deviceId must be a string, or a function that returns one");
      }
      const options = { onProgress, deviceId };

      // Anything file-shaped is read in pieces, so memory does not grow with
      // its length: the model asks for the next chunk when it needs one and
      // frees what is behind the window it is transcribing. WAV is framed
      // simply enough to slice directly; every other container is demuxed and
      // decoded by mediabunny, also a chunk at a time.
      const blob = await platform.asBlob(input);
      if (blob) {
        const streamed = (await wavSource(blob)) ?? (await mediaSource(blob));
        if (streamed) {
          const { seconds, totalSamples, pull } = streamed;
          return this.#finish(await this.#model.transcribe({ stream: { seconds, totalSamples, pull } }, options));
        }
      }

      const samples = await this.#samples(input, sampleRate);
      if (!samples.length) throw new Error("voz: no samples to transcribe");
      return this.#finish(await this.#model.transcribe(samples, options));
    }

    /// The SDK's result: text, words, duration, processing time and the realtime factor.
    #finish(r) {
      const s = r.stages ?? {};
      this.#timings = {
        calls: { windows: s.windows ?? 0, cpuWindows: s.cpuWindows ?? 0 },
        millis: Object.fromEntries(["mel", "encoder", "decode", "gpu"].map((k) => [k, Math.round((s[k] ?? 0) * 1000)])),
      };
      return {
        text: r.text,
        words: r.words,
        duration: r.duration,
        processingTime: r.processingTime,
        realtimeFactor: r.processingTime > 0 ? r.duration / r.processingTime : 0,
      };
    }

    /**
     * Wait for the license requests in flight, and send the device licenses
     * that wait for their batch, so a short-lived page does not close before
     * they finish.
     */
    async flushLicenses() {
      return flushCores(() => this.#model.flushLicenses());
    }

    /** Windows encoded and milliseconds per stage for the last transcription:
     *  useful for attributing a slow run to the mel, the encoder or the decode. */
    get timings() {
      return this.#timings;
    }

    /** Where the model runs: the build, the threads, and whether the encoder
     *  is on the GPU and why not. */
    get info() {
      return this.#model.info;
    }

    /** Stop the worker and free the model. The instance is unusable afterwards. */
    dispose() {
      this.#model.dispose();
    }

    /** Coerce whatever the caller passed into mono 16 kHz samples. */
    async #samples(input, sampleRate) {
      if (input instanceof Float32Array) {
        return resample(input, sampleRate ?? SAMPLE_RATE, SAMPLE_RATE);
      }
      if (input && ArrayBuffer.isView(input) && !(input instanceof Uint8Array)) {
        throw new Error("voz: pass Float32Array samples, or the bytes of an audio file");
      }
      if (input && typeof input === "object" && "samples" in input) {
        return resample(
          input.samples instanceof Float32Array ? input.samples : new Float32Array(input.samples),
          input.sampleRate ?? sampleRate ?? SAMPLE_RATE, SAMPLE_RATE);
      }
      const bytes = await toBytes(input);
      if (!bytes) {
        throw new Error("voz: expected Float32Array samples, { samples, sampleRate }, " +
          "or the bytes of an audio file");
      }
      // Already mono at the model's rate: the decoders downmix and resample.
      return platform.decodeAudio(bytes, SAMPLE_RATE);
    }
  };
}

// The browser's decoder detaches the buffer it decodes, so the caller's bytes
// go in as a copy: an app that transcribes an ArrayBuffer can keep using it.
async function toBytes(input) {
  if (input instanceof Uint8Array) return input.slice();
  if (input instanceof ArrayBuffer) return new Uint8Array(input.slice(0));
  if (typeof Blob !== "undefined" && input instanceof Blob) {
    return new Uint8Array(await input.arrayBuffer());
  }
  return null;
}
