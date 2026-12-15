// Voz on the Ant Kernels runtime: transcripts with a start and end on every word, the native SDK's shape.
import { AntRuntime, AntError } from "./index.js";
import { toSamples, SAMPLE_RATE } from "./src/audio.js";
import { modelBase, hubToken } from "./src/catalog.js";
import { checkDeviceId, downloadLimits } from "./src/bound.js";
export { SAMPLE_RATE };
/** 16kHz mono samples from a file or samples at another rate, as transcribe reads them. */
export const decodeAudio = (input, sampleRate) => toSamples(input, sampleRate);

// The runtime's memory once Voz is loaded and has run a 5-minute file (1,134MB in Chrome): refused up front below it.
const MEMORY_MB = 1200;

// The GPU or the CPU kernels for Voz's encoder, chosen at this page's first load with gpu: true and kept for its later
// loads: a WebGPU adapter that comes and goes, or a probe that measures differently, doesn't move a page between paths.
let gpuChoice = null;

export class Voz {
  #rt; #info;
  constructor(rt, info) { this.#rt = rt; this.#info = info; }

  /** Fetch Voz's files from `modelBaseUrl`, or from Hugging Face at the pinned revision (once: later loads read them
   *  from the browser's private storage), check each against its sha256, and load the model. */
  static async load({ modelBaseUrl, runtime, build, threads, gpu, mel, split, gpuSlots, cpuThreads, gpuSub, fma, lowMemory, memoryMB = MEMORY_MB, cache = true, stallSeconds, fetchSeconds, batch = 1, lanes = 1, onProgress, assetsUrl } = {}) {
    const baseUrl = modelBase("voz", modelBaseUrl);
    const rt = runtime ?? await AntRuntime.load({ build, threads, gpu, mel, split, gpuSlots, cpuThreads, gpuSub, fma, lowMemory, memoryMB, model: "voz", assetsUrl });
    try {
      const info = await rt.call("loadModel", { name: "voz", baseUrl, batch, lanes, cache, memoryMB, hfToken: hubToken(), gpuChoice, ...downloadLimits({ stallSeconds, fetchSeconds }) },
        (p) => onProgress?.(p.loaded / p.total));
      if (rt.info.gpuAsked === true && !gpuChoice && info.gpuMode)
        gpuChoice = { useGpu: info.gpu, reason: info.gpuReason, adapter: info.gpuAdapter, probe: info.gpuProbe };
      return new Voz(rt, { ...rt.info, ...info, timing: { ...rt.info.timing, ...info.timing } });
    } catch (e) { if (!runtime) rt.dispose(); throw e; }
  }

  /** Build, threads, where each file came from (cache or network), and load timings. */
  get info() { return this.#info; }

  /** Transcribe audio, with a start and an end on every word. `input` is samples (16kHz mono, or `sampleRate`), a file's
   *  bytes, or `{ stream: { pull, seconds, totalSamples } }`: audio read in pieces, `pull(count)` resolving to up to
   *  `count` more 16kHz mono samples and to an empty array at the end, so memory doesn't grow with the recording.
   *  `deviceId`: on a server, the end-user device this call serves. */
  async transcribe(input, { onProgress, sampleRate, deviceId } = {}) {
    const device = checkDeviceId(deviceId), progress = (p) => onProgress?.(p.fraction);
    let r;
    if (input?.stream) {
      const { pull, seconds = 0, totalSamples = 0 } = input.stream;
      if (typeof pull !== "function") throw new AntError("input", "a stream's pull(count) returns the next samples");
      r = await this.#rt.call("transcribe", { stream: { seconds, totalSamples }, deviceId: device }, progress, [], pull);
    } else {
      let samples = await toSamples(input, sampleRate);
      if (!samples.length) throw new AntError("input", "no samples to transcribe");
      // The samples move to the worker; the caller's own array stays theirs.
      if (samples === input || samples === input?.samples) samples = samples.slice();
      r = await this.#rt.call("transcribe", { samples, deviceId: device }, progress, [samples.buffer]);
    }
    return { ...r, realtimeFactor: r.duration / r.processingTime };
  }

  /** Wait for the license requests in flight, and send the device licenses that wait for their batch. */
  flushLicenses() { return this.#rt.flushLicenses(); }

  dispose() { this.#rt.dispose(); }
}
