// Groove's public API, written once over whichever core the entry point bound
// (browser.js's WebAssembly core or node.js's native core); @desert-ant-labs/core
// turns either into the same `LoadedModel`.
import { decodeResult, encodeInput, encodeOptions, SAMPLE_RATE } from "./codec.js";

export { SAMPLE_RATE };

/**
 * Build the `Groove` class over a bound SDK (`createWasmSdk` / `createNativeSdk`).
 */
export function makeGroove(sdk) {
  /**
   * Finds the beats, bars, tempo, kick, snare and hi-hat hits, sections and
   * energy of a song, on device. Create one with `await Groove.load(...)` and
   * reuse it.
   *
   * ```js
   * const groove = await Groove.load();
   * const song = await groove.analyze(samples, 44100);
   * song.beats.filter((b) => b.isDownbeat);
   * song.position(12.5).phase;
   * groove.dispose();
   * ```
   */
  return class Groove {
    #model;
    constructor(model) { this.#model = model; }

    /**
     * Load the model. By default the SDK downloads the model from Hugging
     * Face at the pinned revision, checks it and caches it. Pass `directory` (Node) or `modelBaseUrl` (browser) to use files
     * you host yourself.
     */
    static async load(options = {}) {
      return new Groove(await sdk.open(options));
    }

    /**
     * Analyze mono `samples` at any `sampleRate`. The SDK resamples to
     * 22,050Hz. Pass `options.tempo` and `options.beatsPerBar` if you know
     * them.
     */
    async analyze(samples, sampleRate = SAMPLE_RATE, options = {}) {
      return decodeResult(await this.#model.run(
        encodeInput(samples, sampleRate),
        encodeOptions(options),
        options));
    }

    /** Whether the model is usable with no network. */
    isDownloaded() { return this.#model.isDownloaded(); }

    /**
     * Wait for the license requests in flight, so a short-lived process does
     * not exit before they finish.
     */
    flushLicenses() { return this.#model.flushLicenses(); }

    /** Release the model. The analyzer is unusable afterwards. */
    dispose() { this.#model.dispose(); }
  };
}
