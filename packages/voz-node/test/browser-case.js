// Voz's case for the browser inference harness (js/test/browser/run.mjs).
//
// `run` executes inside headless Chromium against the real browser entry: the
// Ant Kernels' WebAssembly core in @desert-ant-labs/ant-web's worker, on the
// files downloaded from the Hub, exactly as a consumer's first page load does.
// It must return something structured-cloneable, since the harness reads it
// back out of the page. `check` then runs in Node.
//
// The fixture is six seconds of a LibriVox recording (public domain), decoded
// from WAV bytes by the same path a consumer's `File` takes. See its README for
// why it starts where it does.

// No checksLicense here: each outage run pays a 388 MB load, and the license
// client is core plumbing the redact case already proves.

/** The demuxer the package imports on demand for a file WAV framing can't slice. */
export const imports = ["mediabunny"];

export async function run({ Voz }, { caseDir }) {
  const audio = await (await fetch(`${caseDir}/fixtures/speech.wav`)).arrayBuffer();

  // No options: this is the browser path a consumer writes. A runner with no
  // GPU (CI) runs the encoder on the CPU kernels, and `info` says why.
  const voz = await Voz.load();
  const result = await voz.transcribe(audio);
  // The same audio as a File, which streams in pieces rather than decoding whole.
  const streamed = await voz.transcribe(new File([audio], "speech.wav", { type: "audio/wav" }));
  const out = {
    text: result.text,
    streamedText: streamed.text,
    duration: result.duration,
    realtimeFactor: result.realtimeFactor,
    // The point of the typed surface: words cross as objects, not a byte blob.
    words: result.words.slice(0, 8),
    wordCount: result.words.length,
    last: result.words[result.words.length - 1] ?? null,
    windows: voz.timings.calls.windows,
    build: voz.info.build,
    gpu: voz.info.gpu,
    gpuMode: voz.info.gpuMode ?? null,
    gpuReason: voz.info.gpuReason ?? null,
    gpuAdapter: voz.info.gpuAdapter ?? null,
    // Voz runs only on the Ant Kernels in the browser: LiteRT.js is never the fallback. A fetch of LiteRT.js's
    // WebAssembly or a .tflite would mean inference off the Ant Kernels.
    litert: performance.getEntriesByType("resource").map((e) => e.name).filter((u) => /\.tflite(\?|$)|litert.*\.wasm(\?|$)/i.test(u)),
  };
  voz.dispose();
  return out;
}

export function check(result) {
  const text = result.text.toLowerCase();
  // What the recording says. Two words, so a single misrecognition does not
  // fail the run, and neither is a word the decoder could invent from silence.
  if (!text.includes("public domain") && !text.includes("volunteer")) {
    throw new Error(`expected the fixture's speech, got "${result.text}"`);
  }
  if (Math.abs(result.duration - 6) > 0.2) {
    throw new Error(`expected 6 s of audio, got ${result.duration}`);
  }
  if (!(result.wordCount > 5)) {
    throw new Error(`expected a handful of words, got ${result.wordCount}`);
  }

  // Word timestamps: the reason this surface is typed rather than a payload.
  for (const word of result.words) {
    if (typeof word.text !== "string" || !word.text.length) {
      throw new Error(`a word came back without text: ${JSON.stringify(word)}`);
    }
    if (!(word.start >= 0) || !(word.end >= word.start)) {
      throw new Error(`word "${word.text}" has a bad span ${word.start}..${word.end}`);
    }
    if (word.end > result.duration + 0.5) {
      throw new Error(`word "${word.text}" ends past the audio at ${word.end}`);
    }
  }
  const starts = result.words.map((w) => w.start);
  if (String(starts) !== String([...starts].sort((a, b) => a - b))) {
    throw new Error(`words are out of order: ${starts.join(" ")}`);
  }
  // A start of exactly zero for everything would satisfy the checks above and
  // mean the times never left the core.
  if (!(result.last && result.last.start > 0.5)) {
    throw new Error("the last word has no plausible time; timestamps did not cross");
  }
  if (!(result.windows > 0)) throw new Error("the encoder was never called");
  if (!["relaxed", "simd128"].includes(result.build)) throw new Error(`odd build ${result.build}`);
  if (result.streamedText !== result.text) {
    throw new Error(`the streamed file transcribed differently: "${result.streamedText}" against "${result.text}"`);
  }
  if (!(result.realtimeFactor > 0)) throw new Error("no realtime factor reported");
  if (result.litert.length) throw new Error(`the page fetched LiteRT's runtime or a .tflite: ${result.litert.join(", ")}`);
  if (!result.gpu && typeof result.gpuReason !== "string") throw new Error("the CPU kernels encoded and nothing says why");
  // DAL_BROWSER_SOFTWARE=1 gives Chromium only a software adapter (or none): the encoder must stay on the Ant
  // Kernels' CPU path, never build on SwiftShader, and transcribe the same.
  if (process.env.DAL_BROWSER_SOFTWARE === "1") {
    if (result.gpu) throw new Error(`the encoder ran on a software adapter (${result.gpuAdapter})`);
    if (!/software one|no WebGPU adapter|has no WebGPU/.test(result.gpuReason)) {
      throw new Error(`expected the CPU kernels for want of a real GPU, got "${result.gpuReason}"`);
    }
  }
  // DAL_BROWSER_REQUIRE_GPU=1 is for a host with a real GPU (in a Chromium that exposes it: DAL_BROWSER_CHANNEL):
  // the encoder must reach that GPU and its probe, whichever way the probe then chose.
  if (process.env.DAL_BROWSER_REQUIRE_GPU === "1") {
    if (!result.gpuAdapter || !result.gpuMode || /software one|no WebGPU|did not start/.test(result.gpuReason ?? "")) {
      throw new Error(`expected the GPU encoder on this host's GPU, got ${result.gpuMode} on ${result.gpuAdapter}: ${result.gpuReason}`);
    }
  }
}
