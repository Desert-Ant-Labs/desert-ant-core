// Uhm's case for the browser inference harness (js/test/browser/run.mjs).
const noLiteRt = () => performance.getEntriesByType("resource").map((e) => e.name)
  .filter((u) => /\.tflite(\?|$)|litert.*\.wasm(\?|$)/i.test(u));

export async function run({ Uhm, SAMPLE_RATE }) {
  const t0 = performance.now();
  const uhm = await Uhm.load();
  const loadMs = Math.round(performance.now() - t0);
  try {
    const seconds = 4;
    const samples = new Float32Array(SAMPLE_RATE * seconds);
    for (let n = 0; n < samples.length; n++) {
      const t = n / SAMPLE_RATE;
      const syllable = 0.5 + 0.5 * Math.sin(2 * Math.PI * 4 * t);
      samples[n] = syllable * 0.2 * Math.sin(2 * Math.PI * 180 * t);
    }
    const t1 = performance.now();
    const result = await uhm.detect(samples, SAMPLE_RATE, {
      words: [{ start: 0.2, end: 0.6, text: "hello" }, { start: 2, end: 2, text: "void" }],
    });
    const inferMs = Math.round(performance.now() - t1);
    return {
      loadMs,
      inferMs,
      audioDuration: result.audioDuration,
      fillerCount: result.fillers.length,
      fillersInRange: result.fillers.every((f) => f.start >= 0 && f.end <= seconds && f.end > f.start),
      confidencesInRange: result.fillers.every((f) => f.confidence > 0 && f.confidence <= 1),
      words: result.words,
      fetchedLiteRt: noLiteRt(),
    };
  } finally {
    uhm.dispose();
  }
}

export function check(result) {
  if (result.fetchedLiteRt.length) throw new Error(`fetched LiteRT: ${result.fetchedLiteRt.join(", ")}`);
  if (Math.abs(result.audioDuration - 4) > 0.05) throw new Error(`duration ${result.audioDuration}, expected 4`);
  if (!result.fillersInRange) throw new Error("a filler span lies outside the audio");
  if (!result.confidencesInRange) throw new Error("a confidence is outside 0..1");
  if (!Array.isArray(result.words)) throw new Error("words were sent but none came back");
  if (result.words.some((w) => w.end <= w.start)) throw new Error("a zero-duration word survived reconciliation");
}
