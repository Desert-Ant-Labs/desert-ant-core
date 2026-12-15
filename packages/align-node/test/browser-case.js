// Align's case for the browser inference harness (js/test/browser/run.mjs).
const noLiteRt = () => performance.getEntriesByType("resource").map((e) => e.name)
  .filter((u) => /\.tflite(\?|$)|litert.*\.wasm(\?|$)/i.test(u));

export async function run({ Align }) {
  const t0 = performance.now();
  const align = await Align.load();
  const loadMs = Math.round(performance.now() - t0);
  try {
    const sampleRate = 16000;
    const samples = new Float32Array(sampleRate * 2);
    for (let i = 4000; i < 24000; i++) samples[i] = 0.25 * Math.sin(2 * Math.PI * 220 * i / sampleRate);
    const words = [
      { text: "hello", start: 0.2, end: 0.7 },
      { text: "world", start: 0.8, end: 1.4 },
    ];
    const t1 = performance.now();
    const refined = await align.refine(samples, sampleRate, words, { language: "en" });
    const inferMs = Math.round(performance.now() - t1);
    return {
      loadMs,
      inferMs,
      count: refined.length,
      texts: refined.map((w) => w.text),
      ordered: refined.every((w) => Number.isFinite(w.start) && Number.isFinite(w.end) && w.end >= w.start),
      fetchedLiteRt: noLiteRt(),
    };
  } finally {
    align.dispose();
  }
}

export function check(r) {
  if (r.fetchedLiteRt.length) throw new Error(`fetched LiteRT: ${r.fetchedLiteRt.join(", ")}`);
  if (r.count !== 2 || JSON.stringify(r.texts) !== '["hello","world"]') throw new Error(`unexpected words: ${JSON.stringify(r)}`);
  if (!r.ordered) throw new Error(`non-monotonic word times: ${JSON.stringify(r)}`);
}
