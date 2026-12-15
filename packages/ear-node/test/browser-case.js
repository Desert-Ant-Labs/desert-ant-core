// Ear's case for the browser inference harness (js/test/browser/run.mjs).
const noLiteRt = () => performance.getEntriesByType("resource").map((e) => e.name)
  .filter((u) => /\.tflite(\?|$)|litert.*\.wasm(\?|$)/i.test(u));

export async function run({ Ear, SAMPLE_RATE }) {
  const t0 = performance.now();
  const ear = await Ear.load();
  const loadMs = Math.round(performance.now() - t0);
  try {
    const samples = new Float32Array(SAMPLE_RATE * 3);
    for (let i = 0; i < samples.length; i++) {
      const env = 0.5 + 0.5 * Math.sin(2 * Math.PI * 4 * i / SAMPLE_RATE);
      samples[i] = 0.25 * env * Math.sin(2 * Math.PI * 180 * i / SAMPLE_RATE);
    }
    const t1 = performance.now();
    const res = await ear.identify(samples, SAMPLE_RATE);
    const inferMs = Math.round(performance.now() - t1);
    return {
      loadMs,
      inferMs,
      hasLanguage: typeof res.language === "string" && res.language.length > 0,
      confidence: res.confidence,
      candidates: res.candidates?.length ?? 0,
      fetchedLiteRt: noLiteRt(),
    };
  } finally {
    ear.dispose();
  }
}

export function check(r) {
  if (r.fetchedLiteRt.length) throw new Error(`fetched LiteRT: ${r.fetchedLiteRt.join(", ")}`);
  if (!r.hasLanguage || !(r.confidence >= 0 && r.confidence <= 1) || r.candidates < 1) {
    throw new Error(`unexpected Ear output: ${JSON.stringify(r)}`);
  }
}
