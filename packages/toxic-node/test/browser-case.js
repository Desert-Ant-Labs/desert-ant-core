// Toxic's case for the browser inference harness (js/test/browser/run.mjs).
const noLiteRt = () => performance.getEntriesByType("resource").map((e) => e.name)
  .filter((u) => /\.tflite(\?|$)|litert.*\.wasm(\?|$)/i.test(u));

export async function run({ Toxic }) {
  const t0 = performance.now();
  const toxic = await Toxic.load();
  const loadMs = Math.round(performance.now() - t0);
  try {
    const t1 = performance.now();
    const res = await toxic.analyze("Thank you so much for your help today, have a lovely afternoon!");
    const inferMs = Math.round(performance.now() - t1);
    const scores = Object.values(res.scores ?? {});
    return {
      loadMs,
      inferMs,
      flagged: res.flagged,
      scoreCount: scores.length,
      valid: scores.length > 0 && scores.every((v) => Number.isFinite(v) && v >= 0 && v <= 1),
      fetchedLiteRt: noLiteRt(),
    };
  } finally {
    toxic.dispose();
  }
}

export function check(r) {
  if (r.fetchedLiteRt.length) throw new Error(`fetched LiteRT: ${r.fetchedLiteRt.join(", ")}`);
  if (!r.valid || r.flagged.length > 0) throw new Error(`unexpected Toxic output: ${JSON.stringify(r)}`);
}
