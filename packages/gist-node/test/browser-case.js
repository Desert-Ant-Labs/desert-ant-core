// Gist's case for the browser inference harness (js/test/browser/run.mjs).
const noLiteRt = () => performance.getEntriesByType("resource").map((e) => e.name)
  .filter((u) => /\.tflite(\?|$)|litert.*\.wasm(\?|$)/i.test(u));

export async function run({ Gist }) {
  const t0 = performance.now();
  const gist = await Gist.load();
  const loadMs = Math.round(performance.now() - t0);
  try {
    const t1 = performance.now();
    const scores = await gist.scores("Sourdough bread recipe with roasted garlic and olive oil");
    const inferMs = Math.round(performance.now() - t1);
    const entries = Object.entries(scores).sort((a, b) => b[1] - a[1]);
    return {
      loadMs,
      inferMs,
      topics: entries.length,
      top: entries.slice(0, 3),
      valid: entries.length === 36 && entries.every(([, v]) => Number.isFinite(v) && v >= 0 && v <= 1),
      fetchedLiteRt: noLiteRt(),
    };
  } finally {
    gist.dispose();
  }
}

export function check(r) {
  if (r.fetchedLiteRt.length) throw new Error(`fetched LiteRT: ${r.fetchedLiteRt.join(", ")}`);
  if (!r.valid) throw new Error(`unexpected Gist output: ${JSON.stringify(r)}`);
}
