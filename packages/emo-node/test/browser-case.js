// Emo's case for the browser inference harness (js/test/browser/run.mjs).
const noLiteRt = () => performance.getEntriesByType("resource").map((e) => e.name)
  .filter((u) => /\.tflite(\?|$)|litert.*\.wasm(\?|$)/i.test(u));

export async function run({ Emo }) {
  const t0 = performance.now();
  const emo = await Emo.load();
  const loadMs = Math.round(performance.now() - t0);
  try {
    const t1 = performance.now();
    const list = await emo.suggestions("Happy birthday! Let's celebrate with cake and balloons");
    const inferMs = Math.round(performance.now() - t1);
    return {
      loadMs,
      inferMs,
      count: list.length,
      top: list.slice(0, 5).map((x) => ({ emoji: x.emoji, confidence: x.confidence })),
      valid: list.length > 0 && list.every((x) => typeof x.emoji === "string" && x.confidence >= 0 && x.confidence <= 1),
      fetchedLiteRt: noLiteRt(),
    };
  } finally {
    emo.dispose();
  }
}

export function check(r) {
  if (r.fetchedLiteRt.length) throw new Error(`fetched LiteRT: ${r.fetchedLiteRt.join(", ")}`);
  if (!r.valid) throw new Error(`unexpected Emo output: ${JSON.stringify(r)}`);
}
