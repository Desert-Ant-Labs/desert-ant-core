// Eye's case for the browser inference harness (js/test/browser/run.mjs).
const noLiteRt = () => performance.getEntriesByType("resource").map((e) => e.name)
  .filter((u) => /\.tflite(\?|$)|litert.*\.wasm(\?|$)/i.test(u));

function synthetic(width, height) {
  const data = new Uint8Array(width * height * 3);
  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) {
      const i = (y * width + x) * 3;
      data[i] = (x * 5 + y * 3) & 255;
      data[i + 1] = (x * 2 + y * 7) & 255;
      data[i + 2] = ((x ^ y) * 9) & 255;
    }
  }
  return { data, width, height };
}

export async function run({ Eye }) {
  const t0 = performance.now();
  const eye = await Eye.load();
  const loadMs = Math.round(performance.now() - t0);
  try {
    const t1 = performance.now();
    const res = await eye.analyze(synthetic(256, 192));
    const inferMs = Math.round(performance.now() - t1);
    return {
      loadMs,
      inferMs,
      hasScores: typeof res.scores?.aesthetic === "number" && Number.isFinite(res.scores.aesthetic),
      embeddingLength: res.embedding?.length ?? 0,
      confidenceCount: Object.keys(res.confidences ?? {}).length,
      fetchedLiteRt: noLiteRt(),
    };
  } finally {
    eye.dispose();
  }
}

export function check(r) {
  if (r.fetchedLiteRt.length) throw new Error(`fetched LiteRT: ${r.fetchedLiteRt.join(", ")}`);
  if (!r.hasScores || r.embeddingLength !== 512 || r.confidenceCount === 0) {
    throw new Error(`unexpected Eye output: ${JSON.stringify(r)}`);
  }
}
