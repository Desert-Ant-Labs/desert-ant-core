// Shapes's case for the browser inference harness (js/test/browser/run.mjs).
const noLiteRt = () => performance.getEntriesByType("resource").map((e) => e.name)
  .filter((u) => /\.tflite(\?|$)|litert.*\.wasm(\?|$)/i.test(u));

function circleStroke(n = 48) {
  const points = [];
  for (let i = 0; i <= n; i++) {
    const a = (2 * Math.PI * i) / n;
    points.push({ x: 100 + 60 * Math.cos(a), y: 100 + 60 * Math.sin(a) });
  }
  return [{ points }];
}

export async function run({ Shapes }) {
  const t0 = performance.now();
  const shapes = await Shapes.load();
  const loadMs = Math.round(performance.now() - t0);
  try {
    const t1 = performance.now();
    const res = await shapes.recognize(circleStroke());
    const inferMs = Math.round(performance.now() - t1);
    return {
      loadMs,
      inferMs,
      kind: res?.kind ?? null,
      outlinePoints: res?.outline?.length ?? 0,
      fetchedLiteRt: noLiteRt(),
    };
  } finally {
    shapes.dispose();
  }
}

export function check(r) {
  if (r.fetchedLiteRt.length) throw new Error(`fetched LiteRT: ${r.fetchedLiteRt.join(", ")}`);
  if (r.kind !== "ellipse") {
    throw new Error(`expected ellipse, got ${JSON.stringify(r)}`);
  }
  if (!(r.outlinePoints > 4)) throw new Error(`empty outline: ${JSON.stringify(r)}`);
}
