// Who's case for the browser inference harness (js/test/browser/run.mjs).
const noLiteRt = () => performance.getEntriesByType("resource").map((e) => e.name)
  .filter((u) => /\.tflite(\?|$)|litert.*\.wasm(\?|$)/i.test(u));

export async function run({ Who }) {
  const t0 = performance.now();
  const who = await Who.load();
  const loadMs = Math.round(performance.now() - t0);
  try {
    const sampleRate = 16000;
    const samples = new Float32Array(sampleRate * 4);
    for (let i = sampleRate; i < sampleRate * 3; i++) {
      samples[i] = 0.2 * Math.sin(2 * Math.PI * 190 * i / sampleRate);
    }
    const t1 = performance.now();
    const d = await who.diarize({ samples, sampleRate });
    const inferMs = Math.round(performance.now() - t1);
    return {
      loadMs,
      inferMs,
      duration: d.duration,
      turns: d.turns.length,
      valid: Number.isFinite(d.duration) && Math.abs(d.duration - 4) < 0.1 && Array.isArray(d.turns),
      fetchedLiteRt: noLiteRt(),
    };
  } finally {
    who.dispose();
  }
}

export function check(r) {
  if (r.fetchedLiteRt.length) throw new Error(`fetched LiteRT: ${r.fetchedLiteRt.join(", ")}`);
  if (!r.valid) throw new Error(`unexpected Who output: ${JSON.stringify(r)}`);
}
