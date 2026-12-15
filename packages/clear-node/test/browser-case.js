// Clear's case for the browser inference harness (js/test/browser/run.mjs).
const noLiteRt = () => performance.getEntriesByType("resource").map((e) => e.name)
  .filter((u) => /\.tflite(\?|$)|litert.*\.wasm(\?|$)/i.test(u));

export async function run({ Clear }) {
  const t0 = performance.now();
  const clear = await Clear.load();
  const loadMs = Math.round(performance.now() - t0);
  try {
    const sampleRate = 48000;
    const samples = new Float32Array(sampleRate);
    for (let i = 0; i < samples.length; i++) samples[i] = 0.2 * Math.sin(2 * Math.PI * 440 * i / sampleRate);
    const t1 = performance.now();
    const result = await clear.enhance(samples, sampleRate);
    const inferMs = Math.round(performance.now() - t1);
    const finite = result.samples.every(Number.isFinite);
    return { loadMs, inferMs, length: result.samples.length, sampleRate: result.sampleRate, finite, fetchedLiteRt: noLiteRt() };
  } finally {
    clear.dispose();
  }
}

export function check(r) {
  if (r.fetchedLiteRt.length) throw new Error(`fetched LiteRT: ${r.fetchedLiteRt.join(", ")}`);
  if (r.sampleRate !== 48000 || r.length < 40000 || !r.finite) throw new Error(`bad Clear output: ${JSON.stringify(r)}`);
}
