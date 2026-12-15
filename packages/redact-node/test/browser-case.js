// Redact's case for the browser inference harness (js/test/browser/run.mjs).
const noLiteRt = () => performance.getEntriesByType("resource").map((e) => e.name)
  .filter((u) => /\.tflite(\?|$)|litert.*\.wasm(\?|$)/i.test(u));

export async function run({ Redact }) {
  const t0 = performance.now();
  const redact = await Redact.load();
  const loadMs = Math.round(performance.now() - t0);
  try {
    const t1 = performance.now();
    const res = await redact.redaction("Email Jane Doe at jane.doe@example.com about the invoice.");
    const inferMs = Math.round(performance.now() - t1);
    return {
      loadMs,
      inferMs,
      redacted: res.redactedText,
      items: res.items.map((m) => ({ label: m.label, original: m.original })),
      fetchedLiteRt: noLiteRt(),
    };
  } finally {
    redact.dispose();
  }
}

export function check(r) {
  if (r.fetchedLiteRt.length) throw new Error(`fetched LiteRT: ${r.fetchedLiteRt.join(", ")}`);
  if (!r.items.some((m) => m.original.includes("jane.doe@example.com"))) {
    throw new Error(`expected email redaction, got ${JSON.stringify(r)}`);
  }
}
