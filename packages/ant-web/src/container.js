// The Ant Kernels container header and table (Sources/AntKernels/Core/Container.swift): "ANTK", u32 version, u32 family,
// u32 alignment, u32 entries, u32 0, then per entry a u16 name length, the UTF-8 name, a u64 offset and a u64 size.
export const FAMILIES = {
  1: "conformer",
  2: "vision",
  3: "text",
  4: "decoder",
  5: "vit",
  6: "audio",
  7: "diarizer",
  8: "enhance",
  9: "audiocnn",
};
export const VERSIONS = [3, 4];

/// The header of a file's first bytes (64KB is enough for every table today), or null when they hold no Ant Kernels file.
export function readHeader(bytes) {
  if (bytes.length < 24) return null;
  const dv = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  if (dv.getUint32(0, true) !== 0x4b544e41) return null;
  const version = dv.getUint32(4, true), family = dv.getUint32(8, true), alignment = dv.getUint32(12, true), count = dv.getUint32(16, true);
  const entries = [];
  let p = 24;
  const dec = new TextDecoder();
  for (let i = 0; i < count && p + 2 <= bytes.length; i++) {
    const n = dv.getUint16(p, true);
    if (p + 2 + n + 16 > bytes.length) break;
    const name = dec.decode(bytes.subarray(p + 2, p + 2 + n));
    entries.push({ name, offset: Number(dv.getBigUint64(p + 2 + n, true)), size: Number(dv.getBigUint64(p + 10 + n, true)) });
    p += 2 + n + 16;
  }
  return { version, family, familyName: FAMILIES[family] ?? null, alignment, entries, complete: entries.length === count };
}
