// 16-bit PCM mono 16kHz WAV bytes (an ArrayBuffer, a Uint8Array or a Node Buffer) to samples in [-1, 1).
export function readWav(bytes) {
  const u8 = bytes instanceof ArrayBuffer ? new Uint8Array(bytes) : bytes;
  const dv = new DataView(u8.buffer, u8.byteOffset, u8.byteLength);
  if (dv.getUint32(0, false) !== 0x52494646 || dv.getUint32(8, false) !== 0x57415645) throw new Error("not a WAV file");
  let p = 12, fmt = null;
  while (p + 8 <= dv.byteLength) {
    const id = dv.getUint32(p, false), len = dv.getUint32(p + 4, true);
    if (id === 0x666d7420) fmt = { format: dv.getUint16(p + 8, true), channels: dv.getUint16(p + 10, true), rate: dv.getUint32(p + 12, true), bits: dv.getUint16(p + 22, true) };
    if (id === 0x64617461) {
      if (!fmt || fmt.format !== 1 || fmt.channels !== 1 || fmt.rate !== 16000 || fmt.bits !== 16) throw new Error("want 16-bit PCM mono 16kHz: " + JSON.stringify(fmt));
      const n = Math.min(len, dv.byteLength - p - 8) >> 1, s = new Float32Array(n);
      for (let i = 0; i < n; i++) s[i] = dv.getInt16(p + 8 + 2 * i, true) / 32768;
      return s;
    }
    p += 8 + len + (len & 1);
  }
  throw new Error("no data chunk");
}
