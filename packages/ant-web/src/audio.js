// Audio to 16kHz mono float samples. PCM WAV at 16kHz is read exactly; anything else goes through the browser's decoder
// and resampler (OfflineAudioContext), whose output differs a little between browsers, so its transcripts can too.
import { AntError } from "./errors.js";
export const SAMPLE_RATE = 16000;

function wav(u8) {
  const dv = new DataView(u8.buffer, u8.byteOffset, u8.byteLength);
  if (u8.length < 12 || dv.getUint32(0, false) !== 0x52494646 || dv.getUint32(8, false) !== 0x57415645) return null;
  let p = 12, fmt = null;
  while (p + 8 <= dv.byteLength) {
    const id = dv.getUint32(p, false), len = dv.getUint32(p + 4, true);
    if (id === 0x666d7420) fmt = { format: dv.getUint16(p + 8, true), channels: dv.getUint16(p + 10, true), rate: dv.getUint32(p + 12, true), bits: dv.getUint16(p + 22, true) };
    if (id === 0x64617461) {
      if (!fmt || fmt.format !== 1 || fmt.bits !== 16 || fmt.rate !== SAMPLE_RATE) return null;
      const ch = fmt.channels, n = Math.floor(Math.min(len, dv.byteLength - p - 8) / (2 * ch)), s = new Float32Array(n);
      for (let i = 0; i < n; i++) {
        let x = 0;
        for (let c = 0; c < ch; c++) x += dv.getInt16(p + 8 + 2 * (i * ch + c), true);
        s[i] = x / ch / 32768;
      }
      return s;
    }
    p += 8 + len + (len & 1);
  }
  return null;
}

async function decode(u8) {
  const Ctx = globalThis.OfflineAudioContext ?? globalThis.webkitOfflineAudioContext;
  if (!Ctx) throw new AntError("audio", "this browser cannot decode audio here; pass 16kHz samples instead");
  let buf;
  try { buf = await new Ctx(1, 1, SAMPLE_RATE).decodeAudioData(u8.slice().buffer); }
  catch (e) { throw new AntError("audio", `the audio could not be decoded: ${e?.message ?? e}`); }
  const ctx = new Ctx(1, Math.ceil(buf.duration * SAMPLE_RATE), SAMPLE_RATE);
  const src = ctx.createBufferSource(); src.buffer = buf; src.connect(ctx.destination); src.start();
  return (await ctx.startRendering()).getChannelData(0);
}

function resample(x, rate) {
  if (rate === SAMPLE_RATE) return x;
  const n = Math.floor(x.length * SAMPLE_RATE / rate), out = new Float32Array(n), r = rate / SAMPLE_RATE;
  for (let i = 0; i < n; i++) { const t = i * r, k = Math.floor(t), f = t - k; out[i] = x[k] * (1 - f) + (x[k + 1] ?? x[k]) * f; }
  return out;
}

/// Samples from what transcribe accepts: a Blob or File, bytes, a Float32Array at 16kHz, or { samples, sampleRate }.
export async function toSamples(input, sampleRate = SAMPLE_RATE) {
  if (input instanceof Float32Array) return resample(input, sampleRate);
  if (input && typeof input === "object" && "samples" in input) return resample(Float32Array.from(input.samples), input.sampleRate ?? sampleRate);
  let u8;
  if (typeof Blob !== "undefined" && input instanceof Blob) u8 = new Uint8Array(await input.arrayBuffer());
  else if (input instanceof ArrayBuffer) u8 = new Uint8Array(input);
  else if (input instanceof Uint8Array) u8 = input;
  else throw new AntError("audio", "transcribe takes a Blob or File, an ArrayBuffer or Uint8Array of a file, a Float32Array, or { samples, sampleRate }");
  return wav(u8) ?? await decode(u8);
}
