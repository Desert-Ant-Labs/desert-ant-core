// Groove's FFI payload schemas: what a run takes and what it returns.
//
// Both cores (the native `dal_run` and the WebAssembly `run`) speak the same
// payloads, so they live here once.
// Mirrors the reader/writer in Sources/Groove/Binding.swift.
import { FfiWriter } from "@desert-ant-labs/core";

/** The catalog id: how both cores are asked for Groove, and the key its
 *  WebAssembly exports are registered under. */
export const MODEL_ID = "groove";

export const PACKAGE_NAME = "@desert-ant-labs/groove";

/** The rate the model works at. Audio at any other rate is resampled. */
export const SAMPLE_RATE = 22_050;

/** Input payload: `f32Array` samples (mono), then `f64 sampleRate`. */
export function encodeInput(samples, sampleRate) {
  return new FfiWriter().f32Array(samples).f64(sampleRate).done();
}

/** Options payload: `f64 tempo`, then `f64 beatsPerBar`; 0 for unknown. */
export function encodeOptions({ tempo, beatsPerBar } = {}) {
  if (tempo != null && !(Number.isFinite(tempo) && tempo > 0)) {
    throw new RangeError("tempo must be a positive number of beats per minute");
  }
  if (beatsPerBar != null && !(Number.isInteger(beatsPerBar) && beatsPerBar >= 2 && beatsPerBar <= 16)) {
    throw new RangeError("beatsPerBar must be an integer from 2 to 16");
  }
  return new FfiWriter().f64(tempo ?? 0).f64(beatsPerBar ?? 0).done();
}

/** Result payload: one `string`, the Song as JSON.
 *
 *  Takes the reader the core hands back, not raw bytes: both cores return one
 *  already positioned. */
export function decodeResult(r) {
  return makeSong(r.str());
}

/** A Song from its JSON: the parsed fields plus `position(time)`,
 *  and `energy.value(time, band)`. */
export function makeSong(json) {
  const s = JSON.parse(json);
  const energy = {
    ...s.energy,
    value(time, band = "overall") {
      const v = this[band];
      if (!v || v.length === 0) return 0;
      const x = Math.min(Math.max(time * this.fps, 0), v.length - 1);
      const i = Math.floor(x), j = Math.min(i + 1, v.length - 1), w = x - i;
      return v[i] * (1 - w) + v[j] * w;
    },
  };
  for (const b of s.beats) b.isDownbeat = b.beat === 1;
  return {
    duration: s.duration,
    tempo: s.tempo,
    beatsPerBar: s.beatsPerBar,
    beats: s.beats,
    hits: s.hits,
    sections: s.sections,
    energy,
    position(time) { return position(s.beats, time); },
  };
}

/** Where `time` falls in the music; see Song.position in Sources/Groove/Song.swift. */
export function position(beats, time) {
  const first = beats[0];
  if (!first) return { bar: 0, beat: 0, phase: 0 };
  if (time < first.time) return { bar: first.bar, beat: first.beat, phase: 0 };
  let lo = 0, hi = beats.length - 1;
  while (lo < hi) {
    const mid = (lo + hi + 1) >> 1;
    if (beats[mid].time <= time) lo = mid; else hi = mid - 1;
  }
  const b = beats[lo];
  const gap = lo + 1 < beats.length ? beats[lo + 1].time - b.time : lo > 0 ? b.time - beats[lo - 1].time : 0;
  if (gap <= 0) return { bar: b.bar, beat: b.beat, phase: 0 };
  return { bar: b.bar, beat: b.beat, phase: ((time - b.time) / gap) % 1 };
}
