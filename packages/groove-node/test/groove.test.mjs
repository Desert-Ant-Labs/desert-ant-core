// The groove-node test suite. Runs server-side in Node against the native core
// (the `@desert-ant-labs/groove/native` entry, i.e. node.js). No model is
// committed, so the suite downloads the pinned revision into a directory under
// the package on the first run and reuses it offline afterward.
import assert from "node:assert/strict";
import { test } from "node:test";
import path from "node:path";
import { fileURLToPath } from "node:url";

import { Groove } from "../node.js";
// From codec.js, not node.js: pure data, so these assert without a native core.
import { FfiWriter, FfiReader } from "@desert-ant-labs/core";
import { encodeInput, encodeOptions, decodeResult, position, SAMPLE_RATE } from "../codec.js";

const here = path.dirname(fileURLToPath(import.meta.url));
const directory = path.join(here, ".model-cache");

/** A click track at 120 BPM with a louder click on every fourth beat. */
function clicks(seconds = 20) {
  const samples = new Float32Array(SAMPLE_RATE * seconds);
  for (let k = 0; k * 0.5 < seconds; k++) {
    const s = Math.floor(k * 0.5 * SAMPLE_RATE);
    const amp = k % 4 === 0 ? 0.9 : 0.5;
    for (let j = 0; j < 400 && s + j < samples.length; j++) {
      samples[s + j] += amp * Math.exp(-j / 60) * Math.sin(2 * Math.PI * 1000 * j / SAMPLE_RATE);
    }
  }
  return samples;
}

let groove;
let loadError;
try {
  groove = await Groove.load({ directory });
} catch (error) {
  loadError = error;
}

// The payload schemas are the contract with Sources/Groove/Binding.swift.
test("input payload carries the samples and the rate", () => {
  const bytes = encodeInput(new Float32Array([0.1, -0.2, 0.3]), 44_100);
  assert.ok(bytes instanceof Uint8Array && bytes.length > 12);
});

test("options carry tempo then meter, 0 for unknown", () => {
  const r = new FfiReader(encodeOptions({ beatsPerBar: 3 }));
  assert.equal(r.f64(), 0);
  assert.equal(r.f64(), 3);
});

test("options out of range throw before reaching the core", () => {
  for (const bad of [{ beatsPerBar: NaN }, { beatsPerBar: 3.5 }, { beatsPerBar: 40 }, { tempo: -1 }, { tempo: Infinity }]) {
    assert.throws(() => encodeOptions(bad), RangeError);
  }
});

test("result decodes the JSON Swift writes", () => {
  const json = JSON.stringify({
    duration: 2, tempo: 120, beatsPerBar: 4,
    beats: [{ time: 0.5, bar: 1, beat: 1, strength: 1 }, { time: 1, bar: 1, beat: 2, strength: 1 }],
    hits: [{ time: 0.5, kind: "kick", strength: 0.9 }],
    sections: [{ start: 0, end: 2, index: 0, group: 0, strength: 1, energy: 0.5 }],
    energy: { fps: 2, overall: [0, 1], low: [0, 0], mid: [0, 0], high: [0, 0] },
  });
  const song = decodeResult(new FfiReader(new FfiWriter().str(json).done()));
  assert.equal(song.beats[0].isDownbeat, true);
  assert.equal(song.position(0.75).phase, 0.5);
  assert.equal(song.energy.value(0.25), 0.5);
});

test("position before the first beat is the first beat at phase 0", () => {
  assert.deepEqual(position([{ time: 1, bar: 1, beat: 1 }], 0.2), { bar: 1, beat: 1, phase: 0 });
});

test("a click track at 120 BPM", { skip: loadError && `no core or model: ${loadError.message}` }, async () => {
  const song = await groove.analyze(clicks(), SAMPLE_RATE);
  assert.ok(Math.abs(song.tempo - 120) < 2, `tempo ${song.tempo}`);
  assert.ok(song.beats.length > 30);
  assert.ok(song.sections.length >= 1);
});
