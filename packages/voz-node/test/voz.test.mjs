// The package's own wiring, against a fake model: what a caller may pass, what
// crosses to the Ant Kernels' runtime, and what comes back. Real inference is
// covered by test/browser-case.js in headless Chromium (`mise run test:browser
// voz`), because the runtime needs a browser's Web Worker.
import test from "node:test";
import assert from "node:assert/strict";
import { spawnSync } from "node:child_process";
import { makeVoz } from "../voz.js";
import { MODEL_ID, SAMPLE_RATE } from "../codec.js";

/** A model that records what it was handed and returns a fixed transcript. */
function fakeAnt() {
  const seen = { loads: [], configured: [] };
  const model = {
    info: { build: "relaxed", threads: 4, gpu: false },
    async transcribe(input, { onProgress, deviceId }) {
      seen.deviceId = deviceId;
      if (input?.stream) {
        const chunks = [];
        for (;;) {
          const next = await input.stream.pull(16000);
          if (!next.length) break;
          chunks.push(next.length);
        }
        seen.streamed = { seconds: input.stream.seconds, totalSamples: input.stream.totalSamples, chunks };
        onProgress?.(1);
        return { text: "streamed words", words: [{ text: "streamed", start: 0.1, end: 0.5 }],
          duration: input.stream.seconds, processingTime: 1 };
      }
      seen.samples = input;
      onProgress?.(0.5);
      return {
        text: "hello there",
        words: [{ text: "hello", start: 0.08, end: 0.4 }, { text: "there", start: 0.48, end: 0.8 }],
        duration: 1, processingTime: 0.25, memoryMB: 900,
        stages: { mel: 0.01, encoder: 0.1, decode: 0.05, gpu: 0, windows: 1, cpuWindows: 0 },
      };
    },
    flushLicenses: async () => seen.flush ?? true,
    dispose: () => { seen.disposed = true; },
  };
  return {
    seen,
    ant: {
      Voz: { load: async (options) => { seen.loads.push(options); return model; } },
      configure: (s) => seen.configured.push(s),
    },
  };
}

function fakePlatform(fake, { decode } = {}) {
  return {
    ant: async () => fake.ant,
    decodeAudio: decode ?? (async () => new Float32Array(SAMPLE_RATE)),
    asBlob: async (input) => (typeof Blob !== "undefined" && input instanceof Blob ? input : null),
  };
}

test("load passes the download limits the caller set, and no key for one it didn't", async () => {
  const fake = fakeAnt();
  const Voz = makeVoz(fakePlatform(fake));
  await Voz.load({ stallSeconds: 5 });
  assert.equal(fake.seen.loads[0].stallSeconds, 5);
  assert.equal("fetchSeconds" in fake.seen.loads[0], false);
});

test("the catalog id and rate", () => {
  assert.equal(MODEL_ID, "voz");
  assert.equal(SAMPLE_RATE, 16000);
});

test("load runs the encoder on WebGPU where it is faster, and passes the caller's options", async () => {
  const fake = fakeAnt();
  const Voz = makeVoz(fakePlatform(fake));
  await Voz.load();
  assert.equal(fake.seen.loads[0].gpu, true);
  assert.equal(fake.seen.loads[0].modelBaseUrl, undefined);
  assert.equal(fake.seen.loads[0].cache, true);
  await Voz.load({ gpu: false, threads: 2, lowMemory: true, modelBaseUrl: "/models/voz/", cache: false, assetsUrl: "/ant/" });
  assert.deepEqual({ ...fake.seen.loads[1], onProgress: undefined },
    { modelBaseUrl: "/models/voz/", onProgress: undefined, cache: false, gpu: false, threads: 2, lowMemory: true, assetsUrl: "/ant/" });
});

test("a modelBaseUrl has to end in a slash", async () => {
  const Voz = makeVoz(fakePlatform(fakeAnt()));
  await assert.rejects(Voz.load({ modelBaseUrl: "https://cdn.example.com/voz" }), /must end in "\/"/);
});

test("the ONNX Runtime options are refused with what replaced them", async () => {
  const Voz = makeVoz(fakePlatform(fakeAnt()));
  for (const o of [{ ort: {} }, { ep: "wasm" }, { webnn: true }, { wasmDir: "/ort/" }]) {
    await assert.rejects(Voz.load(o), /Ant Kernels/);
  }
});

test("DesertAnt.configure reaches the runtime", async () => {
  const { DesertAnt } = await import("@desert-ant-labs/core");
  const fake = fakeAnt();
  await makeVoz(fakePlatform(fake)).load();
  DesertAnt.configure({ apiKey: "key-1" });
  assert.equal(fake.seen.configured.at(-1).apiKey, "key-1");
});

test("words and their times come back, with the realtime factor and timings", async () => {
  const Voz = makeVoz(fakePlatform(fakeAnt()));
  const voz = await Voz.load();
  const fractions = [];
  const result = await voz.transcribe(new Float32Array(16000), { onProgress: (f) => fractions.push(f) });
  assert.equal(result.text, "hello there");
  assert.deepEqual(result.words.map((w) => w.text), ["hello", "there"]);
  assert.equal(result.realtimeFactor, 4);
  assert.deepEqual(fractions, [0.5]);
  assert.equal(voz.timings.calls.windows, 1);
  assert.equal(voz.timings.millis.encoder, 100);
  assert.equal(voz.info.build, "relaxed");
});

test("the device id of a call reaches the model, as a string or a function's value", async () => {
  const fake = fakeAnt();
  const voz = await makeVoz(fakePlatform(fake)).load();
  await voz.transcribe(new Float32Array(16000), { deviceId: "device-7" });
  assert.equal(fake.seen.deviceId, "device-7");
  await voz.transcribe(new Float32Array(16000), { deviceId: () => "device-8" });
  assert.equal(fake.seen.deviceId, "device-8");
  await voz.transcribe(new Float32Array(16000));
  assert.equal(fake.seen.deviceId, undefined);
});

test("a device id that is not a string is refused before the run", async () => {
  const fake = fakeAnt();
  const voz = await makeVoz(fakePlatform(fake)).load();
  await assert.rejects(voz.transcribe(new Float32Array(16000), { deviceId: 42 }), TypeError);
  assert.equal(fake.seen.samples, undefined);
});

test("flushLicenses asks the model, and every core another model registered", async () => {
  const { registerFlush } = await import("@desert-ant-labs/core");
  let other = 0;
  registerFlush(async () => { other += 1; return true; });
  const fake = fakeAnt();
  const voz = await makeVoz(fakePlatform(fake)).load();
  assert.equal(await voz.flushLicenses(), true);
  fake.seen.flush = false;
  assert.equal(await voz.flushLicenses(), false);
  assert.ok(other >= 1);
});

test("samples at another rate are resampled to the model's", async () => {
  const fake = fakeAnt();
  const voz = await makeVoz(fakePlatform(fake)).load();
  await voz.transcribe(new Float32Array(48000), { sampleRate: 48000 });
  assert.equal(fake.seen.samples.length, 16000);
  await voz.transcribe({ samples: new Float32Array(8000), sampleRate: 8000 });
  assert.equal(fake.seen.samples.length, 16000);
  const exact = new Float32Array(1600);
  await voz.transcribe(exact);
  assert.equal(fake.seen.samples, exact);
});

test("encoded audio is decoded through the platform seam", async () => {
  const fake = fakeAnt();
  let decoded = null;
  const voz = await makeVoz(fakePlatform(fake, {
    decode: async (bytes, rate) => { decoded = { length: bytes.length, rate }; return new Float32Array(3200); },
  })).load();
  await voz.transcribe(new Uint8Array([1, 2, 3, 4]));
  assert.deepEqual(decoded, { length: 4, rate: 16000 });
  assert.equal(fake.seen.samples.length, 3200);
});

test("the caller's bytes survive the decoder detaching what it decodes", async () => {
  const voz = await makeVoz(fakePlatform(fakeAnt(), {
    decode: async (bytes) => { structuredClone(bytes.buffer, { transfer: [bytes.buffer] }); return new Float32Array(3200); },
  })).load();
  const buffer = new Uint8Array([1, 2, 3, 4]).buffer, view = new Uint8Array([5, 6, 7, 8]);
  await voz.transcribe(buffer);
  await voz.transcribe(view);
  assert.equal(buffer.byteLength, 4);
  assert.deepEqual([...view], [5, 6, 7, 8]);
});

test("audio it cannot use is refused with the shapes it accepts", async () => {
  const voz = await makeVoz(fakePlatform(fakeAnt())).load();
  await assert.rejects(voz.transcribe(new Float32Array(0)), /no samples/);
  await assert.rejects(voz.transcribe(new Int16Array(16)), /Float32Array samples/);
  await assert.rejects(voz.transcribe("audio.wav"), /expected Float32Array samples/);
});

/** A 16-bit mono 16 kHz WAV of `seconds`, as a Blob a caller would pass. */
function wavBlob(seconds) {
  const frames = seconds * 16000;
  const out = new Uint8Array(44 + frames * 2);
  const dv = new DataView(out.buffer);
  const tag = (at, s) => { for (let i = 0; i < 4; i++) out[at + i] = s.charCodeAt(i); };
  tag(0, "RIFF"); dv.setUint32(4, out.length - 8, true); tag(8, "WAVE");
  tag(12, "fmt "); dv.setUint32(16, 16, true); dv.setUint16(20, 1, true);
  dv.setUint16(22, 1, true); dv.setUint32(24, 16000, true);
  dv.setUint32(28, 32000, true); dv.setUint16(32, 2, true); dv.setUint16(34, 16, true);
  tag(36, "data"); dv.setUint32(40, frames * 2, true);
  for (let i = 0; i < frames; i++) dv.setInt16(44 + i * 2, (i % 1000) * 30, true);
  return new Blob([out]);
}

test("a file is streamed rather than read whole, however long it is", async () => {
  const fake = fakeAnt();
  const voz = await makeVoz(fakePlatform(fake)).load();
  const result = await voz.transcribe(wavBlob(30));
  assert.equal(result.text, "streamed words");
  assert.equal(fake.seen.samples, undefined, "the whole-file path should not have run");
  assert.equal(fake.seen.streamed.seconds, 30);
  assert.equal(fake.seen.streamed.totalSamples, 480000);
  assert.ok(fake.seen.streamed.chunks.length >= 30, "audio arrived in chunks");
  assert.ok(Math.max(...fake.seen.streamed.chunks) <= 16000, "a chunk was larger than asked for");
});

test("dispose stops the model", async () => {
  const fake = fakeAnt();
  const voz = await makeVoz(fakePlatform(fake)).load();
  voz.dispose();
  assert.equal(fake.seen.disposed, true);
});

test("in Node the default entry imports cleanly, and load refuses as unsupported", () => {
  const entry = new URL("../browser.js", import.meta.url).href;
  const child = `
    const { Voz } = await import(${JSON.stringify(entry)});
    try { await Voz.load(); console.log("NO_ERROR"); } catch (e) { console.log("ERR:" + e.code + ":" + e.message); }`;
  const res = spawnSync(process.execPath, ["--input-type=module", "-e", child], { encoding: "utf8", timeout: 60000 });
  const out = (res.stdout || "") + (res.stderr || "");
  assert.match(out, /ERR:unsupported:.*runs in the browser/, out);
});

test("loading Voz again adds nothing to the shared configure state", async () => {
  const shared = globalThis[Symbol.for("desert-ant-labs.configure")];
  const Voz = makeVoz(fakePlatform(fakeAnt()));
  await Voz.load();
  const cores = shared.cores.size;
  const flushes = shared.flushes.size;
  await Voz.load();
  await Voz.load();
  assert.equal(shared.cores.size, cores);
  assert.equal(shared.flushes.size, flushes);
});
