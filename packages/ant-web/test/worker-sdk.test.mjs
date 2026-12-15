// What the SDK's packages need from the worker: DesertAnt.configure's settings in every core, before and after it
// starts; the license flush; a call's device id; and Voz's audio read in pieces through pulls the page answers.
import { test, after } from "node:test";
import assert from "node:assert/strict";
import { rmSync } from "node:fs";
import { fixture, antk, BASE } from "./support/worker-fixture.mjs";

const fx = fixture({
  models: {
    voz: { kind: "voz", family: "conformer", files: { "meta.web.json": new TextEncoder().encode("{}"),
      "vocab.json": new TextEncoder().encode("[]"), "embedding.f16": new Uint8Array(16), "ant/encoder.antk": antk() } },
    good: { family: "text", files: { "ant/good.antk": antk({ family: 3 }) } },
  },
  cores: { simd128: ["voz", "good"], relaxed: [] },
});
after(() => rmSync(fx.dir, { recursive: true, force: true }));

const load = (name) => ({ name, baseUrl: `${BASE}${name}/`, cache: false });
const of = (w, name) => w.test.calls.filter((c) => c[0] === name);

test("settings made before the load reach the core as it starts, and later ones at once", async () => {
  const w = await fx.worker();
  await w.call("init", { build: "simd128", threads: 1 });
  assert.equal((await w.call("configure", { apiKey: "k1", deviceIdSecret: "s1" })).result, true);
  assert.deepEqual(of(w, "configure"), [], "no core yet");
  await w.call("loadModel", load("good"));
  assert.deepEqual(of(w, "configure"), [["configure", "k1"]]);
  assert.deepEqual(of(w, "configureDeviceIdSecret"), [["configureDeviceIdSecret", "s1"]]);
  await w.call("configure", { apiKey: "k2", deviceIdSecret: null });
  assert.deepEqual(of(w, "configure").at(-1), ["configure", "k2"]);
  assert.deepEqual(of(w, "configureDeviceIdSecret").at(-1), ["configureDeviceIdSecret", null]);
});

test("flushLicenses asks the core, and is true before one starts", async () => {
  const w = await fx.worker({ flushed: false });
  await w.call("init", { build: "simd128", threads: 1 });
  assert.equal((await w.call("flushLicenses")).result, true);
  await w.call("loadModel", load("good"));
  assert.equal((await w.call("flushLicenses")).result, false);
});

test("a call's device id reaches the core, and a call without one passes null", async () => {
  const w = await fx.worker();
  await w.call("init", { build: "simd128", threads: 1 });
  await w.call("loadModel", load("good"));
  await w.call("run", { input: new Uint8Array(1), deviceId: "device-7" });
  await w.call("run", { input: new Uint8Array(1) });
  assert.deepEqual(of(w, "run"), [["run", "device-7"], ["run", null]]);
});

test("streamed audio comes from pulls the page answers, until an empty one", async () => {
  const w = await fx.worker();
  await w.call("init", { build: "simd128", threads: 1 });
  await w.call("loadModel", load("voz"));
  const chunks = [new Float32Array(4), new Float32Array(3), new Float32Array(0)];
  const done = w.call("transcribe", { stream: { seconds: 2, totalSamples: 7 }, deviceId: "d" });
  for (let i = 0; i < chunks.length; i++) {
    let m;
    while (!(m = w.posted.find((p) => p.pull && !p.answered))) await new Promise((r) => setTimeout(r, 1));
    m.answered = true;
    assert.equal(m.count, 4);
    w.answer(m.pull, chunks[i]);
  }
  const r = await done;
  assert.equal(r.result.text, "streamed");
  assert.equal(r.result.duration, 7 / 16000);
  assert.deepEqual(of(w, "transcribeStream"), [["transcribeStream", 2, 7, [4, 3], "d"]]);
});

test("a pull the page fails fails the transcription, not the runtime", async () => {
  const w = await fx.worker();
  await w.call("init", { build: "simd128", threads: 1 });
  await w.call("loadModel", load("voz"));
  const done = w.call("transcribe", { stream: { seconds: 1, totalSamples: 0 } });
  let m;
  while (!(m = w.posted.find((p) => p.pull))) await new Promise((r) => setTimeout(r, 1));
  w.answer(m.pull, undefined, "reading the audio failed: gone");
  const r = await done;
  assert.equal(r.error?.code, "internal");
  assert.match(r.error.message, /gone/);
  assert.equal((await w.call("transcribe", { samples: new Float32Array(16) })).error, undefined);
});

test("a page that isn't cross-origin isolated, with no SharedArrayBuffer, loads and runs on one thread", async () => {
  const saved = globalThis.SharedArrayBuffer;
  delete globalThis.SharedArrayBuffer;
  try {
    const w = await fx.worker();
    assert.equal((await w.call("init", { build: "simd128", threads: 4 })).error, undefined);
    const r = await w.call("loadModel", load("good"));
    assert.equal(r.error, undefined, r.error?.message);
    assert.equal((await w.call("run", { input: new Uint8Array(1) })).error, undefined);
  } finally { globalThis.SharedArrayBuffer = saved; }
});

test("the page's app id, license endpoint and stored licenses reach the core, and its writes go back to the page", async (t) => {
  t.after(() => { for (const k of ["__dalAppId", "__dalLicenseEndpoint", "__dalUsageStore"]) delete globalThis[k]; });
  const w = await fx.worker();
  const store = { "ai.desertant.usage.deviceId": "device-1", "ai.desertant.license.ns": "{}" };
  await w.call("init", { build: "simd128", threads: 1, host: { appId: "app.test", licenseEndpoint: "http://localhost/lic", store } });
  assert.equal(globalThis.__dalAppId, "app.test");
  assert.equal(globalThis.__dalLicenseEndpoint, "http://localhost/lic");
  const s = globalThis.__dalUsageStore;
  assert.equal(s.getItem("ai.desertant.usage.deviceId"), "device-1");
  assert.equal(s.getItem("ai.desertant.license.other"), null);
  s.setItem("ai.desertant.license.other", "{\"t\":1}");
  assert.equal(s.getItem("ai.desertant.license.other"), "{\"t\":1}");
  assert.deepEqual(w.posted.at(-1), { store: ["ai.desertant.license.other", "{\"t\":1}"] });
});
