// worker.js's refusals, through its ops as a page sends them, on a stubbed core and fetch (support/worker-fixture.mjs):
// each refusal carries its stable code, before any work it would waste.
import { test, after } from "node:test";
import assert from "node:assert/strict";
import { rmSync } from "node:fs";
import { fixture, antk, BASE } from "./support/worker-fixture.mjs";

const text = (o) => antk({ family: 3, ...o });
const corrupt = text(); corrupt[100] ^= 1;
const fx = fixture({
  models: {
    voz: { kind: "voz", family: "conformer", files: { "meta.web.json": new TextEncoder().encode("{}"),
      "vocab.json": new TextEncoder().encode("[]"), "embedding.f16": new Uint8Array(16), "ant/encoder.antk": antk() } },
    good: { family: "text", files: { "ant/good.antk": text() } },
    badmagic: { family: "text", files: { "ant/x.antk": text({ magic: 0 }) } },
    wrongfamily: { family: "vision", files: { "ant/x.antk": text() } },
    newer: { family: "text", files: { "ant/x.antk": text({ version: 5 }) } },
    older: { family: "text", files: { "ant/x.antk": text({ version: 2 }) } },
    corrupt: { family: "text", files: { "ant/x.antk": text() }, served: { "ant/x.antk": corrupt } },
    badwasm: { family: "text", files: { "ant/x.antk": text() } },
    nocore: { family: "text", files: { "ant/x.antk": text() } },
    two: { family: "text", files: { "ant/two.antk": text(), "side.bin": new Uint8Array(4096) } },
    multi: {
      family: "vit",
      files: {
        "ant/main.antk": antk({ family: 5 }),
        "ant/aux.antk": { bytes: antk({ family: 2 }), family: "vision", repo: "desert-ant-labs/aux", revision: "v1.0.0", suffix: "-staging" },
      },
      variants: {
        lite: { "ant/main.antk": antk({ family: 5 }) },
      },
    },
  },
  cores: { simd128: ["voz", "good", "badmagic", "wrongfamily", "newer", "older", "corrupt", "badwasm", "two", "multi"], relaxed: ["good", "nocore"] },
});
after(() => rmSync(fx.dir, { recursive: true, force: true }));

const init = { build: "simd128", threads: 1 };
const load = (name, o = {}) => ({ name, baseUrl: `${BASE}${name}/`, cache: false, ...o });
const code = (r) => r.error?.code ?? "ok";

async function ready(t) {
  const w = await fx.worker(t);
  assert.equal(code(await w.call("init", init)), "ok");
  return w;
}

test("a sound file loads", async () => {
  const w = await ready();
  const r = await w.call("loadModel", load("good"));
  assert.equal(code(r), "ok", r.error?.message);
  assert.equal(r.result.version, 4);
});

test("state: no load before init, one model a runtime, no call before a load", async () => {
  const w = await fx.worker();
  assert.equal(code(await w.call("loadModel", load("good"))), "state");
  assert.equal(code(await w.call("init", init)), "ok");
  for (const [op, args] of [["transcribe", { samples: new Float32Array(16) }], ["run", { input: new Uint8Array(1) }],
    ["encodeWindow", { feats: new Float32Array(128), n: 1, keys: 1 }]]) {
    assert.equal(code(await w.call(op, args)), "state", op);
  }
  assert.equal(code(await w.call("loadModel", load("good"))), "ok");
  assert.equal(code(await w.call("loadModel", load("good"))), "state");
  assert.equal(code(await w.call("transcribe", { samples: new Float32Array(16) })), "state");
});

test("unknown-model: a name the catalog lacks", async () => {
  const w = await ready();
  const r = await w.call("loadModel", load("nosuch"));
  assert.equal(code(r), "unknown-model");
  assert.match(r.error.message, /it knows voz, good/);
});

test("memory: past what the device reports, past what wasm gives, and a core that has no room", async (t) => {
  const nav = Object.getOwnPropertyDescriptor(globalThis, "navigator");
  t.after(() => Object.defineProperty(globalThis, "navigator", nav));
  Object.defineProperty(globalThis, "navigator", { value: { deviceMemory: 1, userAgent: "test" }, configurable: true, writable: true });
  let w = await fx.worker();
  assert.equal(code(await w.call("init", { ...init, memoryMB: 1200 })), "memory");
  Object.defineProperty(globalThis, "navigator", nav);

  w = await fx.worker();
  assert.equal(code(await w.call("init", { ...init, memoryMB: 1e7 })), "memory");
  w = await ready();
  assert.equal(code(await w.call("loadModel", load("good", { memoryMB: 1e7 }))), "memory");
  assert.ok(!w.test.calls.some(([c]) => c === "fetch"), "refused before any download");

  w = await ready({ allocFails: true });
  const r = await w.call("loadModel", load("good"));
  assert.equal(code(r), "memory");
  assert.match(r.error.message, /no room for ant\/good\.antk/);
});

test("format: no Ant Kernels file, or another family's", async () => {
  let w = await ready();
  let r = await w.call("loadModel", load("badmagic"));
  assert.equal(code(r), "format");
  assert.match(r.error.message, /not an Ant Kernels file/);
  w = await ready();
  r = await w.call("loadModel", load("wrongfamily"));
  assert.equal(code(r), "format");
  assert.match(r.error.message, /holds a text model, not vision/);
});

test("newer and older: only the container versions this runtime reads", async () => {
  let w = await ready();
  let r = await w.call("loadModel", load("newer"));
  assert.equal(code(r), "newer");
  assert.match(r.error.message, /version 5; this runtime reads versions 3-4/);
  w = await ready();
  r = await w.call("loadModel", load("older"));
  assert.equal(code(r), "format");
  assert.match(r.error.message, /version 2; this runtime reads versions 3-4/);
});

test("integrity: bytes that don't hash to the pin", async () => {
  const w = await ready();
  const r = await w.call("loadModel", load("corrupt"));
  assert.equal(code(r), "integrity");
  assert.match(r.error.message, /hashes to [0-9a-f]{64}, not the pinned/);
});

test("unsupported: a core that doesn't compile", async () => {
  const w = await ready({ wasm: { badwasm: new Uint8Array([0, 97, 115, 109, 1, 0, 0, 0, 99]) } });
  const r = await w.call("loadModel", load("badwasm"));
  assert.equal(code(r), "unsupported");
  assert.match(r.error.message, /the simd128 core does not compile here/);
});

test("the header is read from the whole file, however the network splits it", async () => {
  const w = await ready({ chunk: 7 });
  const r = await w.call("loadModel", load("good"));
  assert.equal(code(r), "ok", r.error?.message);
  assert.equal(r.result.family, "text");
});

test("a failed load leaves the runtime ready for another", async () => {
  const w = await ready();
  for (const name of ["badmagic", "corrupt", "nosuch"]) assert.notEqual(code(await w.call("loadModel", load(name))), "ok", name);
  const r = await w.call("loadModel", load("good"));
  assert.equal(code(r), "ok", r.error?.message);
  assert.equal(code(await w.call("run", { input: new Uint8Array(1) })), "ok");
});

test("unsupported: the chosen build has no core for the model, refused before any download", async () => {
  const w = await ready();
  const r = await w.call("loadModel", load("nocore"));
  assert.equal(code(r), "unsupported");
  assert.match(r.error.message, /simd128 build has no nocore core; the relaxed build has one/);
  assert.ok(!w.test.calls.some(([c]) => c === "fetch"), "refused before any download");
  assert.equal(code(await w.call("loadModel", load("good"))), "ok");
});

test("options: batch and lanes take 1-8 windows, refused before any download", async () => {
  for (const o of [{ batch: 0 }, { batch: 9 }, { lanes: 1.5 }, { batch: 1e6 }]) {
    const w = await ready();
    const r = await w.call("loadModel", load("voz", o));
    assert.equal(code(r), "options", JSON.stringify(o));
    assert.ok(!w.test.calls.some(([c]) => c === "fetch"));
  }
});

/// Serve `two`'s files as `how[file]` says: "stall" sends 100 bytes and goes quiet, "trickle" 16 bytes every 50ms for
/// ever. `cancelled` collects the files whose body the runtime let go of.
function network(w, how) {
  const served = globalThis.fetch, cancelled = new Set();
  globalThis.fetch = async (url, init) => {
    const file = Object.keys(how).find((f) => String(url).endsWith(f));
    if (!file) return served(url, init);
    let timer = null;
    const stop = () => { clearInterval(timer); cancelled.add(file); };
    init?.signal?.addEventListener("abort", stop);
    return new Response(new ReadableStream({
      start(c) {
        if (how[file] === "stall") c.enqueue(new Uint8Array(100));
        else timer = setInterval(() => c.enqueue(new Uint8Array(16)), 50);
      },
      cancel: stop,
    }));
  };
  return cancelled;
}

test("network: a file that goes quiet fails the load, stops its siblings, and leaves the runtime ready", async () => {
  const w = await ready();
  const cancelled = network(w, { "side.bin": "stall", "ant/two.antk": "trickle" });
  const r = await w.call("loadModel", load("two", { stallSeconds: 0.3 }));
  assert.equal(code(r), "network");
  assert.equal(r.error.message, `fetching ${BASE}two/side.bin stalled at 100 of 4096 bytes for 0.3s`);
  assert.deepEqual([...cancelled].sort(), ["ant/two.antk", "side.bin"], "both downloads stopped");
  assert.equal(code(await w.call("loadModel", load("good"))), "ok");
});

test("network: a load's downloads past fetchSeconds fail, however steadily they arrive", async () => {
  const w = await ready();
  const cancelled = network(w, { "side.bin": "trickle", "ant/two.antk": "trickle" });
  const r = await w.call("loadModel", load("two", { fetchSeconds: 0.4 }));
  assert.equal(code(r), "network");
  assert.match(r.error.message, /^fetching two's files took over 0.4s \(\d+ of \d+ bytes\)$/);
  assert.equal(cancelled.size, 2);
});

test("options: stallSeconds and fetchSeconds take seconds above 0, refused before any download", async () => {
  for (const o of [{ stallSeconds: 0 }, { fetchSeconds: -1 }, { stallSeconds: "30" }, { fetchSeconds: NaN }, { stallSeconds: 1e9 }]) {
    const w = await ready();
    const r = await w.call("loadModel", load("good", o));
    assert.equal(code(r), "options", JSON.stringify(o));
    assert.ok(!w.test.calls.some(([c]) => c === "fetch"));
  }
  assert.equal(code(await (await ready()).call("loadModel", load("good", { fetchSeconds: Infinity }))), "ok");
});

test("multi-antk, variants, and cross-repo hfRepoSuffix", async () => {
  let w = await ready();
  let r = await w.call("loadModel", load("multi", { customBase: false, hfRepoSuffix: "-staging" }));
  assert.equal(code(r), "ok", r.error?.message);
  assert.deepEqual(w.test.calls.filter(([c]) => c === "antRegister").map(([, f]) => f).sort(), ["ant/aux.antk", "ant/main.antk"]);
  assert.ok(w.test.calls.some(([c, u]) => c === "fetch" && u === "https://huggingface.co/desert-ant-labs/aux-staging/resolve/v1.0.0/ant/aux.antk"));
  assert.ok(w.test.calls.some(([c]) => c === "createSelfHosted"));

  w = await ready();
  r = await w.call("loadModel", load("multi", { variant: "lite" }));
  assert.equal(code(r), "ok", r.error?.message);
  assert.deepEqual(w.test.calls.filter(([c]) => c === "antRegister").map(([, f]) => f), ["ant/main.antk"]);
  assert.ok(w.test.calls.some(([c, v]) => c === "createSelfHostedVariant" && v === "lite"));

  w = await ready();
  r = await w.call("loadModel", load("multi", { variant: "nope" }));
  assert.equal(code(r), "options");
  assert.ok(!w.test.calls.some(([c]) => c === "fetch"), "refused unknown variant before any download");
});
