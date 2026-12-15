// The moderator-node test suite. Runs server-side in Node against the native
// core (the `@desert-ant-labs/moderator/native` entry, i.e. node.js). The
// default browser entry is exercised by browser-case.js in headless Chromium.
//
// Expected scores are the goldens the Swift suite checks
// (Tests/ModeratorTests/Resources/moderator_golden.json), picked the same way:
// by the graph the call actually ran, as DesertAnt.recentRuns reports it. Core
// ML is held to the fp32 reference, LiteRT to its file's outputs, and the Ant
// Kernels to their lane's. So the three SDKs are held to the same numbers. The model is adopted from test/fixtures/model when
// present (hermetic), else downloaded from the Hub at the pinned revision.
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import zlib from "node:zlib";
import { fileURLToPath } from "node:url";
import { test } from "node:test";

import { DesertAnt, Moderator } from "../node.js";

const HERE = path.dirname(fileURLToPath(import.meta.url));
const RESOURCES = path.resolve(HERE, "../../../Tests/ModeratorTests/Resources");
const FIXTURE_DIR = path.join(HERE, "fixtures", "model");
const golden = JSON.parse(fs.readFileSync(path.join(RESOURCES, "moderator_golden.json"), "utf8"));

/** How far one Ant Kernels lane's scores move across devices and toolchains, as in the Swift suite. */
const ANT_TOLERANCE = 1.2e-7;

/** The kernel lane this CPU runs, as the Swift suite names it. */
function antLane() {
  if (process.arch !== "arm64") return "dotprod"; // x86 lanes give the dot product lane's bits
  if (process.platform === "darwin") return "dotprod"; // Apple cores run the dot product lane
  let features = [];
  try {
    const line = fs.readFileSync("/proc/cpuinfo", "utf8").split("\n").find((l) => l.startsWith("Features"));
    features = (line ?? "").split(":")[1]?.trim().split(/\s+/) ?? [];
  } catch {}
  return features.includes("i8mm") ? "i8mm" : features.includes("asimddp") ? "dotprod" : "neon";
}

/**
 * The goldens and tolerance for the file the latest call ran, from the graphs it recorded: the Ant Kernels
 * file against its lane's outputs, LiteRT against its file's, and Core ML (or no record) against the fp32
 * reference, which the int8 Core ML file is held to.
 */
function expected() {
  const graphs = DesertAnt.recentRuns("moderator").at(-1)?.graphs.map((g) => g.graph) ?? [];
  if (golden.antKernels && graphs.some((g) => g.endsWith(".antk"))) {
    return { outputs: golden.antKernels[antLane()], tolerance: ANT_TOLERANCE };
  }
  if (golden.litert && graphs.some((g) => g.endsWith(".tflite"))) return { outputs: golden.litert, tolerance: 0.02 };
  return { outputs: golden, tolerance: 0.02 };
}

/** Deterministic RGB test pattern; same formula as the Swift suite and the golden script. */
function synthetic(width, height) {
  const data = new Uint8Array(width * height * 3);
  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) {
      const i = (y * width + x) * 3;
      data[i] = ((x * 7 + y * 13) ^ (x * y)) & 255;
      data[i + 1] = (x * 3 + y * 5) & 255;
      data[i + 2] = ((x ^ y) * 11) & 255;
    }
  }
  return { data, width, height };
}

/** Minimal PNG decoder (8-bit gray/RGB/RGBA, non-interlaced) for the fixture. */
function decodePng(file) {
  const buf = fs.readFileSync(file);
  let pos = 8, width = 0, height = 0, colorType = 0;
  const idat = [];
  while (pos < buf.length) {
    const len = buf.readUInt32BE(pos), type = buf.toString("latin1", pos + 4, pos + 8);
    const body = buf.subarray(pos + 8, pos + 8 + len);
    if (type === "IHDR") {
      width = body.readUInt32BE(0); height = body.readUInt32BE(4); colorType = body[9];
      assert.equal(body[8], 8); assert.equal(body[12], 0);
    } else if (type === "IDAT") idat.push(body);
    pos += 12 + len;
  }
  const bpp = { 0: 1, 2: 3, 6: 4 }[colorType];
  const raw = zlib.inflateSync(Buffer.concat(idat));
  const stride = width * bpp, out = new Uint8Array(height * stride);
  for (let y = 0; y < height; y++) {
    const filter = raw[y * (stride + 1)], row = raw.subarray(y * (stride + 1) + 1, (y + 1) * (stride + 1));
    for (let i = 0; i < stride; i++) {
      const a = i >= bpp ? out[y * stride + i - bpp] : 0, b = y ? out[(y - 1) * stride + i] : 0;
      const c = i >= bpp && y ? out[(y - 1) * stride + i - bpp] : 0;
      const p = a + b - c, pa = Math.abs(p - a), pb = Math.abs(p - b), pc = Math.abs(p - c);
      const pred = [0, a, b, (a + b) >> 1, pa <= pb && pa <= pc ? a : pb <= pc ? b : c][filter];
      out[y * stride + i] = (row[i] + pred) & 255;
    }
  }
  if (bpp !== 1) return { data: out, width, height };
  const rgb = new Uint8Array(width * height * 3);
  out.forEach((v, i) => rgb.set([v, v, v], i * 3));
  return { data: rgb, width, height };
}

function assertClose(got, pick) {
  const { outputs, tolerance } = expected();
  const want = pick(outputs);
  for (const k of ["nipples", "genitals", "buttocks", "nude", "sexAct"]) {
    assert.ok(Math.abs(got[k] - want[k]) <= tolerance, `${k}: got ${got[k]}, want ${want[k]}`);
  }
}

let moderator;
let loadError;
try {
  moderator = await Moderator.load(fs.existsSync(FIXTURE_DIR) ? { directory: FIXTURE_DIR } : {});
} catch (e) {
  loadError = e;
}
const modelOpts = moderator ? {} : { skip: `model unavailable: ${String(loadError).slice(0, 160)}` };

for (const quality of ["fast", "balanced", "accurate"]) {
  test(`synthetic image matches the reference (${quality})`, modelOpts, async () => {
    const { width, height } = golden.synthetic;
    const result = await moderator.analyze(synthetic(width, height), { quality });
    assertClose(result.regions, (o) => o.synthetic[quality]);
  });

  test(`swimwear fixture is safe (${quality})`, modelOpts, async () => {
    const result = await moderator.analyze(decodePng(path.join(RESOURCES, golden.sfw.file)), { quality });
    assertClose(result.regions, (o) => o.sfw[quality]);
    assert.equal(result.isNSFW, false);
    assert.ok(result.score < 0.2, `score ${result.score}`);
  });
}

test("each call records the graph it ran", modelOpts, async () => {
  DesertAnt.clearRecentRuns();
  await moderator.analyze(synthetic(64, 48));
  const runs = DesertAnt.recentRuns("moderator");
  assert.equal(runs.length, 1);
  assert.equal(runs[0].succeeded, true);
  const graphs = runs[0].graphs.map((g) => g.graph);
  assert.ok(graphs.some((g) => /\.(antk|tflite|mlmodelc|aimodel)(:|$)/.test(g)), `graphs ${graphs}`);
  assert.deepEqual(DesertAnt.recentRuns("someone-else"), []);
});

test("RGBA input scores like RGB", modelOpts, async () => {
  const { data, width, height } = synthetic(97, 61);
  const rgba = new Uint8ClampedArray(width * height * 4);
  for (let i = 0; i < width * height; i++) rgba.set([data[i * 3], data[i * 3 + 1], data[i * 3 + 2], 255], i * 4);
  const a = await moderator.analyze({ data, width, height });
  const b = await moderator.analyze({ data: rgba, width, height });
  assert.deepEqual(a, b);
});

test("threshold and policy only change the decision", modelOpts, async () => {
  const image = synthetic(golden.synthetic.width, golden.synthetic.height);
  const low = await moderator.analyze(image, { threshold: 0 });
  assert.equal(low.isNSFW, true);
  const topless = await moderator.analyze(image, { policy: "allowTopless" });
  const r = topless.regions;
  assert.equal(topless.score, Math.max(r.genitals, r.buttocks, r.nude, r.sexAct));
});

test("rejects malformed input", modelOpts, async () => {
  await assert.rejects(moderator.analyze({ data: new Uint8Array(5), width: 2, height: 2 }), TypeError);
  await assert.rejects(moderator.analyze(synthetic(8, 8), { policy: "nope" }), TypeError);
});

test.after(() => moderator?.dispose());
