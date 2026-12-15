// The runtime's catalog against the Swift SDK's: the Hugging Face repo and revision each model loads from by default,
// and for Voz the files a modelBaseUrl serves, are Sources/<Model>/Catalog.swift's, so the browser and every other
// platform load one release.
import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { MODELS, hubBaseUrl, modelBase } from "../src/catalog.js";

const swift = (product) => readFileSync(new URL(`../../../Sources/${product}/Catalog.swift`, import.meta.url), "utf8");
const PRODUCTS = {
  voz: "Voz",
  clips: "Clips",
  title: "Title",
  moderator: "Moderator",
  align: "Align",
  clear: "Clear",
  ear: "Ear",
  emo: "Emo",
  eye: "Eye",
  face: "Face",
  gist: "Gist",
  groove: "Groove",
  redact: "Redact",
  shapes: "Shapes",
  toxic: "Toxic",
  uhm: "Uhm",
  who: "Who",
};

test("each model's revision is its Swift catalog's", () => {
  for (const [name, product] of Object.entries(PRODUCTS)) {
    const revision = swift(product).match(/static let revision = "([^"]+)"/)?.[1];
    assert.equal(MODELS[name].revision, revision, name);
    assert.equal(MODELS[name].repo, `desert-ant-labs/${name}`, name);
  }
});

test("all variants keep weights in ant/ and sidecars at the root", () => {
  for (const [name, model] of Object.entries(MODELS)) {
    for (const files of [model.files, ...Object.values(model.variants ?? {})]) {
      for (const path of Object.keys(files)) {
        assert.match(path, path.endsWith(".antk") ? /^ant\/[^/]+\.antk$/ : /^[^/]+$/, name);
      }
    }
  }
});

test("each model's Ant Kernels file is its Swift catalog's", () => {
  const ant = {
    voz: /encoderCPU = "([^"]+)"/,
    clips: /antKernels = "ant\/\\\(stem\)\.antk"/,
    title: /antKernels = "([^"]+)"/,
    moderator: /antKernels = "([^"]+)"/,
    align: /antKernels = "([^"]+)"/,
    ear: /antKernels = "([^"]+)"/,
    emo: /antKernels = "([^"]+)"/,
    eye: /antKernels = "([^"]+)"/,
    groove: /antKernels = "([^"]+)"/,
    redact: /antKernels = "([^"]+)"/,
    shapes: /antKernels = "([^"]+)"/,
    toxic: /antKernels = "([^"]+)"/,
    who: /antKernels = "([^"]+)"/,
  };
  for (const [name, product] of Object.entries(PRODUCTS)) {
    const files = Object.keys(MODELS[name].files).filter((f) => f.endsWith(".antk"));
    assert.ok(files.length >= 1, name);
    if (ant[name]) {
      const m = swift(product).match(ant[name]);
      assert.ok(m, `${name}: no Ant Kernels file in Sources/${product}/Catalog.swift`);
      if (m[1]) assert.ok(files.includes(m[1]), `${name}: ${m[1]} not in ${files}`);
    }
  }
});

test("Voz's files are the ones the Swift catalog lists for the web", () => {
  const src = swift("Voz");
  const web = src.match(/\.web: \[([^\]]+)\]/)?.[1];
  assert.ok(web, "no .web entry in Sources/Voz/Catalog.swift");
  const consts = Object.fromEntries([...src.matchAll(/static let (\w+) = "([^"]+)"/g)].map((m) => [m[1], m[2]]));
  const listed = web.split(",").map((s) => s.trim()).filter(Boolean).map((s) => s.startsWith('"') ? s.slice(1, -1) : consts[s]);
  assert.deepEqual(new Set(listed), new Set(Object.keys(MODELS.voz.files)));
});

test("files load from Hugging Face at the pinned revision unless the page serves them", () => {
  assert.equal(hubBaseUrl("moderator"), "https://huggingface.co/desert-ant-labs/moderator/resolve/v1.3.0/");
  globalThis.__dalHfRepoSuffix = "-staging";
  try { assert.equal(hubBaseUrl("title"), `https://huggingface.co/desert-ant-labs/title-staging/resolve/${MODELS.title.revision}/`); }
  finally { delete globalThis.__dalHfRepoSuffix; }
  assert.equal(modelBase("voz", "https://cdn.example.com/voz/"), "https://cdn.example.com/voz/");
  assert.throws(() => modelBase("voz", "https://cdn.example.com/voz"), (e) => e.code === "options");
});
