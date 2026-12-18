import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { test } from "node:test";
import { hubFrontMatter, manifest, renderOrgCard, LLM_MARKERS, MARKERS, ORG_CARD, OWNED_FRONT_MATTER } from "./manifest-docs.mjs";

const license = { url: "https://license.desertant.com/" };

const llm = (over = {}) => ({
  origin: "converted",
  upstream: { model: "Qwen/Qwen3.5-4B" },
  weights: { license: "Apache-2.0" },
  hub: { tags: ["llm"], pipelineTag: "text-generation", libraryName: "desert-ant", language: ["en", "multilingual"] },
  ...over,
});

test("a converted LLM is listed under its upstream's quantizations", () => {
  const front = hubFrontMatter(llm(), license);
  assert.match(front, /^base_model: Qwen\/Qwen3\.5-4B$/m);
  assert.match(front, /^base_model_relation: quantized$/m);
});

test("a model of our own gets no base model and no relation", () => {
  const front = hubFrontMatter(llm({ origin: undefined, upstream: undefined, weights: { license: "desert-ant-labs-source-available" } }), license);
  assert.doesNotMatch(front, /^base_model/m);
});

test("a sidecar cannot set the relation", () => {
  assert.ok(OWNED_FRONT_MATTER.includes("base_model_relation"));
});

test("an LLM's languages are the ones its hub block states", () => {
  assert.match(hubFrontMatter(llm(), license), /^language:\n- en\n- multilingual$/m);
});

test("a model with a languages block keeps its codes", () => {
  const model = llm({ languages: { codes: ["de", "en"] }, hub: { tags: ["text"] } });
  assert.match(hubFrontMatter(model, license), /^language:\n- de\n- en$/m);
});

test("the org card fills both tables from the manifest", () => {
  const card = renderOrgCard(manifest(), readFileSync(ORG_CARD, "utf8"));
  const data = manifest();
  for (const m of data.llms.filter((l) => l.visibility !== "internal")) assert.ok(card.includes(`| [**${m.name}**](https://desertant.com/kernels) |`), m.name);
  assert.ok(card.includes("[Docs](https://desertant.com/docs/diffusion/)") && card.includes("[Docs](https://desertant.com/docs/llm/)"));
  const first = data.models[0];
  assert.ok(card.includes(`| [**${first.name}**](https://desertant.com/models/${first.id}/) |`));
  assert.ok(card.includes(`[Docs](https://desertant.com/docs/${first.id}/)`));
  // The Hub table leaves out the platforms the docs already list.
  assert.ok(!card.includes("| Platform |") && !card.includes("[SDK]("));
  assert.ok(card.includes(MARKERS.start) && card.includes(LLM_MARKERS.start));
});

test("the org card needs both markers", () => {
  assert.throws(() => renderOrgCard(manifest(), `${MARKERS.start}\n${MARKERS.end}\n`), /llms:start/);
});
