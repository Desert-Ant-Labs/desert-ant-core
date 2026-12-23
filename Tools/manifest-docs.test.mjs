import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { test } from "node:test";
import {
  hubFrontMatter,
  mainMatchesPinnedWeights,
  manifest,
  pinnedRevision,
  renderModelHeader,
  renderModelInstall,
  renderOrgCard,
  LLM_MARKERS,
  MARKERS,
  ORG_CARD,
  OWNED_FRONT_MATTER,
} from "./manifest-docs.mjs";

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
  for (const m of data.llms.filter((l) => l.visibility !== "internal")) assert.ok(card.includes(`| [**${m.name}**](https://huggingface.co/${m.weights.repo}) |`), m.name);
  assert.ok(card.includes("[Docs](https://desertant.com/docs/diffusion/)") && card.includes("[Docs](https://desertant.com/docs/llm/)"));
  const first = data.models[0];
  assert.ok(card.includes(`| [**${first.name}**](https://huggingface.co/${first.weights.repo}) |`));
  // Every model on the card, closed beta included, links its card on the Hub.
  for (const m of data.models) assert.ok(card.includes(`| [**${m.name}**](https://huggingface.co/desert-ant-labs/`), m.name);
  assert.ok(card.includes(`[Docs](https://desertant.com/docs/${first.id}/)`));
  // The Hub table leaves out the platforms the docs already list.
  assert.ok(!card.includes("| Platform |") && !card.includes("[SDK]("));
  assert.ok(card.includes(MARKERS.start) && card.includes(LLM_MARKERS.start));
});

test("the org card needs both markers", () => {
  assert.throws(() => renderOrgCard(manifest(), `${MARKERS.start}\n${MARKERS.end}\n`), /llms:start/);
});

test("an LLM's install lists the CLI for macOS, Linux and Windows", () => {
  const text = renderModelInstall(llm({ sdks: { swift: { status: "live", package: "LLM" } } }), "7.0.2");
  assert.match(text, /^\*\*Swift\*\*/m);
  assert.match(text, /install\.sh \| sh$/m);
  assert.match(text, /install\.ps1 \| iex$/m);
  assert.ok(text.indexOf("**CLI**") < text.indexOf("**Swift**"), "the CLI comes first");
});

test("a model of our own gets no CLI install lines", () => {
  const own = llm({ origin: undefined, sdks: { swift: { status: "live", package: "Redact" } } });
  assert.doesNotMatch(renderModelInstall(own, "7.0.2"), /install\.sh/);
});

test("a Mac-only model lists macOS, not every Apple OS", () => {
  const org = manifest().org;
  const header = (platforms) =>
    renderModelHeader(llm({ name: "Big", tagline: "t", summary: "s", sdks: { swift: { status: "live", package: "LLM", platforms } },
      weights: { license: "Apache-2.0", repo: "desert-ant-labs/big", revision: "v0.1.0", url: "https://huggingface.co/desert-ant-labs/big" },
      upstream: { model: "Up/Big", license: "Apache-2.0", url: "https://huggingface.co/Up/Big" } }), org);
  assert.match(header(["macos", "linux"]), /\| \*\*Platforms\*\* \| macOS, Linux \|/);
  assert.match(header(["apple", "linux"]), /\| \*\*Platforms\*\* \| iOS, macOS, tvOS, visionOS, Linux \|/);
});

test("split Standard and Silver revisions link the newest tag and verify each edition on main", () => {
  const org = manifest().org;
  const model = llm({
    name: "Split",
    tagline: "t",
    summary: "s",
    sdks: { swift: { status: "live", package: "LLM", platforms: ["macos"] } },
    weights: {
      license: "Apache-2.0",
      repo: "desert-ant-labs/split",
      revision: "v0.2.2",
      file: "ant/split-nl4.antk",
      url: "https://huggingface.co/desert-ant-labs/split",
    },
    variants: [{ id: "silver", revision: "v0.2.3", file: "ant/split-silver.antk" }],
    upstream: { model: "Up/Split", license: "Apache-2.0", url: "https://huggingface.co/Up/Split" },
  });
  assert.equal(pinnedRevision(model), "v0.2.3");
  assert.match(renderModelHeader(model, org), /\| \*\*Weights\*\* \| \[v0\.2\.3\]\(https:\/\/huggingface\.co\/desert-ant-labs\/split\/tree\/v0\.2\.3\) \|/);

  const v022 = new Map([
    ["ant/split-nl4.antk", "std-oid"],
    ["ant/split-silver.antk", "old-silver-oid"],
    ["tokenizer.json", "tok-oid"],
  ]);
  const v023 = new Map([
    ["ant/split-nl4.antk", "std-oid"],
    ["ant/split-silver.antk", "new-silver-oid"],
    ["tokenizer.json", "tok-oid"],
  ]);
  const trees = new Map([
    ["v0.2.2", v022],
    ["v0.2.3", v023],
  ]);
  assert.equal(mainMatchesPinnedWeights(v023, trees, model), true);
  // Main still holding the older Silver weights fails the check.
  assert.equal(mainMatchesPinnedWeights(v022, trees, model), false);
  // Main holding an untagged newer Silver weight fails the check.
  const ahead = new Map([...v023, ["ant/split-silver.antk", "untagged-silver-oid"]]);
  assert.equal(mainMatchesPinnedWeights(ahead, trees, model), false);
});

test("LLM modalities render an Inputs row and multimodal Hub pipeline tag", () => {
  const org = manifest().org;
  const visionModel = llm({
    name: "VisionLLM",
    tagline: "t",
    summary: "s",
    modalities: ["text", "image"],
    sdks: { swift: { status: "live", package: "LLM", platforms: ["macos"] } },
    weights: { license: "Apache-2.0", repo: "desert-ant-labs/v", revision: "v0.1.0", url: "https://huggingface.co/desert-ant-labs/v" },
    upstream: { model: "Up/V", license: "Apache-2.0", url: "https://huggingface.co/Up/V" },
    hub: { tags: ["llm", "vision"], pipelineTag: "image-text-to-text", libraryName: "desert-ant", language: ["en"] },
  });
  assert.match(renderModelHeader(visionModel, org), /\| \*\*Inputs\*\* \| Text, image \|/);
  assert.match(hubFrontMatter(visionModel, license), /^pipeline_tag: image-text-to-text$/m);

  const textModel = { ...visionModel, modalities: ["text"] };
  assert.match(renderModelHeader(textModel, org), /\| \*\*Inputs\*\* \| Text \|/);
});
