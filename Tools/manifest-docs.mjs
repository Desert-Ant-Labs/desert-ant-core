// Renders manifest.json into the surfaces that publish it. One module so the
// GitHub README table and the Hugging Face org card cannot disagree: they are
// the same function over the same file.

import { existsSync, readFileSync } from "node:fs";

export const MARKERS = { start: "<!-- models:start -->", end: "<!-- models:end -->" };

export function manifest(root = ".") {
  return JSON.parse(readFileSync(`${root}/manifest.json`, "utf8"));
}

/// Whether a model's browser build runs on @desert-ant-labs/ant-web: its package depends on it.
function onAntWeb(id) {
  const pkg = new URL(`../packages/${id}-node/package.json`, import.meta.url);
  return existsSync(pkg) && JSON.parse(readFileSync(pkg, "utf8")).dependencies?.["@desert-ant-labs/ant-web"] !== undefined;
}

/// A model ships when at least one SDK is live. That one fact drives the split:
/// the main table is what a reader can install today, everything else is the
/// closed-beta list underneath it.
export function ships(model) {
  return SDKS.some((sdk) => model.sdks[sdk]?.status === "live");
}

const SDKS = ["swift", "kotlin", "js"];

/// A commit pin is 40 characters of noise in a table cell; a tag is not.
function short(revision) {
  if (!revision) return "main";
  const isCommit = revision.length === 40 && /^[0-9a-f]+$/.test(revision);
  return isCommit ? revision.slice(0, 7) : revision;
}

/// The per-model page, which is the only documentation link a table carries.
/// Absolute because two of the three surfaces that publish this table are not
/// in this repo, so a relative path would resolve against the wrong root.
export function docsURL(model, org) {
  return `${org.github}/desert-ant-core/blob/main/${docsPath(model)}`;
}

export function entrySlug(model) {
  return model.origin === "converted" && model.weights?.repo ? model.weights.repo.split("/")[1] : model.id;
}

export function allEntries(data) {
  return [...(data.models ?? []), ...(data.llms ?? [])];
}

export function docsPath(model) {
  return `docs/models/${entrySlug(model)}.md`;
}

/// The tables every surface publishes: what you can install, then what is
/// coming. Rows follow the manifest's A-Z order. One marked block holds both,
/// so a surface adopting this needs no extra markers. The Hugging Face org card
/// asks for `{ hub: true }`: its readers are already on the Hub, so each name
/// links the model's card there and Docs links its docs on the website.
export function renderTable(models, org, { hub = false } = {}) {
  const shipping = models.filter(ships);
  const preview = models.filter((m) => !ships(m));
  if (hub) {
    const page = (m) => hubCardURL(m, org);
    const main = hubRows(shipping, (m) => m.summary, page, (m) => `${org.site}/docs/${entrySlug(m)}/`);
    // A model no SDK ships has no docs page yet.
    return preview.length ? withPreview(main, hubRows(preview, (m) => m.summary, page)) : main.join("\n");
  }

  const main = [
    "| Model | What it does | Platform | Docs |",
    "| --- | --- | --- | --- |",
    // Two links, because they answer different questions. The SDK page says how
    // to install and call it; the card says what the model is.
    ...shipping.map(
      (m) =>
        `| **${m.name}** | ${m.summary} | ${platforms(m, "short")} | ` +
        `[SDK](${docsURL(m, org)}) [Model](${m.weights.url}) |`
    ),
  ];
  if (!preview.length) return main.join("\n");

  const rest = [
    "| Model | What it does | Docs |",
    "| --- | --- | --- |",
    ...preview.map((m) => `| **${m.name}** | ${m.summary} | [Model](${m.weights.url}) |`),
  ];
  return withPreview(main, rest);
}

const CLOSED_BETA = [
  "### In closed beta",
  "",
  "Weights exist and the models work, but no SDK ships them yet, so there is",
  "nothing to install today. Ask us if you want early access.",
];

/// A model's card on the Hub: the repo its weights are published to.
export function hubCardURL(model, org) {
  return model.weights?.repo ? `https://huggingface.co/${model.weights.repo}` : `${org.hub}/${entrySlug(model)}`;
}

function withPreview(main, rest) {
  return [...main, "", ...CLOSED_BETA, "", ...rest].join("\n");
}

function hubRows(models, describe, page, docs) {
  if (!docs) {
    return ["| Model | What it does |", "| --- | --- |", ...models.map((m) => `| [**${m.name}**](${page(m)}) | ${describe(m)} |`)];
  }
  return [
    "| Model | What it does | Docs |",
    "| --- | --- | --- |",
    ...models.map((m) => `| [**${m.name}**](${page(m)}) | ${describe(m)} | [Docs](${docs(m)}) |`),
  ];
}

export const LLM_MARKERS = { start: "<!-- llms:start -->", end: "<!-- llms:end -->" };

/// The open-weight LLMs a reader can install, for the Hugging Face org card.
/// Internal ones stay off it, like their cards. A name links the model's card
/// on the Hub, and Docs the LLM guide, or the diffusion guide for a
/// block-diffusion model.
export function renderLlmTable(llms, org) {
  return hubRows(
    llms.filter((m) => ships(m) && m.visibility !== "internal"),
    (m) => m.tagline,
    (m) => hubCardURL(m, org),
    (m) => `${org.site}/docs/${m.family === "diffusionGemma" ? "diffusion" : "llm"}/`
  ).join("\n");
}

/// The Hugging Face org card is docs/hub/org-card.md with both tables filled
/// in. The whole card comes from this repo, so its prose is reviewed here and
/// an edit made on the Hub is replaced by the next publish.
export const ORG_CARD = "docs/hub/org-card.md";

export function renderOrgCard(data, template) {
  const specialists = replaceMarked(template, renderTable(data.models, data.org, { hub: true }));
  return replaceMarked(specialists, renderLlmTable(data.llms ?? [], data.org), LLM_MARKERS);
}

/// The keys of a card's front matter that come from the manifest. A sidecar
/// may not set them, so the Hub's search index cannot drift from the registry.
export const OWNED_FRONT_MATTER = [
  "license",
  "license_name",
  "license_link",
  "language",
  "tags",
  "pipeline_tag",
  "library_name",
  "base_model",
  "base_model_relation",
];

/// Front matter is the Hub's search index, not prose. Every owned key is the
/// manifest's; the rest (model-index, base_model for non-converted models) comes
/// from the model's sidecar, `docs/models/<id>.hub.yml`, verbatim.
export function hubFrontMatter(model, license, sidecar = "") {
  const owned = {};
  if (model.origin === "converted" && model.weights.license === "Apache-2.0") {
    owned.license = "apache-2.0";
    if (model.upstream?.model) {
      owned.base_model = model.upstream.model;
      // Converted weights are the upstream model quantized, never trained
      // further. Without the relation the Hub guesses "finetune" and lists the
      // repo among the upstream's fine-tunes instead of its quantizations.
      owned.base_model_relation = "quantized";
    }
  } else {
    owned.license = "other";
    owned.license_name = model.weights.license;
    owned.license_link = license.url;
  }
  // A model with no languages gets no `language` key at all: a denoiser must
  // not claim `en`. An external LLM states only what its upstream card states,
  // in `hub.language`: we never evaluated its coverage per language.
  const codes = model.languages?.codes;
  owned.language = model.hub.language ?? codes ?? (model.languages ? ["multilingual"] : undefined);
  owned.tags = model.hub.tags;
  if (model.hub.pipelineTag) owned.pipeline_tag = model.hub.pipelineTag;
  if (model.hub.libraryName) owned.library_name = model.hub.libraryName;

  const lines = Object.entries(owned)
    .filter(([, value]) => value !== undefined)
    .map(([key, value]) => emit(key, value));
  // The sidecar's own comments explain the file to its editors, not to the Hub.
  const extra = sidecar.split("\n").filter((line) => !/^\s*#/.test(line)).join("\n").trim();
  return [...lines, ...(extra ? [extra] : [])].join("\n");
}

/// The top-level keys of a YAML block, without a YAML parser this repo does not
/// have: a key starts a line in column zero.
export function frontMatterKeys(text) {
  return text
    .split("\n")
    .filter((line) => /^[A-Za-z_][\w-]*:/.test(line))
    .map((line) => line.slice(0, line.indexOf(":")));
}

function emit(key, value) {
  return Array.isArray(value) ? [`${key}:`, ...value.map((v) => `- ${v}`)].join("\n") : `${key}: ${value}`;
}

export function sidecarPath(model) {
  return `docs/models/${entrySlug(model)}.hub.yml`;
}

/// The Hub card is the model page. It gets the Hub's front matter, and its
/// relative links are rewritten, because they resolve inside this repo and 404
/// on huggingface.co: a sibling model page goes to its page on the website, any
/// other path to GitHub.
export function renderHubCard(model, page, org, license, sidecar = "") {
  const body = rewriteLinks(page.replace(/^<!-- model(-install|-footer)?:(start|end) -->\r?\n/gm, ""), org);
  return [
    "---",
    hubFrontMatter(model, license, sidecar),
    "---",
    "",
    `<!-- Generated from ${docsPath(model)} in ${org.github}/desert-ant-core. Edit that file: changes made here are overwritten. -->`,
    "",
    body.trimStart(),
  ].join("\n");
}

function rewriteLinks(markdown, org) {
  // Code is left alone: a Swift subscript followed by a call reads like a link.
  return markdown
    .split(/(^```[\s\S]*?^```)/m)
    .map((chunk, index) =>
      index % 2
        ? chunk
        : chunk.replace(/(\]\()([^)\s]+)(\))/g, (full, open, url, close) => {
            if (/^(https?:|mailto:|#)/.test(url)) return full;
            const [path, anchor] = url.split("#");
            const resolved = posixJoin("docs/models", path);
            const sibling = resolved.match(/^docs\/models\/([a-z0-9.-]+)\.md$/);
            const target = sibling
              ? `${org.site}/docs/${sibling[1]}/`
              : `${org.github}/desert-ant-core/blob/main/${resolved}`;
            return `${open}${target}${anchor ? `#${anchor}` : ""}${close}`;
          })
    )
    .join("");
}

function posixJoin(dir, path) {
  const parts = dir.split("/");
  for (const part of path.split("/")) {
    if (part === "..") parts.pop();
    else if (part !== "." && part !== "") parts.push(part);
  }
  return parts.join("/");
}

/// The files a model's Hugging Face repo gets from this repo, path -> contents:
/// its card and its third-party notices. Shared by mise run hub:publish and the
/// weights scripts, which put both in the same commit as the weights, so a tag
/// holds its own card and notices.
export function renderHubFiles(model, root = ".") {
  if (!ships(model)) return {};
  const { org, license } = manifest(root);
  const sidecar = existsSync(`${root}/${sidecarPath(model)}`) ? readFileSync(`${root}/${sidecarPath(model)}`, "utf8") : "";
  const card = renderHubCard(model, readFileSync(`${root}/${docsPath(model)}`, "utf8"), org, license, sidecar);
  // No notices (an empty list): the card only.
  if (!model.notices?.length) return { "README.md": card };
  return { "README.md": card, "THIRD_PARTY_NOTICES.md": renderModelNotices(model, root) };
}

/// Every relative link in a page that resolves to nothing in this repo. The
/// page is published on GitHub, the website and the Hub, so a broken relative
/// link is broken in three places.
export function brokenRelativeLinks(page, root = ".") {
  const broken = [];
  for (const chunk of page.split(/(^```[\s\S]*?^```)/m).filter((_, index) => index % 2 === 0)) {
    for (const [, url] of chunk.matchAll(/\]\(([^)\s]+)\)/g)) {
      if (/^(https?:|mailto:|#)/.test(url)) continue;
      if (!existsSync(`${root}/${posixJoin("docs/models", url.split("#")[0])}`)) broken.push(url);
    }
  }
  return broken;
}

/// Put markers around a table that predates them, so a hand-written page can be
/// adopted without editing it by hand first. `header` is the start of its header
/// row; the table runs to the next blank line.
export function insertMarkers(text, header) {
  if (text.includes(MARKERS.start)) return text;
  const table = new RegExp(`^\\| ${header} \\|[\\s\\S]*?(?=\\n\\n)`, "m");
  if (!table.test(text)) throw new Error(`no table starting "| ${header} |" to replace`);
  return text.replace(table, `${MARKERS.start}\n${MARKERS.end}`);
}

/// Replace the marked block in `text`, leaving every hand-written line alone.
export function replaceBlock(text, body) {
  const start = text.indexOf(MARKERS.start);
  const end = text.indexOf(MARKERS.end);
  if (start === -1 || end === -1) throw new Error(`missing ${MARKERS.start} / ${MARKERS.end} markers`);
  return text.slice(0, start) + `${MARKERS.start}\n${body}\n` + text.slice(end);
}

export const MODEL_MARKERS = { start: "<!-- model:start -->", end: "<!-- model:end -->" };

/// The license and citation every page ends with. Generated so all of them say
/// the same thing; the website drops both sections, since it has its own.
export const MODEL_INSTALL_MARKERS = { start: "<!-- model-install:start -->", end: "<!-- model-install:end -->" };
export const MODEL_FOOTER_MARKERS = { start: "<!-- model-footer:start -->", end: "<!-- model-footer:end -->" };

/// The page header has room to name the Apple OSes; a table cell does not.
const PLATFORM_NAMES = {
  apple: { short: "Apple", long: "iOS, macOS, tvOS, visionOS" },
  macos: { short: "macOS", long: "macOS" },
  android: { short: "Android", long: "Android" },
  linux: { short: "Linux", long: "Linux" },
  windows: { short: "Windows", long: "Windows" },
  web: { short: "Web", long: "Browser" },
  node: { short: "Node", long: "Node" },
};

/// Rendered in this order rather than the order the SDKs happen to declare
/// them, so every row reads the same way down the column.
const PLATFORM_ORDER = ["apple", "macos", "android", "linux", "windows", "web", "node"];

/// Every platform any live SDK claims, deduplicated and canonically ordered.
function platformIDs(model) {
  const seen = new Set();
  for (const sdk of SDKS) {
    const decl = model.sdks[sdk];
    if (decl?.status === "live") for (const p of decl.platforms ?? []) seen.add(p);
  }
  return PLATFORM_ORDER.filter((p) => seen.has(p));
}

function platforms(model, form = "long") {
  return platformIDs(model)
    .map((p) => PLATFORM_NAMES[p]?.[form] ?? p)
    .join(form === "short" ? " · " : ", ");
}

/// The install snippet per SDK. Versions come from the manifest so a release
/// bump rewrites all ten pages instead of leaving stale coordinates behind.
function install(model, version) {
  const out = [];
  const { swift, kotlin, js } = model.sdks;

  if (swift?.status === "live") {
    out.push(
      "**Swift** ([requirements](../../README.md#swift))",
      "",
      "```swift",
      `.package(url: "https://github.com/Desert-Ant-Labs/desert-ant-core.git", from: "${version}")`,
      "```",
      "",
      `Then add the \`${swift.package}\` product to your target.`,
      ""
    );
  }
  if (kotlin?.status === "live") {
    out.push(
      "**Kotlin** ([requirements](../../README.md#android))",
      "",
      "```kotlin",
      `implementation(platform("ai.desertant:bom:${version}"))`,
      `implementation("${kotlin.package}")`,
      "```",
      ""
    );
  }
  if (js?.status === "live") {
    const lines = [`npm i ${js.package}`];
    out.push(
      "**JavaScript** ([requirements](../../README.md#javascript-and-typescript))",
      "",
      "```bash",
      ...lines,
      "```",
      ""
    );
  }
  // The CLI runs every open-weight LLM on macOS, Linux and Windows, whatever SDKs the manifest lists for it.
  // It is the quickest way to try one, so it comes before the SDKs.
  if (model.origin === "converted") {
    out.unshift(
      "**CLI** ([Desert Ant CLI](https://github.com/Desert-Ant-Labs/desert-ant-cli))",
      "",
      "On macOS or Linux:",
      "",
      "```bash",
      "curl -fsSL https://desertant.com/install.sh | sh",
      "```",
      "",
      "On Windows, from PowerShell:",
      "",
      "```shell",
      "irm https://desertant.com/install.ps1 | iex",
      "```",
      ""
    );
  }
  return out;
}

function parseSemverTag(revision) {
  const m = /^v(\d+)\.(\d+)\.(\d+)$/.exec(revision ?? "");
  return m ? [Number(m[1]), Number(m[2]), Number(m[3])] : null;
}

/// Every revision this entry pins across its primary weights and its variants, deduplicated.
export function pinnedRevisions(model) {
  const seen = new Set();
  const list = [];
  for (const rev of [model.weights?.revision, ...(model.variants ?? []).map((v) => v.revision)]) {
    if (rev && !seen.has(rev)) {
      seen.add(rev);
      list.push(rev);
    }
  }
  return list;
}

/// The tag a model page links under Weights: the highest semver tag pinned across
/// the primary weights and variants, so a newer Silver edition does not leave the
/// page linking an older Standard tag.
export function pinnedRevision(model) {
  const revs = pinnedRevisions(model);
  if (revs.length <= 1) return model.weights.revision;
  const parsed = revs.map((rev) => ({ rev, ver: parseSemverTag(rev) }));
  if (parsed.some((p) => !p.ver)) return model.weights.revision;
  parsed.sort((a, b) => a.ver[0] - b.ver[0] || a.ver[1] - b.ver[1] || a.ver[2] - b.ver[2]);
  return parsed[parsed.length - 1].rev;
}

/// Whether Hub main holds the pinned weights for `model`. Each shared file on the
/// latest pinned tag must match main, and when editions pin separate tags (for
/// example an unchanged Standard file beside a newer Silver file), every explicit
/// file pin must match its own tag on main.
export function mainMatchesPinnedWeights(mainFiles, treesByRevision, model) {
  if (!mainFiles) return false;
  const latestTag = pinnedRevision(model);
  const latestTree = treesByRevision.get(latestTag);
  if (!latestTree) return false;
  const shared = [...latestTree.keys()].filter((path) => mainFiles.has(path));
  if (shared.length === 0 || !shared.every((path) => latestTree.get(path) === mainFiles.get(path))) {
    return false;
  }
  const explicitPins = [
    model.weights?.file ? { file: model.weights.file, rev: model.weights.revision } : null,
    ...(model.variants ?? [])
      .filter((v) => v.file)
      .map((v) => ({ file: v.file, rev: v.revision ?? model.weights.revision })),
  ].filter(Boolean);
  for (const { file, rev } of explicitPins) {
    const tree = treesByRevision.get(rev);
    if (!tree || !tree.has(file) || mainFiles.get(file) !== tree.get(file)) return false;
  }
  return true;
}

/// The weights at the revision the SDK pins: the exact files it downloads.
function weightsTreeURL(model) {
  return `${model.weights.url}/tree/${pinnedRevision(model)}`;
}

/// A model page's generated header: identity and facts. The opening that says
/// what the model is for comes next, hand-written, then the install block.
export function renderModelHeader(model, org) {
  const facts = [["Platforms", platforms(model)]];
  if (model.modalities?.length) {
    const label = model.modalities.join(", ");
    facts.push(["Inputs", label[0].toUpperCase() + label.slice(1)]);
  }
  if (model.origin === "converted" && model.upstream?.model) {
    facts.push(["Upstream", `[${model.upstream.model}](${model.upstream.url}) (${model.upstream.license})`]);
  }
  if (model.languages?.count) facts.push(["Languages", String(model.languages.count)]);
  const rev = pinnedRevision(model);
  facts.push([
    "Weights",
    model.weights.source === "bundled"
      ? `Bundled with the SDK ([${short(rev)}](${weightsTreeURL(model)}))`
      : `[${short(rev)}](${weightsTreeURL(model)})`,
  ]);
  if (model.demo?.page) facts.push(["Demo", model.demo.page]);
  // The one place a page states its lifecycle, so no sentence can be left
  // behind when the manifest moves on.
  if (model.lifecycle === "beta") facts.push(["Status", "Beta"]);

  return [
    `# ${model.name}`,
    "",
    model.tagline,
    "",
    model.summary,
    "",
    "| | |",
    "| --- | --- |",
    ...facts.map(([k, v]) => `| **${k}** | ${v} |`),
  ].join("\n");
}

/// The install lines for each live SDK, at `sdkVersion`, so a release bump
/// rewrites every page.
export function renderModelInstall(model, version) {
  return ["## Install", "", ...install(model, version)].join("\n").trimEnd();
}

export const LICENSE_MARKERS = { start: "<!-- license:start -->", end: "<!-- license:end -->" };

export function renderLicense(org, license, notices = []) {
  return [
    "## License",
    "",
    `[${org.name} Source-Available License](${license.url}). Free for most`,
    "apps, and a commercial license is required at scale. Full terms are at the link.",
    "Licensing: <licensing@desertant.com>.",
    ...notices.flatMap((line) => ["", line]),
  ].join("\n");
}

function weightsNotices(model) {
  if (!model.notices?.length) return [];
  return [`Third-party notices for the weights: [\`THIRD_PARTY_NOTICES.md\`](${model.weights.url}/blob/main/THIRD_PARTY_NOTICES.md).`];
}

function sdkNotices(org) {
  return `Third-party notices for the SDK: [\`THIRD_PARTY_NOTICES.md\`](${org.github}/desert-ant-core/blob/main/THIRD_PARTY_NOTICES.md).`;
}

export function renderModelFooter(model, org, license) {
  if (model.origin === "converted") {
    const upstreamLic = model.weights.license;
    const licName = LICENSE_NAMES[upstreamLic] ?? upstreamLic;
    const licURL = upstreamLic === "Apache-2.0" ? "https://www.apache.org/licenses/LICENSE-2.0" : model.upstream?.url ?? license.url;
    return [
      "## License",
      "",
      `Converted weights keep their upstream [${licName}](${licURL}). The Desert Ant SDK and runtime ship under the [${org.name} Source-Available License](${license.url}). Full terms are at the link. Licensing: <licensing@desertant.com>.`,
      ...weightsNotices(model).flatMap((line) => ["", line]),
      "",
      "---",
      "",
      `© 2026 ${org.name} · <${org.site}>`,
    ].join("\n");
  }
  const summary = model.summary.replace(/\.$/, "");
  return [
    renderLicense(org, license, weightsNotices(model)),
    "",
    "## Citation",
    "",
    "```bibtex",
    `@software{${model.id}_2026,`,
    `  title  = {${model.name}: ${summary}},`,
    `  author = {${org.name}},`,
    "  year   = {2026},",
    `  url    = {${model.weights.url}},`,
    "}",
    "```",
    "",
    "---",
    "",
    `© 2026 ${org.name} · <${org.site}>`,
  ].join("\n");
}

/// The kinds of third-party work a model's notices list, in the order they
/// render. Nothing else is attributed: evaluation data, models that only labeled
/// or generated training data, and training tools are left out by design.
export const NOTICE_KINDS = {
  model: "Models",
  data: "Training data",
  file: "Data in the published files",
};
/// The SDK's own third-party libraries, from the manifest's top-level
/// `notices`: what the packages link, bundle or depend on.
export const SDK_NOTICE_KIND = "library";
export const NOTICE_FIELDS = ["kind", "name", "by", "license", "source", "copyright", "note"];
export const NOTICES_MARKERS = { start: "<!-- notices:start -->", end: "<!-- notices:end -->" };

/// The licenses an entry names: one SPDX id, or several when parts of the work
/// carry different ones. Each has its full text in LICENSES/<id>.txt.
export function noticeLicenses(entry) {
  return [entry.license].flat();
}

function licenseText(id, root) {
  return readFileSync(`${root}/LICENSES/${id}.txt`, "utf8").trim();
}

/// How each license reads in a notice. A license text added to LICENSES/
/// needs a name here too; check:manifest fails without one.
export const LICENSE_NAMES = {
  "Apache-2.0": "Apache License 2.0",
  "CC-BY-2.0": "CC BY 2.0",
  "CC-BY-2.0-FR": "CC BY 2.0 France",
  "CC-BY-3.0": "CC BY 3.0",
  "CC-BY-4.0": "CC BY 4.0",
  "CC-BY-SA-4.0": "CC BY-SA 4.0",
  MIT: "MIT License",
  "ODC-By-1.0": "Open Data Commons Attribution License 1.0",
  "Unicode-DFS-2016": "Unicode License Agreement for Data Files and Software (2016)",
  "LicenseRef-hunspell-en": "English Hunspell dictionary license",
  "LicenseRef-hunspell-fa": "Persian Hunspell dictionary license",
  "LicenseRef-hunspell-lt": "Lithuanian Hunspell dictionary license",
  "LicenseRef-hunspell-nl": "Dutch Hunspell dictionary license",
  "LicenseRef-hunspell-ru": "Russian Hunspell dictionary license",
  "LicenseRef-hunspell-tr": "Turkish Hunspell dictionary license",
  "LicenseRef-NVIDIA-CUDA-EULA": "NVIDIA CUDA Toolkit End User License Agreement",
  "MPL-2.0": "Mozilla Public License 2.0",
  "Unicode-3.0": "Unicode License v3",
};

function licenseName(id) {
  const name = LICENSE_NAMES[id];
  if (!name) throw new Error(`${id} has no entry in LICENSE_NAMES in Tools/manifest-docs.mjs`);
  return name;
}

function renderNoticeEntry(entry, root) {
  const licenses = noticeLicenses(entry).map(licenseName).join(", ");
  const lines = [`- **${entry.name}**, ${entry.by}. ${licenses}.${entry.note ? ` ${entry.note}` : ""}`, `  ${entry.source}`];
  if (entry.copyright) lines.push(`  ${entry.copyright}`);
  return lines.join("\n");
}

/// One model's notices, grouped by kind: what its published files contain or
/// derive from, and the training data whose license asks for attribution.
function renderNoticeSections(model, root, level) {
  const notices = model.notices ?? [];
  const h = "#".repeat(level);
  const out = [];
  for (const [kind, title] of Object.entries(NOTICE_KINDS)) {
    const entries = notices.filter((n) => n.kind === kind);
    if (!entries.length) continue;
    out.push(`${h} ${title}`, "", ...entries.map((n) => renderNoticeEntry(n, root)), "");
  }
  return out;
}

/// Licenses whose full text ships beside the binary it covers rather than in
/// THIRD_PARTY_NOTICES.md, which every npm package and AAR carries. Each one's
/// notice says where the text is: LICENSES/<id>.txt, and the binary's package.
export const LICENSE_TEXT_ELSEWHERE = {
  "LicenseRef-NVIDIA-CUDA-EULA": true,
};

/// The full text of every license the given notices name, once each.
function renderLicenseTexts(notices, root, level) {
  const ids = [...new Set(notices.flatMap(noticeLicenses))].filter((id) => !LICENSE_TEXT_ELSEWHERE[id]).sort();
  if (!ids.length) return [];
  const h = "#".repeat(level);
  const out = [`${h} License texts`, ""];
  for (const id of ids) out.push(`${h}# ${licenseName(id)}`, "", "```text", licenseText(id, root), "```", "");
  return out;
}

/// THIRD_PARTY_NOTICES.md for a model's Hugging Face repo. Generated from the
/// model's `notices` in manifest.json, with the full text of each license.
export function renderModelNotices(model, root = ".") {
  return [
    `# Third-party notices: ${model.name}`,
    "",
    `${model.name}'s weights build on the work below. Each license applies to its own work, and the`,
    "Desert Ant Labs Source-Available License doesn't override it. Training data isn't redistributed here.",
    "",
    ...renderNoticeSections(model, root, 2),
    ...renderLicenseTexts(model.notices ?? [], root, 2),
  ].join("\n").trimEnd() + "\n";
}

/// The generated part of this repo's THIRD_PARTY_NOTICES.md: the SDK's
/// libraries, every shipping model's notices, then each license's text once.
export function renderRepoNotices(manifestData, root = ".") {
  const sdk = manifestData.notices ?? [];
  const shipping = manifestData.models.filter(ships);
  const out = ["## SDK libraries", "", ...sdk.map((n) => renderNoticeEntry(n, root)), "", "## Model weights", ""];
  for (const model of shipping) {
    if (!model.notices?.length) continue; // nothing to attribute, nothing rendered
    out.push(`### ${model.name}`, "", ...renderNoticeSections(model, root, 4));
  }
  out.push(...renderLicenseTexts([...sdk, ...shipping.flatMap((m) => m.notices ?? [])], root, 2));
  return out.join("\n").trimEnd();
}

/// Replace a marked block whichever markers it uses.
export function replaceMarked(text, body, markers = MARKERS) {
  const start = text.indexOf(markers.start);
  const end = text.indexOf(markers.end);
  if (start === -1 || end === -1) throw new Error(`missing ${markers.start} / ${markers.end} markers`);
  // Splice with the host text's own line ending, never a bare newline. Git for
  // Windows checks this repo out CRLF (core.autocrlf defaults on there), and an
  // LF-only block spliced into a CRLF file makes check:docs call every page
  // stale on every run, which docs:render then cannot fix.
  const eol = text.includes("\r\n") ? "\r\n" : "\n";
  const block = `${markers.start}\n${body}\n`.replaceAll("\n", eol);
  return text.slice(0, start) + block + text.slice(end);
}

/// Every generated documentation file, as path -> full new contents. Render and
/// check both go through this, so "what should be on disk" has one definition
/// and the two can never disagree about it.
export function renderAll(root = ".") {
  const data = manifest(root);
  const { models, org, sdkVersion, license } = data;
  const out = {
    "README.md": replaceMarked(readFileSync(`${root}/README.md`, "utf8"), renderTable(models, org)),
    "THIRD_PARTY_NOTICES.md": replaceMarked(
      readFileSync(`${root}/THIRD_PARTY_NOTICES.md`, "utf8"),
      renderRepoNotices(data, root),
      NOTICES_MARKERS
    ),
  };
  for (const model of models.filter(ships)) {
    const path = docsPath(model);
    if (!existsSync(`${root}/${path}`)) {
      throw new Error(`${model.id} ships an SDK but ${path} does not exist`);
    }
    let page = readFileSync(`${root}/${path}`, "utf8");
    page = replaceMarked(page, renderModelHeader(model, org), MODEL_MARKERS);
    page = replaceMarked(page, renderModelInstall(model, sdkVersion), MODEL_INSTALL_MARKERS);
    out[path] = replaceMarked(page, renderModelFooter(model, org, license), MODEL_FOOTER_MARKERS);
    const npm = `packages/${model.id}-node/README.md`;
    if (existsSync(`${root}/${npm}`)) {
      out[npm] = replaceMarked(
        readFileSync(`${root}/${npm}`, "utf8"),
        renderLicense(org, license, [sdkNotices(org), ...weightsNotices(model)]),
        LICENSE_MARKERS
      );
    }
  }
  for (const llm of (data.llms ?? []).filter(ships)) {
    const path = docsPath(llm);
    if (!existsSync(`${root}/${path}`)) {
      throw new Error(`${llm.id} ships an SDK but ${path} does not exist`);
    }
    let page = readFileSync(`${root}/${path}`, "utf8");
    page = replaceMarked(page, renderModelHeader(llm, org), MODEL_MARKERS);
    page = replaceMarked(page, renderModelInstall(llm, sdkVersion), MODEL_INSTALL_MARKERS);
    out[path] = replaceMarked(page, renderModelFooter(llm, org, license), MODEL_FOOTER_MARKERS);
  }
  out["js/README.md"] = replaceMarked(readFileSync(`${root}/js/README.md`, "utf8"), renderLicense(org, license, [sdkNotices(org)]), LICENSE_MARKERS);
  return out;
}
