#!/usr/bin/env node
// Browser inference: run every model's real browser path in headless Chromium (or DAL_BROWSER_ENGINE).
//
// Why this exists: the browser is the *default* entry of every model package
// (`import { Emo } from "@desert-ant-labs/emo"`). The bundle matrix proves the package *builds* for
// the browser; test:wasi proves the Swift core runs under wasm but with the
// model-backed tests compiled out. Neither loads real weights and runs the Ant
// Kernels in a real browser engine, which is exactly what a consumer does.
//
// What it does, per model:
//   1. serves the repo over HTTP (the wasm core, the package sources, and the
//      workspace's node_modules, so the *local* @desert-ant-labs/core is used);
//   2. generates a page whose import map is built from real Node resolution, so
//      it follows npm's hoisting instead of hardcoding a layout;
//   3. imports that model's packages/<model>-node/test/browser-case.js and runs
//      it, which downloads the pinned model from the Hub and does inference;
//   4. asserts the case's own check() back in Node.
//
// Adding a model means adding its browser-case.js; nothing here changes. A
// case that exports `checksLicense` also runs twice more under a simulated
// license outage, asserting the outage changes neither the output nor the
// time. The license client is shared core plumbing, so one case per runtime is
// enough: moderator carries it for the Ant Kernels' path (ant-web, whose worker
// gets the page's endpoint and store). Running the outage pair
// for every model would triple the heavy cases (eye alone is ~4 minutes a run
// on a CPU-only host) for no extra license coverage; voz's case says why it
// opts out too.
// A case that needs a runtime of its own says so by exporting `imports`, a list
// of specifiers resolved from its own package and added to the page's import
// map. The Ant Kernels' runtime, @desert-ant-labs/ant-web, is mapped for every
// case.
//
// Needs `mise run build:wasm` first (it builds ant-web's cores) and network for
// the model download. The browser profile is kept between runs (PROFILE below),
// so a model downloads again only when its pinned revision changes.
//
// Usage:
//   node test/browser/run.mjs                # every model
//   node test/browser/run.mjs --only emo
//   node test/browser/run.mjs --headed       # watch it
import fs from "node:fs";
import http from "node:http";
import path from "node:path";
import { createRequire } from "node:module";
import { fileURLToPath, pathToFileURL } from "node:url";

const REPO = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "../../..");
/** The case file per model; a model may keep others beside it, e.g. a benchmark. */
const CASE = process.env.DAL_BROWSER_CASE ?? "browser-case.js";
const PORT = Number(process.env.DAL_BROWSER_PORT ?? 8766);
const TIMEOUT_MS = Number(process.env.DAL_BROWSER_TIMEOUT_MS ?? 300_000);

const args = process.argv.slice(2);
const only = (() => {
  const i = args.indexOf("--only");
  return i === -1 ? null : args[i + 1]?.split(",").map((s) => s.trim());
})();

// In a terminal a page's download progress is one line rewritten in place (see
// showDownloads), so anything else ends that line first.
let progressLine = false;
const endProgressLine = () => {
  if (progressLine) process.stdout.write("\n");
  progressLine = false;
};
const log = (...m) => {
  endProgressLine();
  console.log(...m);
};
const die = (m) => {
  endProgressLine();
  console.error(`error: ${m}`);
  process.exit(1);
};

// ---------------------------------------------------------------- discovery

/** Every model package that ships a browser entry and a browser test case. */
function findCases() {
  const dir = path.join(REPO, "packages");
  if (!fs.existsSync(dir)) return [];
  return fs
    .readdirSync(dir)
    .filter((d) => d.endsWith("-node"))
    .map((d) => ({ model: d.slice(0, -"-node".length), dir: path.join(dir, d) }))
    .filter((p) => fs.existsSync(path.join(p.dir, "test", CASE)))
    .filter((p) => !only || only.includes(p.model))
    .sort((a, b) => a.model.localeCompare(b.model));
}

/** Load each case in Node, for the `imports` it declares and the `check` it
 *  runs afterwards. Top-level code in a case must therefore be Node-safe,
 *  which is why a case imports a browser runtime inside `run`. */
async function loadCases(entries) {
  return Promise.all(entries.map(async (entry) => ({
    ...entry,
    module: await import(pathToFileURL(path.join(entry.dir, "test", CASE))),
  })));
}

/** An absolute path inside the repo, as a URL the harness server will serve. */
const urlFor = (abs) => "/" + path.relative(REPO, abs).split(path.sep).join("/");

/**
 * The page's import map, resolved the way Node would resolve it from the
 * package itself. That keeps this correct whether npm hoists a dependency to the
 * workspace root or nests it, and it is what makes `@desert-ant-labs/core`
 * resolve to the local js/ through the workspace symlink rather than to a
 * published copy.
 */
function importMap({ model, dir, module }) {
  const require = createRequire(path.join(dir, "package.json"));
  const resolve = (spec) => {
    try {
      return urlFor(require.resolve(spec));
    } catch {
      die(`${model}: cannot resolve ${spec}; run \`mise run build:wasm\` and \`npm install\``);
    }
  };
  // A runtime a package may not depend on, included when the package can
  // resolve it rather than always.
  const optional = (spec) => {
    try {
      return urlFor(require.resolve(spec));
    } catch {
      return null;
    }
  };
  // A case's own runtime has to be resolved under the *import* condition, not
  // require's: a package that maps an entry to a CJS bundle for require and an
  // ESM one for import gives a page a module with no exports on it. `require.resolve` cannot ask for a condition, so this goes
  // through ESM resolution and falls back for anything it cannot see.
  const resolveModule = (spec) => {
    try {
      return urlFor(fileURLToPath(import.meta.resolve(spec)));
    } catch {
      return resolve(spec);
    }
  };
  const map = {
    // The package under test, and the browser side of its `#platform` condition,
    // which an import map has to spell out (it is package-internal).
    [`@desert-ant-labs/${model}`]: urlFor(path.join(dir, "browser.js")),
    "#platform": urlFor(path.join(dir, "platform-browser.js")),
    "@desert-ant-labs/core": resolve("@desert-ant-labs/core"),
    // Whatever the case asked for.
    ...Object.fromEntries((module?.imports ?? []).map((spec) => [spec, resolveModule(spec)])),
  };
  // A package's "browser" field drops its Node-only modules ("./node.js":
  // false), as a bundler would: each becomes an empty module at its URL.
  for (const spec of module?.imports ?? []) {
    let dirOf;
    try { dirOf = path.dirname(fileURLToPath(import.meta.resolve(spec))); } catch { continue; }
    const named = (d) => fs.existsSync(path.join(d, "package.json"))
      && JSON.parse(fs.readFileSync(path.join(d, "package.json"), "utf8")).name === spec;
    while (!named(dirOf) && path.dirname(dirOf) !== dirOf) dirOf = path.dirname(dirOf);
    if (!named(dirOf)) continue;
    const browser = JSON.parse(fs.readFileSync(path.join(dirOf, "package.json"), "utf8")).browser;
    if (!browser || typeof browser !== "object") continue;
    for (const [from, to] of Object.entries(browser)) {
      if (to === false && from.startsWith("./") && from.endsWith(".js")) map[urlFor(path.join(dirOf, from))] = "data:text/javascript,export {}";
    }
  }
  // The Ant Kernels' runtime, for the models whose browser path it is: its
  // entries are what the package's platform seam imports on demand.
  for (const sub of ["", "/voz", "/model", "/clips", "/title", "/moderator"]) {
    const url = optional(`@desert-ant-labs/ant-web${sub}`);
    if (url) map[`@desert-ant-labs/ant-web${sub}`] = url;
  }
  for (const spec of [
    "@desert-ant-labs/core/audio", "@bjorn3/browser_wasi_shim",
  ]) {
    const url = optional(spec);
    if (url) map[spec] = url;
  }
  return map;
}

function renderPage(entry) {
  const map = importMap(entry);
  const caseDir = urlFor(path.join(entry.dir, "test"));
  return `<!doctype html>
<html><body>
<script type="importmap">${JSON.stringify({ imports: map })}</script>
<script type="module">
  import { run } from "${caseDir}/${CASE}";

  const mod = await import("@desert-ant-labs/${entry.model}");
  // Time the case's first load() here, so every model reports one whether or
  // not its case measures it.
  let loadMs = null;
  for (const model of Object.values(mod)) {
    if (typeof model !== "function" || typeof model.load !== "function") continue;
    const load = model.load;
    model.load = async function (...args) {
      const t = performance.now();
      try {
        return await load.apply(this, args);
      } finally {
        loadMs ??= Math.round(performance.now() - t);
      }
    };
  }
  const started = performance.now();
  run(mod, { caseDir: "${caseDir}" }).then(
    (result) => { window.__result = { result, ms: Math.round(performance.now() - started), loadMs }; },
    (error) => { window.__error = String((error && error.stack) || error); },
  );
</script>
</body></html>`;
}

// ---------------------------------------------------------------- server

const MIME = {
  ".html": "text/html",
  ".js": "text/javascript",
  ".mjs": "text/javascript",
  ".wasm": "application/wasm",
  ".json": "application/json",
  ".bin": "application/octet-stream",
};

// DAL_BROWSER_ISOLATED=1 serves every response cross-origin isolated (COOP and COEP), which enables threaded wasm;
// without it the page runs wasm on one thread, as a page without those headers does.
const ISOLATION = process.env.DAL_BROWSER_ISOLATED === "1"
  ? { "cross-origin-opener-policy": "same-origin", "cross-origin-embedder-policy": "require-corp" }
  : {};

function serve(pages) {
  return http.createServer(async (req, res) => {
    try {
      const { pathname } = new URL(req.url, "http://localhost");
      if (pages.has(pathname)) {
        res.writeHead(200, { "content-type": "text/html", ...ISOLATION });
        return res.end(pages.get(pathname));
      }
      const file = path.join(REPO, decodeURIComponent(pathname));
      // Everything served is inside the repo; nothing here should escape it.
      if (!file.startsWith(REPO)) {
        res.writeHead(403);
        return res.end("forbidden");
      }
      const body = await fs.promises.readFile(file);
      res.writeHead(200, { "content-type": MIME[path.extname(file)] ?? "application/octet-stream", ...ISOLATION });
      res.end(body);
    } catch {
      res.writeHead(404);
      res.end("not found");
    }
  });
}

// ---------------------------------------------------------------- run

const cases = await loadCases(findCases());
if (!cases.length) die("no model package has test/browser-case.js");

// A stub dist cannot run inference, so say so before launching anything. A
// model on the Ant Kernels needs ant-web's builds instead of a dist.
const antBuilds = path.join(REPO, "packages", "ant-web", "builds", "cores.js");
const onAnt = (c) => JSON.parse(fs.readFileSync(path.join(c.dir, "package.json"), "utf8"))
  .dependencies?.["@desert-ant-labs/ant-web"] !== undefined;
const missing = cases.filter((c) => (onAnt(c) ? !fs.existsSync(antBuilds) : !fs.existsSync(path.join(c.dir, "dist"))));
if (missing.length) {
  die(`no dist/ or ant-web builds for ${missing.map((c) => c.model).join(", ")}; run \`mise run build:wasm\` first`);
}

// DAL_BROWSER_ENGINE=webkit (or firefox) runs the cases in that engine instead: Safari's
// WebAssembly and WebGPU differ from Chromium's, so it is worth its own run.
const ENGINE = process.env.DAL_BROWSER_ENGINE ?? "chromium";
let engine;
try {
  engine = (await import("playwright"))[ENGINE];
} catch {
  die("playwright is not installed; run `npm install` at the repo root");
}
if (!engine) die(`unknown DAL_BROWSER_ENGINE "${ENGINE}" (chromium, webkit, firefox)`);

const pages = new Map(cases.map((c) => [`/__browser-test__/${c.model}`, renderPage(c)]));
// An empty page on the same origin, for forgetLicenseState.
pages.set("/__browser-test__/", "<!doctype html>");
const server = serve(pages);
await new Promise((resolve, reject) => {
  server.once("error", reject);
  server.listen(PORT, resolve);
});

// GPU flags for every case, not just the ones that need them. The CPU kernels
// don't care; Voz can run its encoder on WebGPU, and headless Chromium exposes
// no adapter without being asked. A real adapter rather than the software one is what makes a timing
// number meaningful: ANGLE's Metal backend gets one on macOS; a Linux runner
// has no Metal and needs Vulkan, falling back to SwiftShader when the runner
// has no GPU at all. Naming the wrong one is not fatal (Chromium ignores it)
// but naming the right one is the difference between a real adapter and none.
// DAL_BROWSER_SOFTWARE=1 forces the software adapter, which is what a runner
// with no GPU has: it is how the no-GPU path gets tested from a machine that
// does have one.
const gpuArgs = process.env.DAL_BROWSER_SOFTWARE === "1"
  ? ["--enable-unsafe-swiftshader", "--use-angle=swiftshader", "--disable-gpu"]
  : process.platform === "darwin"
    ? ["--use-angle=metal"]
    : ["--use-angle=vulkan", "--enable-unsafe-swiftshader"];
// A kept profile, not a fresh context per case: the SDK stores models in the
// origin's private file system, as an app's visitors get, and a fresh context
// starts with none. It sits in the repo, gitignored, where a CI runner that
// keeps its checkout keeps it too. DAL_BROWSER_PROFILE moves it; delete it to
// download again.
// Resolved, because Chromium's storage fails in a profile whose path holds a `..`.
const PROFILE = path.resolve(process.env.DAL_BROWSER_PROFILE ?? path.join(REPO, ".build-browser", ENGINE));
fs.mkdirSync(PROFILE, { recursive: true });
// Playwright's headless shell offers WebGPU only on SwiftShader, which the SDK skips for the CPU kernels, so
// these runs never reach a real GPU. DAL_BROWSER_CHANNEL=chromium runs the full browser's headless mode, which
// sees the machine's GPU: how a GPU host proves the WebGPU path (with DAL_BROWSER_REQUIRE_GPU=1).
const CHANNEL = ENGINE === "chromium" ? process.env.DAL_BROWSER_CHANNEL : undefined;
const context = await engine.launchPersistentContext(PROFILE, {
  ...(CHANNEL ? { channel: CHANNEL } : {}),
  headless: !args.includes("--headed"),
  args: ENGINE !== "chromium" ? [] : [
    "--enable-unsafe-webgpu",
    "--enable-features=WebNN,WebMachineLearningNeuralNetwork",
    ...gpuArgs,
    "--ignore-gpu-blocklist",
    "--enable-gpu",
  ],
});
const failures = [];

const pageGlobals = Object.fromEntries([
  ["__dalHfRepoSuffix", process.env.DAL_HF_REPO_SUFFIX],
  ["__dalHfToken", process.env.HF_TOKEN],
  ["__dalLicenseEndpoint", process.env.DAL_LICENSE_ENDPOINT],
].filter(([, value]) => value));

const LICENSE_PATH = "/__license__/api/v1";
const outages = {
  unavailable: (route) => route.fulfill({
    status: 503,
    headers: { "retry-after": "3600" },
    contentType: "application/json",
    body: '{"error":"retry"}',
  }),
  silent: () => {},
};

function sameText(a, b) {
  if (typeof a === "number" && typeof b === "number") return true;
  if (Array.isArray(a) && Array.isArray(b)) return a.length === b.length && a.every((x, i) => sameText(x, b[i]));
  if (a && b && typeof a === "object" && typeof b === "object") {
    const keys = Object.keys(a);
    return sameText(keys, Object.keys(b)) && keys.every((k) => sameText(a[k], b[k]));
  }
  return a === b;
}

function waitAtMost(promise, ms) {
  let timer;
  const expired = new Promise((resolve) => (timer = setTimeout(resolve, ms)));
  return Promise.race([promise, expired]).finally(() => clearTimeout(timer));
}

const isHub = (url) => /(^|\.)(huggingface\.co|hf\.co)$/.test(new URL(url).hostname);

/** Show the model files a page is downloading from the Hub, each in steps of
 *  10%: `voz  decoder.onnx 100%, encoder.onnx.data (349 MB) 40%`. A terminal
 *  gets one line per page, rewritten in place, because a page can download
 *  several files at once. A log gets a line per file at 0, 50 and 100%, so a
 *  stalled file is one that never reached its next line. Read off the browser's network events, so the page runs as
 *  it would without. Chromium only: the other engines have no such events. */
async function showDownloads(tab, label) {
  if (ENGINE !== "chromium") return;
  const cdp = await tab.context().newCDPSession(tab);
  await cdp.send("Network.enable");
  const downloads = new Map();
  const show = (changed) => {
    if (!process.stdout.isTTY) {
      if (changed.step % 5 === 0) log(`     ${label}  ${changed.name} (${changed.size}) ${changed.step * 10}%`);
      return;
    }
    const files = [...downloads.values()].filter((d) => d.step >= 0)
      .map((d) => `${d.name}${d.step < 10 ? ` (${d.size})` : ""} ${d.step * 10}%`);
    const line = `     ${label}  ${files.join(", ")}`;
    process.stdout.write(`\r\x1b[K${line.slice(0, (process.stdout.columns ?? 120) - 1)}`);
    progressLine = true;
  };
  cdp.on("Network.requestWillBeSent", (e) => {
    // A redirect to the CDN keeps the request's id: the first URL has the file's name.
    if (downloads.has(e.requestId) || !isHub(e.request.url)) return;
    const name = decodeURIComponent(new URL(e.request.url).pathname.split("/").pop());
    downloads.set(e.requestId, { name, total: 0, done: 0, step: -1 });
  });
  cdp.on("Network.responseReceived", (e) => {
    const d = downloads.get(e.requestId);
    const length = Number(e.response.headers["content-length"] ?? e.response.headers["Content-Length"]);
    // Small files finish before a percentage means anything.
    if (!d || e.response.status >= 300 || !(length >= 1_000_000)) return;
    d.total = length;
    d.size = `${Math.round(length / 1e6)} MB`;
  });
  cdp.on("Network.dataReceived", (e) => {
    const d = downloads.get(e.requestId);
    if (!d?.total) return;
    d.done += e.dataLength;
    const step = Math.min(10, Math.floor((d.done / d.total) * 10));
    while (d.step < step) {
      d.step += 1;
      show(d);
    }
  });
}

async function runPage(entry, context, outage) {
  const tab = await context.newPage();
  const globals = outage
    ? { ...pageGlobals, __dalLicenseEndpoint: `http://localhost:${PORT}${LICENSE_PATH}` }
    : pageGlobals;
  await tab.addInitScript((g) => Object.assign(globalThis, g), globals);
  const label = outage ? `${entry.model}, license ${outage}` : entry.model;
  const logs = [];
  const errors = [];
  tab.on("console", (m) => logs.push(`[${label}] ${m.text()}`));
  tab.on("pageerror", (e) => {
    errors.push(e.message);
    logs.push(`[${label}] pageerror: ${e.message}`);
  });
  // Requests to the Hub or its CDN: none once the model is in storage.
  let hubRequests = 0;
  tab.on("request", (r) => {
    if (isHub(r.url())) hubRequests += 1;
  });
  await showDownloads(tab, label);
  const license = { requests: 0 };
  const licenseRequested = new Promise((resolve) => (license.seen = resolve));
  if (outage) {
    await tab.route(`**${LICENSE_PATH}/**`, (route) => {
      license.requests += 1;
      license.seen();
      outages[outage](route);
    });
  }

  try {
    await tab.goto(`http://localhost:${PORT}/__browser-test__/${entry.model}`);
    const handle = await tab.waitForFunction(
      () => window.__result || window.__error,
      null,
      { timeout: TIMEOUT_MS },
    );
    // window.__error is a string, window.__result an object: the page reports a
    // failure inside the model rather than as a harness timeout.
    const value = await handle.jsonValue();
    if (typeof value === "string") throw new Error(value);
    if (outage) await waitAtMost(licenseRequested, 10_000);
    if (outage && errors.length) throw new Error(`license ${outage}: the page threw ${errors.join("; ")}`);
    return { ...value, licenseRequests: license.requests, hubRequests };
  } catch (error) {
    const detail = await tab.evaluate(() => window.__error).catch(() => null);
    endProgressLine();
    logs.forEach((l) => console.error(l));
    throw new Error(detail ?? error.message);
  } finally {
    await tab.close();
  }
}

// The kept profile is for the models alone. The license client keeps its state
// in localStorage, and each case must start without the last one's, as it did
// when every case had a context of its own.
async function forgetLicenseState() {
  const tab = await context.newPage();
  try {
    await tab.goto(`http://localhost:${PORT}/__browser-test__/`);
    await tab.evaluate(() => { localStorage.clear(); sessionStorage.clear(); });
  } finally {
    await tab.close();
  }
}

let outageCasesRan = 0;
for (const entry of cases) {
  try {
    await forgetLicenseState();
    const baseline = await runPage(entry, context, null);
    // The case owns its own assertion, so the harness stays model-agnostic.
    entry.module.check(baseline.result);
    // The load time is in the line already, measured the same way for every model.
    const shown = { ...baseline.result, loadMs: undefined };
    log(`ok   ${entry.model}  (${baseline.ms} ms in browser, ${baseline.loadMs} ms to load, ${baseline.hubRequests} Hub requests)  ${JSON.stringify(shown).slice(0, 120)}`);

    // A license server that answers 503 or never answers must change neither
    // the output nor the time. Only for the cases that opted in: see the top
    // comment for why this is per runtime, not per model.
    if (entry.module.checksLicense) {
      outageCasesRan += 1;
      const runs = {};
      for (const outage of Object.keys(outages)) {
        const run = await runPage(entry, context, outage);
        entry.module.check(run.result);
        if (!run.licenseRequests) throw new Error(`license ${outage}: the page sent no license request`);
        // The baseline stored the model, so a later page must not fetch it again.
        if (run.hubRequests) throw new Error(`license ${outage}: the page made ${run.hubRequests} Hub requests for a stored model`);
        if (!sameText(run.result, baseline.result)) {
          throw new Error(`license ${outage}: the output changed to ${JSON.stringify(run.result).slice(0, 200)}`);
        }
        runs[outage] = run;
        log(`ok   ${entry.model}  license ${outage}  (${run.ms} ms in browser, ${run.loadMs} ms to load)`);
      }
      if (runs.silent.ms - runs.unavailable.ms > 5000) {
        throw new Error(`license silent: the page took ${runs.silent.ms} ms against ${runs.unavailable.ms} ms`);
      }
    }
  } catch (error) {
    failures.push(`${entry.model}: ${error.message}`);
  }
}

await context.close();
server.close();

// --only narrows the run on purpose; a full run with no outage coverage means
// every checksLicense flag went missing, which must fail rather than pass quietly.
if (!only && cases.length && !outageCasesRan) {
  failures.push("no case exports checksLicense, so the license outage path went untested");
}

endProgressLine();
if (failures.length) {
  console.error(`\n${failures.length} of ${cases.length} browser cases failed:`);
  for (const f of failures) console.error(`  ${f}`);
  process.exit(1);
}
log(`\nall ${cases.length} models ran inference in the browser`);
