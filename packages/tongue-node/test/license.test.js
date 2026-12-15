// The license flow through the real base core (dist/core), against a license server on 127.0.0.1.
// Every case runs the package in a child process, so each starts as a new process does.
// The rules themselves (tokens, backoff, batching) are Tests/UsageTests, which also run under wasm.
import { after, before, test } from "node:test";
import assert from "node:assert/strict";
import { spawn } from "node:child_process";
import { mkdirSync, mkdtempSync, readFileSync, rmSync, statSync, writeFileSync } from "node:fs";
import http from "node:http";
import { tmpdir } from "node:os";
import { join } from "node:path";

const repo = new URL("../../../", import.meta.url);
const entry = new URL("../dist/index.js", import.meta.url).href;
const sdkVersion = readFileSync(new URL("VERSION", repo), "utf8").trim();
const modelVersion = /revision = "([^"]+)"/.exec(readFileSync(new URL("Sources/Tongue/Catalog.swift", repo), "utf8"))[1];
const UUID = /^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$/;
const API_KEY = "dal_test_key";
const SECRET = "0123456789abcdef0123456789abcdef";
const APP_ID = "ai.desertant.tongue.license-test";
const TEXT = "kann ich das haben";
const DEAD_ENDPOINT = "http://127.0.0.1:9/api/v1";
const REPLY_DELAY_MS = 300;

// `mise run build:wasm-stub` stages an empty .wasm where there is no wasm toolchain. Nothing here can run against it.
const wasm = new URL("../dist/core/TongueWeb.wasm", import.meta.url);
const built = statSync(wasm, { throwIfNoEntry: false })?.size > 0;
if (!built && process.env.DAL_REQUIRE_WASM_CORE) {
  throw new Error("dist/core holds no real base core, and DAL_REQUIRE_WASM_CORE is set. Run `mise run build:wasm tongue` first.");
}
if (!built) {
  console.warn("\nSKIPPED: the license tests need the real base core. dist/core holds none (or the CI stub).");
  console.warn("         Run `mise run build:wasm tongue`, then `npm test` again.\n");
}
const core = built ? {} : { skip: "no real base core in dist/core: run `mise run build:wasm tongue`" };

const seen = {};
const answered = {};
const server = http.createServer((req, res) => {
  const [, run, mode, ...rest] = req.url.split("/");
  let body = "";
  req.on("data", (chunk) => (body += chunk));
  req.on("end", () => {
    (seen[run] ??= []).push({ path: `/${rest.join("/")}`, headers: req.headers, body: JSON.parse(body) });
    if (mode === "silent") return;
    setTimeout(() => {
      if (res.destroyed) return;
      answered[run] = (answered[run] ?? 0) + 1;
      res.writeHead(503, { "content-type": "application/json", "retry-after": "3600" });
      res.end(JSON.stringify({ error: "retry" }));
    }, REPLY_DELAY_MS);
  });
});

let directory;
let runs = 0;
before(async () => {
  directory = mkdtempSync(join(tmpdir(), "tongue-license-"));
  await new Promise((resolve) => server.listen(0, "127.0.0.1", resolve));
});
after(() => {
  server.closeAllConnections();
  server.close();
  rmSync(directory, { recursive: true, force: true });
});

const prelude = `
process.on("unhandledRejection", (error) => { console.error("UNHANDLED_REJECTION " + error); process.exitCode = 3; });
const say = (value) => console.log("RESULT " + JSON.stringify(value));
const logged = [];
const { Tongue, DesertAnt } = await import(${JSON.stringify(entry)});
DesertAnt.logger = (level, source, message) => logged.push({ level, source, message });
`;

// Runs `body` in a new process. `onResult` runs when the child prints its result, while it may still be alive.
function child(body, { mode = "retry", endpoint, state, onResult } = {}) {
  const run = `run${++runs}`;
  const stateDir = state ?? join(directory, run);
  return new Promise((resolve) => {
    const proc = spawn(process.execPath, ["--input-type=module", "-e", prelude + body], {
      env: {
        ...process.env,
        DAL_API_KEY: "",
        DAL_APP_ID: APP_ID,
        DAL_STATE_DIR: stateDir,
        DAL_LICENSE_ENDPOINT: endpoint ?? `http://127.0.0.1:${server.address().port}/${run}/${mode}/api/v1`,
      },
    });
    let stdout = "";
    let stderr = "";
    let told = false;
    const result = () => {
      const line = stdout.split("\n").find((one) => one.startsWith("RESULT "));
      return line ? JSON.parse(line.slice("RESULT ".length)) : null;
    };
    proc.stdout.on("data", (chunk) => {
      stdout += chunk;
      if (!told && onResult && result()) {
        told = true;
        onResult({ run, proc });
      }
    });
    proc.stderr.on("data", (chunk) => (stderr += chunk));
    const timer = setTimeout(() => proc.kill("SIGKILL"), 30_000);
    proc.on("close", (code, signal) => {
      clearTimeout(timer);
      resolve({ run, code, signal, stderr, result: result(), requests: seen[run] ?? [], answered: answered[run] ?? 0, stateDir });
    });
  });
}

function assertClean(ran) {
  assert.equal(ran.code, 0, ran.stderr);
  assert.ok(!ran.stderr.includes("UNHANDLED_REJECTION"), ran.stderr);
  assert.ok(ran.result, `no result:\n${ran.stderr}`);
}

test("a load sends one license request with the configured key, and flushLicenses waits for its answer", core, async () => {
  const ran = await child(`
    DesertAnt.configure({ apiKey: ${JSON.stringify(API_KEY)} });
    const tongue = await Tongue.load();
    await Tongue.load();
    const detection = tongue.detect(${JSON.stringify(TEXT)});
    const flushed = await tongue.flushLicenses();
    say({ language: detection.language, thenable: typeof detection.then, flushed });
    process.exit(0);
  `);
  assertClean(ran);
  assert.equal(ran.result.language, "de");
  assert.equal(ran.result.thenable, "undefined");
  assert.deepEqual(ran.requests.map((request) => request.path), ["/api/v1/license"]);
  assert.equal(ran.answered, 1, "flushLicenses resolved before the license request was answered");
  const [{ headers, body }] = ran.requests;
  assert.equal(headers.authorization, undefined);
  assert.match(body.installId, UUID);
  assert.deepEqual(body, {
    installId: body.installId,
    model: "tongue",
    modelVersion,
    sdk: { name: "desert-ant-core", version: sdkVersion },
    platform: "server",
    app: { id: APP_ID },
    key: API_KEY,
  });
});

test("a license server that is down or never answers does not break or delay a detection", core, async () => {
  const body = `
    const started = performance.now();
    const tongue = await Tongue.load();
    const detection = tongue.detect(${JSON.stringify(TEXT)}, { deviceId: "device-1" });
    say({ language: detection.language, ms: performance.now() - started });
  `;
  const down = await child(body, { endpoint: DEAD_ENDPOINT });
  assertClean(down);
  assert.equal(down.result.language, "de");
  assert.ok(down.result.ms < 1000, `the first detection took ${down.result.ms} ms`);

  // The request stays open for the client's whole timeout, so the child is ended once the server has seen it.
  let unanswered = null;
  const silent = await child(body, {
    mode: "silent",
    onResult: async ({ run, proc }) => {
      const deadline = Date.now() + 10_000;
      while (!seen[run]?.length && Date.now() < deadline) await new Promise((resolve) => setTimeout(resolve, 20));
      unanswered = seen[run]?.length ?? 0;
      proc.kill();
    },
  });
  assert.ok(silent.result, `no result:\n${silent.stderr}`);
  assert.equal(silent.result.language, "de");
  assert.ok(silent.result.ms < 1000, `the first detection took ${silent.result.ms} ms`);
  assert.ok(unanswered > 0, "the silent server saw no license request");
  assert.ok(!silent.stderr.includes("UNHANDLED_REJECTION"), silent.stderr);
});

test("a core that cannot start fails the load, and a later load starts it", core, async () => {
  const ran = await child(`
    const real = globalThis.WebAssembly;
    globalThis.WebAssembly = undefined;
    const failed = await Tongue.load().then(() => null, (error) => String(error));
    globalThis.WebAssembly = real;
    const tongue = await Tongue.load();
    say({ failed, language: tongue.detect(${JSON.stringify(TEXT)}).language });
    await tongue.flushLicenses();
    process.exit(0);
  `);
  assertClean(ran);
  assert.match(ran.result.failed, /TongueWeb\.wasm/);
  assert.equal(ran.result.language, "de");
  assert.equal(ran.requests.length, 1, JSON.stringify(ran.requests));
});

test("thousands of devices in one synchronous stretch, then a flush, do not stop the process", core, async () => {
  const ran = await child(`
    DesertAnt.configure({ apiKey: ${JSON.stringify(API_KEY)}, deviceIdSecret: ${JSON.stringify(SECRET)} });
    const tongue = await Tongue.load();
    await tongue.flushLicenses();
    for (let index = 0; index < 5000; index += 1) tongue.detect(${JSON.stringify(TEXT)}, { deviceId: "device-" + index });
    const flushed = await tongue.flushLicenses();
    say({ flushed });
    process.exit(0);
  `);
  assertClean(ran);
  assert.equal(typeof ran.result.flushed, "boolean");
  const asked = new Set(ran.requests
    .flatMap((request) => (request.path === "/api/v1/licenses" ? request.body.items : []))
    .map((item) => item.installId));
  // The test server grants nothing, so the core stops after its first batch.
  assert.ok(asked.size > 1, `asked for ${asked.size} devices`);
});

test("on a server with a deviceIdSecret, a detection with a deviceId asks for that device", core, async () => {
  const configure = `DesertAnt.configure({ apiKey: ${JSON.stringify(API_KEY)}, deviceIdSecret: ${JSON.stringify(SECRET)} });`;
  const early = `
    ${configure}
    const tongue = await Tongue.load();
    tongue.detect(${JSON.stringify(TEXT)}, { deviceId: "device-1" });
    tongue.detect(${JSON.stringify(TEXT)}, { deviceId: "device-1" });
    tongue.detect(${JSON.stringify(TEXT)}, { topK: 1, deviceId: () => "device-2" });
    await tongue.flushLicenses();
    say({});
    process.exit(0);
  `;
  const late = `
    ${configure}
    const tongue = await Tongue.load();
    await tongue.flushLicenses();
    tongue.detect(${JSON.stringify(TEXT)}, { deviceId: "device-1" });
    await tongue.flushLicenses();
    say({});
    process.exit(0);
  `;
  const devices = (ran) => [...new Set(ran.requests
    .flatMap((request) => (request.path === "/api/v1/licenses" ? request.body.items : [request.body]))
    .map((item) => item.installId))];
  const first = await child(early);
  assertClean(first);
  const ids = devices(first);
  assert.equal(ids.length, 2, JSON.stringify(first.requests.map((request) => request.body)));
  for (const id of ids) assert.match(id, UUID);
  for (const request of first.requests) {
    assert.equal(request.body.key, API_KEY);
    assert.equal(request.body.platform, "server");
    for (const item of request.body.items ?? [request.body]) assert.equal(item.model, "tongue");
  }
  // Another process, with no state in common, gives a device the same id: it comes from the device id.
  const second = await child(late);
  assertClean(second);
  assert.equal(devices(second).length, 1, JSON.stringify(second.requests.map((request) => request.body)));
  assert.ok(ids.includes(devices(second)[0]), "device-1 got another id in another process");
});

test("a restart is the same install, from the state file", core, async () => {
  const body = `
    const tongue = await Tongue.load();
    await tongue.flushLicenses();
    say({});
    process.exit(0);
  `;
  const first = await child(body);
  assertClean(first);
  const installId = first.requests[0].body.installId;
  assert.match(installId, UUID);
  assert.equal(JSON.parse(readFileSync(join(first.stateDir, "core.json"), "utf8"))["ai.desertant.usage.deviceId"], installId);
  const second = await child(body, { state: first.stateDir });
  assertClean(second);
  assert.equal(second.requests[0].body.installId, installId);
});

test("an install that @desert-ant-labs/tongue 6.0.0 made keeps its install id", core, async () => {
  const state = join(directory, "from-6.0.0");
  const installId = "0b0e7f5c-6a0f-4c57-9d5c-0f2c5a6e1d11";
  mkdirSync(state, { recursive: true });
  writeFileSync(join(state, "tongue.json"), JSON.stringify({ "ai.desertant.usage.deviceId": installId }));
  const ran = await child(`
    const tongue = await Tongue.load();
    await tongue.flushLicenses();
    say({});
    process.exit(0);
  `, { state });
  assertClean(ran);
  assert.equal(ran.requests[0].body.installId, installId);
});
