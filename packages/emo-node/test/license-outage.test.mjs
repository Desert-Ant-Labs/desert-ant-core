import assert from "node:assert/strict";
import { spawn } from "node:child_process";
import { randomUUID } from "node:crypto";
import fs from "node:fs";
import http from "node:http";
import os from "node:os";
import path from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";
import { after, before, test } from "node:test";

const HERE = path.dirname(fileURLToPath(import.meta.url));
const FIXTURE_DIR = path.join(HERE, "fixtures", "model");
const VECTORS = path.join(HERE, "..", "..", "..", "Tests", "UsageTests", "Resources", "license_vectors.json");
const TEXT = "Pay my bills";
const REPLY_DELAY_MS = 4000;
// A load never waits on the license. A server that answers does so REPLY_DELAY_MS after the grant, so the first
// suggestion comes before that answer; a silent one never answers, so a load that waited would sit out the
// client's 10 s request timeout, and this ceiling, well under it, still catches it on a slow host.
const LOAD_CEILING_MS = 8000;
const CLOSED_PORT = "http://127.0.0.1:9/api/v1";

const tampered = JSON.parse(fs.readFileSync(VECTORS, "utf8")).tokens.find((t) => t.name === "tampered-payload").token;

const json = (status, body, headers = {}) => (res) => {
  res.writeHead(status, { "content-type": "application/json", ...headers });
  res.end(JSON.stringify(body));
};

const modes = {
  silent: null,
  "rate-limited": json(429, { error: "slow_down" }, { "retry-after": "60" }),
  "bad-request": json(400, { error: "invalid_request" }),
  "captive-portal": (res) => {
    res.writeHead(200, { "content-type": "text/html" });
    res.end("<html>captive portal</html>");
  },
  "tampered-token": (res, route) => route === "license"
    ? json(200, { token: tampered, serverTime: new Date().toISOString() })(res)
    : json(503, { error: "retry" })(res),
  "reset-mid-response": (res) => {
    res.writeHead(200, { "content-type": "application/json", "content-length": "200" });
    res.write('{"token":"');
    setTimeout(() => res.socket.destroy(), 20);
  },
};

const seen = Object.fromEntries(Object.keys(modes).map((mode) => [mode, []]));
const answered = Object.fromEntries(Object.keys(modes).map((mode) => [mode, 0]));
const grantAt = {};
const server = http.createServer((req, res) => {
  const [, , mode, , , route] = req.url.split("/");
  res.on("error", () => {});
  req.socket.on("error", () => {});
  req.resume();
  req.on("end", () => {
    if (!(mode in modes)) return json(404, { error: "not_found" })(res);
    seen[mode].push(route);
    if (route === "license") grantAt[mode] ??= performance.now();
    const reply = modes[mode];
    if (!reply) return;
    setTimeout(() => {
      if (res.destroyed) return;
      answered[mode] += 1;
      reply(res, route);
    }, REPLY_DELAY_MS);
  });
});

const child = `
import { appendFileSync } from "node:fs";
const mark = (m) => appendFileSync(process.env.OUTAGE_STAGE_FILE, m + "\\n");
process.on("exit", (c) => mark("exit " + c));
process.on("uncaughtException", (e) => { mark("uncaught " + (e && e.stack)); process.exit(4); });
process.on("unhandledRejection", (e) => { console.error("UNHANDLED_REJECTION " + e); process.exitCode = 3; });
const { Emo } = await import(${JSON.stringify(pathToFileURL(path.join(HERE, "..", "node.js")).href)});
const emo = await Emo.load({ directory: ${JSON.stringify(FIXTURE_DIR)} });
const first = await emo.suggestions(${JSON.stringify(TEXT)}, { limit: 5 });
console.log("READY");
await new Promise((resolve) => process.stdin.once("data", resolve));
mark("go");
// Not destroy(): on Windows that builds process.stderr inside stdin's teardown, which can throw EISDIR, and the
// child then dies with exit 1 and an empty stderr. The parent ends stdin, so pausing is enough to let the child exit.
process.stdin.pause();
const second = await emo.suggestions(${JSON.stringify(TEXT)}, { limit: 5 });
mark("second");
emo.dispose();
mark("disposed");
console.log("RESULT " + JSON.stringify({ first, second }));
`;

const sleep = (ms) => new Promise((resolve) => setTimeout(resolve, ms));

async function until(condition, ms = 15_000) {
  const deadline = performance.now() + ms;
  while (!condition() && performance.now() < deadline) await sleep(50);
}

// The parent says when the child may suggest again and exit, so a slow machine cannot end it before the server has answered.
function runChild(name, endpoint, release, answeredSoFar = () => 0) {
  // The child's steps go to a file, since on Windows a child can die after losing its stderr.
  const stageFile = path.join(os.tmpdir(), `emo-outage-${name}-${randomUUID()}.txt`);
  return new Promise((resolve) => {
    const proc = spawn(process.execPath, ["--input-type=module", "-e", child], {
      env: {
        ...process.env,
        DAL_API_KEY: "",
        DAL_LICENSE_ENDPOINT: endpoint,
        DAL_APP_ID: `ai.desertant.emo.outage.${name}.${randomUUID()}`,
        OUTAGE_STAGE_FILE: stageFile,
      },
    });
    const spawnedAt = performance.now();
    let stdout = "";
    let stderr = "";
    let readyAt;
    let answeredAtReady;
    let goAt;
    let resultAt;
    proc.stdin.on("error", () => {});
    proc.stdout.on("data", (chunk) => {
      stdout += chunk;
      if (!readyAt && stdout.includes("READY")) {
        readyAt = performance.now();
        answeredAtReady = answeredSoFar();
        release().then(() => {
          goAt = performance.now();
          proc.stdin.end("go\n");
        });
      }
      if (!resultAt && stdout.includes("RESULT ")) resultAt = performance.now();
    });
    proc.stderr.on("data", (chunk) => (stderr += chunk));
    const timer = setTimeout(() => proc.kill("SIGKILL"), 60_000);
    proc.on("close", (code, signal) => {
      clearTimeout(timer);
      const closedAt = performance.now();
      const line = stdout.split("\n").find((l) => l.startsWith("RESULT "));
      const at = (t) => (t === undefined ? "never" : `${Math.round(t - spawnedAt)} ms`);
      resolve({
        code,
        signal,
        stdout,
        stderr,
        stages: readStages(stageFile),
        timeline: `ready ${at(readyAt)}, go ${at(goAt)}, result ${at(resultAt)}, closed ${at(closedAt)}`,
        readyAt,
        answeredAtReady,
        result: line ? JSON.parse(line.slice("RESULT ".length)) : null,
        exitAfterMs: resultAt ? performance.now() - resultAt : null,
      });
    });
  });
}

function readStages(file) {
  try {
    return fs.readFileSync(file, "utf8");
  } catch {
    return "(none)";
  } finally {
    fs.rmSync(file, { force: true });
  }
}

// Everything a failed child left behind, so a failure that exits without a word still says where it stopped.
function why(run, mode) {
  return [
    `child (${mode}) exited with code ${run.code}, signal ${run.signal}`,
    `timeline: ${run.timeline}`,
    `stages:\n${run.stages}`,
    mode in seen ? `server: saw ${JSON.stringify(seen[mode])}, answered ${answered[mode]}` : "server: none",
    `stdout:\n${run.stdout || "(empty)"}`,
    `stderr:\n${run.stderr || "(empty)"}`,
  ].join("\n");
}

function assertSameSuggestions(actual, expected, label) {
  assert.deepEqual(actual.map((s) => s.emoji), expected.map((s) => s.emoji), label);
  actual.forEach((s, i) => assert.ok(Math.abs(s.confidence - expected[i].confidence) < 1e-6, `${label}: confidence ${i}`));
}

const FAILURES = [...Object.keys(modes), "dns-failure"];
const runs = {};
before(async () => {
  await new Promise((resolve) => server.listen(0, "127.0.0.1", resolve));
  const endpoint = (mode) => mode === "dns-failure"
    ? "http://license.invalid/api/v1"
    : `http://127.0.0.1:${server.address().port}/m/${mode}/api/v1`;
  const release = (mode) => () => mode === "dns-failure"
    ? sleep(2000)
    : until(() => (modes[mode] ? answered[mode] > 0 : seen[mode].includes("license")));
  runs.baseline = await runChild("baseline", CLOSED_PORT, async () => {});
  const run = (mode) => runChild(mode, endpoint(mode), release(mode), () => answered[mode] ?? 0);
  // On Windows a parent hears that a child exited only once the other children it started at the same time exit too,
  // seconds late: a child that really exits 20ms after its result reads as 4s. One child at a time there, so the
  // exit time is the child's own.
  if (process.platform === "win32") {
    for (const mode of FAILURES) runs[mode] = await run(mode);
  } else {
    const results = await Promise.all(FAILURES.map(run));
    FAILURES.forEach((mode, i) => (runs[mode] = results[i]));
  }
});
after(() => {
  server.closeAllConnections();
  server.close();
});

const skipReason = () => (runs.baseline?.result || process.env.CI ? null : "the native model did not load here");

test("with no license server, the model loads, suggests and exits cleanly", (t) => {
  if (skipReason()) return t.skip(skipReason());
  const run = runs.baseline;
  assert.equal(run.code, 0, why(run, "baseline"));
  assert.ok(run.result, why(run, "baseline"));
  assert.ok(run.result.first.some((s) => ["💰", "💳", "🧾", "🏦", "📄"].includes(s.emoji)),
    `got ${run.result.first.map((s) => s.emoji).join(" ")}`);
});

for (const mode of FAILURES) {
  test(`a license server that fails as ${mode} changes nothing for the model`, (t) => {
    if (skipReason()) return t.skip(skipReason());
    const run = runs[mode];
    assert.equal(run.signal, null, why(run, mode));
    assert.equal(run.code, 0, why(run, mode));
    assert.ok(!run.stderr.includes("UNHANDLED_REJECTION"), why(run, mode));
    assert.ok(run.result, why(run, mode));
    assertSameSuggestions(run.result.first, runs.baseline.result.first, "first suggestion");
    assertSameSuggestions(run.result.second, runs.baseline.result.first, "suggestion after the server's reply");
    assert.ok(run.exitAfterMs < 2000, `the process took ${Math.round(run.exitAfterMs)} ms to exit`);
    if (mode !== "dns-failure") {
      assert.ok(seen[mode].includes("license"), `the ${mode} server saw no grant`);
      assert.equal(run.answeredAtReady, 0, `the first suggestion waited for the ${mode} server's answer`);
      const lag = run.readyAt - grantAt[mode];
      assert.ok(lag < LOAD_CEILING_MS, `the first suggestion came ${Math.round(lag)} ms after the grant reached the server`);
      if (modes[mode]) assert.ok(answered[mode] > 0, `the ${mode} server never answered`);
    }
  });
}
