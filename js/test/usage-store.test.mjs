// The file a wasm core on Node keeps its install id and licenses in (nodeUsageStore in src/usage-store.js).
import { afterEach, beforeEach, test } from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { spawn } from "node:child_process";
import { nodeUsageStore } from "../usage-store.js";
import { usageStoreIo } from "../src/usage-store.js";

const INSTALL_ID = "ai.desertant.usage.deviceId";
const VARIABLES = ["DAL_STATE_DIR", "XDG_CONFIG_HOME", "APPDATA", "HOME", "USERPROFILE"];
const environment = Object.fromEntries(VARIABLES.map((name) => [name, process.env[name]]));

let root;
let logged;
beforeEach(() => {
  root = fs.mkdtempSync(path.join(os.tmpdir(), "dal-usage-store-"));
  logged = [];
  globalThis.__dalLog = (level, source, message) => logged.push({ level, source, message });
  for (const name of VARIABLES) delete process.env[name];
  process.env.DAL_STATE_DIR = root;
});
const io = { ...usageStoreIo };
afterEach(() => {
  Object.assign(usageStoreIo, io);
  delete globalThis.__dalUsageStore;
  delete globalThis.__dalLog;
  for (const name of VARIABLES) {
    if (environment[name] === undefined) delete process.env[name];
    else process.env[name] = environment[name];
  }
  fs.chmodSync(root, 0o700);
  fs.rmSync(root, { recursive: true, force: true });
});

// A second process on the same host: a new store over the same folder.
async function open() {
  delete globalThis.__dalUsageStore;
  await nodeUsageStore();
  return globalThis.__dalUsageStore;
}

const stored = (directory = root) => JSON.parse(fs.readFileSync(path.join(directory, "core.json"), "utf8"));

test("a value outlives the process, and each key keeps the others", async () => {
  const first = await open();
  assert.equal(first.getItem(INSTALL_ID), null);
  first.setItem(INSTALL_ID, "id-1");
  first.setItem("ai.desertant.license.key", "{}");
  const second = await open();
  assert.equal(second.getItem(INSTALL_ID), "id-1");
  second.setItem("other", "kept");
  assert.equal(first.getItem("other"), "kept");
  assert.deepEqual(stored(), { [INSTALL_ID]: "id-1", "ai.desertant.license.key": "{}", other: "kept" });
});

test("a write leaves one whole file, readable by its owner only, and no temporary", async () => {
  const store = await open();
  store.setItem("license", "one");
  store.setItem("license", "two");
  assert.deepEqual(fs.readdirSync(root), ["core.json"]);
  assert.deepEqual(stored(), { license: "two" });
  if (process.platform !== "win32") assert.equal(fs.statSync(path.join(root, "core.json")).mode & 0o777, 0o600);
});

test("the folder follows DAL_STATE_DIR, then XDG_CONFIG_HOME, then the home folder", async () => {
  delete process.env.DAL_STATE_DIR;
  process.env.XDG_CONFIG_HOME = path.join(root, "xdg");
  (await open()).setItem(INSTALL_ID, "xdg");
  assert.deepEqual(stored(path.join(root, "xdg", "desert-ant")), { [INSTALL_ID]: "xdg" });

  delete process.env.XDG_CONFIG_HOME;
  process.env.HOME = process.env.USERPROFILE = path.join(root, "home");
  (await open()).setItem(INSTALL_ID, "home");
  assert.deepEqual(stored(path.join(root, "home", ".config", "desert-ant")), { [INSTALL_ID]: "home" });
});

test("an install that has the old tongue.json keeps its install id, and nothing else from it", async () => {
  fs.writeFileSync(path.join(root, "tongue.json"), JSON.stringify({ [INSTALL_ID]: "old-id", "ai.desertant.tongue.license.key": "{}" }));
  const store = await open();
  assert.equal(store.getItem(INSTALL_ID), "old-id");
  assert.equal(store.getItem("ai.desertant.tongue.license.key"), null);
  store.setItem(INSTALL_ID, "new-id");
  assert.equal(store.getItem(INSTALL_ID), "new-id");
});

test("a file that does not parse reads as empty and is replaced by the next write", async () => {
  fs.writeFileSync(path.join(root, "core.json"), '{"ai.desertant');
  const store = await open();
  assert.equal(store.getItem(INSTALL_ID), null);
  store.setItem(INSTALL_ID, "id-1");
  assert.deepEqual(stored(), { [INSTALL_ID]: "id-1" });
  assert.deepEqual(logged, []);
});

test("a folder that cannot be written keeps the values in memory, with one warning", { skip: process.platform === "win32" || process.getuid?.() === 0 }, async () => {
  fs.chmodSync(root, 0o500);
  const store = await open();
  store.setItem(INSTALL_ID, "id-1");
  store.setItem("other", "value");
  assert.equal(store.getItem(INSTALL_ID), "id-1");
  assert.equal(store.getItem("other"), "value");
  assert.deepEqual(fs.readdirSync(root), []);
  assert.equal(logged.length, 1, JSON.stringify(logged));
  assert.equal(logged[0].level, "warning");
  assert.match(logged[0].message, /core\.json cannot be written/);
});

test("a state folder that is a file keeps the values in memory, with one warning", async () => {
  const blocked = path.join(root, "not-a-folder");
  fs.writeFileSync(blocked, "");
  process.env.DAL_STATE_DIR = blocked;
  const store = await open();
  store.setItem(INSTALL_ID, "id-1");
  assert.equal(store.getItem(INSTALL_ID), "id-1");
  assert.equal(logged.length, 1, JSON.stringify(logged));
  assert.equal(logged[0].level, "warning");
});

test("a key that names an inherited property reads as unset", async () => {
  const store = await open();
  assert.equal(store.getItem("constructor"), null);
});

test("processes that start together end with one install id", async () => {
  const script = `
    const { nodeUsageStore } = await import(${JSON.stringify(new URL("../usage-store.js", import.meta.url).href)});
    await nodeUsageStore();
    const store = globalThis.__dalUsageStore;
    if (store.getItem(${JSON.stringify(INSTALL_ID)}) === null) store.setItem(${JSON.stringify(INSTALL_ID)}, "id-" + process.pid);
    console.log(store.getItem(${JSON.stringify(INSTALL_ID)}));
  `;
  const ids = await Promise.all(Array.from({ length: 8 }, () => new Promise((resolve, reject) => {
    const child = spawn(process.execPath, ["--input-type=module", "-e", script], { env: process.env });
    let out = "";
    child.stdout.on("data", (chunk) => (out += chunk));
    child.on("error", reject);
    child.on("close", () => resolve(out.trim()));
  })));
  assert.equal(new Set(ids).size, 1, JSON.stringify(ids));
  assert.equal(stored()[INSTALL_ID], ids[0]);
  assert.deepEqual(fs.readdirSync(root), ["core.json"]);
});

test("a lock and a temporary file that a dead process left are removed", async () => {
  const old = new Date(Date.now() - 60 * 1000);
  for (const name of ["core.json.lock", "core.json.123.abc.tmp"]) {
    fs.writeFileSync(path.join(root, name), "");
    fs.utimesSync(path.join(root, name), old, old);
  }
  const store = await open();
  store.setItem(INSTALL_ID, "id-1");
  assert.deepEqual(fs.readdirSync(root), ["core.json"]);
  assert.deepEqual(logged, []);
});

test("a write that cannot get the lock in time goes ahead with one warning, and leaves the lock", async () => {
  // A lock another process holds: new, so it is not taken for a dead process's.
  fs.writeFileSync(path.join(root, "core.json.lock"), "");
  const store = await open();
  const started = Date.now();
  store.setItem("a", "1");
  assert.ok(Date.now() - started >= 900, "the write waits for the lock first");
  store.setItem("b", "2");
  assert.deepEqual(stored(), { a: "1", b: "2" });
  assert.deepEqual(fs.readdirSync(root).sort(), ["core.json", "core.json.lock"]);
  assert.equal(logged.length, 1, JSON.stringify(logged));
  assert.equal(logged[0].level, "warning");
  assert.match(logged[0].message, /without its lock/);
});

test("a store the host set is left alone", async () => {
  const own = { getItem: () => "host", setItem() {} };
  globalThis.__dalUsageStore = own;
  await nodeUsageStore();
  assert.equal(globalThis.__dalUsageStore, own);
  assert.deepEqual(fs.readdirSync(root), []);
});

// Fails the first `times` calls of usageStoreIo[name] with `code`, then runs the real one.
function failing(name, code, times) {
  const calls = { count: 0 };
  const real = name === "renameSync" ? fs.renameSync : (file) => fs.readFileSync(file, "utf8");
  usageStoreIo[name] = (...args) => {
    if (++calls.count <= times) throw Object.assign(new Error(`${code}: busy`), { code });
    return real(...args);
  };
  return calls;
}

test("on Windows a refused rename and a refused read are tried again until they work", async () => {
  usageStoreIo.windows = true;
  const store = await open();
  store.setItem("a", "1");
  for (const code of ["EPERM", "EACCES", "EBUSY"]) {
    const rename = failing("renameSync", code, 3);
    store.setItem("b", code);
    assert.equal(rename.count, 4, code);
    const read = failing("readFileSync", code, 3);
    assert.equal(store.getItem("a"), "1", code);
    assert.equal(read.count, 4, code);
    usageStoreIo.readFileSync = null;
  }
  assert.deepEqual(stored(), { a: "1", b: "EBUSY" });
  assert.deepEqual(logged, []);
});

test("a read that stays refused stops the write, which keeps the other values in the file", async () => {
  Object.assign(usageStoreIo, { windows: true, transientMs: 60 });
  const store = await open();
  store.setItem("a", "1");
  failing("readFileSync", "EBUSY", Infinity);
  store.setItem("b", "2");
  usageStoreIo.readFileSync = null;
  assert.deepEqual(stored(), { a: "1" });
  assert.equal(store.getItem("b"), "2", "the value stays in memory");
  assert.equal(logged.length, 1, JSON.stringify(logged));
  assert.match(logged[0].message, /kept in memory/);
  assert.deepEqual(fs.readdirSync(root), ["core.json"]);
});

test("off Windows, and on Windows for other errors, nothing is tried again", async () => {
  for (const [windows, code] of [[false, "EPERM"], [true, "EIO"]]) {
    usageStoreIo.windows = windows;
    const store = await open();
    const rename = failing("renameSync", code, 1);
    store.setItem(`key-${code}`, "1");
    assert.equal(rename.count, 1, code);
    usageStoreIo.renameSync = null;
  }
  assert.equal(logged.length, 2, JSON.stringify(logged));
  assert.equal(fs.existsSync(path.join(root, "core.json")), false);
});
