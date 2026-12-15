// fetchVerified against a real HTTP server: a body that stops mid-file fails with the stall's message and leaves no
// partial file in OPFS; a body that is slow but steady loads; a caller's abort stops it with the caller's reason.
import { test, before, after } from "node:test";
import assert from "node:assert/strict";
import { createServer } from "node:http";
import { createHash } from "node:crypto";
import { fetchVerified, finishInstall, Stop } from "../src/cache.js";
import { AntError } from "../src/errors.js";

const SIZE = 64 << 10;
const body = new Uint8Array(SIZE).map((_, i) => (i * 7) & 255);
const pin = { sha256: createHash("sha256").update(body).digest("hex"), size: SIZE };
const PIECE = 4096;

let server, base;
const open = new Set();
before(async () => {
  server = createServer((req, res) => {
    open.add(res);
    res.on("close", () => open.delete(res));
    const path = new URL(req.url, "http://x").pathname;
    if (path === "/silent-headers") return; // never answers
    res.writeHead(200, { "content-length": SIZE });
    let at = 0;
    const send = () => { res.write(body.subarray(at, at + PIECE)); at += PIECE; };
    if (path === "/stall") { send(); send(); return; } // 8192 bytes, then nothing, connection held open
    if (path === "/steady") {
      // A piece every 150ms: 2.4s in all, longer than the 1s stall window, never quiet for 1s.
      const t = setInterval(() => { send(); if (at >= SIZE) { clearInterval(t); res.end(); } }, 150);
      res.on("close", () => clearInterval(t));
      return;
    }
    res.end(body);
  }).listen(0, "127.0.0.1");
  await new Promise((r) => server.once("listening", r));
  base = `http://127.0.0.1:${server.address().port}`;
});
after(() => { for (const r of open) r.destroy(); server.close(); });

/// OPFS's model directory in memory, with synchronous access handles as the worker uses them.
function opfs() {
  const files = new Map(), handles = new Set();
  const fileHandle = (n) => ({
    async createSyncAccessHandle() {
      const h = {
        truncate(n2) { files.set(n, (files.get(n) ?? new Uint8Array()).slice(0, n2)); },
        write(b, { at }) { const f = files.get(n); const g = new Uint8Array(Math.max(f.length, at + b.length)); g.set(f); g.set(b, at); files.set(n, g); },
        read() { return 0; }, getSize() { return files.get(n).length; }, flush() {}, close() { handles.delete(h); },
      };
      handles.add(h);
      return h;
    },
  });
  const d = {
    keys: () => files.keys(),
    async getFileHandle(n, o) { if (!files.has(n)) { if (!o?.create) throw new DOMException("missing", "NotFoundError"); files.set(n, new Uint8Array()); } return fileHandle(n); },
    async removeEntry(n) { if (!files.delete(n)) throw new DOMException("missing", "NotFoundError"); },
  };
  return { files, handles, storage: { getDirectory: async () => ({ getDirectoryHandle: async () => d }), estimate: async () => ({ quota: 1e9, usage: 0 }) } };
}

function withOpfs(t) {
  const nav = Object.getOwnPropertyDescriptor(globalThis, "navigator");
  t.after(() => Object.defineProperty(globalThis, "navigator", nav));
  const fs = opfs();
  Object.defineProperty(globalThis, "navigator", { value: { storage: fs.storage }, configurable: true, writable: true });
  return fs;
}

const into = () => { const buf = new Uint8Array(SIZE); return { buf, sink: (b, o) => buf.set(b, o) }; };

test("a body that goes quiet mid-file fails with where it stalled, and its partial file is gone", async (t) => {
  const fs = withOpfs(t);
  const { sink } = into();
  const t0 = Date.now();
  await assert.rejects(fetchVerified(`${base}/stall`, pin, sink, () => {}, { stallSeconds: 1 }), (e) => {
    assert.ok(e instanceof AntError);
    assert.equal(e.code, "network");
    assert.equal(e.message, `fetching ${base}/stall stalled at 8192 of ${SIZE} bytes for 1s`);
    return true;
  });
  const took = Date.now() - t0;
  assert.ok(took >= 900 && took < 5000, `failed after ${took}ms`);
  assert.equal(fs.files.size, 0, "no partial file and no .ok left in OPFS");
  assert.equal(fs.handles.size, 0, "the access handle is closed");
});

test("a server that never sends its headers fails at 0 bytes", async () => {
  const { sink } = into();
  await assert.rejects(fetchVerified(`${base}/silent-headers`, pin, sink, () => {}, { cache: false, stallSeconds: 0.5 }),
    { code: "network", message: `fetching ${base}/silent-headers stalled at 0 of ${SIZE} bytes for 0.5s` });
});

test("a slow but steady body loads and is cached", async (t) => {
  const fs = withOpfs(t);
  const { buf, sink } = into();
  const t0 = Date.now();
  assert.equal(await fetchVerified(`${base}/steady`, pin, sink, () => {}, { stallSeconds: 1 }), "network");
  assert.ok(Date.now() - t0 > 1500, "slower in all than the stall window");
  assert.deepEqual(buf, body);
  assert.ok(fs.files.has(pin.sha256 + ".ok"));
  assert.equal(fs.handles.size, 0);
});

test("the caller's abort stops a download with the caller's reason and releases its partial file", async (t) => {
  const fs = withOpfs(t);
  const { sink } = into();
  const stop = new Stop();
  const why = new AntError("network", "the load's deadline passed");
  setTimeout(() => stop.stop(why), 300);
  await assert.rejects(fetchVerified(`${base}/stall`, pin, sink, () => {}, { stop, stallSeconds: 30 }), (e) => e === why);
  assert.equal(fs.files.size, 0);
  assert.equal(fs.handles.size, 0);
});

test("a whole body still loads at the defaults", async () => {
  const { buf, sink } = into();
  assert.equal(await fetchVerified(`${base}/whole`, pin, sink, () => {}, { cache: false }), "network");
  assert.deepEqual(buf, body);
});

test("a load's limits: its own, else the page's DesertAnt.setDownloadLimits, else the runtime's defaults", async (t) => {
  const { downloadLimits } = await import("../src/bound.js");
  t.after(() => { delete globalThis.__dalStallSeconds; delete globalThis.__dalFetchSeconds; });
  // Set nowhere: no keys at all, so the worker's defaults apply and the options carry no undefined.
  assert.deepEqual(Object.keys(downloadLimits({})), []);
  globalThis.__dalStallSeconds = 60; globalThis.__dalFetchSeconds = Infinity;
  assert.deepEqual(downloadLimits({}), { stallSeconds: 60, fetchSeconds: Infinity });
  assert.deepEqual(downloadLimits({ stallSeconds: 5 }), { stallSeconds: 5, fetchSeconds: Infinity });
});

test("an upgrade waits for the full cache and keeps shared weights and newer revisions", async (t) => {
  const { files } = withOpfs(t);
  const old = "a".repeat(64), shared = "b".repeat(64), newer = "c".repeat(64);
  const model = { revision: "v0.10.0", repo: "desert-ant-labs/eye", files: { weights: pin } };
  const catalog = { eye: model, face: { files: {}, variants: { detector: { weights: { sha256: shared } } } } };
  for (const hash of [old, shared, newer]) {
    files.set(hash, body);
    files.set(hash + ".ok", body);
    files.set("eye.default." + (hash === newer ? "v0.11.0." : "v0.9.0.") + hash, body);
  }
  files.set(pin.sha256, body);
  await finishInstall(catalog, "eye", null, model.files);
  assert.ok(files.has(old));
  files.set(pin.sha256 + ".ok", body);
  await finishInstall(catalog, "eye", null, model.files);
  assert.ok(!files.has(old) && !files.has(old + ".ok"));
  for (const hash of [shared, newer, pin.sha256]) assert.ok(files.has(hash) && files.has(hash + ".ok"));
});

test("7.0 retires the 6.x manifest files and Voz cache only after a complete install", async (t) => {
  const { files, storage } = withOpfs(t);
  const old = await storage.getDirectory();
  const removed = [];
  const manifest = "DAL1\nR\tweb/voice.bin\nF\tweb/voice.bin\t1\tabc";
  const meta = {
    getFileHandle: async () => ({ getFile: async () => ({ text: async () => manifest }) }),
    removeEntry: async name => removed.push(name),
  };
  const root = {
    getDirectoryHandle: async name => {
      if (name === "web") return { removeEntry: async file => removed.push(file) };
      assert.equal(name, ".dal-meta");
      return meta;
    },
    removeEntry: async name => removed.push(name),
  };
  const base = {
    keys: () => ["v0.5.0", "v0.8.0", "main"],
    getDirectoryHandle: async tag => { assert.equal(tag, "v0.5.0"); return root; },
    removeEntry: async tag => removed.push(tag),
  };
  const folder = (key, child) => ({ getDirectoryHandle: async name => {
    if (name === key) return child;
    throw new Error("unexpected directory");
  } });
  const legacy = folder("desert-ant-models", folder("desert-ant-labs", folder("voz", base)));
  storage.getDirectory = async () => ({
    getDirectoryHandle: name => (name === "desert-ant" ? old : legacy).getDirectoryHandle(name),
  });
  const original = Object.getOwnPropertyDescriptor(globalThis, "caches");
  t.after(() => {
    if (original) Object.defineProperty(globalThis, "caches", original);
    else delete globalThis.caches;
  });
  Object.defineProperty(globalThis, "caches", { configurable: true, value: {
    keys: async () => ["desert-ant-voz-v0.5.0", "desert-ant-voz-v0.8.0", "app"],
    delete: async key => removed.push(key),
  } });
  const voz = { repo: "desert-ant-labs/voz", revision: "v0.7.0", files: { weights: pin } };
  await finishInstall({ voz }, "voz", null, voz.files);
  assert.deepEqual(removed, []);
  files.set(pin.sha256, body);
  files.set(pin.sha256 + ".ok", body);
  await finishInstall({ voz }, "voz", null, voz.files);
  assert.deepEqual(removed, ["desert-ant-voz-v0.5.0", "voice.bin", "web", "manifest", ".dal-meta", "v0.5.0"]);
});

test("an upgrade removes the previous Clips hash without an ownership marker", async (t) => {
  const { files } = withOpfs(t);
  const old = "756373f1f29cdd140e08a7d2e8d9dd9f29fd09eb9dadf299f65de69eafff7899";
  const unrelated = "a".repeat(64);
  const clips = { revision: "v0.2.1", repo: "desert-ant-labs/clips", files: { weights: pin } };
  for (const hash of [old, unrelated]) {
    files.set(hash, body);
    files.set(hash + ".ok", body);
  }
  await finishInstall({ clips }, "clips", null, clips.files);
  assert.ok(files.has(old) && files.has(old + ".ok"));
  files.set(pin.sha256, body);
  files.set(pin.sha256 + ".ok", body);
  await finishInstall({ clips }, "clips", null, clips.files);
  assert.ok(!files.has(old) && !files.has(old + ".ok"));
  for (const hash of [unrelated, pin.sha256]) assert.ok(files.has(hash) && files.has(hash + ".ok"));
});
