// Model files: fetched once, checked against their sha256 pin as they stream, kept in the origin private file system
// (OPFS) under their hash, read from there on later loads. Runs in a dedicated worker, which has OPFS's synchronous
// access handles. Without OPFS, or past the storage quota, files are fetched every load and still checked.
import { Sha256 } from "./sha256.js";
import { AntError } from "./errors.js";

const DIR = "desert-ant";
const CHUNK = 4 << 20;

async function dir() {
  try { return await (await navigator.storage.getDirectory()).getDirectoryHandle(DIR, { create: true }); } catch { return null; }
}

/// Bytes of the cached file `sha256` through `sink(bytes, offset)`, or false when it isn't cached.
async function readCached(d, sha256, size, sink, progress) {
  try {
    await d.getFileHandle(sha256 + ".ok");
    const h = await (await d.getFileHandle(sha256)).createSyncAccessHandle();
    try {
      if (h.getSize() !== size) return false;
      const buf = new Uint8Array(Math.min(CHUNK, size));
      for (let at = 0; at < size;) {
        const n = h.read(buf.subarray(0, Math.min(buf.length, size - at)), { at });
        if (n <= 0) return false;
        sink(buf.subarray(0, n), at); at += n; progress(at);
      }
      return true;
    } finally { h.close(); }
  } catch { return false; }
}

/// How long a download may go without a byte before it fails, and how long a load's downloads may take in all.
export const STALL_SECONDS = 30, FETCH_SECONDS = 1800;

/// Stops downloads with a reason of its own: AbortSignal's `reason` and `abort(reason)` start at Chrome 98, after the
/// oldest browser this package runs in.
export class Stop {
  reason = null;
  #fns = new Set();
  stop(reason) { if (this.reason) return; this.reason = reason; for (const f of this.#fns) f(reason); }
  on(f) { this.#fns.add(f); return () => this.#fns.delete(f); }
}

/// Fetch `url` (expecting `size` bytes hashing to `sha256`) into `sink(bytes, offset)`, from OPFS when it holds the file.
/// `progress(bytes)` as they arrive. Returns where the bytes came from: "cache" or "network".
/// `hfToken` goes to Hugging Face URLs only, for a repo that needs one. The download fails with AntError("network") when
/// `stallSeconds` pass without a byte (headers included), and with `stop`'s reason when the caller stops it; either way
/// the partial file in OPFS is gone before the promise rejects.
export async function fetchVerified(url, { sha256, size }, sink, progress = () => {},
  { cache = true, hfToken, stop = new Stop(), stallSeconds = STALL_SECONDS } = {}) {
  if (stop.reason) throw stop.reason;
  const d = cache ? await dir() : null;
  if (d && await readCached(d, sha256, size, sink, progress)) return "cache";
  let at = 0, idle = null, why = null, fail;
  const ac = new AbortController();
  // A fetch or a read rejects with the reason it stopped for, however the browser words its AbortError.
  const halted = new Promise((_, no) => { fail = no; });
  halted.catch(() => {});
  const halt = (e) => { if (why) return; why = e; ac.abort(); fail(e); };
  const off = stop.on(halt);
  if (stop.reason) halt(stop.reason);
  const quiet = () => {
    clearTimeout(idle);
    if (!Number.isFinite(stallSeconds)) return;
    idle = setTimeout(() => halt(new AntError("network", `fetching ${url} stalled at ${at} of ${size} bytes for ${stallSeconds}s`)),
      stallSeconds * 1000);
  };
  const until = (p) => Promise.race([p, halted]);
  let out = null, reader = null;
  try {
    quiet();
    let r;
    const headers = hfToken && url.startsWith("https://huggingface.co/") ? { Authorization: `Bearer ${hfToken}` } : undefined;
    try { r = await until(fetch(url, { signal: ac.signal, ...(headers && { headers }) })); } catch (e) {
      throw why ?? new AntError("network", `fetching ${url} failed: ${e.message ?? e}`);
    }
    if (!r.ok) throw new AntError("network", `fetching ${url}: HTTP ${r.status}`);
    if (d) {
      try {
        const est = await navigator.storage.estimate?.();
        if (!est || est.quota - est.usage > size * 1.1) {
          await d.removeEntry(sha256 + ".ok").catch(() => {});
          out = await (await d.getFileHandle(sha256, { create: true })).createSyncAccessHandle();
          out.truncate(0);
        }
      } catch { out = null; }
    }
    const hash = new Sha256();
    reader = r.body.getReader();
    for (;;) {
      const { done, value } = await until(reader.read());
      if (why) throw why;
      if (done) break;
      quiet();
      if (at + value.length > size) throw new AntError("integrity", `${url} is longer than the ${size} bytes expected`);
      hash.update(value); sink(value, at);
      if (out) {
        try { out.write(value, { at }); } catch {
          try { out.close(); } catch {}
          out = null;
          await d.removeEntry(sha256).catch(() => {});
        }
      }
      at += value.length; progress(at);
    }
    reader = null;
    if (at !== size) throw new AntError("integrity", `${url} ended at ${at} of ${size} bytes`);
    const got = hash.hex();
    if (got !== sha256) throw new AntError("integrity", `${url} hashes to ${got}, not the pinned ${sha256}`);
    if (out) {
      try {
        out.flush(); out.close(); out = null;
        await d.getFileHandle(sha256 + ".ok", { create: true });
      } catch {
        if (out) { try { out.close(); } catch {} out = null; }
        await d.removeEntry(sha256).catch(() => {});
      }
    }
  } catch (e) {
    throw why ?? e;
  } finally {
    clearTimeout(idle);
    off();
    ac.abort();
    reader?.cancel().catch(() => {});
    if (out) { out.close(); await d.removeEntry(sha256).catch(() => {}); }
  }
  return "network";
}

function superseded(tag, revision) {
  if (!/^v\d+\.\d+\.\d+$/.test(tag)) return false;
  const parts = revision.slice(1).split(".").map(Number);
  for (const [i, n] of tag.slice(1).split(".").map(Number).entries()) {
    if (n !== parts[i]) return n < parts[i];
  }
  return true;
}

// These files predate ownership markers. Only retire hashes known to belong to the replaced model.
const previousHashes = {
  voz: "a8ad38f4144d12445dce0e32a723859816596c1c667906c062df97c94a81e741",
  clips: "756373f1f29cdd140e08a7d2e8d9dd9f29fd09eb9dadf299f65de69eafff7899",
  ear: "538d66c747024d4ef2ae33aef273817c7baea21171430fef0c2713a66bb6af18",
  eye: "95750930bb7bb00f3233e0fea8aab1ce3392c724e0934206cc1fbd2e98155921",
  groove: "48775b6a5c4c68e195304def7f4d31f66b5ea1bbbe9558cb2d934c9e6b009414",
  toxic: "db477e6fe2642e0b004808384ae29a0c19c43affa8f216d3ede1dd6cd23f6e2b",
  who: "6321db030dcff196a694610c047cb10f632ab95420746dae67723bd46c13c273",
};

// The 6.x browser store used the native cache layout. Only its manifest identifies SDK files.
async function retireLegacy({ repo, revision }) {
  let base = await navigator.storage.getDirectory();
  for (const part of ["desert-ant-models", ...repo.split("/")]) base = await base.getDirectoryHandle(part);
  for await (const tag of base.keys()) {
    if (!superseded(tag, revision)) continue;
    try {
      const root = await base.getDirectoryHandle(tag);
      const meta = await root.getDirectoryHandle(".dal-meta");
      const manifest = await (await meta.getFileHandle("manifest")).getFile();
      const [format, ...lines] = (await manifest.text()).split("\n");
      if (format !== "DAL1") continue;
      for (const line of lines) {
        const [type, path] = line.split("\t");
        if (type !== "F") continue;
        const parts = path.split("/"), file = parts.pop();
        let parent = root;
        try {
          const folders = [];
          for (const part of parts) {
            folders.push([parent, part]);
            parent = await parent.getDirectoryHandle(part);
          }
          await parent.removeEntry(file).catch(e => { if (e.name !== "NotFoundError") throw e; });
          for (const [dir, name] of folders.reverse()) {
            // Non-recursive removal leaves sibling files and app-owned data alone.
            try { await dir.removeEntry(name); }
            catch (e) { if (e.name !== "InvalidModificationError" && e.name !== "NotFoundError") throw e; }
          }
        } catch (e) { if (e.name !== "NotFoundError") throw e; }
      }
      await meta.removeEntry("manifest");
      await root.removeEntry(".dal-meta");
      await base.removeEntry(tag);
    } catch {}
  }
}

// A hash can belong to several models. Record ownership only after the whole download reached OPFS.
export async function finishInstall(catalog, name, variant, files) {
  try {
    const d = await dir();
    if (!d) return;
    const model = catalog[name], hashes = Object.values(files).map(f => f.sha256);
    for (const hash of hashes) {
      await d.getFileHandle(hash);
      await d.getFileHandle(hash + ".ok");
    }
    const prefix = name + "." + (variant || "default") + ".";
    for (const hash of hashes) await d.getFileHandle(prefix + model.revision + "." + hash, { create: true });
    const live = new Set(Object.values(catalog).flatMap(m => [m.files, ...Object.values(m.variants ?? {})])
      .flatMap(table => Object.values(table).map(f => f.sha256)));
    async function retire(hash) {
      if (live.has(hash)) return;
      for (const file of [hash, hash + ".ok"]) {
        try { await d.removeEntry(file); }
        catch (e) { if (e.name !== "NotFoundError") throw e; }
      }
    }
    if (previousHashes[name]) await retire(previousHashes[name]);
    for await (const key of d.keys()) {
      if (!key.startsWith(prefix)) continue;
      const match = /^(v\d+\.\d+\.\d+)\.([a-f0-9]{64})$/.exec(key.slice(prefix.length));
      if (!match || !superseded(match[1], model.revision)) continue;
      const [, tag, hash] = match;
      if (tag === model.revision && hashes.includes(hash)) continue;
      await retire(hash);
      await d.removeEntry(key);
    }
    if (name === "voz" && globalThis.caches) {
      for (const key of await caches.keys()) {
        if (key.startsWith("desert-ant-voz-") && superseded(key.slice("desert-ant-voz-".length), model.revision)) await caches.delete(key);
      }
    }
    if (!variant) await retireLegacy(model);
  } catch {} // Storage can be unavailable or full even after a successful load.
}

/// Drop every cached model file.
export async function clearCache() {
  try { await (await navigator.storage.getDirectory()).removeEntry(DIR, { recursive: true }); } catch {}
}
