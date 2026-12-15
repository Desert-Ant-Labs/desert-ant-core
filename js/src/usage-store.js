// A file-backed store for what a wasm core keeps on Node (the install id and
// the licenses). In a module of its own, with no import but the log, so a
// package with its own wasm core (Tongue) takes nothing else with it.
//
// Node-only (uses node:*).
import { log } from "./log.js";

const STATE_FILE = "core.json";
// What @desert-ant-labs/tongue 6.0.0 wrote in the same folder: its install id is carried over.
const OLD_STATE_FILE = "tongue.json";
const INSTALL_ID_KEY = "ai.desertant.usage.deviceId";
// A write waits this long for another process's write, then goes ahead with a warning: the wait holds the main thread.
const LOCK_WAIT_MS = 1000;
// Windows answers these for a lock file another process is making or removing.
const BUSY_ON_WINDOWS = ["EPERM", "EACCES", "EBUSY"];
// A lock or a temporary file this old belongs to a process that died.
const STALE_MS = 10 * 1000;

// Windows refuses a read of the file, and a rename over it, while another process has it open or is replacing it
// (EPERM, EACCES or EBUSY). That clears within milliseconds, so on Windows both are tried again for a short while.
// They go through here so a test can make them fail.
export const usageStoreIo = {
  windows: process.platform === "win32",
  transientMs: 1000,
  readFileSync: null,
  renameSync: null,
};

/**
 * Keep what a wasm core stores (the install id and the licenses) in a file, so
 * a restarted process is the same install: `DAL_STATE_DIR/core.json`, else
 * under `XDG_CONFIG_HOME/desert-ant`, `APPDATA/desert-ant` on Windows, or
 * `~/.config/desert-ant`. Installed as `globalThis.__dalUsageStore`, which the
 * Swift core reads, and only when the host set none. Call it before the core
 * starts: a core with no store when it first looks keeps everything in memory.
 */
export async function nodeUsageStore() {
  if (globalThis.__dalUsageStore != null) return;
  const fs = await import("node:fs");
  const path = await import("node:path");
  const os = await import("node:os");
  const { DAL_STATE_DIR, XDG_CONFIG_HOME, APPDATA } = process.env;
  const directory = DAL_STATE_DIR
    || (XDG_CONFIG_HOME && path.join(XDG_CONFIG_HOME, "desert-ant"))
    || (process.platform === "win32" && APPDATA && path.join(APPDATA, "desert-ant"))
    || path.join(os.homedir(), ".config", "desert-ant");
  const file = path.join(directory, STATE_FILE);
  const pause = new Int32Array(new SharedArrayBuffer(4));
  const io = {
    readFileSync: (from) => (usageStoreIo.readFileSync ?? fs.readFileSync)(from, "utf8"),
    renameSync: (from, to) => (usageStoreIo.renameSync ?? fs.renameSync)(from, to),
  };
  const retried = (operation) => {
    const ends = Date.now() + usageStoreIo.transientMs;
    for (let wait = 5; ; wait = Math.min(wait * 2, 100)) {
      try {
        return operation();
      } catch (error) {
        if (!usageStoreIo.windows || !BUSY_ON_WINDOWS.includes(error.code) || Date.now() + wait > ends) throw error;
      }
      Atomics.wait(pause, 0, 0, wait);
    }
  };

  // A missing file and one that does not parse both read as empty: a power loss can leave the second, and the next write replaces it.
  // Any other failure is an error for a write, which would otherwise replace every value in the file with its own.
  const read = (from, { forWrite = false } = {}) => {
    let text;
    try {
      text = retried(() => io.readFileSync(from));
    } catch (error) {
      if (forWrite && error.code !== "ENOENT") throw error;
      return {};
    }
    try {
      const all = JSON.parse(text);
      return typeof all === "object" && all !== null && !Array.isArray(all) ? all : {};
    } catch {
      return {};
    }
  };
  // Two processes on one host share the file, so a write holds a lock file from its read to its rename.
  const lock = `${file}.lock`;
  let warnedOfLock = false;
  const locked = (write) => {
    const ends = Date.now() + LOCK_WAIT_MS;
    let held = false;
    while (!held) {
      try {
        fs.closeSync(fs.openSync(lock, "wx", 0o600));
        held = true;
      } catch (error) {
        const busy = error.code === "EEXIST" || (process.platform === "win32" && BUSY_ON_WINDOWS.includes(error.code));
        if (!busy) throw error;
        let made;
        try {
          made = fs.statSync(lock, { throwIfNoEntry: false })?.mtimeMs;
          if (made !== undefined && Date.now() - made > STALE_MS) {
            fs.rmSync(lock, { force: true });
            continue;
          }
        } catch {
          // The lock cannot be read or removed right now. It counts as held.
        }
        if (Date.now() >= ends) break;
        // The lock went away between the open and the look: try again at once.
        if (made !== undefined || error.code !== "EEXIST") Atomics.wait(pause, 0, 0, 5);
      }
    }
    if (!held && !warnedOfLock) {
      warnedOfLock = true;
      log("warning", "core", `${file} was written without its lock after a ${LOCK_WAIT_MS}ms wait, so a license another process stored at the same moment can be lost. That process asks for it again at its next start.`);
    }
    try {
      write();
    } finally {
      if (held) fs.rmSync(lock, { force: true });
    }
  };
  // A process that died between its write and its rename left a file that holds the API key.
  const removeOldTemporaries = () => {
    try {
      for (const name of fs.readdirSync(directory)) {
        if (!name.startsWith(`${STATE_FILE}.`) || !name.endsWith(".tmp")) continue;
        const old = path.join(directory, name);
        const made = fs.statSync(old, { throwIfNoEntry: false })?.mtimeMs;
        if (made !== undefined && Date.now() - made > STALE_MS) fs.rmSync(old, { force: true });
      }
    } catch {}
  };
  // Holds every value this process wrote, so a folder that takes no file still gives one process a stable install.
  const memory = new Map();
  let warned = false;

  globalThis.__dalUsageStore = {
    getItem(key) {
      // Read each time: another process on this host may have written since.
      const kept = read(file);
      // Own keys only: a key such as "constructor" must not read an inherited property.
      let value = Object.hasOwn(kept, key) ? kept[key] : memory.get(key);
      if (value === undefined && key === INSTALL_ID_KEY) {
        const old = read(path.join(directory, OLD_STATE_FILE));
        if (Object.hasOwn(old, key)) value = old[key];
      }
      return typeof value === "string" ? value : null;
    },
    setItem(key, value) {
      memory.set(key, value);
      const temporary = `${file}.${process.pid}.${Math.random().toString(36).slice(2)}.tmp`;
      try {
        fs.mkdirSync(directory, { recursive: true, mode: 0o700 });
        locked(() => {
          const kept = read(file, { forWrite: true });
          // Processes that start together each make an install id. The first one written is the id of them all: the core reads it back.
          if (key === INSTALL_ID_KEY && typeof kept[key] === "string" && kept[key] !== "") return;
          // Values another process wrote stay in the file. The API key is part of a license's name, so only the owner reads it.
          const handle = fs.openSync(temporary, "wx", 0o600);
          try {
            fs.writeSync(handle, JSON.stringify({ ...kept, [key]: value }));
            // On disk before the rename, so a power loss leaves the old file or the new one, never an empty one.
            fs.fsyncSync(handle);
          } finally {
            fs.closeSync(handle);
          }
          retried(() => io.renameSync(temporary, file));
          removeOldTemporaries();
        });
      } catch (error) {
        if (!warned) log("warning", "core", `The license state is kept in memory, because ${file} cannot be written: ${error.message}`);
        warned = true;
        // After the warning: removing the temporary file can fail for the reason the write did.
        try {
          fs.rmSync(temporary, { force: true });
        } catch {}
      }
    },
  };
}
