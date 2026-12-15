// The shared server-side native loader for the model node packages: it resolves
// the per-host prebuilt Swift core under native/<platform>-<arch>, binds the
// `dal_*` C ABI with koffi, and runs blocking calls on a libuv worker thread.
//
// Each package ships a model-specific native library so text models do not pull
// unrelated models or optional capabilities into their binary. Every library
// implements the same C symbols and identifies its one model by `modelId`.
//
// Node-only (uses node:*, koffi). Browser code never imports this file.
import { createPublicKey, verify } from "node:crypto";
import { createRequire } from "node:module";
import os from "node:os";
import path from "node:path";
import fs from "node:fs";
import { FfiReader } from "./ffi.js";
import { makeCallGroups } from "./callgroup.js";
import { registerCore } from "./configure.js";
import { LOG_LEVELS, hostDownloadLimits, hostLogLevel, hostLogHandler, registerLogInstaller } from "./log.js";

const require = createRequire(import.meta.url);

// koffi is loaded lazily (only when a native library is actually loaded), so
// loadNative()/nativeDir() work in environments without the optional koffi peer.
let _koffi;
function koffiModule() {
  return (_koffi ??= require("koffi"));
}

// The Swift native library name is supplied by each model package and all
// libraries expose the same ABI.
const coreFile = (name) => ({ linux: `lib${name}.so`, darwin: `lib${name}.dylib`, win32: `${name}.dll` });

// The Linux core opens the system libcurl itself (Tools/curlcompat) rather
// than linking it, so a host without one still loads the library and would
// only fail at the first download or license request, as an abort. Asked right
// after the core loads, before any other call, so it is an ordinary error from
// load() instead. A core built before the probe existed has no such symbol;
// its dlopen already failed on a missing libcurl, so there is nothing to check.
// Exported for the unit test, which hands it a fake core; node.js does not
// re-export it.
export function checkLibcurl(core, packageName, platform = process.platform) {
  if (platform !== "linux") return;
  let available;
  try {
    available = core.func("int dal_curl_available()");
  } catch {
    return;
  }
  if (available()) return;
  throw new Error(
    `${packageName}: libcurl is required (downloads and licensing) but ` +
      `libcurl.so.4 could not be loaded. Install libcurl4 (Debian, Ubuntu) or ` +
      `libcurl (Fedora, Amazon Linux).`,
  );
}

export function verifyLicenseSignature(signature, message, publicKey) {
  if (signature.length !== 64 || publicKey.length !== 65 || publicKey[0] !== 4) return false;
  const coordinate = (start) => Buffer.from(publicKey.subarray(start, start + 32)).toString("base64url");
  try {
    const key = createPublicKey({
      key: { kty: "EC", crv: "P-256", x: coordinate(1), y: coordinate(33) },
      format: "jwk",
    });
    return verify("sha256", message, { key, dsaEncoding: "ieee-p1363" }, signature);
  } catch {
    return false;
  }
}

export function licenseVerifyCallback(koffi) {
  const bytes = (pointer, length) =>
    length > 0 ? Uint8Array.from(koffi.decode(pointer, koffi.array("uint8", length))) : new Uint8Array();
  return (signature, signatureLength, message, messageLength, publicKey, publicKeyLength) =>
    verifyLicenseSignature(
      bytes(signature, signatureLength),
      bytes(message, messageLength),
      bytes(publicKey, publicKeyLength),
    )
      ? 1
      : 0;
}

// Before 2.16.3 (3.1.2 on 3.x), a koffi callback from a core thread can crash Node, or hang or crash it at exit.
export function koffiCallbacksAreSafe(version) {
  const [major, minor, patch] = String(version).split(".").map(Number);
  const since = (m, n, p) => major === m && (minor > n || (minor === n && patch >= p));
  return major > 3 || since(3, 1, 2) || since(2, 16, 3);
}

// The Linux core has no crypto of its own, so it checks license signatures through Node.
export function installLicenseVerifier(core, koffi, platform = process.platform) {
  if (platform !== "linux" || !koffiCallbacksAreSafe(koffi.version)) return;
  const verifier = koffi.pointer(
    koffi.proto("int", ["const uint8_t *", "int", "const uint8_t *", "int", "const uint8_t *", "int"]),
  );
  let install;
  try {
    install = core.func("dal_set_license_verifier", "int", [verifier]);
  } catch {
    return;
  }
  install(koffi.register(licenseVerifyCallback(koffi), verifier));
  // A core thread's call waits for this event loop, so the loop stays up until none is in flight.
  process.on("beforeExit", () => {
    if (install(null) > 0) setTimeout(() => {}, 10);
  });
}

// The log level and handler in `globalThis.__dalLogLevel` / `__dalLog` (see
// log.js), applied to the core at load and again whenever DesertAnt.logLevel or .logger
// change them. A core built before these symbols existed logs as it did. The
// handler is a koffi callback from a core thread, so it needs the same koffi
// as the license verifier, and the same drain at exit.
export function installLogging(core, koffi, platform = process.platform) {
  let setLevel, setLogger;
  try {
    setLevel = core.func("int dal_set_log_level(int)");
  } catch {
    return;
  }
  const proto = koffi.pointer(koffi.proto("void", ["int", "const char *", "const char *"]));
  try {
    setLogger = core.func("dal_set_logger", "int", [proto]);
  } catch {
    setLogger = null;
  }
  let registered = null;
  const apply = () => {
    const level = hostLogLevel();
    if (level !== null) setLevel(LOG_LEVELS.indexOf(level));
    if (!setLogger || !koffiCallbacksAreSafe(koffi.version)) return;
    const handler = hostLogHandler();
    if (!handler) {
      if (registered && setLogger(null) === 0) {
        koffi.unregister(registered);
        registered = null;
      }
      return;
    }
    const next = koffi.register((level, source, message) => {
      handler(LOG_LEVELS[level] ?? "error", source, message);
    }, proto);
    setLogger(next);
    if (registered) koffi.unregister(registered);
    registered = next;
  };
  apply();
  registerLogInstaller(apply);
  if (!setLogger) return;
  // A core thread's call waits for this event loop, so the loop stays up until none is in flight.
  process.on("beforeExit", () => {
    if (registered && setLogger(null) > 0) setTimeout(() => {}, 10);
  });
  void platform;
}

// DesertAnt.stallSeconds and .fetchSeconds (see log.js), applied to the core at load and again whenever they change.
// A core built before dal_set_download_limits existed downloads with its own defaults.
export function installDownloadLimits(core) {
  let setLimits;
  try {
    setLimits = core.func("int dal_set_download_limits(double, double)");
  } catch {
    return;
  }
  const apply = () => {
    const { stallSeconds, fetchSeconds } = hostDownloadLimits();
    setLimits(stallSeconds ?? 30, fetchSeconds ?? 1800);
  };
  apply();
  registerLogInstaller(apply);
}

// A core built before dal_configure existed keeps reading DAL_API_KEY itself.
export function installConfigure(core) {
  let configure;
  try {
    configure = core.func("void dal_configure(const char*)");
  } catch {
    return;
  }
  let configureSecret;
  try {
    configureSecret = core.func("void dal_configure_device_id_secret(const char*)");
  } catch {
    configureSecret = null;
  }
  registerCore(({ apiKey, deviceIdSecret }) => {
    configure(apiKey);
    configureSecret?.(deviceIdSecret ?? null);
  });
}

// Resolves whether no device license is left in the queue.
export async function flushNative(lib, callAsync) {
  return (await callAsync(lib.flushLicenses)) !== 0;
}

/**
 * The C ABI every model-specific native library implements. Everything but the
 * constructor is generic, since options in and results out are FFI payloads
 * whose schema belongs to the model. The constructor is named per model
 * (`emo_create`) so two models can also be linked into one binary.
 */
export const dalSymbols = (modelId) => ({
  create: `void* ${modelId}_create(const char*, const char*, const char*)`,
  isDownloaded: "int dal_is_downloaded(void*)",
  download: "int dal_download(void*)",
  // One entry for every modality: the input is the model's own payload, like the
  // options and the result. A video model needs no new symbol here.
  run: "void* dal_run(void*, const uint8_t*, int, const uint8_t*, int, const char*, const char*)",
  destroy: "void dal_destroy(void*)",
  flushLicenses: "int dal_flush_licenses()",
  bufferFree: "void dal_buffer_free(void*)",
});

/**
 * Load and bind the prebuilt native core for this host.
 *
 * @param {object} o
 * @param {string} o.here directory of the model's node.js (import.meta dir)
 * @param {string} o.packageName consumer package (for error messages)
 * @param {string} o.coreName the package's native library base name (e.g. "EmoNode")
 * @param {string} o.modelId catalog id, which also prefixes the constructor symbol
 * @param {Record<string,string>} [o.symbols] koffi prototypes keyed by a friendly
 *   name; defaults to this model's ABI ({@link dalSymbols})
 * @param {string[]} [o.targets] supported target keys for the error hint
 * @returns {{ lib: Record<string,any>, koffi: any, callAsync: Function,
 *   decodeResult: (ptr:any)=>FfiReader, version: string,
 *   nativeDir: ()=>string, defaultCacheRoot: ()=>string,
 *   recentRuns: (modelId?:string)=>object[], clearRecentRuns: ()=>void }}
 */
export function loadNative({ here, packageName, coreName, modelId, symbols, targets }) {
  if (!coreName) throw new Error(`${packageName}: loadNative needs the native library's coreName`);
  if (!symbols && !modelId) throw new Error(`${packageName}: loadNative needs a modelId`);
  symbols ??= dalSymbols(modelId);
  const version = JSON.parse(fs.readFileSync(path.join(here, "package.json"), "utf8")).version;
  const supported = (targets ?? ["linux-x64", "linux-arm64", "darwin-arm64"]).join(", ");

  function nativeDir() {
    const key = `${process.platform}-${process.arch}`;
    const dir = path.join(here, "native", key);
    if (!fs.existsSync(dir)) {
      throw new Error(
        `${packageName}: no prebuilt native for ${key}. ` +
          `Supported server-side targets: ${supported}. ` +
          `Use the Swift package or a browser build where this model has one.`,
      );
    }
    return dir;
  }

  // Without /sys/devices/system/cpu the CPU backend cannot count cores on arm64
  // and every inference fails, though the library loads fine. Caught here so it
  // reads as a setup problem rather than "the model failed to run".
  function checkCpuTopology(dir) {
    if (process.platform !== "linux" || process.arch !== "arm64") return;
    // Read rather than stat: the shim answers open, so a successful read is the
    // only proof it is really loaded. Checking LD_PRELOAD for the name instead
    // would accept a typo'd or wrong-arch path and hand back the opaque failure.
    try {
      if (fs.readFileSync("/sys/devices/system/cpu/present", "utf8").trim()) return;
    } catch {}
    const shim = path.join(dir, "libdalcpushim.so");
    throw new Error(
      `${packageName}: this host does not mount /sys/devices/system/cpu, which the ` +
        `CPU backend needs to enumerate cores on arm64 (AWS Lambda is one such host). ` +
        `Set LD_PRELOAD=${shim} to preload the shim bundled with this package, ` +
        `or run on x86_64, which does not need it.`,
    );
  }

  const CORE = coreFile(coreName);
  let lib;
  function loadLib() {
    if (lib) return lib;
    const koffi = koffiModule();
    const dir = nativeDir();
    checkCpuTopology(dir);
    const core = koffi.load(path.join(dir, CORE[process.platform] || CORE.linux));
    checkLibcurl(core, packageName);
    installLicenseVerifier(core, koffi);
    installLogging(core, koffi);
    installDownloadLimits(core);
    installConfigure(core);
    lib = {};
    for (const [name, proto] of Object.entries(symbols)) lib[name] = core.func(proto);
    // The run history (DesertAnt.recentRuns) is optional: a core built before it
    // has neither symbol, and a model there just reports no runs.
    for (const [name, proto] of Object.entries(RUN_HISTORY_SYMBOLS)) {
      try {
        lib[name] = core.func(proto);
      } catch {
        lib[name] = null;
      }
    }
    return lib;
  }

  // This core's recorded calls (see DesertAnt.recentRuns), oldest first.
  function recentRuns(id) {
    const l = loadLib();
    if (!l.recentRuns) return [];
    const ptr = l.recentRuns(id ?? null);
    if (!ptr) return [];
    try {
      return decodeRunHistory(decodeResult(ptr));
    } finally {
      l.bufferFree(ptr);
    }
  }

  function clearRecentRuns() {
    loadLib().clearRecentRuns?.();
  }

  // Run a blocking native function on a libuv worker thread (koffi async) so the
  // Node event loop stays free during download and inference.
  function callAsync(fn, ...args) {
    return new Promise((resolve, reject) => {
      fn.async(...args, (err, res) => (err ? reject(err) : resolve(res)));
    });
  }

  // Decode a native result pointer: a big-endian uint32 length prefix, then the
  // FFIBuffer payload. Returns a reader positioned at the payload start; the
  // caller frees the pointer (via `dal_buffer_free`).
  function decodeResult(ptr) {
    const koffi = koffiModule();
    const head = Uint8Array.from(koffi.decode(ptr, koffi.array("uint8", 4)));
    const len = new DataView(head.buffer).getUint32(0, false);
    const full = Uint8Array.from(koffi.decode(ptr, koffi.array("uint8", 4 + len)));
    return new FfiReader(full.subarray(4));
  }

  function defaultCacheRoot() {
    return path.join(os.homedir(), ".cache");
  }

  // The managed cache layout (<cacheRoot>/desert-ant-models/<repo>/<revision>)
  // is owned by desert-ant-core's Swift ModelStore, so there is no JS-side
  // model-path computation.

  const { withCallGroup } = makeCallGroups();

  return {
    get koffi() {
      return koffiModule();
    },
    lib: new Proxy({}, { get: (_t, prop) => loadLib()[prop] }),
    callAsync,
    decodeResult,
    withCallGroup,
    version,
    nativeDir,
    defaultCacheRoot,
    recentRuns,
    clearRecentRuns,
  };
}

const RUN_HISTORY_SYMBOLS = {
  recentRuns: "void* dal_recent_runs(const char*)",
  clearRecentRuns: "void dal_clear_recent_runs()",
};

const PROCESSORS = [[1, "cpu"], [2, "gpu"], [4, "npu"]];
const FALLBACKS = { 1: "virtualDevice", 2: "compileFailed", 3: "buffersUnavailable", 4: "acceleratorMissing" };

/**
 * The run history payload (`dal_recent_runs`): a count, then per call the model
 * id and its record (format version, succeeded, wall milliseconds, graphs).
 * Processors are names, as Kotlin's `Processor`; an empty list is a runtime that
 * places work itself and does not say where (Core ML).
 */
export function decodeRunHistory(r) {
  const processors = (bits) => PROCESSORS.filter(([bit]) => bits & bit).map(([, name]) => name);
  const out = [];
  for (let n = r.u32(); n > 0; n--) {
    const modelId = r.str();
    r.u32(); // record format version
    const succeeded = r.u32() === 1;
    const durationMillis = r.f64();
    const graphs = [];
    for (let g = r.u32(); g > 0; g--) {
      const graph = r.str();
      const requested = processors(r.u32());
      const used = processors(r.u32());
      const fallback = r.u32();
      graphs.push({ graph, processors: used, requested, fallbackReason: FALLBACKS[fallback] ?? null });
    }
    out.push({ modelId, durationMillis, succeeded, graphs });
  }
  return out;
}
