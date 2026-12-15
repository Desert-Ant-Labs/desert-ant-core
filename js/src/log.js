// The SDK's log, from JavaScript: `DesertAnt.logLevel` and `DesertAnt.logger`,
// the same names as the Kotlin SDK's, which every model package re-exports.
// Every message the Swift core and the runtime it drives write goes through the
// core's `Log` (Sources/PlatformSupport/Log.swift); this is the host's side of
// it, the same on both runtimes.
//
// The two settings are kept in `globalThis.__dalLogLevel` and `__dalLog`, which
// is how they reach a wasm core (its Swift reads them, like the other `__dal*`
// host settings) and how one setting covers every core in the process. The
// globals are the transport, not the API. A core already loaded registers an
// installer, so a later change reaches it too.
//
// Browser-safe: no `node:*`.

import { clearRecentRuns, configure, recentRuns } from "./configure.js";

export const LOG_LEVELS = ["debug", "info", "warning", "error", "off"];

const INSTALLERS = Symbol.for("desert-ant-labs.log-installers");

/** The level name a host wrote, normalized to {@link LOG_LEVELS}; null for none. */
export function hostLogLevel() {
  const raw = globalThis.__dalLogLevel;
  if (typeof raw !== "string") return null;
  const name = raw.trim().toLowerCase();
  const alias = { verbose: "debug", warn: "warning", silent: "off", none: "off" }[name] ?? name;
  return LOG_LEVELS.includes(alias) ? alias : null;
}

/** The handler a host set, when it is a function. */
export function hostLogHandler() {
  const handler = globalThis.__dalLog;
  return typeof handler === "function" ? handler : null;
}

/** DesertAnt.stallSeconds and .fetchSeconds as a host set them: seconds above 0, or null for the default. */
export function hostDownloadLimits() {
  const take = (v) => (typeof v === "number" && v > 0 ? v : null);
  return { stallSeconds: take(globalThis.__dalStallSeconds), fetchSeconds: take(globalThis.__dalFetchSeconds) };
}

/** A native core registers how to apply the globals, so a later change reaches it. */
export function registerLogInstaller(install) {
  (globalThis[INSTALLERS] ??= new Set()).add(install);
}

// The level a host set, applied to a wasm core now and again whenever
// DesertAnt.logLevel changes. A core built before the export existed reads the
// global itself at its first message, and a later change does not reach it.
export function installLogLevel(exports) {
  if (typeof exports.setLogLevel !== "function") return;
  const apply = () => {
    const level = hostLogLevel();
    if (level !== null) exports.setLogLevel(level);
  };
  apply();
  registerLogInstaller(apply);
}

/**
 * Write one message from JavaScript the way the Swift core writes its own on
 * wasm: to the host's handler, else the console, when the level allows it. For
 * what a package has to say before any core is up, or about a core that failed.
 */
export function log(level, source, message) {
  try {
    const least = hostLogLevel() ?? "warning";
    if (least === "off" || LOG_LEVELS.indexOf(level) < LOG_LEVELS.indexOf(least)) return;
    const handler = hostLogHandler();
    if (handler) handler(level, source, message);
    else console[level === "warning" ? "warn" : level](`[desert-ant] ${source}: ${message}`);
  } catch {
    // A host handler that throws must not break the caller: a log line is never worth an error.
  }
}

function reinstall() {
  for (const install of globalThis[INSTALLERS] ?? []) install();
}

/**
 * The SDK's settings, for every Desert Ant model in the process, on either
 * runtime. `logLevel` is the least severe level that is written: `"debug"`,
 * `"info"`, `"warning"` (the default), `"error"` or `"off"`. `logger` receives
 * every message instead of the platform's log (the unified log on macOS,
 * standard error on Linux and Windows, the console on wasm):
 * `(level, source, message)`, where `level` is a {@link LOG_LEVELS} name and
 * `source` is what wrote it (`core`, `http`, `ant`, a model id). Null (the
 * default) is the platform's log.
 */
export const DesertAnt = {
  /** Sets the API key; each call replaces the earlier key. */
  configure(settings) {
    configure(settings);
  },
  /**
   * The recent calls of every native model in this process, oldest first
   * within each model's library, with the graphs each ran: Kotlin's
   * `DesertAnt.recentRuns`. Pass a catalog id (`"moderator"`) to keep one
   * model's. Meant for debugging; in memory only, never sent anywhere. Empty
   * in a browser, whose core keeps none.
   */
  recentRuns(modelId) {
    return recentRuns(modelId);
  },
  /** Empty the {@link DesertAnt.recentRuns} history. */
  clearRecentRuns() {
    clearRecentRuns();
  },
  get logLevel() {
    return hostLogLevel() ?? "warning";
  },
  set logLevel(level) {
    if (typeof level !== "string" || !LOG_LEVELS.includes(level.trim().toLowerCase())) {
      throw new Error(`DesertAnt.logLevel: expected one of ${LOG_LEVELS.join(", ")}, got ${String(level)}`);
    }
    globalThis.__dalLogLevel = level.trim().toLowerCase();
    reinstall();
  },
  get logger() {
    return hostLogHandler();
  },
  /** Seconds a model download may go without a byte before it fails. 30 by default; see setDownloadLimits. */
  get stallSeconds() {
    return hostDownloadLimits().stallSeconds ?? 30;
  },
  /** Seconds a model's files may take to download in all. 1800 by default; see setDownloadLimits. */
  get fetchSeconds() {
    return hostDownloadLimits().fetchSeconds ?? 1800;
  },
  /**
   * Set how long a model download may wait: either limit or both, in seconds above 0, or Infinity for none. A value
   * that isn't seconds above 0 throws a TypeError, and neither limit changes.
   */
  setDownloadLimits({ stallSeconds, fetchSeconds } = {}) {
    for (const [name, value] of [["stallSeconds", stallSeconds], ["fetchSeconds", fetchSeconds]]) {
      if (value !== undefined && !(typeof value === "number" && value > 0)) {
        throw new TypeError(`DesertAnt.setDownloadLimits: ${name} takes seconds above 0 (Infinity for no limit), not ${String(value)}`);
      }
    }
    if (stallSeconds !== undefined) globalThis.__dalStallSeconds = stallSeconds;
    if (fetchSeconds !== undefined) globalThis.__dalFetchSeconds = fetchSeconds;
    reinstall();
  },
  set logger(handler) {
    if (handler !== null && typeof handler !== "function") {
      throw new Error("DesertAnt.logger: expected a function or null");
    }
    globalThis.__dalLog = handler ?? undefined;
    reinstall();
  },
};

