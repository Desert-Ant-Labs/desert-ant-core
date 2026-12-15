// The host's side of the SDK's log (src/log.js), and how the native loader
// applies it to a core (installLogging), against a fake core.
import { test, afterEach } from "node:test";
import assert from "node:assert/strict";
import { DesertAnt, hostLogLevel, hostLogHandler, LOG_LEVELS } from "../src/log.js";
import { installDownloadLimits, installLogging } from "../src/native.js";

afterEach(() => {
  delete globalThis.__dalLogLevel;
  delete globalThis.__dalLog;
  delete globalThis.__dalStallSeconds;
  delete globalThis.__dalFetchSeconds;
  delete globalThis[Symbol.for("desert-ant-labs.log-installers")];
});

// A core with the two symbols, recording what it was told.
function fakeCore(calls, { withLogger = true } = {}) {
  return {
    func(proto, ret, args) {
      if (proto === "int dal_set_log_level(int)") return (level) => (calls.push(["level", level]), 0);
      if (proto === "dal_set_logger" && withLogger) {
        assert.equal(ret, "int");
        assert.equal(args.length, 1);
        return (fn) => (calls.push(["logger", fn]), 0);
      }
      throw new Error(`symbol not found: ${proto}`);
    },
  };
}

const fakeKoffi = {
  version: "2.16.3",
  pointer: (p) => p,
  proto: (ret, args) => ({ ret, args }),
  register: (fn) => ({ registered: fn }),
  unregister() {},
};

test("the level names are the core's raw values in order", () => {
  assert.deepEqual(LOG_LEVELS, ["debug", "info", "warning", "error", "off"]);
});

test("DesertAnt.logLevel writes the global and rejects an unknown name", () => {
  assert.equal(DesertAnt.logLevel, "warning");
  DesertAnt.logLevel = "Info ";
  assert.equal(globalThis.__dalLogLevel, "info");
  assert.equal(hostLogLevel(), "info");
  assert.equal(DesertAnt.logLevel, "info");
  assert.throws(() => { DesertAnt.logLevel = "loud"; }, /expected one of debug, info, warning, error, off/);
});

test("aliases a host may have copied from another tool are read", () => {
  globalThis.__dalLogLevel = "WARN";
  assert.equal(hostLogLevel(), "warning");
  globalThis.__dalLogLevel = "silent";
  assert.equal(hostLogLevel(), "off");
  globalThis.__dalLogLevel = 3;
  assert.equal(hostLogLevel(), null);
});

test("DesertAnt.logger writes the global and null clears it", () => {
  const handler = () => {};
  DesertAnt.logger = handler;
  assert.equal(hostLogHandler(), handler);
  assert.equal(DesertAnt.logger, handler);
  DesertAnt.logger = null;
  assert.equal(hostLogHandler(), null);
  assert.throws(() => { DesertAnt.logger = "nope"; }, /expected a function or null/);
});

test("a core loaded after the host set a level and a handler gets both", () => {
  const seen = [];
  DesertAnt.logLevel = "debug";
  DesertAnt.logger = (level, source, message) => seen.push([level, source, message]);
  const calls = [];
  installLogging(fakeCore(calls), fakeKoffi);
  assert.deepEqual(calls[0], ["level", 0]);
  assert.equal(calls[1][0], "logger");
  // The registered callback hands the core's raw level to the host as a name.
  calls[1][1].registered(2, "litert", "GPU accelerator could not be loaded");
  assert.deepEqual(seen, [["warning", "litert", "GPU accelerator could not be loaded"]]);
});

test("a change after load reaches a core already loaded", () => {
  const calls = [];
  installLogging(fakeCore(calls), fakeKoffi);
  assert.deepEqual(calls, []);
  DesertAnt.logLevel = "off";
  assert.deepEqual(calls, [["level", 4]]);
});

test("a core without a logger symbol still takes the level", () => {
  DesertAnt.logLevel = "error";
  const calls = [];
  installLogging(fakeCore(calls, { withLogger: false }), fakeKoffi);
  assert.deepEqual(calls, [["level", 3]]);
});

test("a koffi that cannot take callbacks from core threads gets the level only", () => {
  DesertAnt.logLevel = "info";
  DesertAnt.logger = () => {};
  const calls = [];
  installLogging(fakeCore(calls), { ...fakeKoffi, version: "2.15.0" });
  assert.deepEqual(calls, [["level", 1]]);
});

test("a core built before the symbols existed is left alone", () => {
  DesertAnt.logLevel = "info";
  installLogging({ func() { throw new Error("symbol not found"); } }, fakeKoffi);
});

test("DesertAnt.setDownloadLimits: 30 and 1800 by default, seconds above 0, the other SDKs' message, and a native core", () => {
  assert.equal(DesertAnt.stallSeconds, 30);
  assert.equal(DesertAnt.fetchSeconds, 1800);
  const calls = [];
  installDownloadLimits({
    func(proto) {
      if (proto === "int dal_set_download_limits(double, double)") return (stall, fetch) => (calls.push([stall, fetch]), 0);
      throw new Error(`symbol not found: ${proto}`);
    },
  });
  assert.deepEqual(calls, [[30, 1800]], "applied at load");
  DesertAnt.setDownloadLimits({ stallSeconds: 5, fetchSeconds: Infinity });
  assert.equal(DesertAnt.stallSeconds, 5);
  assert.deepEqual(calls.at(-1), [5, Infinity], "and again on a change");
  for (const [bad, shown] of [[0, "0"], [-1, "-1"], [NaN, "NaN"], [-Infinity, "-Infinity"], [-0.75, "-0.75"], ["30", "30"], [null, "null"]]) {
    assert.throws(() => DesertAnt.setDownloadLimits({ stallSeconds: 60, fetchSeconds: bad }), {
      name: "TypeError",
      message: `DesertAnt.setDownloadLimits: fetchSeconds takes seconds above 0 (Infinity for no limit), not ${shown}`,
    });
  }
  assert.equal(DesertAnt.stallSeconds, 5, "neither changed");
  assert.equal(DesertAnt.fetchSeconds, Infinity);
  assert.throws(() => { DesertAnt.stallSeconds = 1; }, TypeError, "read-only");
});

test("a core without dal_set_download_limits loads as before", () => {
  assert.doesNotThrow(() => installDownloadLimits({ func() { throw new Error("symbol not found"); } }));
});

test("a message written from JavaScript goes to the handler, when the level allows it", async () => {
  const { log } = await import("../src/log.js");
  const seen = [];
  DesertAnt.logger = (...args) => seen.push(args);
  log("info", "tongue", "below the default level");
  log("warning", "tongue", "written");
  DesertAnt.logLevel = "off";
  log("error", "tongue", "off");
  assert.deepEqual(seen, [["warning", "tongue", "written"]]);
  DesertAnt.logLevel = "debug";
  DesertAnt.logger = () => {
    throw new Error("the host's handler failed");
  };
  assert.doesNotThrow(() => log("warning", "tongue", "never an error"));
});
