// The libcurl probe in src/native.js, against fake cores: a host without
// libcurl must get an ordinary error from load(), not an abort later.
import { test } from "node:test";
import assert from "node:assert/strict";
import { checkLibcurl, dalSymbols, decodeRunHistory, flushNative } from "../src/native.js";
import { FfiReader, FfiWriter } from "../src/ffi.js";

const core = (probe) => ({
  func(proto) {
    assert.equal(proto, "int dal_curl_available()");
    if (!probe) throw new Error("symbol not found");
    return probe;
  },
});

test("a Linux core that cannot open libcurl throws the install hint", () => {
  assert.throws(() => checkLibcurl(core(() => 0), "@desert-ant-labs/align", "linux"), {
    message: /^@desert-ant-labs\/align: libcurl is required \(downloads and licensing\).*Install libcurl4/,
  });
});

test("a Linux core that opened libcurl passes", () => {
  checkLibcurl(core(() => 1), "pkg", "linux");
});

test("a core built before the probe existed is not checked", () => {
  checkLibcurl(core(null), "pkg", "linux");
});

test("other platforms never ask", () => {
  checkLibcurl({ func: () => assert.fail("probed off Linux") }, "pkg", "darwin");
});

const callNow = (fn) => Promise.resolve(fn());

test("a flush reports whether device licenses are left", async () => {
  assert.equal(dalSymbols("emo").flushLicenses, "int dal_flush_licenses()");
  assert.equal(await flushNative({ flushLicenses: () => 0 }, callNow), false);
  assert.equal(await flushNative({ flushLicenses: () => 1 }, callNow), true);
});

// koffi 3.0 to 3.1.6 crashes Node when an async call to a function that returns void finishes.
test("no call that runs on a worker thread returns void", () => {
  const symbols = dalSymbols("emo");
  for (const name of ["download", "run", "flushLicenses"]) assert.doesNotMatch(symbols[name], /^void /);
});

test("the run history reads each call's graphs as the core writes them", () => {
  const w = new FfiWriter();
  w.u32(2);
  w.str("moderator"); w.u32(1); w.u32(1); w.f64(12.5); w.u32(1);
  w.str("moderator.mlmodelc"); w.u32(0); w.u32(0); w.u32(0);
  w.str("eye"); w.u32(1); w.u32(0); w.f64(3); w.u32(1);
  w.str("ant/eye.antk"); w.u32(2); w.u32(1); w.u32(4);
  assert.deepEqual(decodeRunHistory(new FfiReader(w.done())), [
    { modelId: "moderator", durationMillis: 12.5, succeeded: true,
      graphs: [{ graph: "moderator.mlmodelc", processors: [], requested: [], fallbackReason: null }] },
    { modelId: "eye", durationMillis: 3, succeeded: false,
      graphs: [{ graph: "ant/eye.antk", processors: ["cpu"], requested: ["gpu"], fallbackReason: "acceleratorMissing" }] },
  ]);
});
