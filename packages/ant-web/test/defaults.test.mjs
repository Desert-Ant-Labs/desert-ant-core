// The load options a page leaves out, per device class and model: phones get PHONE_THREADS (4 for a model not in it) and
// lowMemory, desktops up to 16
// threads and the permanent int8 copies.
import { test } from "node:test";
import assert from "node:assert/strict";
import { deviceDefaults, isPhone } from "../src/detect.js";

const threaded = (cores) => ({ sharedMemory: true, cores });
const ua = {
  s26: "Mozilla/5.0 (Linux; Android 16; SM-S942B) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/143.0.0.0 Mobile Safari/537.36",
  pixel: "Mozilla/5.0 (Linux; Android 16; Pixel 10) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/143.0.0.0 Mobile Safari/537.36",
  iphone: "Mozilla/5.0 (iPhone; CPU iPhone OS 26_1 like Mac OS X) AppleWebKit/605.1.15 (KHTML, like Gecko) Version/26.1 Mobile/15E148 Safari/604.1",
  ipad: "Mozilla/5.0 (iPad; CPU OS 26_1 like Mac OS X) AppleWebKit/605.1.15 (KHTML, like Gecko) Version/26.1 Mobile/15E148 Safari/604.1",
  mac: "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/143.0.0.0 Safari/537.36",
  windows: "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/143.0.0.0 Safari/537.36",
  linux: "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/143.0.0.0 Safari/537.36",
};

test("phones default to lowMemory and their model's thread count, 4 for any other", () => {
  for (const k of ["s26", "pixel", "iphone", "ipad"]) {
    for (const m of ["clips", "voz"]) {
      assert.deepEqual(deviceDefaults(threaded(8), { userAgent: ua[k] }, m), { threads: 7, lowMemory: true }, `${k} ${m}`);
      assert.deepEqual(deviceDefaults(threaded(4), { userAgent: ua[k] }, m), { threads: 3, lowMemory: true }, `${k} ${m}`);
    }
    for (const m of ["title", "moderator", undefined])
      assert.deepEqual(deviceDefaults(threaded(8), { userAgent: ua[k] }, m), { threads: 4, lowMemory: true }, `${k} ${m}`);
  }
});

test("desktops ignore the model", () => {
  assert.deepEqual(deviceDefaults(threaded(12), { userAgent: ua.mac }, "voz"), { threads: 11, lowMemory: false });
});

test("desktops keep the permanent copies and up to 16 threads", () => {
  for (const k of ["mac", "windows", "linux"])
    assert.deepEqual(deviceDefaults(threaded(12), { userAgent: ua[k] }), { threads: 11, lowMemory: false }, k);
  assert.deepEqual(deviceDefaults(threaded(32), { userAgent: ua.mac }), { threads: 16, lowMemory: false });
});

test("the browser's own mobile answer wins over the user agent", () => {
  assert.equal(isPhone({ userAgentData: { mobile: true }, userAgent: ua.linux }), true);
  assert.equal(isPhone({ userAgentData: { mobile: false }, userAgent: ua.s26 }), false);
  assert.equal(deviceDefaults(threaded(8), { userAgentData: { mobile: true }, userAgent: ua.linux }).lowMemory, true);
});

test("without shared memory: one thread, lowMemory still by device class", () => {
  assert.deepEqual(deviceDefaults({ sharedMemory: false, cores: 8 }, { userAgent: ua.s26 }), { threads: 1, lowMemory: true });
  assert.deepEqual(deviceDefaults({ sharedMemory: false, cores: 8 }, { userAgent: ua.mac }), { threads: 1, lowMemory: false });
});

test("no navigator (a worker test, Node): desktop defaults", () => {
  assert.deepEqual(deviceDefaults(threaded(4), undefined), { threads: 3, lowMemory: false });
});
