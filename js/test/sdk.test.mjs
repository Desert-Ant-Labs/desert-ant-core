// The shared model-SDK runtime: load / run / dispose.
import { test } from "node:test";
import assert from "node:assert/strict";
import { LoadedModel, readyModel } from "../src/sdk.js";
import { FfiReader, FfiWriter } from "../src/ffi.js";

/** A core in the normalized shape, recording what it was asked to do. */
function fakeCore({ downloaded = false, failDownload = false } = {}) {
  const calls = [];
  let live = new Set();
  let next = 1;
  return {
    calls,
    isLive: (h) => live.has(h),
    create(cacheRoot, directory) {
      calls.push(["create", cacheRoot, directory]);
      const handle = next++;
      live.add(handle);
      return handle;
    },
    createSelfHosted(files) {
      calls.push(["createSelfHosted", Object.keys(files).sort()]);
      const handle = next++;
      live.add(handle);
      return handle;
    },
    isDownloaded: () => downloaded,
    async download(handle, onProgress) {
      calls.push(["download", handle]);
      if (failDownload) throw new Error("network is down");
      onProgress?.(0.5);
    },
    async run(handle, text, options, group, deviceId) {
      calls.push(["run", handle, text, options, group, deviceId]);
      return new FfiReader(new FfiWriter().str(`ran:${text}`).done());
    },
    destroy(handle) {
      calls.push(["destroy", handle]);
      live.delete(handle);
    },
    async flushLicenses() {
      calls.push(["flushLicenses"]);
      return true;
    },
    withCallGroup: async (body) => {
      const id = "group-1";
      calls.push(["groupStart", id]);
      try { return await body(id); } finally { calls.push(["groupEnd", id]); }
    },
  };
}

test("readyModel downloads before returning, so load() surfaces failures", async () => {
  const core = fakeCore();
  const progress = [];
  const model = await readyModel({
    core, packageName: "@x/y", handle: core.create("/cache", ""),
    onProgress: (f) => progress.push(f),
  });
  assert.deepEqual(core.calls.map((c) => c[0]), ["create", "download"]);
  assert.deepEqual(progress, [0.5, 1], "progress ends at 1");
  assert.ok(model instanceof LoadedModel);
});

test("a failed download disposes the handle and names the package", async () => {
  const core = fakeCore({ failDownload: true });
  const handle = core.create("/cache", "");
  await assert.rejects(
    () => readyModel({ core, packageName: "@desert-ant-labs/emo", handle }),
    /@desert-ant-labs\/emo: model download failed.*network is down/s,
  );
  assert.equal(core.isLive(handle), false, "the handle is released, not leaked");
});

test("a null handle is a create failure, not a download attempt", async () => {
  const core = fakeCore();
  await assert.rejects(
    () => readyModel({ core, packageName: "@x/y", handle: 0 }),
    /@x\/y: failed to create the model/,
  );
  assert.deepEqual(core.calls, []);
});

test("run passes the options payload and resolved device id through, and drops the group", async () => {
  const core = fakeCore();
  const model = await readyModel({ core, packageName: "@x/y", handle: core.create("/c", "") });
  const options = new FfiWriter().u32(3).done();
  const r = await model.run("hello", options, { group: 7, deviceId: () => "device-42" });
  assert.equal(r.str(), "ran:hello");
  const run = core.calls.find((c) => c[0] === "run");
  assert.deepEqual(run.slice(2), ["hello", options, null, "device-42"]);
});
test("a deviceId that is not a string is refused before the run", async () => {
  const core = fakeCore();
  const model = await readyModel({ core, packageName: "@x/y", handle: core.create("/c", "") });
  for (const deviceId of [42, {}, async () => "device-42"]) {
    await assert.rejects(model.run("hello", new Uint8Array(), { deviceId }), TypeError);
  }
  assert.equal(core.calls.filter((c) => c[0] === "run").length, 0);
});


test("dispose releases the handle once and makes later calls throw", async () => {
  const core = fakeCore();
  const model = await readyModel({ core, packageName: "@x/y", handle: core.create("/c", "") });
  model.dispose();
  model.dispose(); // idempotent
  assert.equal(core.calls.filter((c) => c[0] === "destroy").length, 1);
  await assert.rejects(() => model.run("x", new Uint8Array()), /@x\/y: model disposed/);
});

test("withCallGroup still runs the body with a group id", async () => {
  const core = fakeCore();
  const model = await readyModel({ core, packageName: "@x/y", handle: core.create("/c", "") });
  const seen = await model.withCallGroup(async (group) => {
    await model.run("a", new Uint8Array(), { group });
    return group;
  });
  assert.equal(seen, "group-1");
  assert.equal(core.calls.find((c) => c[0] === "run")[4], null);
});

test("flushLicenses reaches the core, and a core without the hook is not an error", async () => {
  const core = fakeCore();
  const model = await readyModel({ core, packageName: "@x/y", handle: core.create("/c", "") });
  assert.equal(await model.flushLicenses(), true);
  assert.equal(core.calls.filter((c) => c[0] === "flushLicenses").length, 1);

  // Defensive only: both cores bind the hook. A host-supplied binary that lacks it
  // must still not make the wrapper throw.
  const older = { ...fakeCore(), flushLicenses: undefined };
  const other = await readyModel({ core: older, packageName: "@x/y", handle: older.create("/c", "") });
  assert.equal(await other.flushLicenses(), true);
});
