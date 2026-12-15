import test from "node:test";
import assert from "node:assert/strict";
import { createAntSdk } from "../src/ant.js";

// The options open() hands the Ant Kernels runtime's AntModel.load.
async function loadOptions(options) {
  const seen = [];
  const sdk = createAntSdk({
    model: "toxic",
    packageName: "@desert-ant-labs/toxic",
    ant: async () => ({ configure: () => {}, AntModel: { load: async (model, o) => { seen.push(o); return {}; } } }),
  });
  await sdk.open(options);
  return seen[0];
}

test("open passes the download limits the caller set, and no key for one it didn't", async () => {
  const unset = await loadOptions({ modelBaseUrl: "/m/" });
  assert.equal("stallSeconds" in unset, false);
  assert.equal("fetchSeconds" in unset, false);
  const set = await loadOptions({ stallSeconds: 5, fetchSeconds: Infinity });
  assert.equal(set.stallSeconds, 5);
  assert.equal(set.fetchSeconds, Infinity);
  assert.equal("fetchSeconds" in await loadOptions({ stallSeconds: 5 }), false);
});
