// The `node` conditional-exports entry: the same Groove API as browser.js, run
// through the prebuilt Swift core instead of WebAssembly. The koffi harness
// lives in @desert-ant-labs/core/node; the public API is `groove.js`.
import { fileURLToPath } from "node:url";
import path from "node:path";
import { createNativeSdk } from "@desert-ant-labs/core/node";
import { MODEL_ID, PACKAGE_NAME, SAMPLE_RATE } from "./codec.js";
import { makeGroove } from "./groove.js";
export { DesertAnt } from "@desert-ant-labs/core/node";

export { SAMPLE_RATE };

const HERE = path.dirname(fileURLToPath(import.meta.url));

export const Groove = makeGroove(createNativeSdk({
  here: HERE,
  packageName: PACKAGE_NAME,
  modelId: MODEL_ID,
  coreName: "GrooveNode",
}));
