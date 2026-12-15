// On-device Groove for JavaScript: the universal entry. Runs in the browser on
// the Ant Kernels (@desert-ant-labs/ant-web: WebAssembly SIMD in a Web Worker)
// and server-side in Node via `@desert-ant-labs/groove/native`.
import * as platform from "#platform";
import { createAntSdk } from "@desert-ant-labs/core";
import { MODEL_ID, PACKAGE_NAME, SAMPLE_RATE } from "./codec.js";
import { makeGroove } from "./groove.js";
export { DesertAnt } from "@desert-ant-labs/core";
export { SAMPLE_RATE };

export const Groove = makeGroove(createAntSdk({
  model: MODEL_ID,
  packageName: PACKAGE_NAME,
  ant: platform.ant,
}));
