// On-device filler-word detection for JavaScript: the universal entry.
// Runs in the browser on the Ant Kernels (@desert-ant-labs/ant-web: WebAssembly
// SIMD in a Web Worker) and server-side in Node via `@desert-ant-labs/uhm/native`.
import * as platform from "#platform";
import { createAntSdk } from "@desert-ant-labs/core";
import { MODEL_ID, PACKAGE_NAME, BIAS, SAMPLE_RATE } from "./codec.js";
import { makeUhm } from "./uhm.js";
export { DesertAnt } from "@desert-ant-labs/core";

export { BIAS, SAMPLE_RATE };

export const Uhm = makeUhm(createAntSdk({
  model: MODEL_ID,
  packageName: PACKAGE_NAME,
  ant: platform.ant,
}));
