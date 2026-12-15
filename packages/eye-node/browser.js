// On-device Eye for JavaScript: the universal entry. Runs in the browser on
// the Ant Kernels (@desert-ant-labs/ant-web: WebAssembly SIMD in a Web Worker)
// and server-side in Node via `@desert-ant-labs/eye/native`.
import * as platform from "#platform";
import { createAntSdk } from "@desert-ant-labs/core";
import { MODEL_ID, PACKAGE_NAME } from "./codec.js";
import { makeEye } from "./eye.js";
export { DesertAnt, Faceprint } from "@desert-ant-labs/core";
export { Analysis, Face } from "./analysis.js";
export { Tag } from "./tags.js";

export const Eye = makeEye(createAntSdk({
  model: MODEL_ID,
  packageName: PACKAGE_NAME,
  ant: platform.ant,
}));
