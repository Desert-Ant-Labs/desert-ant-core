// On-device Emo for JavaScript: the universal entry. Runs in the browser on
// the Ant Kernels (@desert-ant-labs/ant-web: WebAssembly SIMD in a Web Worker)
// and server-side in Node via `@desert-ant-labs/emo/native`.
import * as platform from "#platform";
import { createAntSdk } from "@desert-ant-labs/core";
import { MODEL_ID, PACKAGE_NAME } from "./codec.js";
import { makeEmo } from "./emo.js";
export { DesertAnt } from "@desert-ant-labs/core";

export const Emo = makeEmo(createAntSdk({
  model: MODEL_ID,
  packageName: PACKAGE_NAME,
  ant: platform.ant,
}));
