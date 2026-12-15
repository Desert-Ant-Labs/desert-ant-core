// On-device Shapes for JavaScript: the universal entry. Runs in the browser on
// the Ant Kernels (@desert-ant-labs/ant-web: WebAssembly SIMD in a Web Worker)
// and server-side in Node via `@desert-ant-labs/shapes/native`.
import * as platform from "#platform";
import { createAntSdk } from "@desert-ant-labs/core";
import { MODEL_ID, PACKAGE_NAME } from "./codec.js";
import { makeShapes } from "./shapes.js";
export { DesertAnt } from "@desert-ant-labs/core";
export { arrowheads } from "./shapes.js";
export { UnsupportedError } from "./unsupported.js";

export const Shapes = makeShapes(createAntSdk({
  model: MODEL_ID,
  packageName: PACKAGE_NAME,
  ant: platform.ant,
}));
