// On-device Face for JavaScript: the universal entry. Runs in the browser on
// the Ant Kernels (@desert-ant-labs/ant-web: WebAssembly SIMD in a Web Worker)
// and server-side in Node via `@desert-ant-labs/face/native`.
import * as platform from "#platform";
import { createAntSdk } from "@desert-ant-labs/core";
import { MODEL_ID, PACKAGE_NAME } from "./codec.js";
import { makeFace, makeFaceDetector } from "./face.js";

const sdk = createAntSdk({
  model: MODEL_ID,
  packageName: PACKAGE_NAME,
  ant: platform.ant,
});

export const Face = makeFace(sdk);
export const FaceDetector = makeFaceDetector(sdk);

export { FaceLibrary } from "./face.js";
export { Faceprint, Level } from "./faceprint.js";
export { DesertAnt } from "@desert-ant-labs/core";
