// On-device Who for JavaScript: the universal entry. Runs in the browser on
// the Ant Kernels (@desert-ant-labs/ant-web: WebAssembly SIMD in a Web Worker)
// and server-side in Node via `@desert-ant-labs/who/native`.
import * as platform from "#platform";
import { createAntSdk } from "@desert-ant-labs/core";
import { MODEL_ID, PACKAGE_NAME } from "./codec.js";
import { makeWho } from "./who.js";
export { DesertAnt } from "@desert-ant-labs/core";
export { Diarization, Turn } from "./diarization.js";

export const Who = makeWho(createAntSdk({
  model: MODEL_ID,
  packageName: PACKAGE_NAME,
  ant: platform.ant,
}), platform.decodeAudio);
