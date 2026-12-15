// On-device NSFW image detection for JavaScript: the universal entry. In the
// browser it runs on the Ant Kernels (@desert-ant-labs/ant-web: WebAssembly SIMD
// in a Web Worker). In Node it imports cleanly for an SSR pass, and
// Moderator.load() points at `@desert-ant-labs/moderator/native`, the prebuilt
// native core, which runs the Ant Kernels too.
//
// Node-only code lives behind `#platform`, which bundlers resolve by condition
// (browser -> platform-browser.js, otherwise platform-node.js), so this file
// never references `node:*`. Nothing starts at import time.
import * as platform from "#platform";
import { createAntSdk } from "@desert-ant-labs/core";
import { MODEL_ID, PACKAGE_NAME } from "./codec.js";
import { makeModerator } from "./moderator.js";
export { DesertAnt } from "@desert-ant-labs/core";

export const Moderator = makeModerator(createAntSdk({
  model: MODEL_ID,
  packageName: PACKAGE_NAME,
  ant: platform.ant,
}));
