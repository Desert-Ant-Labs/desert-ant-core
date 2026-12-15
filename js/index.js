// @desert-ant-labs/core: shared JavaScript runtime for Desert Ant Labs on-device
// model SDKs. This entry is browser-safe (no `node:*`): the shared model-SDK
// runtime (load / run / dispose over the Ant Kernels' browser runtime or the
// native core), and the FFI codecs. Optional audio support lives in the "./audio"
// subpath. Node-only code lives in "./node".
export { FfiReader, FfiWriter } from "./src/ffi.js";
export { Faceprint, Level, matches } from "./src/faceprint.js";
export { DesertAnt, LOG_LEVELS, installLogLevel, log } from "./src/log.js";
export { registerCore, registerFlush, flushCores } from "./src/configure.js";
export { makeCallGroups, CALL_GROUP_END_SYMBOL } from "./src/callgroup.js";
export { LoadedModel, readyModel } from "./src/sdk.js";
export { createAntSdk, AntLoadedModel } from "./src/ant.js";
