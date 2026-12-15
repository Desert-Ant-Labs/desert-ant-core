// @desert-ant-labs/core/base: the JavaScript half of the base core, and nothing
// else. The settings every model shares (the API key, the log), what a wasm
// core registers with them, and `attachCore`, which registers a core in one
// call. Browser-safe (no `node:*`).
//
// For a package with its own wasm core (@desert-ant-labs/tongue), which needs
// none of the main entry's model runtime.
export { DesertAnt, LOG_LEVELS, installLogLevel, log } from "./src/log.js";
export { registerCore, registerFlush, flushCores } from "./src/configure.js";
export { attachCore } from "./src/base-core.js";
