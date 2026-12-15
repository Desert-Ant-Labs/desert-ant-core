// What every wasm core does when it is up, whichever surface it exports: take
// the log level, the API key and the device id secret the app set, now and at
// every later change, and join the flush that waits for every core's licenses.
//
// Browser-safe: no `node:*`.
import { registerCore, registerFlush } from "./configure.js";
import { installLogLevel } from "./log.js";

/**
 * @param {object} exports the core's exports (the BridgeJS-generated wasm ABI)
 * @param {() => Promise<boolean>} [flush] the function a model passes to `flushCores` for this core, so one flush calls the core once
 */
export function attachCore(exports, flush = () => exports.flushLicenses()) {
  installLogLevel(exports);
  if (typeof exports.flushLicenses === "function") registerFlush(flush);
  if (typeof exports.configure === "function") {
    registerCore(({ apiKey, deviceIdSecret }) => {
      exports.configure(apiKey);
      exports.configureDeviceIdSecret?.(deviceIdSecret ?? null);
    });
  }
}
