// Type declarations for @desert-ant-labs/core/base: the settings every model
// shares, without the model runtime of the main entry.
export {
  DesertAnt,
  LOG_LEVELS,
  installLogLevel,
  log,
  registerCore,
  registerFlush,
  flushCores,
} from "./index.js";
export type { DesertAntSettings, LogLevel } from "./index.js";

/** Internal: give a wasm core the log level, the API key and the device id secret, now and at every change, and add it to `flushCores`. */
export function attachCore(exports: {
  configure?: (apiKey: string) => void;
  configureDeviceIdSecret?: (secret: string | null) => void;
  flushLicenses?: () => Promise<boolean>;
  setLogLevel?: (level: import("./index.js").LogLevel) => void;
}, flush?: () => Promise<boolean>): void;
