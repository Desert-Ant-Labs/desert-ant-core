// Type declarations for @desert-ant-labs/core/usage-store (Node only).

/**
 * Keep what a wasm core stores (the install id and the licenses) in a file, so
 * a restarted process is the same install: `core.json` in `DAL_STATE_DIR`, else
 * under `XDG_CONFIG_HOME/desert-ant`, `APPDATA/desert-ant` on Windows, or
 * `~/.config/desert-ant`. Does nothing when the host set its own
 * `globalThis.__dalUsageStore`. Call it before the core starts.
 */
export function nodeUsageStore(): Promise<void>;
