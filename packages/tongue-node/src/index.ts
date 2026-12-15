/**
 * tongue: on-device language identification for short text, across 84 languages.
 *
 * ```ts
 * import { Tongue } from "@desert-ant-labs/tongue";
 *
 * const tongue = await Tongue.load();
 * tongue.detect("kann ich das haben").language;   // "de"
 * ```
 *
 * One entry point for browser and Node. The model is the SDK's Swift core,
 * compiled to WebAssembly (`dist/core/TongueWeb.wasm`), the same code the Swift
 * and Kotlin SDKs run. It needs no inference runtime, so once `load` has
 * resolved a detection is synchronous. The platforms differ in how the 2 MB
 * weights are read and how the core starts.
 */
import { attachCore, flushCores } from "@desert-ant-labs/core/base";
// Resolved per platform by the "browser" condition in package.json, so a
// browser build contains no node: specifiers at all. See platform.browser.ts.
import { readModel, startCore } from "./platform.js";

// The SDK's one `DesertAnt`, so a key set through any Desert Ant package reaches this one.
export { DesertAnt } from "@desert-ant-labs/core/base";
export type { DesertAntSettings, LogLevel } from "@desert-ant-labs/core/base";

/**
 * What the core exports to this package.
 *
 * Declared here so `mise run check:types` can assert it is identical to what
 * BridgeJS generates from `Sources/Tongue/Web/Bridge.swift`: a Swift signature
 * that changed without this changing fails that check. Internal to the package,
 * but exported because the check has to name it.
 */
export interface ModelCore {
  create(metadataJSON: string, weights: Uint8Array): number;
  detect(handle: number, text: string, topK: number, deviceId: string | null): string;
  destroy(handle: number): void;
  configure(apiKey: string): void;
  configureDeviceIdSecret(secret: string | null): void;
  flushLicenses(): Promise<boolean>;
  setLogLevel(level: "debug" | "info" | "warning" | "error" | "off"): void;
  LogLevel: {
    readonly Debug: "debug";
    readonly Info: "info";
    readonly Warning: "warning";
    readonly Error: "error";
    readonly Off: "off";
  };
}

/** The contents of `tongue_meta.json`. */
export interface Metadata {
  readonly labels: readonly string[];
  readonly num_buckets: number;
  readonly dim: number;
  readonly ngram_orders: readonly number[];
  readonly embed_scale: number;
  readonly latin_labels?: readonly string[];
}

export interface Prediction {
  /** ISO 639-1 or 639-3 code. */
  readonly language: string;
  readonly probability: number;
}

export type Verdict = "decisive" | "narrowing" | "ambiguous";

/** What the script of the text says before the model runs. */
export interface Route {
  readonly verdict: Verdict;
  readonly candidates: readonly string[];
  readonly script: string | null;
}

/**
 * How much to trust an answer.
 *
 * Keyed off evidence (input length and how far the top candidate leads the
 * runner-up), not raw softmax confidence, which is badly overconfident on very
 * short text. `"hi i am"` reads as Welsh to any character model at high
 * probability; the margin and the length are what reveal it as a guess.
 */
export type Reliability = "confident" | "likely" | "tentative" | "empty";

export interface Detection {
  readonly normalized: string;
  readonly candidates: readonly Prediction[];
  readonly reliability: Reliability;
  readonly route: Route;
  /** Top candidate, or `null` on empty input. */
  readonly language: string | null;
  /**
   * True when the top two ranked candidates are too close to separate. Present
   * both rather than crowning one: `"la casa"` is equally Italian and Spanish,
   * and saying so is more useful than picking. Detection ranks the runner-up
   * whatever `topK` is, so this holds even when one candidate was returned; ask
   * for two to show them.
   */
  readonly isTooCloseToCall: boolean;
}

export interface LoadOptions {
  /** Directory or base URL holding tongue_int8.bin and tongue_meta.json. */
  readonly from?: string;
}

export interface DetectOptions {
  readonly topK?: number;
  /** The end-user device this call serves, for a process that serves many. Licensing counts one license a month for each. */
  readonly deviceId?: string | (() => string);
}

// One core for every model in the process. A start that failed is tried again by the next load.
let starting: Promise<ModelCore> | null = null;

function core(): Promise<ModelCore> {
  return (starting ??= startCore().then(
    (exports) => {
      attachCore(exports);
      return exports;
    },
    (error: unknown) => {
      starting = null;
      // A browser's own message names neither the file nor the package.
      throw new Error(
        `tongue: the core (TongueWeb.wasm in this package's dist/core) did not start: ${String(error)}. ` +
          `See "The core in a browser" in the package README.`,
        { cause: error },
      );
    },
  ));
}

// The core holds each model until `destroy`. A Tongue the app dropped without `dispose()` is released here when it is collected.
const dropped =
  typeof FinalizationRegistry === "function"
    ? new FinalizationRegistry<{ core: ModelCore; handle: number }>(({ core, handle }) => core.destroy(handle))
    : null;

export class Tongue {
  private constructor(
    private readonly core: ModelCore,
    private handle: number,
  ) {
    dropped?.register(this, { core, handle }, this);
  }

  /** Load from explicit bytes: `tongue_meta.json`, parsed or as text, and `tongue_int8.bin`. */
  static async fromBytes(metadata: Metadata | string, weightBytes: Uint8Array): Promise<Tongue> {
    const exports = await core();
    const json = typeof metadata === "string" ? metadata : JSON.stringify(metadata);
    return new Tongue(exports, exports.create(json, weightBytes));
  }

  /**
   * Load the model.
   *
   * On Node this reads the weights out of the package by default. In a browser
   * they are fetched, and there is nothing sensible to default to (a bundler
   * does not serve files out of node_modules), so pass `from`:
   *
   * ```ts
   * const tongue = await Tongue.load({ from: "/models/tongue" });
   * ```
   *
   * The two files to serve are exported for exactly this, so a bundler can
   * fingerprint them rather than needing a copy step:
   *
   * ```ts
   * import metaUrl from "@desert-ant-labs/tongue/model/tongue_meta.json?url";
   * ```
   */
  static async load(options: LoadOptions = {}): Promise<Tongue> {
    const [{ metadata, bytes }] = await Promise.all([readModel(options.from), core()]);
    return Tongue.fromBytes(metadata, bytes);
  }

  /** Identify the language of a short string. */
  detect(text: string, options: number | DetectOptions = 3): Detection {
    const call = typeof options === "object" && options !== null ? options : { topK: options };
    let device: unknown = null;
    try {
      device = typeof call.deviceId === "function" ? call.deviceId() : call.deviceId;
    } catch {
      // The app's own function failed. The call counts with no device id.
    }
    const detection = JSON.parse(
      this.core.detect(this.handle, String(text), Math.trunc(call.topK ?? 3), typeof device === "string" ? device : null),
    ) as Omit<Detection, "language" | "route"> & { route: Omit<Route, "script"> & { script?: string } };
    return {
      ...detection,
      route: { ...detection.route, script: detection.route.script ?? null },
      language: detection.candidates[0]?.language ?? null,
    };
  }

  /** Wait for the license requests in flight, for every model loaded in the process. Resolves false when device licenses still wait. */
  flushLicenses(): Promise<boolean> {
    return flushCores();
  }

  /** Release the model. A later `detect` throws. */
  dispose(): void {
    if (this.handle === 0) return;
    dropped?.unregister(this);
    this.core.destroy(this.handle);
    this.handle = 0;
  }
}
