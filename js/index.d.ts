// Type declarations for the browser-safe entry of @desert-ant-labs/core.

/** Big-endian cursor over the length-prefixed FFIBuffer payload the native core
 *  returns (the JS counterpart of Kotlin's FfiReader and Swift's FFIWriter). */
export class FfiReader {
  constructor(bytes: Uint8Array);
  u32(): number;
  i32(): number;
  f64(): number;
  bytes(n: number): Uint8Array;
  str(): string;
  readonly offset: number;
  readonly remaining: number;
}

/** Builds the FFIBuffer payloads the native core reads (the JS counterpart of
 *  Swift's `FFIReader`): a model's `dal_run` options. */
export class FfiWriter {
  u32(v: number): this;
  f64(v: number): this;
  str(s: string): this;
  strings(values: Iterable<string>): this;
  blob(bytes: Uint8Array | ArrayLike<number>): this;
  raw(bytes: Uint8Array | ArrayLike<number>): this;
  readonly length: number;
  done(): Uint8Array;
}

/** How sure a match must be: the cosine similarity at or above which two faceprints are one person. */
export declare const Level: Readonly<{ recommended: 0.4129; strict: 0.5116 }>;
export type LevelName = "recommended" | "strict";

/** One face's identity, from Face or from Eye with `faceprints`: 128 numbers of unit length. Compare faceprints of
 *  one `model` only. */
export declare class Faceprint {
  constructor(values: ArrayLike<number>, model?: string);
  readonly values: Float32Array;
  readonly model: string;
  /** The values as 512 bytes, little-endian float32. */
  readonly data: Uint8Array;
  static fromData(data: Uint8Array | ArrayBuffer, model: string): Faceprint;
  static fromJSON(json: string | { model: string; data: string }): Faceprint;
  /** The direction of the mean: one reference from several photos of a person. */
  static average(faceprints: Faceprint[]): Faceprint | null;
  toJSON(): { model: string; data: string };
  /** Cosine similarity, -1..1. 0 for faceprints of different lengths, which come from different embedders. */
  similarity(other: Faceprint): number;
  isSamePerson(other: Faceprint, level?: LevelName | number): boolean;
  /** Whether `other` comes from the same embedder: the same model and length. */
  isComparable(other: Faceprint): boolean;
}

/** Every faceprint matching `reference`, most similar first. */
export declare function matches(
  reference: Faceprint, faceprints: Faceprint[], options?: { level?: LevelName | number },
): { index: number; similarity: number }[];

export interface DesertAntSettings {
  /** The API key from platform.desertant.com. */
  apiKey: string;
  /**
   * Only for a process that serves many devices, such as a server: 32 or more
   * random bytes as text, kept on the server and never changed. The SDK uses it
   * to turn each call's `deviceId` into the install id it sends. The device id
   * never leaves the server, and only the holder of the secret can link the two.
   * `configure` throws outside Node, because a secret in a page or a worker is public.
   */
  deviceIdSecret?: string;
}

/** Internal: a model package registers each core it starts, so `DesertAnt.configure` reaches it. Returns a function that removes the core; one registered twice is removed for both. */
export function registerCore(apply: (settings: { apiKey: string; deviceIdSecret: string | null }) => void): () => void;

/** Internal: a model package registers the flush of each core it starts, so `flushLicenses()` on any model reaches it. Returns a function that removes the flush; one registered twice is removed for both. */
export function registerFlush(flush: () => Promise<boolean>): () => void;

/** Internal: flush every registered core, and `own` when it is not one of them. Resolves true when every core sent everything. */
export function flushCores(own?: () => Promise<boolean>): Promise<boolean>;

/** Per-call options. */
export interface CallOptions {
  /** @deprecated Has no effect. */
  group?: string;
  /** The end-user device this call serves, for a process that serves many. Licensing counts one license a month for each. */
  deviceId?: string | (() => string);
}

/** A loaded model behind an opaque core handle: what a model package's public
 *  class delegates to, identical on both runtimes. */
export class LoadedModel {
  /** The model's own input payload in, its own result payload out: one shape for
   *  every modality. */
  run(input: Uint8Array, options: Uint8Array, call?: CallOptions): Promise<FfiReader>;
  isDownloaded(): boolean;
  /** @deprecated Has no effect: runs `body` with a group id that nothing reads. */
  withCallGroup<T>(body: (group: string) => Promise<T>): Promise<T>;
  /** Wait for the license requests in flight, and send the device licenses that wait, for every model loaded in the process. Resolves false when devices still wait. */
  flushLicenses(): Promise<boolean>;
  dispose(): void;
}

/** How a model is loaded, shared by both runtimes. A model package extends this
 *  with its own inference options. */
export interface ModelLoadOptions {
  directory?: string;
  modelBaseUrl?: string;
  cacheRoot?: string;
  onProgress?: (fraction: number) => void;
}

/** A bound SDK: `open(options)` resolves the model and returns it ready. */
export interface ModelSdk {
  core: NormalizedCore;
  /** `variant` is another way to run the model (Face's `"detector"`, Eye's `"faceprints"`). */
  open(options?: ModelLoadOptions, how?: { variant?: string }): Promise<LoadedModel>;
}

/** The native core, normalized to what {@link LoadedModel} drives. */
export interface NormalizedCore {
  create(cacheRoot: string, directory: string | null, variant?: string): number;
  isDownloaded(handle: number): boolean;
  download(handle: number, onProgress?: (fraction: number) => void): Promise<void | boolean>;
  run(
    handle: number,
    input: Uint8Array,
    options: Uint8Array | null,
    group: string | null,
    deviceId: string | null,
  ): Promise<FfiReader>;
  destroy(handle: number): void;
  /** Wait for the license requests in flight. */
  flushLicenses?(): Promise<boolean>;
  /** @deprecated Has no effect. */
  withCallGroup<T>(body: (group: string) => Promise<T>): Promise<T>;
}

/** Download/load a fresh handle and wrap it, so `load()` surfaces failures. */
export function readyModel(options: {
  core: NormalizedCore;
  packageName: string;
  handle: number;
  onProgress?: (fraction: number) => void;
  /** Called once when the model is disposed, or when it fails to load. */
  onDispose?: () => void;
}): Promise<LoadedModel>;

/** A log level name, from the most talkative to silent. */
export type LogLevel = "debug" | "info" | "warning" | "error" | "off";
export const LOG_LEVELS: readonly LogLevel[];

/**
 * The SDK's settings, for every Desert Ant model in the process, on either
 * runtime. The same names as the Kotlin SDK's `DesertAnt`.
 */
export const DesertAnt: {
  /** Sets the API key before the first model loads, and on a server the device id secret. Each call replaces the earlier key. */
  configure(settings: DesertAntSettings): void;
  /** The least severe level the SDK writes. `"warning"` by default. Set it at any time. */
  logLevel: LogLevel;
  /**
   * Receives every SDK message instead of the platform's log (the unified log
   * on macOS, standard error on Linux and Windows, the console in the browser).
   * `source` is what wrote it: `core`, `http`, or a model id. Null (the
   * default) is the platform's log.
   */
  logger: ((level: LogLevel, source: string, message: string) => void) | null;
  /** Seconds a model download may go without a byte before it fails, headers included. 30 by default. */
  readonly stallSeconds: number;
  /** Seconds a model's files may take to download in all before the load fails. 1800 by default. */
  readonly fetchSeconds: number;
  /**
   * Set how long a model download may wait: either limit or both, in seconds above 0, or Infinity for none. A value
   * that isn't seconds above 0 throws a TypeError, and neither limit changes.
   */
  setDownloadLimits(limits: { stallSeconds?: number; fetchSeconds?: number }): void;
  /**
   * The recent calls of every native model in this process, oldest first
   * within each model's library, with the graphs each ran. Pass a catalog id
   * (`"moderator"`) to keep one model's. Meant for debugging; in memory only,
   * never sent anywhere. Empty in a browser.
   */
  recentRuns(modelId?: string): RunRecord[];
  /** Empty the `recentRuns` history. */
  clearRecentRuns(): void;
};

/** A processor a graph ran on. */
export type Processor = "cpu" | "gpu" | "npu";

/** One graph of a model call. */
export interface GraphRun {
  /** The model file, plus the signature or function when the file has several. */
  graph: string;
  /** Where it ran. Empty for Core ML, which places work itself and does not say. */
  processors: Processor[];
  requested: Processor[];
  /** Why a graph that asked for an accelerator runs on the CPU, or null. */
  fallbackReason: "virtualDevice" | "compileFailed" | "buffersUnavailable" | "acceleratorMissing" | null;
}

/** One model call, as `DesertAnt.recentRuns` keeps it. */
export interface RunRecord {
  modelId: string;
  durationMillis: number;
  succeeded: boolean;
  graphs: GraphRun[];
}

/** Internal: apply the host's log level to a wasm core now, and again whenever `DesertAnt.logLevel` changes. */
export function installLogLevel(exports: { setLogLevel?: (level: LogLevel) => void }): void;

/** Internal: write one SDK message from JavaScript, to `DesertAnt.logger` or the console, when `DesertAnt.logLevel` allows it. */
export function log(level: Exclude<LogLevel, "off">, source: string, message: string): void;

/** @deprecated Has no effect: `withCallGroup` runs the body with a group id that nothing reads. */
export function makeCallGroups(endGroup?: (id: string) => void): {
  withCallGroup: <T>(body: (group: string) => Promise<T>) => Promise<T>;
};

/** @deprecated The C prototype of a call-group release the core no longer needs. */
export const CALL_GROUP_END_SYMBOL: string;

/** The browser half of a model package on the Ant Kernels (`@desert-ant-labs/ant-web`), over a model that runs the
 *  native SDK's payloads in ant-web's worker. `ant` imports ant-web, so a page that never loads the model never
 *  downloads the runtime. */
export function createAntSdk(options: {
  model: string;
  packageName: string;
  ant: () => Promise<{ AntModel: any; configure: (settings: { apiKey: string; deviceIdSecret: string | null }) => void }>;
}): { open(options?: ModelLoadOptions): Promise<AntLoadedModel> };

/** A model loaded into ant-web, with `LoadedModel`'s surface. */
export class AntLoadedModel {
  run(input: Uint8Array, options: Uint8Array, call?: CallOptions): Promise<FfiReader>;
  isDownloaded(): boolean;
  /** @deprecated Has no effect: runs `body` with a group id that nothing reads. */
  withCallGroup<T>(body: (group: string) => Promise<T>): Promise<T>;
  flushLicenses(): Promise<boolean>;
  readonly info: Record<string, unknown>;
  dispose(): void;
}
