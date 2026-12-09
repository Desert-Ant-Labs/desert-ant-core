// Type declarations for the browser-safe entry of @desert-ant-labs/core.

/** A named tensor exchanged with the wasm core / LiteRT.js host. */
export interface HostTensor {
  data: Uint8Array;
  dims: number[];
  type: "int32" | "float32" | "uint8" | string;
}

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

export function loadLiteRt(options: {
  litert?: any;
  wasmDir?: string;
  defaultWasmDir: () => Promise<string>;
  packageName: string;
}): Promise<any>;

export function assertBrowserRuntime(options: { packageName: string; litert?: any }): void;

/** A tensor crossing to or from the JS host, mirroring `HostTensor` in
 *  Sources/JSHost/Host.swift. */
export interface HostTensor {
  data: Uint8Array;
  dims: number[];
  type: string;
}

/** The model host a wasm core is instantiated with: the JS half of the contract
 *  BridgeJS generates from Sources/JSHost/Host.swift, whose generated form is a
 *  package's own `dist/bridge-js.d.ts` (`Imports`). `mise run check:types` proves
 *  this matches it. */
export interface ModelHost {
  /** `name` keys the compiled model: the artifact's file name, or `""` for the one the page compiled. */
  createSessionFromPath(path: string, name: string): Promise<void>;
  createSessionFromBytes(bytes: Uint8Array, name: string): Promise<void>;
  /** The last dimension the compiled model declares for `input`, or 0 when it declares none. */
  inputWidth(input: string, name: string): number;
  run(inputs: Record<string, HostTensor>, name: string): Promise<Record<string, HostTensor>>;
  runSignature(signature: string, inputs: Record<string, HostTensor>, name: string): Promise<Record<string, HostTensor>>;
}

/** The import object a core is instantiated with. */
export interface HostImports {
  readonly dalModelHost: ModelHost;
}

/** A stable import object whose methods forward to whatever host is installed:
 *  a core instantiates at import time, its LiteRT session exists only after
 *  `load()`. */
export function makeModelHostSeam(): {
  imports: HostImports;
  install: (host: ModelHost) => void;
};

/** The LiteRT.js implementation of that contract, plus the `setModel` hook the
 *  `modelBaseUrl` path uses to supply a model the page compiled itself. */
export function makeLiteRtHost(options: {
  accelerator?: "auto" | "wasm" | "webgpu" | string;
  loadAndCompile: (data: Uint8Array, opts: { accelerator: string }) => Promise<any>;
  Tensor: new (data: any, dims: number[]) => any;
  readModelSource: (source: any) => Promise<any>;
}): {
  host: ModelHost;
  setModel: (model: any, compiledFor?: string, name?: string) => void;
  /** The models named under `prefix` (one loaded instance's) compile for `accelerator`. */
  scope: (prefix: string, accelerator: string) => void;
  /** The instance behind `prefix` is gone: free its models, each once the runs using it finish. */
  release: (prefix: string) => void;
};

/** The prefix of the models the core instance behind `handle` compiles. */
export function handleNamespace(handle: number): string;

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

/** What a core reports about its model, from the Swift catalog declaration.
 *  Mirrors `ModelInfo` in Sources/WasmBindings/Exports.swift. */
export interface ModelInfo {
  id: string;
  sdkVersion: string;
  /** The runnable artifact, compiled by the host (never crosses into the core). */
  artifact: string;
  /** Sidecars handed to the core, keyed by these names. */
  sidecars: string[];
}

/** Names a `modelBaseUrl` must serve, as in the model catalog. */
export interface ModelFileNames {
  /** The runnable artifact, compiled by the host (never crosses into the core). */
  model: string;
  /** Sidecars handed to the core, keyed by these names. */
  sidecars: string[];
}

export function fetchSelfHostedModel(
  baseUrl: string,
  files: ModelFileNames,
): Promise<{ sidecars: Record<string, Uint8Array>; modelBytes: Uint8Array }>;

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
  litert?: unknown;
  litertWasmDir?: string;
  /** `"auto"`: WebGPU when the page has an adapter, else (or when WebGPU fails to compile) wasm.
   *  The default is the model package's: `"wasm"` unless it says otherwise. */
  accelerator?: "auto" | "wasm" | "webgpu" | "webnn";
}

/** A bound SDK: `open(options)` resolves the model and returns it ready. */
export interface ModelSdk {
  core: NormalizedCore;
  /** `variant` is another way to run the model (Face's `"detector"`); `files` is what its `modelBaseUrl` serves. */
  open(options?: ModelLoadOptions, how?: { variant?: string; files?: { artifact: string; sidecars: string[] } }): Promise<LoadedModel>;
}

/** Either core, normalized to what {@link LoadedModel} drives. */
export interface NormalizedCore {
  create(cacheRoot: string, directory: string | null, variant?: string): number;
  createSelfHosted?(files: Record<string, Uint8Array>, variant?: string): number;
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
  /** Wait for the license requests in flight, on either core. */
  flushLicenses?(): Promise<boolean>;
  /** @deprecated Has no effect. */
  withCallGroup<T>(body: (group: string) => Promise<T>): Promise<T>;
}

/** Wrap the WebAssembly ABI in the normalized core shape. */
export function wasmCore(exports: WasmCore): NormalizedCore;

/** Download/load a fresh handle and wrap it, so `load()` surfaces failures. */
export function readyModel(options: {
  core: NormalizedCore;
  packageName: string;
  handle: number;
  onProgress?: (fraction: number) => void;
  /** Called once when the model is disposed, or when it fails to load. */
  onDispose?: () => void;
}): Promise<LoadedModel>;

/** The browser/WebAssembly half of a model package: instantiate the core through
 *  the package's `#platform` seam and return a bound SDK. */
export function createWasmSdk(options: {
  platform: any;
  packageName: string;
  /** The accelerator when load options name none. Default `"wasm"`. */
  defaultAccelerator?: "auto" | "wasm" | "webgpu";
}): Promise<ModelSdk>;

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
   * on macOS, standard error on Linux and Windows, the console on wasm).
   * `source` is what wrote it: `core`, `http`, `litert`, `onnxruntime`, or a
   * model id. Null (the default) is the platform's log.
   */
  logger: ((level: LogLevel, source: string, message: string) => void) | null;
};

/** @deprecated Has no effect: `withCallGroup` runs the body with a group id that nothing reads. */
export function makeCallGroups(endGroup?: (id: string) => void): {
  withCallGroup: <T>(body: (group: string) => Promise<T>) => Promise<T>;
};

/** @deprecated The C prototype of a call-group release the core no longer needs. */
export const CALL_GROUP_END_SYMBOL: string;

/** The model-agnostic WebAssembly ABI a Desert Ant core exports, the twin of the
 *  native `dal_*` symbols. BridgeJS generates it from the `@JS` declarations in
 *  Sources/WasmBindings, so a model package's own `dist/bridge-js.d.ts` is the
 *  source of truth; core is model-agnostic and cannot import that, so this
 *  restates it and `mise run check:types` proves the two still agree. Handles are
 *  opaque numbers.
 */
export interface WasmCore {
  modelInfo(): ModelInfo;
  create(cacheRoot: string | null, directory: string | null): number;
  /** One of the model's variants (Face's `"detector"`, Eye's `"faceprints"`), or 0 for a variant it has none of. */
  createVariant(variant: string, cacheRoot: string | null, directory: string | null): number;
  createSelfHosted(files: Record<string, Uint8Array>): number;
  createSelfHostedVariant(variant: string, files: Record<string, Uint8Array>): number;
  isDownloaded(handle: number): boolean;
  download(handle: number, onProgress: (fraction: number) => void): Promise<boolean>;
  run(
    handle: number,
    input: Uint8Array,
    options: Uint8Array | null,
    group: string | null,
    deviceId: string | null,
  ): Promise<Uint8Array>;
  endCallGroup(id: string | null): void;
  destroy(handle: number): void;
  flushLicenses(): Promise<boolean>;
  setLogLevel(level: LogLevel): void;
  LogLevel: {
    readonly Debug: "debug";
    readonly Info: "info";
    readonly Warning: "warning";
    readonly Error: "error";
    readonly Off: "off";
  };
  configure(apiKey: string): void;
  configureDeviceIdSecret(secret: string | null): void;
}

/** An instantiated core: its exports, and the hook that installs the model host
 *  it was instantiated with. */
export interface InstantiatedCore {
  exports: WasmCore;
  installHost: (host: ModelHost) => void;
}

export function browserSetup(options: {
  init: () => Promise<{ init: (arg: object) => Promise<{ exports: WasmCore }> }>;
}): Promise<InstantiatedCore>;

export function browserWasmDir(): Promise<string>;
export function browserReadModelSource(source: any): Promise<any>;
export function browserCacheRoot(): Promise<string>;

/** Voz's browser runtime: the ONNX Runtime Web half of its wasm core. The
 *  contract is Sources/Voz/Engine+Wasm.swift, one object on
 *  `globalThis.__vozHost`, not the shared `ModelHost` seam above: Voz runs
 *  three models and would need a session name on every call. */
export interface VozTensor {
  data: Float32Array | Int32Array | BigInt64Array;
  dims: readonly number[];
  type: string;
}

export interface VozHost {
  run(model: "mel" | "encoder" | "decoder", inputs: Record<string, VozTensor>):
    Promise<Record<string, VozTensor>>;
}

export interface VozTimings {
  calls: Record<string, number>;
  millis: Record<string, number>;
}

export function configureOrt(options: { ort: any; wasmDir?: string }): any;

export function expand(blob: ArrayBuffer | Uint8Array, packed: any): Uint8Array;

export function decodeStepFor(meta: any, webnn: boolean): { file: string; lanes: number };

export function hasWebNN(): boolean;

export type VozFetchFile =
  (url: string, name: string) => Promise<ArrayBuffer | Uint8Array>;

export function fetchVozBundle(baseUrl: string, options?: {
  webnn?: boolean;
  fetchFile?: VozFetchFile;
}): Promise<{
  meta: any;
  metaBytes: Uint8Array;
  step: { file: string; lanes: number };
  files: Record<string, Uint8Array>;
}>;

export function makeVozHost(options: { ort: any; sessions: Record<string, any> }): {
  host: VozHost;
  install(target?: object): any;
  readonly timings: VozTimings;
  resetTimings(): void;
};

export function createVozSessions(options: {
  ort: any;
  models: Record<string, ArrayBuffer | Uint8Array>;
  weights?: Record<string, any>;
  providers?: Record<string, any[]>;
  ep?: string;
  onModel?: (name: string) => void;
  onLoaded?: () => void;
}): Promise<Record<string, any>>;

export function loadVoz(options: {
  baseUrl: string;
  ort: any;
  wasmDir?: string;
  webnn?: boolean;
  fetchFile?: VozFetchFile;
  ep?: string;
}): Promise<{
  host: any;
  meta: any;
  metaBytes: Uint8Array;
  vocab: Uint8Array;
  embedding: Uint8Array;
}>;
