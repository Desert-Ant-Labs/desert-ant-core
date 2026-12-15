/** Why the runtime refused or failed. `code` is stable for an app to branch on:
 *  "unsupported" (the browser lacks a feature), "memory" (the device would not give the memory), "network",
 *  "integrity" (a file did not match its sha256 pin), "format" or "newer" (a file this runtime can't run),
 *  "unknown-model", "audio", "options", "state", "worker", "disposed", "internal". */
export declare class AntError extends Error {
  readonly code: string;
}

export interface AntFeatures {
  wasm: boolean;
  simd128: boolean;
  relaxedSimd: boolean;
  crossOriginIsolated: boolean;
  /** SharedArrayBuffer and shared wasm memory: only on a cross-origin isolated page. Threads need it. */
  sharedMemory: boolean;
  opfs: boolean;
  webgpu: boolean;
  cores: number;
  deviceMemoryGB: number | null;
}

/** What this browser runs, without starting anything. */
export declare function features(): AntFeatures;

export interface AntRuntimeOptions {
  /** "auto" (the default) takes relaxed SIMD where the browser has it and SIMD128 otherwise. */
  build?: "auto" | "relaxed" | "simd128";
  /** Kernel threads. Default: the device's measured best on a cross-origin isolated page, 1 otherwise. */
  threads?: number;
  /** Voz's encoder on WebGPU: true runs it where the device has an adapter, a window there comes out the same as on
   *  the CPU kernels bit for bit, and beats them (measured once per device and cached), alone or beside them. A page's
   *  first Voz load chooses and its later loads keep that choice. "force" keeps the GPU regardless. Voz's
   *  `info.gpuReason` says why the GPU or the CPU kernels encode. Other models run on the CPU kernels. Default false. */
  gpu?: boolean | "force";
  /** Memory to take at start, in MB, so a device without it is refused before any download. */
  memoryMB?: number;
  /** Hold the weights once where a model would keep a second, faster copy: less memory, slower where the copy is
   *  made per call. Default: on for phones and tablets, off elsewhere. */
  lowMemory?: boolean;
  /** The model the runtime is for ("voz", "clips"...), which picks a phone's default thread count. */
  model?: string;
  /** Where this package's directory is served (its src/ and builds/ side by side, as npm installs them), for an app
   *  whose bundler moves the package's files. Default: where this module was loaded from. */
  assetsUrl?: string;
}

export interface AntRuntimeInfo {
  build: "relaxed" | "simd128";
  threads: number;
  gpu: boolean;
  gpuReason: string | null;
  features: AntFeatures;
  /** Seconds to fetch, compile and start the core. */
  timing: { fetch: number; compile: number; start: number };
}

/** The Ant Kernels runtime in a Web Worker. Models load on top of it. */
export declare class AntRuntime {
  static load(options?: AntRuntimeOptions): Promise<AntRuntime>;
  readonly info: AntRuntimeInfo;
  /** Wait for the license requests in flight, and send the device licenses that wait for their batch. */
  flushLicenses(): Promise<boolean>;
  dispose(): void;
}

/** The API key, and for a server that names its end-user devices the device id secret, for every model this page runs,
 *  now and later. `@desert-ant-labs/core`'s `DesertAnt.configure` does this for the SDK's packages. */
export declare function configure(settings: { apiKey: string; deviceIdSecret?: string | null }): void;
