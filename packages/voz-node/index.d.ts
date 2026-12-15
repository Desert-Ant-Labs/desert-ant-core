export { DesertAnt, type LogLevel } from "@desert-ant-labs/core";

/** A word and when it sounds, in seconds from the start of the audio. Times
 *  land on encoder frame boundaries, so their resolution is 80 ms. */
export interface VozWord {
  text: string;
  start: number;
  end: number;
}

export interface VozResult {
  text: string;
  /** Every word, in order, with its start and end. */
  words: VozWord[];
  /** Seconds of audio. */
  duration: number;
  /** Seconds of wall clock spent transcribing it. */
  processingTime: number;
  /** Seconds of audio per second of wall clock. */
  realtimeFactor: number;
}

export interface VozTimings {
  calls: Record<string, number>;
  millis: Record<string, number>;
}

export interface VozLoadOptions {
  /** Serve the files yourself instead of from Hugging Face. Must end in "/".
   *  Each file is checked against the sha256 the package pins either way. */
  modelBaseUrl?: string;
  /** Fraction in [0, 1] as the files download. */
  onProgress?: (fraction: number) => void;
  /** Keep the files in the origin's private storage for the next load.
   *  Default true. */
  cache?: boolean;
  /** A download that goes this many seconds without a byte fails with a
   *  "network" error. Default 30. */
  stallSeconds?: number;
  /** The downloads together fail with a "network" error past this many
   *  seconds. Default 1800; Infinity for no limit. */
  fetchSeconds?: number;
  /** The encoder on WebGPU where a window there matches the CPU kernels bit
   *  for bit and beats them, measured once per device and kept for the page
   *  (default true). false keeps the CPU kernels; "force" keeps the GPU. */
  gpu?: boolean | "force";
  /** Kernel threads, on a cross-origin isolated page. Default: the device's
   *  measured best. Without isolation the model runs on one thread. */
  threads?: number;
  /** Hold the weights once: less memory, a little slower. Default: on for
   *  phones and tablets. */
  lowMemory?: boolean;
  /** Where @desert-ant-labs/ant-web's directory is served, for an app whose
   *  bundler moves the package's files. */
  assetsUrl?: string;
}

export interface VozTranscribeOptions {
  /** Fraction in [0, 1] as the audio is transcribed. */
  onProgress?: (fraction: number) => void;
  /** The rate of `Float32Array` samples, when it is not 16 kHz. */
  sampleRate?: number;
  /** The end-user device this call serves. Licensing counts one license a month for each. */
  deviceId?: string | (() => string);
}

/**
 * What `transcribe` accepts.
 *
 * A `File` or `Blob` is read in pieces, so memory does not grow with the
 * length of the recording. Samples are taken as they are.
 */
export type VozAudio =
  | Blob
  | Float32Array
  | { samples: Float32Array | ArrayLike<number>; sampleRate?: number }
  | ArrayBuffer
  | Uint8Array;

/** Where the model runs, as the runtime settled it at load. */
export interface VozInfo {
  /** "relaxed" or "simd128": the WebAssembly build this browser runs. */
  build: string;
  threads: number;
  /** Whether the encoder runs on WebGPU, and why it does or doesn't. */
  gpu: boolean;
  gpuReason?: string | null;
  /** "gpu", "split" (the GPU and the CPU kernels both encode) or "cpu". */
  gpuMode?: "gpu" | "split" | "cpu";
  [key: string]: unknown;
}

export declare class Voz {
  /** Fetch the model's files, check them, and load the model in a Web Worker.
   *  Hold the instance and reuse it: it carries about 1.2 GB of memory.
   *  Rejects with an `AntError` whose `code` is "unsupported" where the
   *  browser can't run it (no WebAssembly SIMD, no module workers) and in Node. */
  static load(options?: VozLoadOptions): Promise<Voz>;
  /** Transcribe audio, with a start and an end on every word. */
  transcribe(input: VozAudio, options?: VozTranscribeOptions): Promise<VozResult>;
  /** Wait for the license requests in flight, and send the device licenses that wait for their batch. */
  flushLicenses(): Promise<boolean>;
  /** Windows encoded and milliseconds per stage (mel, encoder, decode, gpu)
   *  for the last transcription. */
  readonly timings: VozTimings;
  /** Where the model runs. */
  readonly info: VozInfo;
  /** Stop the worker and free the model. */
  dispose(): void;
}

/** The rate the model's frontend takes. Anything else is resampled. */
export declare const SAMPLE_RATE: number;
