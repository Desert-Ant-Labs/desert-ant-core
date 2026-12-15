import type { AntRuntime, AntRuntimeInfo, AntRuntimeOptions } from "./index.js";

/** A word and when it sounds, in seconds from the start of the audio. Times land on encoder frame boundaries, so their
 *  resolution is 80ms. */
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
  /** The runtime's memory after the call, in MB. */
  memoryMB: number;
}

export interface VozLoadOptions extends AntRuntimeOptions {
  /** Where Voz's files are served, ending in "/". Default: Voz's Hugging Face repo at the revision this package pins.
   *  Each file is checked against the sha256 this package pins, wherever it came from. */
  modelBaseUrl?: string;
  /** A runtime to load into. Default: a new one with these options. */
  runtime?: AntRuntime;
  /** Keep the files in the browser's private storage (OPFS) and read them from there next time. Default true. */
  cache?: boolean;
  /** A download that goes this many seconds without a byte fails with AntError "network". Default: what the page set
   *  with DesertAnt.setDownloadLimits, else 30. */
  stallSeconds?: number;
  /** The load's downloads together fail with AntError "network" past this many seconds. Default: what the page set
   *  with DesertAnt.setDownloadLimits, else 1800. Infinity for no limit. */
  fetchSeconds?: number;
  /** Windows the encoder takes in one pass, and windows each decode step runs: 1-8, default 1. */
  batch?: number;
  lanes?: number;
  /** Fraction in [0, 1] as the files arrive. */
  onProgress?: (fraction: number) => void;
}

export interface VozTranscribeOptions {
  /** Fraction in [0, 1] as the audio is transcribed. */
  onProgress?: (fraction: number) => void;
  /** The rate of `Float32Array` samples, when it is not 16kHz. */
  sampleRate?: number;
  /** On a server: the end-user device this call serves. Licensing counts one license a month for each. */
  deviceId?: string | (() => string);
}

/** Audio read in pieces: `pull(count)` resolves to up to `count` more 16kHz mono samples, and to an empty array when the
 *  audio is over. `seconds` and `totalSamples` (0: unknown) are for progress only. */
export interface VozStream {
  stream: { pull: (count: number) => Promise<Float32Array>; seconds?: number; totalSamples?: number };
}

/** What `transcribe` accepts. 16-bit PCM WAV at 16kHz is read exactly; other files go through the browser's decoder. */
export type VozAudio = Blob | ArrayBuffer | Uint8Array | Float32Array | { samples: Float32Array | ArrayLike<number>; sampleRate?: number } | VozStream;

export declare const SAMPLE_RATE: number;

/** 16kHz mono samples from what transcribe accepts, as it reads them. */
export declare function decodeAudio(input: VozAudio, sampleRate?: number): Promise<Float32Array>;

export interface VozInfo extends AntRuntimeInfo {
  /** Where each file came from this load. */
  sources: Record<string, "cache" | "network">;
  family: string;
  version: number;
  timing: AntRuntimeInfo["timing"] & { files: number; load: number };
  memoryMB: number;
}

export declare class Voz {
  static load(options?: VozLoadOptions): Promise<Voz>;
  readonly info: VozInfo;
  transcribe(input: VozAudio, options?: VozTranscribeOptions): Promise<VozResult>;
  /** Wait for the license requests in flight, and send the device licenses that wait for their batch. */
  flushLicenses(): Promise<boolean>;
  dispose(): void;
}
