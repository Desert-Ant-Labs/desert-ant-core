import type { AntRuntime, AntRuntimeOptions } from "./index.js";

export interface ModelLoadOptions extends AntRuntimeOptions {
  /** Where the model's files are served, ending in "/". Default: the model's Hugging Face repo at the revision this
   *  package pins. Each file is checked against the sha256 this package pins, wherever it came from. */
  modelBaseUrl?: string;
  /** A runtime to load into. Default: a new one with these options. Each runtime holds one model. */
  runtime?: AntRuntime;
  /** Keep the files in the browser's private storage (OPFS) and read them from there next time. Default true. */
  cache?: boolean;
  /** A download that goes this many seconds without a byte fails with AntError "network". Default: what the page set
   *  with DesertAnt.setDownloadLimits, else 30. */
  stallSeconds?: number;
  /** The load's downloads together fail with AntError "network" past this many seconds. Default: what the page set
   *  with DesertAnt.setDownloadLimits, else 1800. Infinity for no limit. */
  fetchSeconds?: number;
  /** Fraction in [0, 1] as the files arrive. */
  onProgress?: (fraction: number) => void;
}

/** Per call: on a server, the end-user device the call serves (a string, or a function that returns one). Licensing
 *  counts one license a month for each. */
export interface CallOptions {
  deviceId?: string | (() => string);
}

export interface Moment {
  /** The transcript sentences the moment spans, by index. */
  sentenceIDs: number[];
  text: string;
  score: number;
  percentile: number;
  estimatedDurationSec: number;
}

export declare class Clips {
  static load(options?: ModelLoadOptions): Promise<Clips>;
  /** The moments in a transcript, its sentences in spoken order. */
  clips(transcript: string[], options?: { limit?: number } & CallOptions): Promise<Moment[] & { processingTime: number; memoryMB: number }>;
  /** Wait for the license requests in flight, and send the device licenses that wait for their batch. */
  flushLicenses(): Promise<boolean>;
  dispose(): void;
}
