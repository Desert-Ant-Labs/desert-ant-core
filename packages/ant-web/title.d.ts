import type { CallOptions, ModelLoadOptions } from "./clips.js";

export interface Card {
  title: string;
  description: string;
}

export declare class Titles {
  static load(options?: ModelLoadOptions): Promise<Titles>;
  /** A title and a one-line description for a passage. */
  describe(text: string, options?: CallOptions): Promise<Card & { processingTime: number; memoryMB: number }>;
  /** Wait for the license requests in flight, and send the device licenses that wait for their batch. */
  flushLicenses(): Promise<boolean>;
  dispose(): void;
}
