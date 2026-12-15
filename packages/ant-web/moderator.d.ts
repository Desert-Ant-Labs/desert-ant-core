import type { CallOptions, ModelLoadOptions } from "./clips.js";

export interface Regions {
  nipples: number;
  genitals: number;
  buttocks: number;
  nude: number;
  sexAct: number;
}

export interface ModerationOptions extends CallOptions {
  /** Score at or above which isNSFW is true. Default 0.5. */
  threshold?: number;
  /** "allowTopless": a bare chest alone does not flag. Default "standard". */
  policy?: "standard" | "allowTopless";
  /** More crops for more accuracy: "fast", "balanced" or "accurate" (default). */
  quality?: "fast" | "balanced" | "accurate";
}

export interface Moderation {
  score: number;
  isNSFW: boolean;
  regions: Regions;
  processingTime: number;
  memoryMB: number;
}

export declare class Moderator {
  static load(options?: ModelLoadOptions): Promise<Moderator>;
  /** How likely an image is to show nudity, overall and per region. */
  analyze(image: ImageData | { width: number; height: number; data: Uint8Array | Uint8ClampedArray }, options?: ModerationOptions): Promise<Moderation>;
  /** Wait for the license requests in flight, and send the device licenses that wait for their batch. */
  flushLicenses(): Promise<boolean>;
  dispose(): void;
}
