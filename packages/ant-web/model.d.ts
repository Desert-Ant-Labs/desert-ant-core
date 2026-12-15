import type { AntRuntimeInfo } from "./index.js";
import type { CallOptions, ModelLoadOptions } from "./clips.js";

/** A model that runs over its core's binding payloads (the native SDK's FFI payloads), for a package that encodes and
 *  decodes them itself. */
export declare class AntModel {
  static load(name: "moderator" | "clips" | "title", options?: ModelLoadOptions): Promise<AntModel>;
  readonly info: AntRuntimeInfo & Record<string, unknown>;
  /** One call: the input and options payloads, the result payload's bytes. */
  run(input: Uint8Array, options?: Uint8Array | null, call?: CallOptions): Promise<Uint8Array>;
  /** Wait for the license requests in flight, and send the device licenses that wait for their batch. */
  flushLicenses(): Promise<boolean>;
  dispose(): void;
}
