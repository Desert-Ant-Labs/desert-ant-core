// Node half of the `#platform` seam, for browser.js running server-side (an SSR
// pass). Resolved only through the non-browser condition, so the browser bundle
// never sees `node:*`.
//
// Voz runs on the Ant Kernels in the browser's WebAssembly runtime, in a Web
// Worker, and has no runtime in Node: importing the package is safe there, and
// Voz.load() refuses with an "unsupported" AntError rather than running on
// anything else.
import { installAudioHost } from "@desert-ant-labs/core/audio/node";

export async function ant() {
  const { AntError } = await import("@desert-ant-labs/ant-web");
  throw new AntError("unsupported",
    "@desert-ant-labs/voz runs in the browser, on the Ant Kernels in a Web Worker; it has no runtime in Node. "
      + "Load it in a page, or run Voz on a server with the Swift SDK.");
}

/**
 * A Blob for a path on disk, so a file streams under Node too.
 */
export async function asBlob(input) {
  if (typeof Blob !== "undefined" && input instanceof Blob) return input;
  return null;
}

/** Node has no Web Audio, so this is the portable WAV codec: WAV in, mono at
 *  the requested rate out. */
export async function decodeAudio(bytes, sampleRate) {
  return installAudioHost().decode(null, bytes, sampleRate);
}
