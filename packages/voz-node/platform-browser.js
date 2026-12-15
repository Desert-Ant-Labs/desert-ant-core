// Browser half of the `#platform` seam, resolved through the "browser" import
// condition so the node-only code in platform-node.js never enters the browser
// module graph.
import { installAudioHost } from "@desert-ant-labs/core/audio";

/**
 * The Ant Kernels' runtime, imported on demand, so a page that imports `Voz`
 * without calling `Voz.load()` downloads none of it: bundlers split a dynamic
 * import into its own chunk.
 */
export async function ant() {
  const [{ Voz }, { configure }] = await Promise.all([
    import("@desert-ant-labs/ant-web/voz"), import("@desert-ant-labs/ant-web")]);
  return { Voz, configure };
}

/** A Blob for anything the browser hands over that is already one. Files and
 *  Blobs are read lazily from disk, which is what lets a long recording stream
 *  rather than be held. */
export async function asBlob(input) {
  return typeof Blob !== "undefined" && input instanceof Blob ? input : null;
}

/**
 * Web Audio decodes any container the browser supports and renders it to mono
 * at the rate we ask for.
 *
 * Then it is checked against what the container says it holds, because
 * `decodeAudioData` can return a short buffer and no error: a 29-minute file
 * came back as 54.7 seconds, and the only sign of it was a transcript that
 * stopped early with everything reporting success. Reading the duration from a
 * media element is a second opinion from the same browser, and a cheap one:
 * it parses the metadata without decoding.
 *
 * Silent truncation is worse than a failure here. A caller who gets an error
 * converts the file; a caller who gets 3% of their audio may never notice.
 *
 * A video file is the case this cannot be strict about: its audio track is
 * allowed to be shorter than the movie (a recording whose microphone stopped
 * early is a real file, not a broken one), and the container duration is the
 * longest track. So a mismatch there is a warning and a mismatch in an
 * audio-only file, where the two durations are the same thing, is an error.
 */
export async function decodeAudio(bytes, sampleRate) {
  const samples = await installAudioHost().decode(null, bytes, sampleRate);
  const { seconds: declared, video } = await containerMetadata(bytes);
  const decoded = samples.length / sampleRate;
  // 2% and a second of slack: a container's duration is rounded, and an
  // encoder's padding is real audio that the decoder may drop.
  if (declared && decoded < declared * 0.98 - 1) {
    const detail = `decoded ${decoded.toFixed(1)}s of a ${declared.toFixed(1)}s file`;
    if (video) {
      console.warn(
        `voz: ${detail}. In a video that is normal when the audio track is shorter `
        + "than the picture; if it is not, the browser's decoder truncated it and "
        + "converting the file to WAV will tell you which.");
    } else {
      throw new Error(
        `voz: this browser ${detail}. That is the browser's decoder, not the model. `
        + "Convert the file to WAV, or decode it yourself and pass the samples.");
    }
  }
  return samples;
}

/**
 * What the container claims, from a media element: its duration in seconds and
 * whether it carries a picture. Metadata only, so no decode, and the element is
 * never attached to the page.
 *
 * A `<video>` rather than an `Audio()`, because it reports both, and reports
 * audio-only files with `videoWidth === 0`.
 */
async function containerMetadata(bytes) {
  const empty = { seconds: null, video: false };
  if (typeof document === "undefined" || typeof URL?.createObjectURL !== "function") return empty;
  const url = URL.createObjectURL(new Blob([bytes]));
  try {
    return await new Promise((resolve) => {
      const element = document.createElement("video");
      element.preload = "metadata";
      const done = (value) => { element.src = ""; resolve(value); };
      element.addEventListener("loadedmetadata", () => {
        done({
          seconds: Number.isFinite(element.duration) && element.duration > 0
            ? element.duration : null,
          video: element.videoWidth > 0,
        });
      });
      element.addEventListener("error", () => done(empty));
      // A container the element cannot parse is not a reason to fail a decode
      // that worked, so give up rather than hang.
      setTimeout(() => done(empty), 5000);
      element.src = url;
    });
  } finally {
    URL.revokeObjectURL(url);
  }
}
