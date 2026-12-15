import { installAudioHost } from "@desert-ant-labs/core/audio/node";

export async function ant() {
  const { AntError } = await import("@desert-ant-labs/ant-web");
  throw new AntError("unsupported",
    "@desert-ant-labs/who's default entry runs in the browser. For server-side inference in Node, "
      + 'import from "@desert-ant-labs/who/native", the prebuilt native core.');
}

/** The portable WAV decoder, rendered to mono at `sampleRate`. */
export function decodeAudio(bytes, sampleRate) {
  return installAudioHost().decode(null, bytes, sampleRate);
}
