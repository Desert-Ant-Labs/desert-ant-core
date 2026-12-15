import { installAudioHost } from "@desert-ant-labs/core/audio";

export async function ant() {
  const [{ AntModel }, { configure }] = await Promise.all([
    import("@desert-ant-labs/ant-web/model"), import("@desert-ant-labs/ant-web")]);
  return { AntModel, configure };
}

/** Web Audio decodes any container the browser supports and renders it to mono at `sampleRate`. */
export function decodeAudio(bytes, sampleRate) {
  return installAudioHost().decode(null, bytes, sampleRate);
}
