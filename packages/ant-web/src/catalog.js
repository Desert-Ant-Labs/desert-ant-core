// The model files this runtime knows, pinned by sha256: a file is used only when its bytes hash to the pin, wherever it
// was served from. Sizes size the download and the core's buffer before the first byte arrives. `repo` and `revision`
// are the Hugging Face repo and tag the files load from when the page serves none itself: the Swift catalog's
// (Sources/<Model>/Catalog.swift), which test/catalog.test.mjs holds them to.
import { AntError } from "./errors.js";

const FACE_DETECT = {
  repo: "desert-ant-labs/face",
  revision: "v1.1.0",
  family: "vision",
  sha256: "a8a63dbb3c5286b4b9c18a315eaff1e249f7e798bb4a47c2421ac5a6286b3322",
  size: 7639325,
};
const FACE_EMBED = {
  repo: "desert-ant-labs/face",
  revision: "v1.1.0",
  family: "vision",
  sha256: "dcbd69bf6299fa7bba7562e51560733846e0254963c973bb781ae8101faae776",
  size: 9583808,
};

export const MODELS = {
  voz: {
    repo: "desert-ant-labs/voz",
    revision: "v0.7.0",
    kind: "voz",
    core: "voz",
    family: "conformer",
    files: {
      "meta.web.json": { sha256: "b90f60764d501830d4689178a2940a43472847bf702234cecd4af0fed6d2ac17", size: 577 },
      "vocab.json": { sha256: "3eb2f73e8853dce5156c2ed97c0b1bb84eb4ebd201eb1761d15977fc1ea31490", size: 78654 },
      "embedding.f16": { sha256: "07163e5f6f8a68f9ffeed7a8ff770c68098c2db216232321912188bd614b9a72", size: 10487040 },
      "ant/encoder.antk": { sha256: "7def8b0981dbbfa4ba1c6390d014184f4de27c03a4c0b722920fd0539c8be58f", size: 387874848 },
    },
  },
  clips: {
    repo: "desert-ant-labs/clips",
    revision: "v0.2.1",
    kind: "binding",
    core: "clips",
    family: "text",
    files: {
      "clip_tokenizer.bin": { sha256: "f14166c0b746be5e4581954bfbbf0ec04b54c1eae3485f7abd8f62aa28a38fb4", size: 4081378 },
      "ant/clips.antk": { sha256: "7ec1bf2277439e8f1c862cd054e7b3927b772198ed9e8013081c33fc20aef995", size: 297133764 },
    },
  },
  title: {
    repo: "desert-ant-labs/title",
    revision: "v0.4.0",
    kind: "binding",
    core: "title",
    family: "decoder",
    files: {
      "ant/title.antk": { sha256: "855ecfede8541f915175b03295f9b5a8e1a97adab07a2f3c07ea58812ebc4c6d", size: 246841348 },
    },
  },
  moderator: {
    repo: "desert-ant-labs/moderator",
    revision: "v1.3.0",
    kind: "binding",
    core: "moderator",
    family: "vision",
    files: {
      "ant/moderator.antk": { sha256: "a29b97a99615ed225ba324fa1e3a5cf02255a69018dfe15e753e4d5c20cef03e", size: 9316640 },
    },
  },
  align: {
    repo: "desert-ant-labs/align",
    revision: "v1.2.0",
    kind: "binding",
    core: "align",
    family: "audiocnn",
    files: {
      "ant/align.antk": { sha256: "dac3e24c325d620b885a397c274a9507b108a9eb116b6c48ee5eebe6bd5aeb90", size: 970656 },
      "refiner_config.json": { sha256: "78e08e86beed911272cd7f60ce41cc8572ac735e4f1a79d9b6fb35dd16c06e93", size: 388 },
      "mel_filters.bin": { sha256: "7c77b3f1132c3957b39b79b5bef3983465029075b87044d0d274959205ed052a", size: 41120 },
      "calibrator.bin": { sha256: "be95ba25b9963e62b56fa50d5992206b59618ce27a0d9e5021eff9fa8643b039", size: 70220 },
    },
  },
  clear: {
    repo: "desert-ant-labs/clear",
    revision: "v0.4.1",
    kind: "binding",
    core: "clear",
    family: "enhance",
    files: {
      "ant/clear-studio.antk": { sha256: "14dc205f5c1c1b82d278f6c63aafe76db1ce2676cc80302db9078a5ce1e8cdab", size: 24200288 },
    },
  },
  ear: {
    repo: "desert-ant-labs/ear",
    revision: "v0.2.1",
    kind: "binding",
    core: "ear",
    family: "vit",
    files: {
      "ant/ear.antk": { sha256: "ae8bf7fd096c98735ab168a3a2b33ae434ba14a28da1a263f95b24e5b0786454", size: 13991264 },
      "languages.json": { sha256: "0a08f30dec26ad25730a1fa9375a5d693f5a159032d0cd7818007b7dbc3eae18", size: 628 },
      "ear_meta.json": { sha256: "765ce37471abf2e2d4654f2230b917e5628ccbedc3fbdefc8a77fd108cdba82e", size: 2068 },
      "mel_filters.f32": { sha256: "a3099fcba1a7f30f229b230011146ea0140db8de4f467b44aaa5de70bcc0f325", size: 64328 },
    },
  },
  emo: {
    repo: "desert-ant-labs/emo",
    revision: "v0.8.0",
    kind: "binding",
    core: "emo",
    family: "text",
    files: {
      "ant/emo.antk": { sha256: "80018fcb9e891c8e00213975550cbef377a5323d7259f5db8dbc15a57cd0666b", size: 10301472 },
      "emo_meta.json": { sha256: "a3143258ac4099de65367cd4598073f1f5ce94f0eb505a30331762619967d3f6", size: 6280 },
      "emo_tokenizer.bin": { sha256: "f54462a7a2344f15c9430ed4e399c49444f890dd6094c745a0c5391690bf019d", size: 733197 },
    },
  },
  eye: {
    repo: "desert-ant-labs/eye",
    revision: "v1.2.0",
    kind: "binding",
    core: "eye",
    family: "vit",
    files: {
      "ant/eye.antk": { sha256: "965d93eca0da175d61569ea88524f847aa54b58f5755b6e80f8be6f5861efe5c", size: 76966368 },
      "eye_meta.json": { sha256: "c63c7c0386436c64d7833ceddd87258f962928f145f8f9cfb2b79f3422191919", size: 280069 },
      "ant/face_detect.antk": FACE_DETECT,
    },
    variants: {
      faceprints: {
        "ant/eye.antk": { sha256: "965d93eca0da175d61569ea88524f847aa54b58f5755b6e80f8be6f5861efe5c", size: 76966368 },
        "eye_meta.json": { sha256: "c63c7c0386436c64d7833ceddd87258f962928f145f8f9cfb2b79f3422191919", size: 280069 },
        "ant/face_detect.antk": FACE_DETECT,
        "ant/face.antk": FACE_EMBED,
      },
    },
  },
  face: {
    repo: "desert-ant-labs/face",
    revision: "v1.1.0",
    kind: "binding",
    core: "face",
    family: "vision",
    files: {
      "ant/face_detect.antk": { sha256: FACE_DETECT.sha256, size: FACE_DETECT.size },
      "ant/face.antk": { sha256: FACE_EMBED.sha256, size: FACE_EMBED.size },
    },
    variants: {
      detector: {
        "ant/face_detect.antk": { sha256: FACE_DETECT.sha256, size: FACE_DETECT.size },
      },
    },
  },
  gist: {
    repo: "desert-ant-labs/gist",
    revision: "v2.3.0",
    kind: "binding",
    core: "gist",
    family: "text",
    files: {
      "ant/gist.antk": { sha256: "b51a13a6787950ad44af7b157ad46554d28104cf2cd07e042b6f8e1ef092f4f6", size: 74552160 },
      "gist_tokenizer.bin": { sha256: "95081ee4239ab56b27f1df505e159a64156cbd4d700147d7ea7f50ec46cadad3", size: 4625812 },
      "gist_config.json": { sha256: "bcd41c4d9f8ff983792a7fcc5189777e248e3e9156a8517393cd4b448d8f981d", size: 796 },
      "taxonomy.json": { sha256: "ad94b05564ffd4af1e102984fbd54751b699ce7cfce49b9c8854f0feb4157d0a", size: 8018 },
    },
  },
  groove: {
    repo: "desert-ant-labs/groove",
    revision: "v1.1.0",
    kind: "binding",
    core: "groove",
    family: "vit",
    files: {
      "ant/groove.antk": { sha256: "e7f6c0fb6634e43a1126d18237e89129c7beb94a4a26f864ead394102eff4da4", size: 3714592 },
      "groove_meta.json": { sha256: "18047a401386058d0c9d0a32be5e3da603f3b6c0c172dc1222ae7628d5379a6f", size: 1599 },
      "mel_filters.f32": { sha256: "133bddc0d94877553e8a161703c0de36e086efb93aef672b3b9f03b1ebf0c6a6", size: 262664 },
    },
  },
  redact: {
    repo: "desert-ant-labs/redact",
    revision: "v0.4.3",
    kind: "binding",
    core: "redact",
    family: "text",
    files: {
      "ant/redact.antk": { sha256: "8ddfc24a46cb656ad681313e6accc4433ec330e6b56be743706aaedfd8cb9f34", size: 25073504 },
      "redact_tokenizer.bin": { sha256: "81bc354dc99285e05b8f70edca9df3afbd83dfa4b0cea18d0448ab17ce58aae2", size: 391416 },
      "labels.json": { sha256: "228835734235f85ec4bf31391a296aa6e8a36684e1171e841ac94f7b3f9b430a", size: 3842 },
    },
  },
  shapes: {
    repo: "desert-ant-labs/shapes",
    revision: "v2.3.0",
    kind: "binding",
    core: "shapes",
    family: "vit",
    files: {
      "ant/shapes.antk": { sha256: "33618599a8d6a58e592ff6a9e7af3ccb47bcaa037b25bd9f3c79643f9c7c2eed", size: 762656 },
      "shapes_meta.json": { sha256: "cd5f108082d67ffdf6b038c6cd97cf18f10b6b50ec627e562774fab5d421ff20", size: 9343 },
    },
  },
  toxic: {
    repo: "desert-ant-labs/toxic",
    revision: "v0.2.3",
    kind: "binding",
    core: "toxic",
    family: "text",
    files: {
      "ant/toxic.antk": { sha256: "44995c948b675569a27341197a173a5e60c55dd0e9d9925cf9998fcb3a6d16c6", size: 94554028 },
      "toxic_meta.json": { sha256: "9d9f2a978cde37801330590ee42f39eea85776e72c17023a7b1305a9b563f7e1", size: 2337 },
      "toxic_tokenizer.bin": { sha256: "11712520c8aa365c2eecf92fa0a719fba84645bc793dafc3aeffcecdad9be80f", size: 9412432 },
    },
  },
  uhm: {
    repo: "desert-ant-labs/uhm",
    revision: "v1.2.1",
    kind: "binding",
    core: "uhm",
    family: "audio",
    files: {
      "ant/uhm.antk": { sha256: "3441714ceede0a4c4ec4f3192fb84880f3838f0315df6c333190ff2ed9e5055a", size: 25074976 },
    },
  },
  who: {
    repo: "desert-ant-labs/who",
    revision: "v0.3.5",
    kind: "binding",
    core: "who",
    family: "diarizer",
    files: {
      "ant/who.antk": { sha256: "87e9f486fda1da7e166f237aa576f759a209e32c8e706b77526e5d71fa5b1f4d", size: 23838752 },
      "ant/voice.antk": { family: "vision", sha256: "4533d18cc26b9683cf7f559b88ade80bf2e4782e6d0f5e1b437510eb94f127f9", size: 5355872 },
      "who_meta.json": { sha256: "37b2a3191f5d990c8985bd15bc7f9844fd2dda7d18fd7129f5e4e280af53bac7", size: 4103 },
      "who_mel_banks.f32": { sha256: "730d76d5d2099d964c705c82c4556e2b10792d287666aa97edb0633f88f08ce0", size: 23652 },
      "who_voice_banks.f32": { sha256: "df33ff45ac021f5d014356b4e9ab4b9f91fadd836649962ee6e89eadfcd264e3", size: 82248 },
      "who_embed.f16": { sha256: "2f2cb55e4370c30b3d5f0401bf421e018fcc8633f5d3aef225375704c60a8c1c", size: 2621960 },
    },
  },
};

/// Where `name`'s files load from: `modelBaseUrl` (ending in /, against the page's address), or its Hugging Face repo at
/// the pinned revision.
export function modelBase(name, modelBaseUrl) {
  if (modelBaseUrl == null) return hubBaseUrl(name);
  if (typeof modelBaseUrl !== "string" || !modelBaseUrl.endsWith("/"))
    throw new AntError("options", `modelBaseUrl is where ${name}'s files are served, ending in /`);
  return new URL(modelBaseUrl, globalThis.location?.href).href;
}

/// Where `name`'s files load from by default: its Hugging Face repo at the pinned revision.
/// A page that sets globalThis.__dalHfRepoSuffix (as the SDK's other packages read it) loads from that repo instead.
export function hubBaseUrl(name) {
  const m = MODELS[name];
  return hubRepoBaseUrl(m.repo, m.revision);
}

/// Base URL for any Hugging Face `repo` at `revision`, honoring globalThis.__dalHfRepoSuffix.
export function hubRepoBaseUrl(repo, revision) {
  const suffix = globalThis.__dalHfRepoSuffix;
  return `https://huggingface.co/${repo}${typeof suffix === "string" ? suffix : ""}/resolve/${revision}/`;
}

/// The Hugging Face token a page set (globalThis.__dalHfToken, as the SDK's other packages read it), for a repo that
/// needs one. Sent to huggingface.co only.
export function hubToken() {
  const t = globalThis.__dalHfToken;
  return typeof t === "string" && t ? t : undefined;
}
