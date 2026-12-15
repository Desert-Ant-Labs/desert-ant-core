// node scripts/builds.mjs <cores dir> <kernel dir> [--all]: the package's builds, from <cores>/<Model>Web-<build> (swift
// package js output) and <kernel>/antpar-<build>.wasm (Tools/web-gpu/build-antpar.sh). Each core's wasm without its
// custom sections (names, DWARF) as <model>.wasm, its JS glue as <model>.js with its own runtime-<model>.js and
// bridge-<model>.js (strings decoded from a copy, since TextDecoder refuses views of a SharedArrayBuffer), and the
// kernel module. The worker makes the memory shared when the page can run threads. builds/cores.js lists the models
// each build holds, which the worker reads before it fetches a core; --all fails unless every model has a core in
// both builds.
import { readFileSync, writeFileSync, mkdirSync, copyFileSync, rmSync, existsSync } from "node:fs";
import { fileURLToPath } from "node:url";
const [coresDir, kernelDir] = process.argv.slice(2).filter((a) => !a.startsWith("--"));
const all = process.argv.includes("--all");
const here = fileURLToPath(new URL("../builds/", import.meta.url));
const MODELS = [
  ["voz", "VozWeb"],
  ["clips", "ClipsWeb"],
  ["title", "TitleWeb"],
  ["moderator", "ModeratorWeb"],
  ["align", "AlignWeb"],
  ["clear", "ClearWeb"],
  ["ear", "EarWeb"],
  ["emo", "EmoWeb"],
  ["eye", "EyeWeb"],
  ["face", "FaceWeb"],
  ["gist", "GistWeb"],
  ["groove", "GrooveWeb"],
  ["redact", "RedactWeb"],
  ["shapes", "ShapesWeb"],
  ["toxic", "ToxicWeb"],
  ["uhm", "UhmWeb"],
  ["who", "WhoWeb"],
];
const missing = [];
for (const b of ["relaxed", "simd128"]) for (const [m, M] of MODELS) if (!existsSync(`${coresDir}/${M}-${b}/${M}.wasm`)) missing.push(`${M}-${b}`);
if (all && missing.length) throw new Error(`no core for ${missing.join(", ")} in ${coresDir}`);
rmSync(here, { recursive: true, force: true });
const list = {};
function strip(b) {
  let p = 8; const out = [b.subarray(0, 8)];
  const u = () => { let r = 0, s = 0, x; do { x = b[p++]; r |= (x & 0x7f) << s; s += 7; } while (x & 0x80); return r >>> 0; };
  while (p < b.length) { const start = p, id = b[p++], len = u(), end = p + len; if (id !== 0) out.push(b.subarray(start, end)); p = end; }
  return Buffer.concat(out);
}
for (const b of ["relaxed", "simd128"]) {
  const dst = `${here}${b}`;
  rmSync(dst, { recursive: true, force: true }); mkdirSync(dst, { recursive: true });
  const cores = {};
  for (const [m, M] of MODELS) {
    const d = `${coresDir}/${M}-${b}`;
    if (existsSync(`${d}/${M}.wasm`)) cores[m] = [d, `${M}.wasm`];
  }
  list[b] = Object.keys(cores);
  for (const [m, [src, wasm]] of Object.entries(cores)) {
    const w = strip(readFileSync(`${src}/${wasm}`));
    writeFileSync(`${dst}/${m}.wasm`, w);
    writeFileSync(`${dst}/${m}.js`, readFileSync(`${src}/instantiate.js`, "utf8").replace('"./bridge-js.js"', `"./bridge-${m}.js"`));
    // Strings decode from a copy: TextDecoder refuses views of a SharedArrayBuffer (as patch-core.mjs does).
    const bridge = readFileSync(`${src}/bridge-js.js`, "utf8"), rt = readFileSync(`${src}/runtime.js`, "utf8");
    const b1 = "return textDecoder.decode(bytes); }", r1 = "const bytes = this.getUint8Array().subarray(bytesOffset, bytesOffset + byteLength);";
    if (!bridge.includes(b1) || !rt.includes(r1)) throw new Error(`${m}: string decoders not found`);
    writeFileSync(`${dst}/bridge-${m}.js`, bridge.replace(b1, "return textDecoder.decode(bytes.buffer instanceof ArrayBuffer ? bytes : bytes.slice()); }"));
    writeFileSync(`${dst}/runtime-${m}.js`, rt.replace(r1, "const bytes = this.getUint8Array().slice(bytesOffset, bytesOffset + byteLength);"));
    writeFileSync(`${dst}/${m}.js`, readFileSync(`${dst}/${m}.js`, "utf8").replace('"./runtime.js"', `"./runtime-${m}.js"`));
    console.log(b, m, (w.length / 1e6).toFixed(1) + "MB");
  }
  copyFileSync(`${kernelDir}/antpar-${b}.wasm`, `${dst}/antpar.wasm`);
}
writeFileSync(`${here}cores.js`, `// The models each build holds a core for (scripts/builds.mjs).\nexport default ${JSON.stringify(list)};\n`);
