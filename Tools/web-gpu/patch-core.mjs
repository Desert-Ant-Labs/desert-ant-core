// node patch-core.mjs <built core dir> <out dir>: the core's package as built, plus VozWeb-shared.wasm, the same
// module with its memory shared (maximum 4GB) so workers can run the kernel module on it, and bridge-js.js decoding
// strings from a copy (TextDecoder refuses views of a SharedArrayBuffer), as runtime.js does.
import { readFileSync, writeFileSync, cpSync } from "node:fs";
const [src, dst] = process.argv.slice(2);
cpSync(src, dst, { recursive: true });
const b = readFileSync(`${dst}/VozWeb.wasm`);
const leb = (n) => { const o = []; do { let x = n & 0x7f; n >>>= 7; if (n) x |= 0x80; o.push(x); } while (n); return o; };
let p = 8, out = [b.subarray(0, 8)];
const u = () => { let r = 0, s = 0, x; do { x = b[p++]; r |= (x & 0x7f) << s; s += 7; } while (x & 0x80); return r >>> 0; };
let done = false;
while (p < b.length) {
  const start = p, id = b[p++], len = u(), body = p, end = p + len;
  if (id === 5) {
    if (u() !== 1) throw new Error("expected one memory");
    const flags = b[p++], min = u();
    if (flags !== 0) throw new Error(`memory flags ${flags}`);
    const sec = [1, 3, ...leb(min), ...leb(65535)];
    out.push(Buffer.from([5, ...leb(sec.length), ...sec]));
    console.log(`memory: ${min} pages, now shared with a maximum of 65535 pages (Chrome reads 65536 as none)`);
    done = true;
  } else out.push(b.subarray(start, end));
  p = end;
}
if (!done) throw new Error("no memory section");
writeFileSync(`${dst}/VozWeb-shared.wasm`, Buffer.concat(out));
const js = `${dst}/bridge-js.js`, s = readFileSync(js, "utf8");
const old = "return textDecoder.decode(bytes); }";
if (!s.includes(old)) throw new Error("bridge-js.js: decodeUTF8 not found");
writeFileSync(js, s.replace(old, "return textDecoder.decode(bytes.buffer instanceof ArrayBuffer ? bytes : bytes.slice()); }"));
// runtime.js picks its string decoder by options.sharedMemory, which instantiate.js leaves unset: copy there too.
const rt = `${dst}/runtime.js`, r = readFileSync(rt, "utf8");
const sub = "const bytes = this.getUint8Array().subarray(bytesOffset, bytesOffset + byteLength);";
if (!r.includes(sub)) throw new Error("runtime.js: swjs_decode_string not found");
writeFileSync(rt, r.replace(sub, "const bytes = this.getUint8Array().slice(bytesOffset, bytesOffset + byteLength);"));
