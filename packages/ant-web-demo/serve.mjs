// node serve.mjs [--map /prefix/=dir ...] [--port 8800] [--isolated 0|1] [--cors 0|1] [--models dir] [--modelRoot dir: /models/<model>/] [--clips dir] [--results dir] [--cert c.pem --key k.pem]:
// the demo, with COOP and COEP when isolated (threads), Voz's files under /models/voz/, clips under /clips/, and bench
// results posted to /result written to the results dir. HTTPS with a cert, for a phone's secure context.
import { createServer } from "node:http";
import { createServer as createTls } from "node:https";
import { createReadStream, statSync, readFileSync, writeFileSync, mkdirSync } from "node:fs";
import { join, extname, normalize } from "node:path";
import { fileURLToPath } from "node:url";
const a = process.argv.slice(2), o = {};
const maps = [];
for (let i = 0; i < a.length; i += 2) { if (a[i] === "--map") { const [pre, dir] = a[i + 1].split("="); maps.push([pre, dir]); } else o[a[i].slice(2)] = a[i + 1]; }
// Bytes sent since the last /bytes?reset=1: a comparison page's download size, all its workers' fetches included.
let sent = 0;
const port = +(o.port ?? 8800), isolated = (o.isolated ?? "1") === "1", root = fileURLToPath(new URL(".", import.meta.url));
const results = o.results ?? join(root, "results");
mkdirSync(results, { recursive: true });
const types = { ".html": "text/html", ".js": "text/javascript", ".mjs": "text/javascript", ".wasm": "application/wasm", ".json": "application/json", ".wav": "audio/wav" };
const handler = (req, res) => {
  const url = new URL(req.url, "http://x");
  if (isolated) { res.setHeader("Cross-Origin-Opener-Policy", "same-origin"); res.setHeader("Cross-Origin-Embedder-Policy", "require-corp"); }
  // --cors 1: a model server other origins fetch from (their COEP needs the CORP header to say so).
  if (o.cors === "1") { res.setHeader("Access-Control-Allow-Origin", "*"); res.setHeader("Cross-Origin-Resource-Policy", "cross-origin"); }
  else res.setHeader("Cross-Origin-Resource-Policy", "same-origin");
  if (req.method === "POST" && url.pathname.endsWith("/result")) {
    const chunks = [];
    req.on("data", (c) => chunks.push(c));
    req.on("end", () => { writeFileSync(join(results, (url.searchParams.get("label") ?? "result").replace(/[^\w.-]/g, "_") + ".json"), Buffer.concat(chunks)); res.end("ok"); });
    return;
  }
  if (url.pathname === "/bytes") { if (url.searchParams.get("reset") === "1") sent = 0; res.end(String(sent)); return; }
  let p = decodeURIComponent(url.pathname);
  let file;
  const m = maps.find(([pre]) => p.startsWith(pre));
  if (m) file = join(m[1], normalize(p.slice(m[0].length)));
  else if (p.startsWith("/models/voz/") && o.models) file = join(o.models, normalize(p.slice(12)));
  else if (p.startsWith("/models/") && o.modelRoot) file = join(o.modelRoot, normalize(p.slice(8)));
  else if (p.startsWith("/clips/") && o.clips) file = join(o.clips, normalize(p.slice(7)));
  else file = join(root, normalize(p === "/" ? "/index.html" : p));
  try {
    const s = statSync(file);
    if (!s.isFile()) throw 0;
    res.writeHead(200, { "Content-Type": types[extname(file)] ?? "application/octet-stream", "Content-Length": s.size, "Cache-Control": "no-cache" });
    createReadStream(file).on("data", (c) => { sent += c.length; }).pipe(res);
  } catch { res.writeHead(404); res.end("not found"); }
};
const server = o.cert ? createTls({ cert: readFileSync(o.cert), key: readFileSync(o.key) }, handler) : createServer(handler);
server.listen(port, o.host ?? "127.0.0.1", () => console.log(`demo on ${o.cert ? "https" : "http"}://${o.host ?? "127.0.0.1"}:${port}/ isolated=${isolated}`));
