// Node half of the `#platform` seam, for browser.js running server-side (e.g.
// an SSR pass). Resolved only through the non-browser condition, so the browser
// bundle never sees `node:*`.
export async function ant() {
  const { AntError } = await import("@desert-ant-labs/ant-web");
  throw new AntError("unsupported",
    "@desert-ant-labs/gist's default entry runs in the browser. For server-side inference in Node, "
      + 'import from "@desert-ant-labs/gist/native", the prebuilt native core.');
}
