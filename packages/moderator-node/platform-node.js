// Node half of the `#platform` seam, for browser.js running server-side (e.g.
// an SSR pass). Resolved only through the non-browser condition, so the browser
// bundle never sees `node:*`.
//
// The browser runtime runs in a Web Worker, which Node doesn't have; the native
// core does the same work in Node.
export async function ant() {
  const { AntError } = await import("@desert-ant-labs/ant-web");
  throw new AntError("unsupported",
    "@desert-ant-labs/moderator's default entry runs in the browser. For server-side inference in Node, "
      + 'import from "@desert-ant-labs/moderator/native", the prebuilt native core.');
}
