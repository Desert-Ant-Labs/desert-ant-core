// Browser half of the `#platform` seam, resolved through the "browser" import
// condition so the node-only code in platform-node.js never enters the browser
// module graph.

/** The Ant Kernels' runtime, imported on demand: a page that imports Moderator
 *  without loading it downloads none of it. */
export async function ant() {
  const [{ AntModel }, { configure }] = await Promise.all([
    import("@desert-ant-labs/ant-web/model"), import("@desert-ant-labs/ant-web")]);
  return { AntModel, configure };
}
