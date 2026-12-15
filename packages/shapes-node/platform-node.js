import { UnsupportedError } from "./unsupported.js";

export async function ant() {
  throw new UnsupportedError(
    "@desert-ant-labs/shapes's default entry runs in the browser. For server-side inference in Node, "
      + 'import from "@desert-ant-labs/shapes/native", the prebuilt native core.');
}
