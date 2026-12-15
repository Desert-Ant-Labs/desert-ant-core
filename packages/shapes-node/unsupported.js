// The error `Shapes.load()` rejects with where it has no Shapes path: the default entry in plain Node, which
// points to `/native`. Nothing loads or downloads first.

/** `Shapes.load()` has no way to run Shapes here. `code` is always `"unsupported"`. */
export class UnsupportedError extends Error {
  constructor(message) {
    super(message);
    this.name = "UnsupportedError";
    this.code = "unsupported";
  }
}
