// Voz's package-level constants. What a `modelBaseUrl` has to serve, and the
// sha256 each file is held to, are @desert-ant-labs/ant-web's (src/catalog.js),
// which mirrors Sources/Voz/Catalog.swift.

/** The catalog id. */
export const MODEL_ID = "voz";

export const PACKAGE_NAME = "@desert-ant-labs/voz";

/** Mono 16 kHz is what the model's frontend takes. Anything else is resampled
 *  before it reaches the model. */
export const SAMPLE_RATE = 16000;
