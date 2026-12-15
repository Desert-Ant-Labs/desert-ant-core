// Normalization via the JS host's String.prototype.normalize, keeping ICU
// out of the wasm payload.
#if os(WASI)
import JavaScriptKit

// `nonisolated(unsafe)` because `JSObject` is not Sendable: a JS reference belongs
// to the context that made it, and this module only ever runs on wasm, which is
// single-threaded. Same basis as every other wasm-only unchecked global here.
//
// The method is called through `call`, with no JavaScript made from text: a page
// whose Content Security Policy has no 'unsafe-eval' refuses the `Function`
// constructor.
private nonisolated(unsafe) let jsNormalize: JSObject? =
    JSObject.global.String.function?.prototype.object?.normalize.object

private func normalize(_ s: String, _ form: String) -> String {
    guard let call = jsNormalize?.call.function else { return s }
    return call(this: jsNormalize!, s, form).string ?? s
}

func nfkcNormalize(_ s: String) -> String { normalize(s, "NFKC") }

func nfcNormalize(_ s: String) -> String { normalize(s, "NFC") }
#endif
