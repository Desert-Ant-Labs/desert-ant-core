// Redact's browser core: multilingual PII redaction on the Ant Kernels' wasm build (ant/redact.antk),
// with its tokenizer and labels sidecars beside it.
#if os(WASI) && DAL_WASM_ANT
import DesertAnt
import WasmBindings
@_spi(RedactBindings) import Redact

installWasmModel(
    WasmModel(RedactModel.self, binding: RedactBinding.self, sidecars: RedactModel.sidecars) { files, session in
        guard let tokenizer = files[RedactModel.tokenizer], let labels = files[RedactModel.labels] else {
            throw RedactError.resourceMissing
        }
        return Redact(assets: ModelAssets(
            tokenizer: tokenizer,
            labelsJSON: String(decoding: labels, as: UTF8.self),
            session: session,
            antKernels: true))
    })
#endif
