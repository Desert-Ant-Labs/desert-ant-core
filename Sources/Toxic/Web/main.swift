// Toxic's browser core: hate-speech triage on the Ant Kernels' wasm build (ant/toxic.antk),
// with its meta and tokenizer sidecars beside it (the 4-bit embedding table lives inside the .antk).
#if os(WASI) && DAL_WASM_ANT
import DesertAnt
import WasmBindings
@_spi(ToxicBindings) import Toxic

installWasmModel(
    WasmModel(ToxicModel.self, binding: ToxicBinding.self,
              sidecars: [ToxicModel.meta(for: .linux), ToxicModel.tokenizer]) { files, session in
        guard let meta = files[ToxicModel.meta(for: .linux)], let tokenizer = files[ToxicModel.tokenizer] else {
            throw ToxicError.resourceMissing
        }
        return Toxic(assets: ModelAssets(
            metaJSON: String(decoding: meta, as: UTF8.self),
            tokenizer: tokenizer,
            table: nil,
            session: session))
    })
#endif
