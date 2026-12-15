// Emo's browser core: emoji suggestion on the Ant Kernels' wasm build (ant/emo.antk),
// with its meta and tokenizer sidecars beside it.
#if os(WASI) && DAL_WASM_ANT
import DesertAnt
import WasmBindings
@_spi(EmoBindings) import Emo

installWasmModel(
    WasmModel(EmoModel.self, binding: EmoBinding.self, sidecars: EmoModel.sidecars) { files, session in
        guard let meta = files[EmoModel.meta], let tokenizer = files[EmoModel.tokenizer] else {
            throw EmoError.modelNotFound
        }
        return Emo(assets: ModelAssets(
            metaJSON: String(decoding: meta, as: UTF8.self),
            tokenizer: tokenizer,
            session: session))
    })
#endif
