// Ear's browser core: spoken language identification on the Ant Kernels' wasm build (ant/ear.antk),
// with its language table, meta and mel filterbank sidecars beside it.
#if os(WASI) && DAL_WASM_ANT
import DesertAnt
import WasmBindings
@_spi(EarBindings) import Ear

installWasmModel(
    WasmModel(EarModel.self, binding: EarBinding.self,
              sidecars: [EarModel.languages, EarModel.meta, EarModel.melFilters]) { files, session in
        guard let languages = files[EarModel.languages],
              let meta = files[EarModel.meta],
              let mel = files[EarModel.melFilters] else {
            throw EarError.modelNotFound
        }
        return try Ear(assets: ModelAssets(
            languagesJSON: String(decoding: languages, as: UTF8.self),
            metaJSON: String(decoding: meta, as: UTF8.self),
            melFilters: mel,
            session: session,
            antKernels: true))
    })
#endif
