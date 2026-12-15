// Groove's browser core: music analysis on the Ant Kernels' wasm build (ant/groove.antk),
// with its meta and mel filterbank sidecars beside it.
#if os(WASI) && DAL_WASM_ANT
import DesertAnt
import WasmBindings
@_spi(GrooveBindings) import Groove

installWasmModel(
    WasmModel(GrooveModel.self, binding: GrooveBinding.self,
              sidecars: [GrooveModel.meta, GrooveModel.melFilters]) { files, session in
        guard let meta = files[GrooveModel.meta], let filters = files[GrooveModel.melFilters] else {
            throw GrooveError.modelNotFound
        }
        return try Groove(assets: ModelAssets(
            metaJSON: String(decoding: meta, as: UTF8.self),
            melFilters: filters,
            session: session,
            antKernels: true))
    })
#endif
