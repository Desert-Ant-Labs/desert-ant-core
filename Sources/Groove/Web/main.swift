#if os(WASI)
import DesertAnt
import WasmBindings
@_spi(GrooveBindings) import Groove

// Groove's WebAssembly entry point. The exported surface is the shared one in
// `WasmBindings`, with payloads from `Groove/Binding.swift`. Only the
// self-hosted `modelBaseUrl` path is model-specific, because only Groove knows
// its sidecars.
installWasmModel(
    WasmModel(GrooveModel.self, binding: GrooveBinding.self) { sidecars, session in
        guard let meta = sidecars[GrooveModel.meta], let filters = sidecars[GrooveModel.melFilters] else {
            throw GrooveError.modelNotFound
        }
        return try Groove(assets: ModelAssets(
            metaJSON: String(decoding: meta, as: UTF8.self), melFilters: filters, session: session))
    })
#endif
