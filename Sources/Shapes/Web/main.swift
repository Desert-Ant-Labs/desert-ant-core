// Shapes's browser core: shape recognition on the Ant Kernels' wasm build (ant/shapes.antk),
// with its shapes_meta.json sidecar beside it.
#if os(WASI) && DAL_WASM_ANT
import DesertAnt
import WasmBindings
@_spi(ShapesBindings) import Shapes

installWasmModel(
    WasmModel(ShapesModel.self, binding: ShapesBinding.self, sidecars: [ShapesModel.meta]) { files, session in
        guard let meta = files[ShapesModel.meta] else {
            throw ShapesError.resourceMissing
        }
        return Shapes(assets: ModelAssets(
            metaJSON: String(decoding: meta, as: UTF8.self),
            session: session))
    })
#endif
