// Clear's browser core: the enhancement network on the Ant Kernels' wasm build (ant/clear-studio.antk).
// Only a build with the kernels (DAL_WASM_SIMD, which build:wasm sets for this core) has a body.
#if os(WASI) && DAL_WASM_ANT
import DesertAnt
import WasmBindings
@_spi(ClearBindings) import Clear

installWasmModel(
    WasmModel(ClearModel.self, binding: ClearBinding.self, sidecars: []) { _, session in
        Clear(assets: ModelAssets(session: session, variant: ClearModel.variant, antKernels: true))
    })
#endif
