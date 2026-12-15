// Moderator's browser core: the model on the Ant Kernels' wasm build, over the file the page fetched into this module's
// memory (antAlloc, antRegister). Only a build with the kernels (DAL_WASM_SIMD, which build:wasm sets for this core) has
// a body; any other wasm build of the package compiles it empty. Moderator has no sidecars.
#if os(WASI) && DAL_WASM_ANT
import DesertAnt
import WasmBindings
@_spi(ModeratorBindings) import Moderator

installWasmModel(
    WasmModel(ModeratorModel.self, binding: ModeratorBinding.self, sidecars: []) { _, session in
        Moderator(assets: ModelAssets(session: session))
    })
#endif
