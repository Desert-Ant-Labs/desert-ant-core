// Title's browser core: the model on the Ant Kernels' wasm build, over the file the page fetched into this module's
// memory (antAlloc, antRegister). Only a build with the kernels (DAL_WASM_SIMD, which build:wasm sets for this core) has
// a body; any other wasm build of the package compiles it empty.
#if os(WASI) && DAL_WASM_ANT
import DesertAnt
import WasmBindings
@_spi(TitleBindings) import Title

installWasmModel(
    WasmModel(TitleModel.self, binding: TitleWebBinding.self, sidecars: []) { _, session in
        try TitleWebModel(session: session, path: TitleModel.antKernels)
    })
#endif
