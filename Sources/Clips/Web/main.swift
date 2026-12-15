// Clips's browser core: the model on the Ant Kernels' wasm build, over the file the page fetched into this module's
// memory (antAlloc, antRegister), with the tokenizer beside it. The file holds both functions over one trunk, so one
// session runs the model. Only a build with the kernels (DAL_WASM_SIMD, which build:wasm sets for this core) has a body;
// any other wasm build of the package compiles it empty.
#if os(WASI) && DAL_WASM_ANT
import DesertAnt
import WasmBindings
@_spi(ClipBindings) import Clips

installWasmModel(
    WasmModel(ClipModel.self, binding: ClipBinding.self, sidecars: [ClipModel.tokenizer]) { files, session in
        guard let tokenizer = files[ClipModel.tokenizer] else { throw ClipError.modelNotFound }
        return Clips(assets: try ModelAssets(tokenizer: tokenizer, antKernels: session))
    })
#endif
