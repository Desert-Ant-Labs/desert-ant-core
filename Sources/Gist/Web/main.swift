// Gist's browser core: topic tagging on the Ant Kernels' wasm build (ant/gist.antk),
// with its tokenizer, config and taxonomy sidecars beside it.
#if os(WASI) && DAL_WASM_ANT
import DesertAnt
import WasmBindings
@_spi(GistBindings) import Gist

installWasmModel(
    WasmModel(GistModel.self, binding: GistBinding.self,
              sidecars: [GistModel.tokenizer, GistModel.config, GistModel.taxonomy]) { files, session in
        guard let tokenizer = files[GistModel.tokenizer],
              let config = files[GistModel.config],
              let taxonomy = files[GistModel.taxonomy] else {
            throw GistError.modelNotFound
        }
        return Gist(assets: ModelAssets(
            tokenizer: tokenizer,
            configJSON: String(decoding: config, as: UTF8.self),
            taxonomyJSON: String(decoding: taxonomy, as: UTF8.self),
            antKernels: session))
    })
#endif
