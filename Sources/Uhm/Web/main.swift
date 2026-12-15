#if os(WASI) && DAL_WASM_ANT
import DesertAnt
import WasmBindings
@_spi(UhmBindings) import Uhm

// Uhm's browser core: filler-word detection on the Ant Kernels' wasm build (ant/uhm.antk).
installWasmModel(
    WasmModel(UhmModel.self, binding: UhmBinding.self) { _, session in
        Uhm(assets: ModelAssets(session: session))
    })
#elseif os(WASI)
import DesertAnt
import WasmBindings
@_spi(UhmBindings) import Uhm

// The WebAssembly entry point of @desert-ant-labs/uhm's non-Ant build.
installWasmModel(
    WasmModel(UhmModel.self, binding: UhmBinding.self) { _, _ in
        throw UhmError.unsupported(UhmModel.webUnsupported)
    })
#endif
