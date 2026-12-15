// Align's browser core: both cascade stages in one Ant Kernels file (ant/align.antk, audiocnn),
// with the refiner config, mel filters and calibrator sidecars beside it.
#if os(WASI) && DAL_WASM_ANT
import DesertAnt
import WasmBindings
@_spi(AlignBindings) import Align

installWasmModel(
    WasmModel(AlignModel.self, binding: AlignBinding.self, sidecars: AlignModel.sidecars) { files, session in
        guard let config = files[AlignModel.config],
              let mel = files[AlignModel.melFilters],
              let cal = files[AlignModel.calibratorFile] else {
            throw AlignError.unsupported("missing Align sidecars")
        }
        return Align(assets: try ModelAssets(
            configJSON: String(decoding: config, as: UTF8.self),
            melFilters: mel,
            calibratorBytes: cal,
            coarse: session,
            fine: session,
            antKernels: true))
    })
#endif
