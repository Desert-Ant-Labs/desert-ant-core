// Face's browser core: the detector (ant/face_detect.antk) and embedder (ant/face.antk)
// on the Ant Kernels' wasm build.
#if os(WASI) && DAL_WASM_ANT
import DesertAnt
import WasmBindings
@_spi(FaceBindings) import Face

installWasmModel(
    WasmModel(FaceModel.self, binding: FaceBinding.self, sidecars: [], opensAntSession: false,
              selfHosted: { _, _ in
                  let detect = try antWebLicensedSession(registered: FaceModel.antDetector, sdk: FaceModel.sdkInfo)
                  let embed = try antWebLicensedSession(registered: FaceModel.antEmbedder, sdk: FaceModel.sdkInfo)
                  return FaceBinding.make(detect: detect, embed: embed, antKernels: true)
              },
              selfHostedVariant: { variant, _, _ in
                  guard variant == "detector" else { throw FaceError.resourceMissing }
                  let detect = try antWebLicensedSession(registered: FaceModel.antDetector, sdk: FaceModel.sdkInfo)
                  return FaceBinding.make(detect: detect, antKernels: true)
              }))
#endif
