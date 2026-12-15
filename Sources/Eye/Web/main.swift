// Eye's browser core: the multi-function ViT (ant/eye.antk) and Face's detector (ant/face_detect.antk,
// plus ant/face.antk for the faceprints variant) on the Ant Kernels' wasm build.
#if os(WASI) && DAL_WASM_ANT
import DesertAnt
import WasmBindings
@_spi(EyeBindings) import Eye

private func makeEye(files: [String: [UInt8]], faceprints: Bool) throws -> Eye {
    guard let meta = files[EyeModel.meta] else { throw EyeError.resourceMissing }
    var sessions: [String: any InferenceSession] = [:]
    var owner: AntSession?
    for function in EyeModel.functions {
        let s = try antWebSession(registered: EyeModel.antKernels, function: function, sharing: owner)
        if owner == nil { owner = s }
        sessions[function] = licensed(s, sdk: EyeModel.sdkInfo)
    }
    let detector = try antWebLicensedSession(registered: "ant/face_detect.antk", sdk: EyeModel.sdkInfo)
    let embedder = faceprints ? try antWebLicensedSession(registered: "ant/face.antk", sdk: EyeModel.sdkInfo) : nil
    return Eye(assets: try ModelAssets(sessions: sessions, meta: meta, faceDetector: detector,
                                       faceEmbedder: embedder, antFaces: true))
}

installWasmModel(
    WasmModel(EyeModel.self, binding: EyeBinding.self, sidecars: [EyeModel.meta], opensAntSession: false,
              selfHosted: { files, _ in try makeEye(files: files, faceprints: false) },
              selfHostedVariant: { variant, files, _ in
                  guard variant == "faceprints" else { throw EyeError.resourceMissing }
                  return try makeEye(files: files, faceprints: true)
              }))
#endif
