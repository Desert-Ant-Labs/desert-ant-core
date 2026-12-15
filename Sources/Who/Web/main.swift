// Who's browser core: speaker diarization on the Ant Kernels' wasm build (ant/who.antk and ant/voice.antk),
// with the int8 meta, mel banks, voice banks and embedding sidecars beside them.
#if os(WASI) && DAL_WASM_ANT
import DesertAnt
import WasmBindings
@_spi(WhoBindings) import Who


installWasmModel(
    WasmModel(WhoModel.self, binding: WhoBinding.self, sidecars: WhoModel.sidecars, opensAntSession: false) { files, _ in
        guard let meta = files[WhoModel.meta],
              let melBanks = files[WhoModel.melBanks],
              let voiceBanks = files[WhoModel.voiceBanks],
              let embedding = files[WhoModel.embedding] else {
            throw WhoError.modelNotFound
        }
        let diarizer = try antWebLicensedSession(registered: WhoModel.antKernels, sdk: WhoModel.sdkInfo)
        let voice = try antWebLicensedSession(registered: WhoModel.antKernelsVoice, sdk: WhoModel.sdkInfo)
        return WhoBound(try Who(assets: try ModelAssets.antKernels(
            metaJSON: String(decoding: meta, as: UTF8.self),
            melBanks: melBanks,
            voiceBanks: voiceBanks,
            embedding: embedding,
            diarizer: diarizer,
            voice: voice)))
    })
#endif
