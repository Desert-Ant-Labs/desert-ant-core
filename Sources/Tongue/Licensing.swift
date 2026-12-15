// Re-exported so `import Tongue` alone gives an app `DesertAnt.configure` and
// `InferenceContext`: the `DesertAnt` module is the runtime layer, which Tongue
// does not link.
@_exported import DesertAntBase
func licenseLoad() {
    licenseOnLoad(TongueModel.sdkInfo)
}

func licenseRun() {
    licenseOnRun(TongueModel.sdkInfo, deviceId: InferenceContext.deviceId)
}
