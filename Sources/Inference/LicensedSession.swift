/// The session under the license checks, for a model that drives its runtime's own entry points (Title's generation
/// on the Ant Kernels) rather than `run`, and licenses its runs itself.
public func unlicensed(_ session: any InferenceSession) -> any InferenceSession {
    (session as? LicensedSession)?.base ?? session
}

/// A session the factory built, with its model's license checks: one for this install when the
/// model loads, and one for each end-user device a run names.
struct LicensedSession: InferenceSession {
    let base: any InferenceSession
    let sdk: SDKInfo

    var runsConcurrently: Bool { base.runsConcurrently }

    func inputWidth(_ name: String) -> Int? { base.inputWidth(name) }

    func run(inputs: [String: Tensor], outputs: [String], deviceId: String?) async throws -> [Tensor] {
        licenseOnRun(sdk, deviceId: deviceId)
        return try await base.run(inputs: inputs, outputs: outputs, deviceId: deviceId)
    }
}
