import DesertAnt

/// The sidecar files and a ready inference session. The entry point for custom
/// deployments; the public Swift API loads assets itself.
@_spi(EarBindings)
public struct ModelAssets: Sendable {
    /// Contents of `languages.json`: the codes the head emits, in head order.
    public let languagesJSON: String
    /// Contents of `ear_meta.json`: frontend geometry and artifact description.
    public let metaJSON: String
    /// Contents of `mel_filters.f32`: `[mels, bins]` header then the table.
    public let melFilters: [UInt8]
    /// The platform's ready-to-run session for the model artifact.
    let session: any InferenceSession
    /// Whether `session` runs the Ant Kernels' file, whose tensors are `image` and `logits`.
    let antKernels: Bool

    /// Bindings entry point: build from an already-constructed session plus the sidecars.
    @_spi(EarBindings)
    public init(languagesJSON: String, metaJSON: String, melFilters: [UInt8],
                session: any InferenceSession, antKernels: Bool = false) {
        self.languagesJSON = languagesJSON
        self.metaJSON = metaJSON
        self.melFilters = melFilters
        self.session = session
        self.antKernels = antKernels
    }

    /// Build from a resolved model directory: read the sidecars and let the core
    /// pick this platform's session for the artifact.
    ///
    /// Where ``EarModel/antKernelsTargets`` include the device, the session runs the Ant Kernels' file with no other
    /// runtime to stand in: a missing file, one that doesn't load or a CPU whose self-test fails throws
    /// ``EarError/unsupported(_:)``, and a file too new for this SDK ``EarError/needsNewerSDK(_:)``. Elsewhere off Apple (the
    /// browser, other architectures) Ear doesn't load: ``EarError/unsupported(_:)``, never another runtime.
    static func ear(files: StoredModel, computeUnits: ComputeUnits = .all) async throws -> ModelAssets {
        #if os(Linux) || os(Android) || os(Windows)
        if EarModel.antKernelsTargets.includesCurrent {
            guard files.exists(EarModel.antKernels) else {
                throw EarError.unsupported("\(EarModel.antKernels) is not in the model's folder, and Ear runs only on the Ant Kernels here")
            }
            let session: any InferenceSession
            do {
                session = try await files.inferenceSession(model: EarModel.antKernels, sdk: EarModel.sdkInfo)
            } catch {
                if let newer = antKernelsNeedNewerSDK(error, model: EarModel.product, file: EarModel.antKernels,
                                                      sdk: EarModel.sdkVersion) {
                    throw EarError.needsNewerSDK(newer)
                }
                if let error = error as? InferenceError { throw EarError.unsupported(error.message) }
                throw EarError.unsupported("\(EarModel.antKernels) didn't load on the Ant Kernels: \(error)")
            }
            return ModelAssets(languagesJSON: try files.readString(EarModel.languages), metaJSON: try files.readString(EarModel.meta),
                               melFilters: try files.read(EarModel.melFilters), session: session, antKernels: true)
        }
        throw EarError.unsupported("Ear runs only on the Ant Kernels here, which don't run on this CPU architecture")
        #elseif os(WASI)
        throw EarError.unsupported("Ear doesn't run in the browser yet: it runs only on the Ant Kernels, which the web build doesn't have")
        #else
        return ModelAssets(
            languagesJSON: try files.readString(EarModel.languages),
            metaJSON: try files.readString(EarModel.meta),
            melFilters: try files.read(EarModel.melFilters),
            session: try await files.policySession(
                EarModel.artifact(for: .current), policy: EarModel.runtimePolicy,
                requested: computeUnits, model: EarModel.id, sdk: EarModel.sdkInfo))
        #endif
    }
}
